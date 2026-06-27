const std = @import("std");
const am = @import("amanni");

const types = @import("types.zig");
const LLM = @import("LLM.zig").LLM;
const Prompts = @import("Prompts.zig");
const Tools = @import("Tools.zig");
const ToolExecutor = @import("ToolExecutor.zig").ToolExecutor;
const Context = @import("Context.zig");
const History = @import("History.zig").History;

const Allocator = std.mem.Allocator;
const Intent = am.Intent.Intent;
const interactive = am.interactive;

/// Autonomous web agent for Lightpanda.
pub const Agent = struct {
    allocator: Allocator,
    config: types.AgentConfig,
    llm: LLM,
    history: History,
    notification: *am.Notification,

    // Browser context
    app: *am.App,
    browser: *am.Browser,
    session: *am.Session,
    runner: am.Session.Runner,
    state: interactive.SessionState,

    pub fn init(allocator: Allocator, app: *am.App, llm_config: types.LLMConfig, agent_config: types.AgentConfig) !Agent {
        const browser = try allocator.create(am.Browser);
        errdefer allocator.destroy(browser);
        try browser.init(app, .{}, null);
        errdefer browser.deinit();

        try browser.http_client.setUserAgentOverride(
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
        );

        const notification = try am.Notification.init(allocator);
        errdefer notification.deinit();

        var session = try browser.newSession(notification);
        errdefer browser.closeAllSessions();

        _ = try session.createPage();

        const runner = try session.runner(.{});

        var state = interactive.SessionState.init(allocator);
        errdefer state.deinit();

        var llm = try LLM.init(allocator, llm_config);
        errdefer llm.deinit();

        return .{
            .allocator = allocator,
            .config = agent_config,
            .llm = llm,
            .history = History.init(allocator),
            .notification = notification,
            .app = app,
            .browser = browser,
            .session = session,
            .runner = runner,
            .state = state,
        };
    }

    pub fn deinit(self: *Agent) void {
        self.llm.deinit();
        self.history.deinit();
        self.state.deinit();
        self.browser.deinit();
        self.allocator.destroy(self.browser);
        // Notification.deinit already calls allocator.destroy(self)
        self.notification.deinit();
    }

    /// Run the agent on a task.
    pub fn run(self: *Agent, task: []const u8) !types.AgentResult {
        // Bootstrap: perform an initial action so the first context is meaningful.
        try self.bootstrapNavigation(task);

        var failures: usize = 0;
        var step: usize = 0;
        var last_action_sig: ?[]u8 = null;
        defer if (last_action_sig) |s| self.allocator.free(s);
        var repeat_count: usize = 0;

        while (step < self.config.max_steps) : (step += 1) {
            std.log.info("[Agent] Step {d}/{d}, failures={d}", .{ step, self.config.max_steps, failures });

            const frame = self.session.currentFrame() orelse {
                std.log.info("[Agent] Break: no current frame", .{});
                break;
            };

            var ctx = Context.buildContext(self.allocator, self.session, frame, .{ .url = frame.url }) catch |err| {
                std.log.info("[Agent] Break: buildContext failed: {s}", .{@errorName(err)});
                break;
            };
            defer ctx.deinit(self.allocator);

            const user_prompt = Prompts.buildUserPrompt(
                self.allocator,
                task,
                ctx.url,
                ctx.title,
                ctx.markdown,
                self.history.steps.items,
                &[_]Prompts.TabInfo{},
                0,
                &[_][]const u8{},
                &[_][]const u8{},
            ) catch |err| {
                std.log.info("[Agent] Break: buildUserPrompt failed: {s}", .{@errorName(err)});
                break;
            };
            defer self.allocator.free(user_prompt);

            const today_date = formatTodayDate(self.allocator) catch |err| {
                std.log.info("[Agent] formatTodayDate failed: {s}", .{@errorName(err)});
                break;
            };
            defer self.allocator.free(today_date);
            const system_prompt = Prompts.systemPrompt(self.allocator, today_date) catch |err| {
                std.log.info("[Agent] systemPrompt failed: {s}", .{@errorName(err)});
                break;
            };
            defer self.allocator.free(system_prompt);
            const raw_response = self.llm.complete(system_prompt, user_prompt) catch |err| {
                std.log.info("[Agent] LLM call failed: {s} (failures={d})", .{ @errorName(err), failures + 1 });
                failures += 1;
                if (failures >= self.config.max_failures) {
                    std.log.info("[Agent] Break: max failures reached", .{});
                    break;
                }
                continue;
            };
            defer self.allocator.free(raw_response);
            std.log.info("[Agent] LLM response len={d}", .{raw_response.len});

            const actions = Tools.parseActions(self.allocator, raw_response) catch |err| {
                std.log.info("[Agent] parseActions failed: {s} (failures={d})", .{ @errorName(err), failures + 1 });
                failures += 1;
                if (failures >= self.config.max_failures) break;
                continue;
            };
            defer {
                for (actions) |*a| a.deinit(self.allocator);
                self.allocator.free(actions);
            }
            std.log.info("[Agent] Parsed {d} actions", .{actions.len});

            if (actions.len == 0) {
                std.log.info("[Agent] No actions returned (failures={d})", .{failures + 1});
                failures += 1;
                if (failures >= self.config.max_failures) break;
                continue;
            }

            const sig = std.fmt.allocPrint(self.allocator, "{s}|{s}", .{ actions[0].name, actions[0].params }) catch null;
            var is_repeat = false;
            if (sig) |s| {
                defer self.allocator.free(s);
                if (last_action_sig) |prev| {
                    const same_action = std.mem.eql(u8, prev, s);
                    const fuzzy_action = (std.mem.eql(u8, actions[0].name, "extract") or
                        std.mem.eql(u8, actions[0].name, "capture") or
                        std.mem.eql(u8, actions[0].name, "scroll")) and
                        std.mem.startsWith(u8, prev, actions[0].name) and
                        std.mem.startsWith(u8, s, actions[0].name);
                    if (same_action or fuzzy_action) {
                        is_repeat = true;
                    } else {
                        self.allocator.free(prev);
                        last_action_sig = self.allocator.dupe(u8, s) catch null;
                        repeat_count = 1;
                    }
                } else {
                    last_action_sig = self.allocator.dupe(u8, s) catch null;
                    repeat_count = 1;
                }
            }
            if (is_repeat) repeat_count += 1;

            if (repeat_count >= 3) {
                std.log.info("[Agent] Loop detected: same action repeated {d} times", .{repeat_count});
                failures += 1;
                if (failures >= self.config.max_failures) {
                    std.log.info("[Agent] Break: max failures reached (loop)", .{});
                    break;
                }
                continue;
            }

            var executor = ToolExecutor.init(
                self.allocator,
                self.app,
                self.session,
                &self.runner,
                &self.state,
                null,
            );

            var step_results = std.ArrayList(types.ActionResult).empty;
            defer {
                for (step_results.items) |*r| r.deinit(self.allocator);
                step_results.deinit(self.allocator);
            }

            var done_result: ?types.ActionResult = null;

            for (actions) |action| {
                const result = executor.execute(action) catch |err| {
                    const err_msg = try std.fmt.allocPrint(self.allocator, "Execute error: {s}", .{@errorName(err)});
                    try step_results.append(self.allocator, .{ .success = false, .error_message = err_msg });
                    continue;
                };

                try step_results.append(self.allocator, result);

                if (result.is_done) {
                    done_result = result;
                    break;
                }
            }

            // Deep-clone actions and results into owned slices for history
            const owned_actions = try self.allocator.alloc(types.Action, actions.len);
            errdefer self.allocator.free(owned_actions);
            for (actions, 0..) |action, i| {
                owned_actions[i] = try action.clone(self.allocator);
            }

            const owned_results = try self.allocator.alloc(types.ActionResult, step_results.items.len);
            errdefer self.allocator.free(owned_results);
            for (step_results.items, 0..) |result, i| {
                owned_results[i] = try result.clone(self.allocator);
            }

            try self.history.addStep(owned_actions, owned_results, null);

            if (done_result) |dr| {
                return .{
                    .success = dr.success,
                    .content = try self.allocator.dupe(u8, dr.content orelse ""),
                    .steps_taken = step + 1,
                };
            }

            if (self.history.errorCount() >= self.config.max_failures) {
                break;
            }

            // Brief pause to avoid hitting API rate limits.
            std.Thread.sleep(1_000_000_000);
        }
        return .{
            .success = false,
            .content = try self.allocator.dupe(u8, "Max steps reached without completing the task."),
            .steps_taken = step,
        };
    }

    /// Bootstrap navigation: direct URL if task starts with http, otherwise DuckDuckGo search.
    fn bootstrapNavigation(self: *Agent, task: []const u8) !void {
        var executor = ToolExecutor.init(
            self.allocator,
            self.app,
            self.session,
            &self.runner,
            &self.state,
            null,
        );

        if (std.mem.startsWith(u8, task, "http://") or std.mem.startsWith(u8, task, "https://")) {
            var action = types.Action{ .name = try self.allocator.dupe(u8, "navigate"), .params = try std.fmt.allocPrint(self.allocator, "{{\"url\":\"{s}\"}}", .{task}) };
            defer action.deinit(self.allocator);

            var result = executor.execute(action) catch |err| {
                std.log.info("[Agent] Bootstrap navigate failed: {s}", .{@errorName(err)});
                return;
            };
            defer result.deinit(self.allocator);
            std.log.info("[Agent] Bootstrap: {s}", .{result.content orelse ""});
        } else {
            var action = types.Action{ .name = try self.allocator.dupe(u8, "search"), .params = try std.fmt.allocPrint(self.allocator, "{{\"query\":\"{s}\"}}", .{task}) };
            defer action.deinit(self.allocator);

            var result = executor.execute(action) catch |err| {
                std.log.info("[Agent] Bootstrap search failed: {s}", .{@errorName(err)});
                return;
            };
            defer result.deinit(self.allocator);
            std.log.info("[Agent] Bootstrap: {s}", .{result.content orelse ""});
        }
    }
};

/// Format today's date and time as a human-readable string.
fn formatTodayDate(allocator: std.mem.Allocator) ![]const u8 {
    const ts = std.time.timestamp();
    const epoch_secs = std.time.epoch.EpochSeconds{ .secs = @intCast(ts) };
    const epoch_day = epoch_secs.getEpochDay();
    const year_day = epoch_day.calculateYearDay();
    const month_day = year_day.calculateMonthDay();
    const months = [_][]const u8{ "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December" };
    const day_names = [_][]const u8{ "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday" };
    const days_since_epoch = @divFloor(ts, 86400);
    const dow = @mod(days_since_epoch + 4, 7); // 1970-01-01 was Thursday (4 if Sunday=0)
    const secs_in_day: u32 = @intCast(@mod(ts, 86400));
    const hours = secs_in_day / 3600;
    const mins = (secs_in_day % 3600) / 60;
    return std.fmt.allocPrint(allocator, "{s}, {d} {s} {d}, {d:0>2}:{d:0>2} UTC", .{
        day_names[@intCast(dow)],
        month_day.day_index + 1,
        months[@intFromEnum(month_day.month) - 1],
        year_day.year,
        hours,
        mins,
    });
}
