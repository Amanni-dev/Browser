const std = @import("std");
const am = @import("amanni");
const types = @import("types.zig");
const Search = @import("../Search.zig");
const Markdown = @import("../Markdown.zig");
const Intent = am.Intent.Intent;
const interactive = am.interactive;

const Allocator = std.mem.Allocator;

const ActionTag = enum {
    navigate,
    click,
    input,
    scroll,
    search,
    extract,
    back,
    forward,
    new_tab,
    switch_tab,
    close_tab,
    done,
};

/// Execute agent actions against the Lightpanda browser.
pub const ToolExecutor = struct {
    allocator: Allocator,
    app: *am.App,
    session: *am.Session,
    runner: *am.Session.Runner,
    state: *interactive.SessionState,

    yield_fn: ?*const fn () void = null,

    pub fn init(
        allocator: Allocator,
        app: *am.App,
        session: *am.Session,
        runner: *am.Session.Runner,
        state: *interactive.SessionState,
        yield_fn: ?*const fn () void,
    ) ToolExecutor {
        return .{
            .allocator = allocator,
            .app = app,
            .session = session,
            .runner = runner,
            .state = state,
            .yield_fn = yield_fn,
        };
    }

    pub fn execute(self: *ToolExecutor, action: types.Action) !types.ActionResult {
        const tag = std.meta.stringToEnum(ActionTag, action.name) orelse {
            return .{ .success = false, .error_message = try self.allocator.dupe(u8, "Unknown action") };
        };
        return switch (tag) {
            .navigate => self.executeNavigate(action),
            .click => self.executeClick(action),
            .input => self.executeInput(action),
            .scroll => self.executeScroll(action),
            .search => self.executeSearch(action),
            .extract => self.executeExtract(action),
            .back => self.executeBack(),
            .forward => self.executeForward(),
            .new_tab => self.executeNewTab(action),
            .switch_tab => self.executeSwitchTab(action),
            .close_tab => self.executeCloseTab(action),
            .done => self.executeDone(action),
        };
    }

    /// Navigate to a URL, wait for load, and refresh state.
    fn navigateTo(self: *ToolExecutor, url: []const u8, reason: am.Frame.NavigateReason, timeout_ms: u32) !types.ActionResult {
        const current_frame = self.session.currentFrame() orelse {
            return .{ .success = false, .error_message = try self.allocator.dupe(u8, "No active frame") };
        };

        const url_z = try self.allocator.dupeZ(u8, url);
        defer self.allocator.free(url_z);

        const encoded = am.URL.ensureEncoded(current_frame.call_arena, url_z, "UTF-8") catch |err| {
            return .{ .success = false, .error_message = try std.fmt.allocPrint(self.allocator, "URL encode failed: {s}", .{@errorName(err)}) };
        };

        self.session.initiateRootNavigation(current_frame._frame_id, encoded, .{
            .reason = reason,
            .kind = .{ .push = null },
        }) catch |err| {
            return .{ .success = false, .error_message = try std.fmt.allocPrint(self.allocator, "Navigation failed: {s}", .{@errorName(err)}) };
        };

        self.runner.wait(.{ .ms = timeout_ms, .until = .done }) catch |err| {
            return .{ .success = false, .error_message = try std.fmt.allocPrint(self.allocator, "Navigation timeout: {s}", .{@errorName(err)}) };
        };

        self.refreshState(.{ .url = url }) catch {};

        return .{ .success = true, .content = try std.fmt.allocPrint(self.allocator, "Navigated to {s}", .{url}) };
    }

    fn parseActionParams(action: types.Action, allocator: std.mem.Allocator) !std.json.Parsed(std.json.Value) {
        return std.json.parseFromSlice(std.json.Value, allocator, action.params, .{});
    }

    fn executeNavigate(self: *ToolExecutor, action: types.Action) !types.ActionResult {
        const parsed = try parseActionParams(action, self.allocator);
        defer parsed.deinit();
        const url_val = parsed.value.object.get("url") orelse return error.MissingParam;
        if (url_val != .string) return error.InvalidParam;
        return self.navigateTo(url_val.string, .address_bar, 10000);
    }

    fn executeClick(self: *ToolExecutor, action: types.Action) !types.ActionResult {
        const parsed = try parseActionParams(action, self.allocator);
        defer parsed.deinit();
        const index_val = parsed.value.object.get("index") orelse return error.MissingParam;
        if (index_val != .integer) return error.InvalidParam;
        const index: usize = @intCast(index_val.integer);

        if (index >= self.state.dom_index.items.len) {
            return .{
                .success = false,
                .error_message = try std.fmt.allocPrint(self.allocator, "Index {d} out of range (max {d})", .{ index, self.state.dom_index.items.len }),
            };
        }

        const entry = self.state.dom_index.items[index];

        // If it's a link with href, navigate
        if (std.mem.eql(u8, entry.kind, "link") and entry.href != null) {
            var result = try self.navigateTo(entry.href.?, .script, 5000);
            if (result.content) |old| self.allocator.free(old);
            result.content = try std.fmt.allocPrint(self.allocator, "Clicked link and navigated to {s}", .{entry.href.?});
            return result;
        }

        // Otherwise, dispatch a click event on the element
        const el = entry.node.is(am.Element) orelse {
            return .{ .success = false, .error_message = try self.allocator.dupe(u8, "Not an element") };
        };
        const html_el = el.is(am.Element.Html) orelse {
            return .{ .success = false, .error_message = try self.allocator.dupe(u8, "Not an HTML element") };
        };

        const current_frame = self.session.currentFrame() orelse {
            return .{ .success = false, .error_message = try self.allocator.dupe(u8, "No active frame") };
        };

        html_el.click(current_frame) catch |err| {
            return .{ .success = false, .error_message = try std.fmt.allocPrint(self.allocator, "Click failed: {s}", .{@errorName(err)}) };
        };

        self.runner.wait(.{ .ms = 5000, .until = .done }) catch {};
        self.refreshState(.{ .url = current_frame.url }) catch {};

        return .{ .success = true, .content = try std.fmt.allocPrint(self.allocator, "Clicked element [{d}]", .{index}) };
    }

    fn executeInput(self: *ToolExecutor, action: types.Action) !types.ActionResult {
        const parsed = try parseActionParams(action, self.allocator);
        defer parsed.deinit();
        const index_val = parsed.value.object.get("index") orelse return error.MissingParam;
        const text_val = parsed.value.object.get("text") orelse return error.MissingParam;
        if (index_val != .integer or text_val != .string) return error.InvalidParam;
        const index: usize = @intCast(index_val.integer);
        const text = text_val.string;

        if (index >= self.state.dom_index.items.len) {
            return .{
                .success = false,
                .error_message = try std.fmt.allocPrint(self.allocator, "Index {d} out of range (max {d})", .{ index, self.state.dom_index.items.len }),
            };
        }

        const entry = self.state.dom_index.items[index];
        const el = entry.node.is(am.Element) orelse {
            return .{ .success = false, .error_message = try self.allocator.dupe(u8, "Not an element") };
        };

        const current_frame = self.session.currentFrame() orelse {
            return .{ .success = false, .error_message = try self.allocator.dupe(u8, "No active frame") };
        };

        if (el.is(am.Element.Html.Input)) |input| {
            input.setValue(text, current_frame) catch |err| {
                return .{ .success = false, .error_message = try std.fmt.allocPrint(self.allocator, "Set value failed: {s}", .{@errorName(err)}) };
            };
        } else if (el.is(am.Element.Html.TextArea)) |textarea| {
            textarea.setValue(text, current_frame) catch |err| {
                return .{ .success = false, .error_message = try std.fmt.allocPrint(self.allocator, "Set value failed: {s}", .{@errorName(err)}) };
            };
        } else {
            return .{ .success = false, .error_message = try self.allocator.dupe(u8, "Not a fillable element") };
        }

        return .{ .success = true, .content = try std.fmt.allocPrint(self.allocator, "Filled [{d}] with \"{s}\"", .{ index, text }) };
    }

    fn executeScroll(self: *ToolExecutor, action: types.Action) !types.ActionResult {
        const parsed = try parseActionParams(action, self.allocator);
        defer parsed.deinit();
        const direction_val = parsed.value.object.get("direction") orelse return error.MissingParam;
        if (direction_val != .string) return error.InvalidParam;
        const direction = direction_val.string;

        const current_frame = self.session.currentFrame() orelse {
            return .{ .success = false, .error_message = try self.allocator.dupe(u8, "No active frame") };
        };

        // TODO: implement scroll via JavaScript evaluation
        // current_frame.evaluate("window.scrollBy(0, 500)") etc.

        self.refreshState(.{ .url = current_frame.url }) catch {};

        return .{ .success = true, .content = try std.fmt.allocPrint(self.allocator, "Scrolled {s}", .{direction}) };
    }

    fn executeSearch(self: *ToolExecutor, action: types.Action) !types.ActionResult {
        const parsed = try parseActionParams(action, self.allocator);
        defer parsed.deinit();
        const query_val = parsed.value.object.get("query") orelse return error.MissingParam;
        if (query_val != .string) return error.InvalidParam;
        const query = query_val.string;

        const search_url = Search.buildDuckDuckGoUrl(self.allocator, query) catch |err| {
            return .{ .success = false, .error_message = try std.fmt.allocPrint(self.allocator, "Search failed: {s}", .{@errorName(err)}) };
        };
        defer self.allocator.free(search_url);
        const current_frame = self.session.currentFrame() orelse {
            return .{ .success = false, .error_message = try self.allocator.dupe(u8, "No active frame") };
        };

        const search_url_z = try self.allocator.dupeZ(u8, search_url);
        defer self.allocator.free(search_url_z);

        const encoded = am.URL.ensureEncoded(current_frame.call_arena, search_url_z, "UTF-8") catch |err| {
            return .{ .success = false, .error_message = try std.fmt.allocPrint(self.allocator, "URL encode failed: {s}", .{@errorName(err)}) };
        };

        self.session.initiateRootNavigation(current_frame._frame_id, encoded, .{
            .reason = .address_bar,
            .kind = .{ .push = null },
        }) catch |err| {
            return .{ .success = false, .error_message = try std.fmt.allocPrint(self.allocator, "Navigation failed: {s}", .{@errorName(err)}) };
        };

        self.runner.wait(.{ .ms = 10000, .until = .done }) catch |err| {
            return .{ .success = false, .error_message = try std.fmt.allocPrint(self.allocator, "Search timeout: {s}", .{@errorName(err)}) };
        };

        _ = self.runner.waitForSelector("h2", 3000) catch null;

        self.refreshState(.{ .search = query }) catch {};

        return .{ .success = true, .content = try std.fmt.allocPrint(self.allocator, "Searched: {s}", .{query}) };
    }

    fn executeExtract(self: *ToolExecutor, action: types.Action) !types.ActionResult {
        const parsed = try parseActionParams(action, self.allocator);
        defer parsed.deinit();
        const query_val = parsed.value.object.get("query") orelse return error.MissingParam;
        if (query_val != .string) return error.InvalidParam;
        const query = query_val.string;

        // Build markdown of current page
        var aw = std.Io.Writer.Allocating.init(self.allocator);
        defer aw.deinit();

        const current_frame = self.session.currentFrame() orelse {
            return .{ .success = false, .error_message = try self.allocator.dupe(u8, "No active frame") };
        };

        Markdown.renderPage(.{ .url = current_frame.url }, current_frame, &aw.writer, null) catch |err| {
            return .{ .success = false, .error_message = try std.fmt.allocPrint(self.allocator, "Render failed: {s}", .{@errorName(err)}) };
        };

        const markdown = aw.written();

        const max_len: usize = 8000;
        const content = if (markdown.len > max_len) markdown[0..max_len] else markdown;
        return .{
            .success = true,
            .content = try std.fmt.allocPrint(self.allocator, "Extracted for '{s}':\n{s}", .{ query, content }),
        };
    }

    fn executeBack(self: *ToolExecutor) !types.ActionResult {
        const current_frame = self.session.currentFrame() orelse {
            return .{ .success = false, .error_message = try self.allocator.dupe(u8, "No active frame") };
        };

        _ = self.session.navigation.back(current_frame) catch |err| {
            const msg = switch (err) {
                error.InvalidStateError => "no previous page in history",
                else => @errorName(err),
            };
            return .{ .success = false, .error_message = try std.fmt.allocPrint(self.allocator, "Back failed: {s}", .{msg}) };
        };

        self.runner.wait(.{ .ms = 10000, .until = .done }) catch |err| {
            return .{ .success = false, .error_message = try std.fmt.allocPrint(self.allocator, "Back wait failed: {s}", .{@errorName(err)}) };
        };

        const final_frame = self.session.currentFrame() orelse {
            return .{ .success = false, .error_message = try self.allocator.dupe(u8, "Frame closed after back") };
        };

        self.refreshState(.{ .url = final_frame.url }) catch {};
        return .{ .success = true, .content = try self.allocator.dupe(u8, "Went back") };
    }

    fn executeForward(self: *ToolExecutor) !types.ActionResult {
        const current_frame = self.session.currentFrame() orelse {
            return .{ .success = false, .error_message = try self.allocator.dupe(u8, "No active frame") };
        };

        _ = self.session.navigation.forward(current_frame) catch |err| {
            const msg = switch (err) {
                error.InvalidStateError => "no next page in history",
                else => @errorName(err),
            };
            return .{ .success = false, .error_message = try std.fmt.allocPrint(self.allocator, "Forward failed: {s}", .{msg}) };
        };

        self.runner.wait(.{ .ms = 10000, .until = .done }) catch |err| {
            return .{ .success = false, .error_message = try std.fmt.allocPrint(self.allocator, "Forward wait failed: {s}", .{@errorName(err)}) };
        };

        const final_frame = self.session.currentFrame() orelse {
            return .{ .success = false, .error_message = try self.allocator.dupe(u8, "Frame closed after forward") };
        };

        self.refreshState(.{ .url = final_frame.url }) catch {};
        return .{ .success = true, .content = try self.allocator.dupe(u8, "Went forward") };
    }

    fn executeNewTab(self: *ToolExecutor, action: types.Action) !types.ActionResult {
        const browser = self.session.browser;
        var notification = try am.Notification.init(self.allocator);
        errdefer notification.deinit();
        const new_session = try browser.newSession(notification);
        _ = try new_session.createPage();

        const parsed = try parseActionParams(action, self.allocator);
        defer parsed.deinit();
        if (parsed.value.object.get("url")) |url_val| {
            if (url_val == .string) {
                const url = url_val.string;
                const current_frame = new_session.currentFrame() orelse {
                    return .{ .success = false, .error_message = try self.allocator.dupe(u8, "No frame in new tab") };
                };
                const url_z = try self.allocator.dupeZ(u8, url);
                defer self.allocator.free(url_z);
                const encoded = am.URL.ensureEncoded(current_frame.call_arena, url_z, "UTF-8") catch |err| {
                    return .{ .success = false, .error_message = try std.fmt.allocPrint(self.allocator, "URL encode failed: {s}", .{@errorName(err)}) };
                };
                new_session.initiateRootNavigation(current_frame._frame_id, encoded, .{
                    .reason = .address_bar,
                    .kind = .{ .push = null },
                }) catch |err| {
                    return .{ .success = false, .error_message = try std.fmt.allocPrint(self.allocator, "Navigation failed: {s}", .{@errorName(err)}) };
                };
                var runner = try new_session.runner(.{});
                runner.wait(.{ .ms = 10000, .until = .done }) catch {};
            }
        }

        return .{
            .success = true,
            .content = try std.fmt.allocPrint(self.allocator, "Opened new tab [{d}]", .{browser.sessions.items.len - 1}),
        };
    }

    fn executeSwitchTab(self: *ToolExecutor, action: types.Action) !types.ActionResult {
        const parsed = try parseActionParams(action, self.allocator);
        defer parsed.deinit();
        const index_val = parsed.value.object.get("index") orelse return error.MissingParam;
        if (index_val != .integer) return error.InvalidParam;
        const index: usize = @intCast(index_val.integer);

        const browser = self.session.browser;
        if (index >= browser.sessions.items.len) {
            return .{ .success = false, .error_message = try std.fmt.allocPrint(self.allocator, "Tab {d} does not exist (max {d})", .{ index, browser.sessions.items.len - 1 }) };
        }
        if (!browser.switchSession(index)) {
            return .{ .success = false, .error_message = try std.fmt.allocPrint(self.allocator, "Failed to switch to tab {d}", .{index}) };
        }

        const new_session = browser.currentSession() orelse {
            return .{ .success = false, .error_message = try std.fmt.allocPrint(self.allocator, "Tab {d} is not available", .{index}) };
        };

        // Update our session reference
        self.session = new_session;
        // Runner is created on-demand; we keep a pointer to it in our state
        const runner_ptr = try self.allocator.create(am.Session.Runner);
        runner_ptr.* = try new_session.runner(.{});
        self.runner = runner_ptr;
        self.refreshState(.{ .url = new_session.currentFrame().?.url }) catch {};

        return .{
            .success = true,
            .content = try std.fmt.allocPrint(self.allocator, "Switched to tab [{d}]", .{index}),
        };
    }

    fn executeCloseTab(self: *ToolExecutor, action: types.Action) !types.ActionResult {
        const parsed = try parseActionParams(action, self.allocator);
        defer parsed.deinit();
        const index_val = parsed.value.object.get("index") orelse return error.MissingParam;
        if (index_val != .integer) return error.InvalidParam;
        const index: usize = @intCast(index_val.integer);

        const browser = self.session.browser;
        if (browser.sessions.items.len <= 1) {
            return .{ .success = false, .error_message = try self.allocator.dupe(u8, "Cannot close the last tab") };
        }
        if (index >= browser.sessions.items.len) {
            return .{ .success = false, .error_message = try std.fmt.allocPrint(self.allocator, "Tab {d} does not exist (max {d})", .{ index, browser.sessions.items.len - 1 }) };
        }
        browser.closeSession(index);

        const new_session = browser.currentSession() orelse {
            return .{ .success = false, .error_message = try self.allocator.dupe(u8, "No active session after close") };
        };
        self.session = new_session;
        const runner_ptr = try self.allocator.create(am.Session.Runner);
        runner_ptr.* = try new_session.runner(.{});
        self.runner = runner_ptr;
        self.refreshState(.{ .url = self.session.currentFrame().?.url }) catch {};

        return .{
            .success = true,
            .content = try std.fmt.allocPrint(self.allocator, "Closed tab [{d}]. Active: [{d}]", .{ index, browser.active_session }),
        };
    }

    fn executeDone(self: *ToolExecutor, action: types.Action) !types.ActionResult {
        const parsed = try parseActionParams(action, self.allocator);
        defer parsed.deinit();
        const success_val = parsed.value.object.get("success") orelse return error.MissingParam;
        const text_val = parsed.value.object.get("text") orelse return error.MissingParam;
        if (success_val != .bool or text_val != .string) return error.InvalidParam;

        return .{
            .success = success_val.bool,
            .content = try self.allocator.dupe(u8, text_val.string),
            .is_done = true,
        };
    }

    /// Refresh the DOM index state after navigation or click.
    fn refreshState(self: *ToolExecutor, intent: Intent) !void {
        self.state.reset();
        const current_frame = self.session.currentFrame() orelse return;

        var aw = std.Io.Writer.Allocating.init(self.allocator);
        defer aw.deinit();

        Markdown.renderPage(intent, current_frame, &aw.writer, self.state) catch {};
    }
};
