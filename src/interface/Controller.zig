// Copyright (C) 2026  Amanni
//
// hello@amanni.dev
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU Affero General Public License as
// published by the Free Software Foundation, either version 3 of the
// License, or (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

const std = @import("std");
const am = @import("amanni");
const Window = @import("Window.zig").Window;
const Renderer = @import("Renderer.zig");
const agent_types = @import("../agent/types.zig");
const LLM = @import("../agent/LLM.zig").LLM;
const History = @import("../agent/History.zig").History;
const Prompts = @import("../agent/Prompts.zig");
const Tools = @import("../agent/Tools.zig");
const ToolExecutor = @import("../agent/ToolExecutor.zig").ToolExecutor;
const SessionMemory = @import("SessionMemory.zig").SessionMemory;
const DesignFingerprint = @import("SessionMemory.zig").DesignFingerprint;
const InterfaceManifest = @import("InterfaceManifest.zig").InterfaceManifest;
const BehavioralTracker = @import("BehavioralTracker.zig").BehavioralTracker;
const LiquidLayout = @import("LiquidLayout.zig").LiquidLayout;
const TabManager = @import("TabManager.zig").TabManager;
const BackgroundAgent = @import("BackgroundAgent.zig").BackgroundAgent;
const SearchEngineClient = @import("../search/SearchEngineClient.zig").SearchEngineClient;
const inference_api = @import("inference").api;

const Allocator = std.mem.Allocator;
const SessionState = am.interactive.SessionState;

const LANDING_PAGE =
    \\<!DOCTYPE html>
    \\<html><head><meta charset="utf-8"><style>
    \\*{margin:0;padding:0;box-sizing:border-box;}
    \\body{background:#fff;font-family:-apple-system,BlinkMacSystemFont,system-ui,sans-serif;}
    \\.wrap{display:flex;flex-direction:column;align-items:center;justify-content:center;height:100vh;}
    \\input{width:480px;padding:14px 18px;border:1px solid #d1d5db;border-radius:8px;font-size:16px;outline:none;}
    \\input:focus{border-color:#111;}
    \\.loader{display:none;margin-top:24px;width:20px;height:20px;border:2px solid #e5e7eb;border-top-color:#111;border-radius:50%;animation:spin 1s linear infinite;}
    \\@keyframes spin{to{transform:rotate(360deg);}}
    \\</style></head><body>
    \\<div class="wrap">
    \\<input id="q" type="text" autocomplete="off" autofocus/>
    \\<div class="loader" id="loader"></div>
    \\</div>
    \\<script>
    \\const q=document.getElementById('q');
    \\q.addEventListener('keydown',function(e){if(e.key==='Enter'&&q.value.trim()){window.webkit.messageHandlers.zigBridge.postMessage(JSON.stringify({t:'q',v:q.value.trim()}));q.blur();}});
    \\function showLoader(){document.getElementById('loader').style.display='block';document.getElementById('q').style.display='none';}
    \\function hideLoader(){document.getElementById('loader').style.display='none';document.getElementById('q').style.display='block';}
    \\document.addEventListener('click',function(e){const el=e.target.closest('[data-index]');if(el){e.preventDefault();window.webkit.messageHandlers.zigBridge.postMessage(JSON.stringify({t:'c',v:el.dataset.index}));}});
    \\let lastScrollY=window.scrollY,lastScrollT=Date.now();
    \\window.addEventListener('scroll',function(){const now=Date.now();if(now-lastScrollT>50){window.webkit.messageHandlers.zigBridge.postMessage(JSON.stringify({t:'s',v:window.scrollY,ts:now}));lastScrollT=now;}});
    \\window.addEventListener('resize',function(){window.webkit.messageHandlers.zigBridge.postMessage(JSON.stringify({t:'r',v:window.innerWidth+'x'+window.innerHeight,ts:Date.now()}));});
    \\window.liquid={condense:function(){},expand:function(){},restore:function(){},focus:function(){},promoteSection:function(){},fadeOthers:function(){},restoreOpacity:function(){},clearHighlight:function(){},setBadge:function(){}};
    \\setInterval(function(){window.webkit.messageHandlers.zigBridge.postMessage(JSON.stringify({t:'n',v:'check',ts:Date.now()}));},3000);
    \\</script></body></html>
;

fn isUrl(s: []const u8) bool {
    return std.mem.startsWith(u8, s, "http://") or std.mem.startsWith(u8, s, "https://");
}

fn isSearchEngine(url: []const u8) bool {
    return std.mem.indexOf(u8, url, "duckduckgo.com") != null or
        std.mem.indexOf(u8, url, "google.com/search") != null or
        std.mem.indexOf(u8, url, "bing.com/search") != null;
}

fn replaceSpaces(allocator: Allocator, s: []const u8) ![]const u8 {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);
    for (s) |c| {
        try buf.append(allocator, if (c == ' ') '+' else c);
    }
    return buf.toOwnedSlice(allocator);
}

fn isActionableInput(entry: am.interactive.DomIndexEntry) bool {
    return std.mem.eql(u8, entry.kind, "input");
}

pub const Controller = struct {
    allocator: Allocator,
    app: *am.App,
    window: Window,
    llm: LLM,
    llm_config: agent_types.LLMConfig,
    ui_llm: LLM,
    ui_llm_config: agent_types.LLMConfig,
    agent_config: agent_types.AgentConfig,

    browser: ?*am.Browser,
    notification: ?*am.Notification,
    session: ?*am.Session,
    state: SessionState,
    memory: ?SessionMemory,
    manifest: InterfaceManifest,
    tracker: BehavioralTracker,
    liquid: LiquidLayout,
    tabs: TabManager,
    search_engine: SearchEngineClient,
    current_goal: ?[]const u8,
    work_mutex: std.Thread.Mutex,
    is_agent_mode: bool,

    pub fn init(allocator: Allocator, app: *am.App) !Controller {
        var llm_config = am.AgentConfig.loadLLMConfig(allocator, "llm_config.json") catch agent_types.LLMConfig{ .provider = "groq", .model = "llama3-70b-8192", .api_key = null, .base_url = null, .local_model_path = null };
        errdefer am.AgentConfig.deinitLLMConfig(&llm_config, allocator);

        var llm = try LLM.init(allocator, llm_config);
        errdefer llm.deinit();

        var ui_llm_config = am.AgentConfig.loadLLMConfig(allocator, "ui_llm_config.json") catch agent_types.LLMConfig{ .provider = "cerebras", .model = "gpt-oss-120b", .api_key = null, .base_url = null, .local_model_path = null };
        errdefer am.AgentConfig.deinitLLMConfig(&ui_llm_config, allocator);
        var ui_llm = try LLM.init(allocator, ui_llm_config);
        errdefer ui_llm.deinit();

        const agent_config = am.AgentConfig.loadAgentConfig(allocator, "agent_config.json") catch agent_types.AgentConfig{};

        var ctrl = Controller{
            .allocator = allocator,
            .app = app,
            .window = Window.create(),
            .llm = llm,
            .llm_config = llm_config,
            .ui_llm = ui_llm,
            .ui_llm_config = ui_llm_config,
            .agent_config = agent_config,
            .browser = null,
            .notification = null,
            .session = null,
            .state = SessionState.init(allocator),
            .memory = null,
            .manifest = InterfaceManifest.init(allocator),
            .tracker = BehavioralTracker.init(allocator),
            .liquid = undefined,
            .tabs = TabManager.init(allocator),
            .search_engine = blk: {
                const se_url = std.process.getEnvVarOwned(allocator, "AMANNI_SE_URL") catch "http://localhost:8080";
                const se_key = std.process.getEnvVarOwned(allocator, "AMANNI_SE_API_KEY") catch null;
                break :blk SearchEngineClient.init(allocator, se_url, se_key);
            },
            .current_goal = null,
            .work_mutex = .{},
            .is_agent_mode = false,
        };
        ctrl.liquid = LiquidLayout.init(allocator, ctrl.window);
        return ctrl;
    }

    pub fn deinit(self: *Controller) void {
        self.tabs.deinit();
        self.state.deinit();
        if (self.memory) |*m| m.deinit();
        self.manifest.deinit();
        self.tracker.deinit();
        self.liquid.deinit();
        if (self.current_goal) |g| self.allocator.free(g);
        self.window.destroy();
        self.llm.deinit();
        am.AgentConfig.deinitLLMConfig(&self.llm_config, self.allocator);
        self.ui_llm.deinit();
        am.AgentConfig.deinitLLMConfig(&self.ui_llm_config, self.allocator);
        if (self.session) |_| {
            if (self.browser) |b| b.closeAllSessions();
        }
        if (self.browser) |b| {
            b.deinit();
            self.allocator.destroy(b);
        }
        if (self.notification) |n| {
            n.deinit();
        }
    }

    pub fn start(self: *Controller) !void {
        const network_thread = try std.Thread.spawn(.{}, struct {
            fn run(a: *am.App) void {
                a.network.run();
            }
        }.run, .{self.app});

        setGlobalController(self);
        inference_api.yield_fn = struct {
            fn yield() void {
                if (getGlobalController()) |ctrl| ctrl.window.flush();
            }
        }.yield;
        self.window.setHandler(struct {
            fn cb(msg: []const u8) void {
                if (getGlobalController()) |ctrl| ctrl.handleMessage(msg);
            }
        }.cb);
        self.window.setHtml(LANDING_PAGE);
        self.window.run();

        self.app.network.stop();
        network_thread.join();
    }

    fn handleMessage(self: *Controller, msg: []const u8) void {
        std.log.info("[INTERFACE] Message from UI: {s}\n", .{msg});
        const parsed = std.json.parseFromSlice(std.json.Value, self.allocator, msg, .{}) catch |err| {
            std.log.err("[INTERFACE] Failed to parse UI message: {s}\n", .{@errorName(err)});
            return;
        };
        defer parsed.deinit();

        const root = parsed.value;
        if (root != .object) return;
        const t_val = root.object.get("t") orelse return;
        if (t_val != .string) return;
        const msg_type = t_val.string;

        const ts_val = root.object.get("ts");
        const now_ms: i64 = if (ts_val) |ts|
            if (ts == .integer) ts.integer else std.time.milliTimestamp()
        else
            std.time.milliTimestamp();

        if (std.mem.eql(u8, msg_type, "q")) {
            const v_val = root.object.get("v") orelse return;
            if (v_val != .string) return;
            const query = self.allocator.dupe(u8, v_val.string) catch return;
            std.log.info("[INTERFACE] Query received, showing loader...\n", .{});
            self.window.evalJs("showLoader()");
            self.window.flush();
            defer self.allocator.free(query);
            self.processQuery(query);
        } else if (std.mem.eql(u8, msg_type, "c")) {
            const v_val = root.object.get("v") orelse return;
            if (v_val != .string) return;
            const index = std.fmt.parseInt(usize, v_val.string, 10) catch return;
            self.tracker.recordClick(index, now_ms);
            std.log.info("[INTERFACE] Click received idx={d}, showing loader...\n", .{index});
            self.window.evalJs("showLoader()");
            self.window.flush();
            self.processClick(index);
        } else if (std.mem.eql(u8, msg_type, "i")) {
            const v_val = root.object.get("v") orelse return;
            if (v_val != .string) return;
            const index = std.fmt.parseInt(usize, v_val.string, 10) catch return;
            const text_val = root.object.get("text") orelse return;
            if (text_val != .string) return;
            const text = self.allocator.dupe(u8, text_val.string) catch return;
            self.tracker.recordInput(index, now_ms);
            std.log.info("[INTERFACE] Input received idx={d}, showing loader...\n", .{index});
            self.window.evalJs("showLoader()");
            self.window.flush();
            defer self.allocator.free(text);
            self.processInput(index, text);
        } else if (std.mem.eql(u8, msg_type, "h")) {
            const v_val = root.object.get("v") orelse return;
            if (v_val != .string) return;
            const index = std.fmt.parseInt(usize, v_val.string, 10) catch return;
            const enter_val = root.object.get("enter");
            const is_enter = if (enter_val) |e| e == .bool and e.bool else true;
            if (is_enter) {
                self.tracker.recordHoverEnter(index, now_ms);
                std.log.info("[INTERFACE] Hover enter idx={d}\n", .{index});
            } else {
                self.tracker.recordHoverExit(index, now_ms);
                std.log.info("[INTERFACE] Hover exit idx={d}\n", .{index});
            }
        } else if (std.mem.eql(u8, msg_type, "s")) {
            const v_val = root.object.get("v") orelse return;
            const scroll_y: f32 = if (v_val == .integer)
                @floatFromInt(v_val.integer)
            else if (v_val == .float)
                @floatCast(v_val.float)
            else
                return;
            self.tracker.recordScroll(scroll_y, now_ms);
            std.log.info("[INTERFACE] Scroll y={d:.0} v={d:.0}\n", .{ scroll_y, self.tracker.getScrollVelocity() });
        } else if (std.mem.eql(u8, msg_type, "f")) {
            const v_val = root.object.get("v") orelse return;
            if (v_val != .string) return;
            const index = std.fmt.parseInt(usize, v_val.string, 10) catch return;
            self.tracker.recordFocus(index, now_ms);
            std.log.info("[INTERFACE] Focus idx={d}\n", .{index});
        } else if (std.mem.eql(u8, msg_type, "r")) {
            const v_val = root.object.get("v") orelse return;
            if (v_val != .string) return;
            const wh = v_val.string;
            const x_idx = std.mem.indexOf(u8, wh, "x") orelse return;
            const w = std.fmt.parseInt(u32, wh[0..x_idx], 10) catch return;
            const h = std.fmt.parseInt(u32, wh[x_idx + 1 ..], 10) catch return;
            self.tracker.recordResize(w, h, now_ms);
            std.log.info("[INTERFACE] Resize {d}x{d}\n", .{ w, h });
        } else if (std.mem.eql(u8, msg_type, "bq")) {
            const v_val = root.object.get("v") orelse return;
            if (v_val != .string) return;
            const query = self.allocator.dupe(u8, v_val.string) catch return;
            defer self.allocator.free(query);
            std.log.info("[INTERFACE] Background query: {s}\n", .{query});
            self.processBackgroundQuery(query);
        } else if (std.mem.eql(u8, msg_type, "t")) {
            const v_val = root.object.get("v") orelse return;
            if (v_val != .string) return;
            const tab_id = std.fmt.parseInt(u32, v_val.string, 10) catch return;
            std.log.info("[INTERFACE] Switch to tab {d}\n", .{tab_id});
            _ = self.tabs.setActive(tab_id);
            if (self.tabs.getTabContent(tab_id)) |content| {
                if (content.len > 0) {
                    self.renderHtmlFragment(content, tab_id) catch {
                        if (self.tabs.getActiveHtml()) |html| self.window.setHtmlAsync(html);
                    };
                } else if (self.tabs.getActiveHtml()) |html| {
                    self.window.setHtmlAsync(html);
                }
            } else if (self.tabs.getActiveHtml()) |html| {
                self.window.setHtmlAsync(html);
            }
            self.tracker.reset();
        } else if (std.mem.eql(u8, msg_type, "x")) {
            const v_val = root.object.get("v") orelse return;
            if (v_val != .string) return;
            const tab_id = std.fmt.parseInt(u32, v_val.string, 10) catch return;
            std.log.info("[INTERFACE] Close tab {d}\n", .{tab_id});
            self.tabs.close(tab_id);
            if (self.tabs.getActiveHtml()) |html| {
                self.window.setHtmlAsync(html);
            } else {
                self.window.setHtmlAsync(LANDING_PAGE);
                self.tabs.active_id = 0;
            }
            self.tracker.reset();
        } else if (std.mem.eql(u8, msg_type, "a")) {
            const v_val = root.object.get("v") orelse return;
            if (v_val != .string) return;
            const index = std.fmt.parseInt(usize, v_val.string, 10) catch return;
            const text_val = root.object.get("text") orelse return;
            if (text_val != .string) return;
            const text = text_val.string;
            std.log.info("[INTERFACE] Answer question idx={d}: {s}\n", .{ index, text });
            if (self.memory) |*memory| {
                if (index < memory.pending_questions.items.len) {
                    const q = &memory.pending_questions.items[index];
                    if (q.answer) |a| memory.allocator.free(a);
                    q.answer = memory.allocator.dupe(u8, text) catch null;
                }
            }
        } else if (std.mem.eql(u8, msg_type, "g")) {
            const v_val = root.object.get("v") orelse return;
            if (v_val != .string) return;
            const text = v_val.string;
            std.log.info("[INTERFACE] New seed: {s}\n", .{text});
            if (self.memory) |*memory| {
                memory.seeds.append(memory.allocator, .{
                    .text = memory.allocator.dupe(u8, text) catch return,
                }) catch return;
            }
        } else if (std.mem.eql(u8, msg_type, "n")) {
            self.liquid.tick(&self.tracker);
        }
    }

    fn processQuery(self: *Controller, query: []const u8) void {
        std.log.info("[INTERFACE] User query: {s}\n", .{query});
        self.work_mutex.lock();
        defer self.work_mutex.unlock();

        if (self.current_goal) |g| self.allocator.free(g);
        self.current_goal = self.allocator.dupe(u8, query) catch null;

        self.window.evalJs("showLoader()");

        if (isUrl(query)) {
            self.is_agent_mode = false;
            self.navigateAndRender(query, null) catch |err| {
                std.log.err("[INTERFACE] navigateAndRender failed: {s}\n", .{@errorName(err)});
                self.showError(@errorName(err));
            };
            return;
        }

        const se_configured = blk: {
            const se_url_env = std.process.getEnvVarOwned(self.allocator, "AMANNI_SE_URL") catch null;
            if (se_url_env) |u| {
                self.allocator.free(u);
                break :blk true;
            }
            break :blk false;
        };

        const se_avail = self.search_engine.availability(query) catch null;
        const use_native = if (se_avail) |a| a.has_results and a.freshness > 0.5 else false;

        if (use_native) {
            std.log.info("[INTERFACE] Mix SE has results, querying native index\n", .{});
            const se_markdown = self.search_engine.query(query, 10) catch null;
            if (se_markdown) |md| {
                defer self.allocator.free(md);
                const html = self.wrapMarkdownAsHtml(md, query) catch |err| {
                    std.log.err("[INTERFACE] Failed to wrap SE results: {s}\n", .{@errorName(err)});
                    self.showError(@errorName(err));
                    return;
                };
                defer self.allocator.free(html);
                self.renderHtmlFragment(html, null) catch |err| {
                    std.log.err("[INTERFACE] renderHtmlFragment failed: {s}\n", .{@errorName(err)});
                    self.showError(@errorName(err));
                };
                self.window.evalJs("hideLoader()");
                return;
            }
        }

        if (se_configured) {
            std.log.err("[INTERFACE] Search Engine configured but unavailable. No fallback permitted.\n", .{});
            self.showError("Search Engine unavailable");
            return;
        }

        std.log.info("[INTERFACE] Falling back to DuckDuckGo + agent\n", .{});

        self.is_agent_mode = true;
        self.runAgentCollect(query) catch |err| {
            std.log.err("[INTERFACE] runAgentCollect failed: {s}\n", .{@errorName(err)});
            self.showError(@errorName(err));
            return;
        };
        const clean_html = self.synthesizeInterface() catch |err| {
            std.log.err("[INTERFACE] synthesizeInterface failed: {s}\n", .{@errorName(err)});
            self.showError(@errorName(err));
            return;
        };
        defer self.allocator.free(clean_html);
        self.renderHtmlFragment(clean_html, null) catch |err| {
            std.log.err("[INTERFACE] renderHtmlFragment failed: {s}\n", .{@errorName(err)});
            self.showError(@errorName(err));
            return;
        };
    }

    fn processClick(self: *Controller, index: usize) void {
        self.work_mutex.lock();
        defer self.work_mutex.unlock();

        self.window.evalJs("showLoader()");

        const click_entry = self.manifest.get(index);
        const click_label = if (click_entry) |e| e.label else "";

        const pre_url = if (self.session) |s| if (s.currentFrame()) |f| f.url else null else null;

        self.routeClick(index) catch |err| {
            self.showError(@errorName(err));
            return;
        };

        const post_url = if (self.session) |s| if (s.currentFrame()) |f| f.url else null else null;

        const url_changed = if (pre_url) |pu| if (post_url) |po| !std.mem.eql(u8, pu, po) else true else false;

        if (url_changed) {
            for (0..3) |_| {
                self.window.flush();
            }
            if (self.current_goal) |parent_goal| {
                const new_goal = std.fmt.allocPrint(self.allocator, "{s} > {s}", .{ parent_goal, click_label }) catch parent_goal;
                self.allocator.free(self.current_goal.?);
                self.current_goal = new_goal;
            } else if (click_label.len > 0) {
                self.current_goal = self.allocator.dupe(u8, click_label) catch null;
            }
        }

        const clean_html = self.synthesizeInterface() catch |err| {
            self.showError(@errorName(err));
            return;
        };
        defer self.allocator.free(clean_html);
        self.renderHtmlFragment(clean_html, null) catch |err| self.showError(@errorName(err));
    }

    fn routeClick(self: *Controller, index: usize) !void {
        const entry = self.manifest.get(index) orelse {
            std.log.err("[INTERFACE] Click index {d} not in manifest (max {d})\n", .{ index, self.manifest.entries.items.len });
            return error.InvalidIndex;
        };

        std.log.info("[INTERFACE] Click manifest: idx={d}, action={s}, kind={s}\n", .{ index, entry.action, entry.kind });

        if (entry.dom_index == null) {
            if (entry.href) |url| {
                try self.navigateAndRender(url, null);
                return;
            }
            std.log.err("[INTERFACE] Memory artifact {d} has no href to navigate\n", .{index});
            return error.NoAction;
        }

        if (std.mem.eql(u8, entry.action, "display")) {
            std.log.info("[INTERFACE] Clicked display element (kind={s}), no action\n", .{entry.kind});
            return;
        }

        if (std.mem.eql(u8, entry.action, "navigate")) {
            if (entry.href) |url| {
                try self.navigateAndRender(url, null);
                return;
            }
        }

        if (entry.dom_index) |dom_idx| {
            if (dom_idx >= self.state.dom_index.items.len) {
                std.log.err("[INTERFACE] DOM index {d} out of range (max {d})\n", .{ dom_idx, self.state.dom_index.items.len });
                return error.IndexOutOfRange;
            }
            try self.executeClick(dom_idx);
        } else if (entry.href) |url| {
            try self.navigateAndRender(url, null);
        } else {
            std.log.err("[INTERFACE] Manifest entry {d} has no actionable payload\n", .{index});
            return error.NoAction;
        }
    }

    fn processInput(self: *Controller, index: usize, text: []const u8) void {
        self.work_mutex.lock();
        defer self.work_mutex.unlock();

        const entry = self.manifest.get(index) orelse {
            std.log.err("[INTERFACE] Input index {d} not in manifest\n", .{index});
            return;
        };

        if (!std.mem.eql(u8, entry.kind, "input") and !std.mem.eql(u8, entry.kind, "textarea")) {
            std.log.err("[INTERFACE] Input index {d} is not an input element (kind={s})\n", .{ index, entry.kind });
            return;
        }

        if (entry.dom_index) |dom_idx| {
            self.executeInput(dom_idx, text) catch |err| self.showError(@errorName(err));
        }
    }

    fn waitResponsive(self: *Controller, runner: *am.Session.Runner, opts: am.Session.Runner.WaitOpts) !void {
        const start_ms = std.time.milliTimestamp();
        const tick_opts = am.Session.Runner.TickOpts{ .ms = 200, .until = opts.until };
        while (true) {
            self.window.flush();
            const result = runner.tick(tick_opts) catch |err| return err;
            if (result == .done) return;
            const elapsed: u64 = @intCast(std.time.milliTimestamp() - start_ms);
            if (elapsed >= opts.ms) return;
            const next_ms: u32 = if (result.ok > 50) 50 else result.ok;
            if (next_ms > 0) std.Thread.sleep(@as(u64, std.time.ns_per_ms) * next_ms);
        }
    }

    fn ensureSession(self: *Controller) !void {
        if (self.session != null) return;
        std.log.info("[INTERFACE] Creating browser session...\n", .{});

        const browser = try self.allocator.create(am.Browser);
        errdefer self.allocator.destroy(browser);
        try browser.init(self.app, .{}, null);
        try browser.http_client.setUserAgentOverride(
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
        );

        const notification = try am.Notification.init(self.allocator);
        errdefer notification.deinit();

        var session = try browser.newSession(notification);
        errdefer browser.closeAllSessions();

        _ = try session.createPage();

        self.browser = browser;
        self.notification = notification;
        self.session = session;
    }

    fn logToUi(self: *Controller, msg: []const u8) void {
        std.log.info("[INTERFACE] {s}\n", .{msg});
        _ = self;
    }

    fn navigateAndRender(self: *Controller, url: []const u8, target_tab_id: ?u32) !void {
        std.log.info("[INTERFACE] navigateAndRender: {s}\n", .{url});
        try self.ensureSession();
        const session = self.session.?;

        const frame = session.currentFrame() orelse return error.NoFrame;
        const url_z = try self.allocator.dupeZ(u8, url);
        defer self.allocator.free(url_z);
        const encoded_url = try am.URL.ensureEncoded(self.allocator, url_z, "UTF-8");
        defer self.allocator.free(encoded_url);

        self.logToUi("Navigating...");

        try session.initiateRootNavigation(frame._frame_id, encoded_url, .{
            .reason = .address_bar,
            .kind = .{ .push = null },
        });

        var runner = try session.runner(.{});
        self.waitResponsive(&runner, .{ .ms = 10000, .until = .done }) catch return error.NavigationTimeout;

        for (0..4) |_| {
            self.window.flush();
        }

        const final_frame = session.currentFrame() orelse return error.NoFrame;

        self.logToUi("Rendering page...");
        self.state.reset();

        if (self.memory) |*memory| {
            try memory.setLocation(final_frame.url, (try final_frame.getTitle()) orelse "Untitled");
        }

        var aw = std.Io.Writer.Allocating.init(self.allocator);
        defer aw.deinit();
        try am.Markdown.renderPage(.{ .url = final_frame.url }, final_frame, &aw.writer, &self.state);

        if (self.state.dom_index.items.len == 0) {
            std.log.info("[INTERFACE] Empty DOM after first render — waiting for SPA hydration...\n", .{});
            for (0..6) |_| {
                self.window.flush();
            }
            self.state.reset();
            try am.Markdown.renderPage(.{ .url = final_frame.url }, final_frame, &aw.writer, &self.state);
        }

        std.log.info("[INTERFACE] DOM index built: {d} elements\n", .{self.state.dom_index.items.len});

        const clean_html = try self.synthesizeInterface();
        defer self.allocator.free(clean_html);
        try self.renderHtmlFragment(clean_html, target_tab_id);
    }

    fn initDefaultGaps(self: *Controller, task: []const u8) !void {
        _ = self;
        _ = task;
    }

    fn updateRadar(self: *Controller, step: u32, total: u32, url: []const u8) void {
        if (self.memory) |*memory| {
            for (memory.gaps.items) |*g| {
                if (!g.found) {
                    for (memory.digests.items) |d| {
                        if (std.mem.indexOf(u8, d.summary, g.label) != null or
                            std.mem.indexOf(u8, d.title, g.label) != null)
                        {
                            g.found = true;
                            break;
                        }
                    }
                }
            }
        }

        var url_escaped = std.ArrayList(u8).empty;
        defer url_escaped.deinit(self.allocator);
        for (url) |c| {
            if (c == '\'') {
                url_escaped.appendSlice(self.allocator, "\\'") catch continue;
            } else {
                url_escaped.append(self.allocator, c) catch continue;
            }
        }

        const js = std.fmt.allocPrint(
            self.allocator,
            "window.liquid.updateRadar({{step:{d},total:{d},url:'{s}',gaps:[{s}]}})",
            .{
                step,
                total,
                url_escaped.items,
                self.gapsJson() catch "",
            },
        ) catch return;
        defer self.allocator.free(js);
        self.window.evalJs(js);
    }

    fn gapsJson(self: *Controller) ![]const u8 {
        if (self.memory) |memory| {
            var buf = std.ArrayList(u8).empty;
            const w = buf.writer(self.allocator);
            for (memory.gaps.items, 0..) |g, i| {
                if (i > 0) try w.writeByte(',');
                try w.print("{{label:'{s}',found:{s}}}", .{ g.label, if (g.found) "true" else "false" });
            }
            return try buf.toOwnedSlice(self.allocator);
        }
        return "";
    }

    fn runAgentCollect(self: *Controller, task: []const u8) !void {
        std.log.info("[INTERFACE] Agent task: {s}\n", .{task});
        try self.ensureSession();
        const session = self.session.?;

        if (self.memory) |*m| m.deinit();
        self.memory = try SessionMemory.init(self.allocator, task);

        try self.initDefaultGaps(task);

        if (std.mem.startsWith(u8, task, "http://") or std.mem.startsWith(u8, task, "https://")) {
            try self.navigateOnly(task, .address_bar, 10000);
        } else {
            const encoded = try replaceSpaces(self.allocator, task);
            defer self.allocator.free(encoded);
            const search_url = try std.fmt.allocPrint(self.allocator, "https://duckduckgo.com/?q={s}&ia=web&df=y", .{encoded});
            defer self.allocator.free(search_url);
            try self.navigateOnly(search_url, .address_bar, 10000);
        }
        self.window.flush();

        var history = History.init(self.allocator);
        defer history.deinit();

        var visited_urls = std.ArrayList([]const u8).empty;
        defer {
            for (visited_urls.items) |u| self.allocator.free(u);
            visited_urls.deinit(self.allocator);
        }
        var collected_snippets = std.ArrayList([]const u8).empty;
        defer {
            for (collected_snippets.items) |s| self.allocator.free(s);
            collected_snippets.deinit(self.allocator);
        }

        const today_date = try formatTodayDate(self.allocator);
        defer self.allocator.free(today_date);

        var step: usize = 0;
        var loop_count: usize = 0;
        while (step < self.agent_config.max_steps) : (step += 1) {
            std.log.info("[INTERFACE] Agent step {d}/{d}\n", .{ step + 1, self.agent_config.max_steps });
            try self.refreshStateOnly();
            const frame = session.currentFrame() orelse return error.NoFrame;

            if (visited_urls.items.len == 0 or !std.mem.eql(u8, visited_urls.items[visited_urls.items.len - 1], frame.url)) {
                try visited_urls.append(self.allocator, try self.allocator.dupe(u8, frame.url));
            }

            self.updateRadar(@intCast(step + 1), @intCast(self.agent_config.max_steps), frame.url);
            self.window.flush();

            var aw_md = std.Io.Writer.Allocating.init(self.allocator);
            defer aw_md.deinit();
            am.Markdown.renderPage(.{ .url = frame.url }, frame, &aw_md.writer, &self.state) catch {};
            const markdown = self.allocator.dupe(u8, aw_md.written()) catch break;
            defer self.allocator.free(markdown);

            const title = (try frame.getTitle()) orelse "Untitled";

            for (collected_snippets.items) |s| self.allocator.free(s);
            collected_snippets.clearRetainingCapacity();
            if (self.memory) |memory| {
                for (memory.snippets.items) |snippet| {
                    try collected_snippets.append(self.allocator, try self.allocator.dupe(u8, snippet.content));
                }
            }

            const prompt = try Prompts.buildUserPrompt(
                self.allocator,
                task,
                frame.url,
                title,
                markdown,
                history.steps.items,
                &[_]Prompts.TabInfo{},
                0,
                visited_urls.items,
                collected_snippets.items,
            );
            defer self.allocator.free(prompt);

            const sys_prompt = try Prompts.systemPrompt(self.allocator, today_date);
            defer self.allocator.free(sys_prompt);

            const raw = self.llm.complete(sys_prompt, prompt) catch |err| {
                std.log.err("[INTERFACE] LLM step failed: {s}\n", .{@errorName(err)});
                break;
            };
            defer self.allocator.free(raw);
            std.log.info("[INTERFACE] LLM raw response ({d} bytes)\n", .{raw.len});
            self.window.flush();

            const actions = Tools.parseActions(self.allocator, raw) catch |err| {
                std.log.err("[INTERFACE] Action parse failed: {s}\n", .{@errorName(err)});
                break;
            };
            defer {
                for (actions) |*a| a.deinit(self.allocator);
                self.allocator.free(actions);
            }
            if (actions.len == 0) {
                std.log.info("[INTERFACE] No actions returned by LLM\n", .{});
                break;
            }
            std.log.info("[INTERFACE] Parsed {d} actions\n", .{actions.len});

            if (self.isLooping(actions, history)) {
                loop_count += 1;
                std.log.warn("[INTERFACE] Loop detected ({d}/{d})\n", .{ loop_count, self.agent_config.max_failures });
                if (loop_count >= self.agent_config.max_failures) {
                    std.log.warn("[INTERFACE] Breaking due to loop\n", .{});
                    break;
                }
                continue;
            }

            var runner = try session.runner(.{});
            var executor = ToolExecutor.init(self.allocator, self.app, session, &runner, &self.state, agentYield);
            var results: std.ArrayList(agent_types.ActionResult) = .empty;
            defer {
                for (results.items) |*r| r.deinit(self.allocator);
                results.deinit(self.allocator);
            }

            var done = false;
            for (actions[0..@min(actions.len, self.agent_config.max_actions_per_step)]) |action| {
                std.log.info("[INTERFACE] Executing action: {s} | params: {s}\n", .{ action.name, action.params });

                if (std.mem.eql(u8, action.name, "capture")) {
                    try self.handleCapture(action, step, frame.url, title);
                    try results.append(self.allocator, .{
                        .success = true,
                        .content = try self.allocator.dupe(u8, "Captured to session memory"),
                    });
                    continue;
                }

                const result: agent_types.ActionResult = executor.execute(action) catch |err| .{
                    .success = false,
                    .error_message = try std.fmt.allocPrint(self.allocator, "Execute error: {s}", .{@errorName(err)}),
                };
                if (!result.success) {
                    std.log.err("[INTERFACE] Action failed: {s}\n", .{result.error_message orelse "unknown"});
                }
                done = done or result.is_done;
                try results.append(self.allocator, result);
                self.window.flush();
                if (done) break;
            }

            const owned_actions = try self.allocator.alloc(agent_types.Action, actions.len);
            errdefer self.allocator.free(owned_actions);
            for (actions, 0..) |action, i| {
                owned_actions[i] = try action.clone(self.allocator);
            }

            const owned_results = try self.allocator.alloc(agent_types.ActionResult, results.items.len);
            errdefer self.allocator.free(owned_results);
            for (results.items, 0..) |result, i| {
                owned_results[i] = try result.clone(self.allocator);
            }

            try history.addStep(owned_actions, owned_results, null);

            if (self.memory) |*memory| {
                const current_frame = session.currentFrame() orelse break;
                if (!isSearchEngine(current_frame.url)) {
                    const domain = extractDomain(self.allocator, current_frame.url) catch current_frame.url;
                    const cur_title = (try current_frame.getTitle()) orelse "Untitled";
                    const md_preview = if (markdown.len > 300) markdown[0..300] else markdown;
                    const summary = try std.fmt.allocPrint(self.allocator, "{s}: {s}", .{ cur_title, md_preview });
                    defer self.allocator.free(summary);
                    try memory.addDigest(current_frame.url, cur_title, summary, domain);
                    self.allocator.free(domain);

                    self.indexPageRealtime(current_frame.url, cur_title, markdown) catch |err| {
                        std.log.warn("[INTERFACE] Realtime index failed for {s}: {s}\n", .{ current_frame.url, @errorName(err) });
                    };
                }
            }

            if (done or history.errorCount() >= self.agent_config.max_failures) {
                std.log.info("[INTERFACE] Agent loop ended (done={s}, errors={d})\n", .{ if (done) "yes" else "no", history.errorCount() });
                break;
            }
            for (0..4) |_| {
                self.window.flush();
            }
        }

        std.log.info("[INTERFACE] Agent finished after {d} steps\n", .{step});
    }

    fn isLooping(self: *Controller, actions: []const agent_types.Action, history: History) bool {
        _ = self;
        const lookback: usize = 5;
        const lookback_start = if (history.steps.items.len > lookback) history.steps.items.len - lookback else 0;
        for (actions) |action| {
            if (std.mem.eql(u8, action.name, "navigate")) {
                if (extractParamString(action.params, "url")) |url| {
                    for (history.steps.items[lookback_start..]) |step| {
                        for (step.actions) |past| {
                            if (std.mem.eql(u8, past.name, "navigate")) {
                                if (extractParamString(past.params, "url")) |past_url| {
                                    if (std.mem.eql(u8, past_url, url)) return true;
                                }
                            }
                        }
                    }
                }
            } else if (std.mem.eql(u8, action.name, "click")) {
                if (extractParamInt(action.params, "index")) |idx| {
                    for (history.steps.items[lookback_start..]) |step| {
                        for (step.actions) |past| {
                            if (std.mem.eql(u8, past.name, "click")) {
                                if (extractParamInt(past.params, "index")) |past_idx| {
                                    if (past_idx == idx) return true;
                                }
                            }
                        }
                    }
                }
            }
        }
        return false;
    }

    fn extractDomain(allocator: Allocator, url: []const u8) ![]const u8 {
        if (std.mem.indexOf(u8, url, "://")) |proto_end| {
            const domain_start = proto_end + 3;
            const end = std.mem.indexOfScalarPos(u8, url, domain_start, '/') orelse url.len;
            return try allocator.dupe(u8, url[domain_start..end]);
        }
        return try allocator.dupe(u8, url);
    }

    fn indexPageRealtime(self: *Controller, url: []const u8, title: []const u8, markdown: []const u8) !void {
        var dom_entries = std.ArrayList(SearchEngineClient.DomIndexEntry).empty;
        defer dom_entries.deinit(self.allocator);

        for (self.state.dom_index.items) |entry| {
            const kind = if (std.mem.eql(u8, entry.kind, "link")) "link" else if (std.mem.eql(u8, entry.kind, "button")) "button" else if (std.mem.eql(u8, entry.kind, "submit")) "submit" else if (std.mem.eql(u8, entry.kind, "input")) "input" else if (std.mem.eql(u8, entry.kind, "textarea")) "textarea" else "other";

            const label = entry.label;
            const href = entry.href;

            try dom_entries.append(self.allocator, .{
                .kind = kind,
                .label = label,
                .href = href,
            });
        }

        const page = SearchEngineClient.RealtimePage{
            .url = url,
            .title = title,
            .markdown_dom = markdown,
            .timestamp = std.time.milliTimestamp(),
            .dom_index = dom_entries.items,
        };

        try self.search_engine.indexRealtime(page);
        std.log.info("[INTERFACE] Realtime indexed: {s}\n", .{url});
    }

    fn handleCapture(self: *Controller, action: agent_types.Action, step: usize, url: []const u8, title: []const u8) !void {
        if (isSearchEngine(url)) {
            std.log.info("[INTERFACE] Ignoring capture from search engine: {s}\n", .{url});
            return;
        }
        const memory = &self.memory.?;

        const parsed = try std.json.parseFromSlice(std.json.Value, self.allocator, action.params, .{});
        defer parsed.deinit();
        const root = parsed.value;
        if (root != .object) return;

        if (root.object.get("snippets")) |snippets_val| {
            if (snippets_val == .array) {
                for (snippets_val.array.items) |item| {
                    if (item == .string) {
                        try memory.addSnippet(url, title, item.string, 0.8);
                    }
                }
            }
        }

        if (root.object.get("artifact_indices")) |indices_val| {
            if (indices_val == .array) {
                for (indices_val.array.items) |item| {
                    if (item == .integer) {
                        const idx: usize = @intCast(item.integer);
                        if (idx < self.state.dom_index.items.len) {
                            const entry = self.state.dom_index.items[idx];
                            try memory.addArtifact(url, title, idx, entry.kind, entry.label, entry.href, step);
                        }
                    }
                }
            }
        }

        if (root.object.get("design_note")) |note_val| {
            if (note_val == .string) {
                try memory.design_tokens.addVibe(note_val.string);
            }
        }

        std.log.info("[INTERFACE] Capture: {d} snippets, {d} artifacts in memory\n", .{
            memory.snippets.items.len,
            memory.artifacts.items.len,
        });
    }

    fn synthesizeInterface(self: *Controller) ![]const u8 {
        std.log.info("[INTERFACE] Synthesizing interface...\n", .{});

        const session = self.session orelse return error.NoSession;
        const frame = session.currentFrame() orelse return error.NoFrame;

        if (self.memory) |*memory| {
            try memory.setLocation(frame.url, (try frame.getTitle()) orelse "Untitled");
        }

        self.manifest.clear();
        if (self.memory) |memory| {
            self.manifest = try InterfaceManifest.fromMemoryAndDom(self.allocator, &memory, &self.state, memory.current_url);
        } else {
            self.manifest = try InterfaceManifest.fromDomState(self.allocator, &self.state);
        }

        const memory_json = if (self.memory) |*m| try m.toJson(self.allocator) else try self.allocator.dupe(u8, "{}");
        defer self.allocator.free(memory_json);

        const manifest_json = try self.manifest.toJson(self.allocator);
        defer self.allocator.free(manifest_json);

        std.log.info("[INTERFACE] Memory={d} chars, Manifest={d} entries\n", .{ memory_json.len, self.manifest.entries.items.len });

        const fingerprint_json = if (self.memory) |*m|
            if (m.fingerprint) |f| try f.toJson(self.allocator) else try self.allocator.dupe(u8, "null")
        else
            try self.allocator.dupe(u8, "null");
        defer self.allocator.free(fingerprint_json);

        const intent = if (self.memory) |m| m.intent else (self.current_goal orelse "");
        const nav_context = self.current_goal orelse "";
        const today_date = formatTodayDate(self.allocator) catch try self.allocator.dupe(u8, "unknown date");
        defer self.allocator.free(today_date);
        const prompt = try Renderer.buildRenderPrompt(self.allocator, intent, nav_context, memory_json, manifest_json, fingerprint_json, today_date);
        defer self.allocator.free(prompt);

        const html = self.ui_llm.complete("", prompt) catch |err| {
            std.log.err("[INTERFACE] UI LLM render failed ({s})\n", .{@errorName(err)});
            return err;
        };
        defer self.allocator.free(html);

        if (std.mem.trim(u8, html, " \t\n\r").len == 0) {
            std.log.err("[INTERFACE] UI LLM returned empty HTML\n", .{});
            return error.EmptyResponse;
        }

        std.log.info("[INTERFACE] HTML rendered: {d} bytes\n", .{html.len});
        const preview_len = if (html.len > 2000) 2000 else html.len;
        std.log.info("[INTERFACE] HTML preview ({d} chars):\n{s}\n", .{ preview_len, html[0..preview_len] });

        const clean_html = try self.extractMainContent(html);

        if (self.memory) |*memory| {
            if (memory.fingerprint) |*f| f.deinit(self.allocator);
            memory.fingerprint = try self.extractFingerprint(clean_html);
        }

        return clean_html;
    }

    fn wrapMarkdownAsHtml(self: *Controller, markdown: []const u8, query: []const u8) ![]const u8 {
        var buf = std.ArrayList(u8).empty;
        const w = buf.writer(self.allocator);

        try w.print(
            \\<div class="se-results">
            \\  <h2>Résultats Mix pour "{s}"</h2>
            \\  <div class="se-content">
        , .{query});

        var in_pre = false;
        var lines = std.mem.splitSequence(u8, markdown, "\n");
        while (lines.next()) |line| {
            const trimmed = std.mem.trim(u8, line, " \t\r");
            if (trimmed.len == 0) {
                try w.writeAll("\\n");
                continue;
            }

            if (std.mem.startsWith(u8, trimmed, "### ")) {
                try w.print("\\n    <h3>{s}</h3>\\n", .{trimmed[4..]});
            } else if (std.mem.startsWith(u8, trimmed, "## ")) {
                try w.print("\\n    <h2>{s}</h2>\\n", .{trimmed[3..]});
            } else if (std.mem.startsWith(u8, trimmed, "# ")) {
                try w.print("\\n    <h1>{s}</h1>\\n", .{trimmed[2..]});
            } else if (std.mem.startsWith(u8, trimmed, "- ")) {
                try w.print("\\n    <li>{s}</li>\\n", .{trimmed[2..]});
            } else if (std.mem.startsWith(u8, trimmed, "> ")) {
                try w.print("\\n    <blockquote>{s}</blockquote>\\n", .{trimmed[2..]});
            } else if (std.mem.startsWith(u8, trimmed, "```")) {
                in_pre = !in_pre;
                if (in_pre) {
                    try w.writeAll("\\n    <pre><code>");
                } else {
                    try w.writeAll("</code></pre>\\n");
                }
            } else if (in_pre) {
                try w.writeAll(trimmed);
                try w.writeAll("\\n");
            } else {
                try w.writeAll("\\n    <p>");
                try w.writeAll(trimmed);
                try w.writeAll("</p>\\n");
            }
        }

        try w.writeAll(
            \\  </div>
            \\</div>
        );

        return try buf.toOwnedSlice(self.allocator);
    }

    fn extractFingerprint(self: *Controller, html: []const u8) !DesignFingerprint {
        var found_accent = false;
        var accent: []const u8 = undefined;
        const style_open = "<style>";
        const style_close = "</style>";
        if (std.mem.indexOf(u8, html, style_open)) |open_pos| {
            const css_start = open_pos + style_open.len;
            if (std.mem.indexOfPos(u8, html, css_start, style_close)) |close_pos| {
                const css = html[css_start..close_pos];
                var search_pos: usize = 0;
                while (std.mem.indexOfPos(u8, css, search_pos, ":#")) |colon_hash| {
                    const hex_start = colon_hash + 2;
                    if (hex_start + 6 <= css.len) {
                        const candidate = css[hex_start .. hex_start + 6];
                        var valid = true;
                        for (candidate) |c| {
                            if (!std.ascii.isHex(c)) valid = false;
                        }
                        if (valid) {
                            accent = try std.fmt.allocPrint(self.allocator, "#{s}", .{candidate});
                            found_accent = true;
                            break;
                        }
                    }
                    search_pos = colon_hash + 1;
                }
            }
        }
        if (!found_accent) {
            accent = try self.allocator.dupe(u8, "#111");
        }
        const typeface = try self.allocator.dupe(u8, "-apple-system,BlinkMacSystemFont,system-ui,sans-serif");
        return DesignFingerprint.init(self.allocator, accent, typeface);
    }

    fn executeClick(self: *Controller, index: usize) !void {
        if (self.session == null) return error.NoSession;
        if (index >= self.state.dom_index.items.len) return error.IndexOutOfRange;
        const entry = self.state.dom_index.items[index];

        const frame = self.session.?.currentFrame() orelse return error.NoFrame;
        const el = entry.node.is(am.Element) orelse return error.InvalidNodeType;
        const html_el = el.is(am.Element.Html) orelse return error.InvalidNodeType;
        try html_el.click(frame);
        var runner = try self.session.?.runner(.{});
        self.waitResponsive(&runner, .{ .ms = 5000, .until = .done }) catch |err| {
            std.log.warn("[INTERFACE] Click wait failed: {s}\n", .{@errorName(err)});
        };
    }

    fn executeInput(self: *Controller, index: usize, text: []const u8) !void {
        if (self.session == null) return error.NoSession;
        if (index >= self.state.dom_index.items.len) return error.IndexOutOfRange;
        const entry = self.state.dom_index.items[index];
        if (!isActionableInput(entry)) return;

        const frame = self.session.?.currentFrame() orelse return error.NoFrame;
        const el = entry.node.is(am.Element) orelse return error.InvalidNodeType;
        if (el.is(am.Element.Html.Input)) |input| {
            try input.setValue(text, frame);
        } else if (el.is(am.Element.Html.TextArea)) |textarea| {
            try textarea.setValue(text, frame);
        }
    }

    fn navigateOnly(self: *Controller, url: []const u8, reason: am.Frame.NavigateReason, timeout_ms: u32) !void {
        try self.ensureSession();
        const session = self.session.?;

        const frame = session.currentFrame() orelse return error.NoFrame;
        const url_z = try self.allocator.dupeZ(u8, url);
        defer self.allocator.free(url_z);
        const encoded_url = try am.URL.ensureEncoded(self.allocator, url_z, "UTF-8");
        defer self.allocator.free(encoded_url);

        try session.initiateRootNavigation(frame._frame_id, encoded_url, .{
            .reason = reason,
            .kind = .{ .push = null },
        });

        var runner = try session.runner(.{});
        self.waitResponsive(&runner, .{ .ms = timeout_ms, .until = .done }) catch return error.NavigationTimeout;

        for (0..4) |_| {
            self.window.flush();
        }

        const post_frame = session.currentFrame() orelse return error.NoFrame;
        self.state.reset();
        var aw = std.Io.Writer.Allocating.init(self.allocator);
        defer aw.deinit();
        try am.Markdown.renderPage(.{ .url = post_frame.url }, post_frame, &aw.writer, &self.state);
        if (self.state.dom_index.items.len == 0) {
            std.log.info("[INTERFACE] Empty DOM after navigate — waiting for SPA hydration...\n", .{});
            self.waitResponsive(&runner, .{ .ms = 8000, .until = .done }) catch {};
            self.state.reset();
            const retry_frame = session.currentFrame() orelse return error.NoFrame;
            try am.Markdown.renderPage(.{ .url = retry_frame.url }, retry_frame, &aw.writer, &self.state);
        }
    }

    fn refreshStateOnly(self: *Controller) !void {
        if (self.session == null) return error.NoSession;
        const frame = self.session.?.currentFrame() orelse return error.NoFrame;

        self.state.reset();
        var aw = std.Io.Writer.Allocating.init(self.allocator);
        defer aw.deinit();
        try am.Markdown.renderPage(.{ .url = frame.url }, frame, &aw.writer, &self.state);

        if (self.state.dom_index.items.len == 0) {
            std.log.info("[INTERFACE] Empty DOM on refresh — waiting for SPA hydration...\n", .{});
            for (0..6) |_| {
                self.window.flush();
            }
            self.state.reset();
            try am.Markdown.renderPage(.{ .url = frame.url }, frame, &aw.writer, &self.state);
        }
    }

    fn renderCurrentPage(self: *Controller) !void {
        try self.synthesizeInterface();
    }

    fn extractMainContent(self: *Controller, html: []const u8) ![]const u8 {
        var trimmed = html;

        if (std.mem.startsWith(u8, trimmed, "```")) {
            const first_nl = std.mem.indexOf(u8, trimmed, "\n") orelse 0;
            trimmed = trimmed[first_nl..];
            if (std.mem.endsWith(u8, trimmed, "\n```")) {
                trimmed = trimmed[0 .. trimmed.len - 4];
            } else if (std.mem.endsWith(u8, trimmed, "```")) {
                trimmed = trimmed[0 .. trimmed.len - 3];
            }
            trimmed = std.mem.trim(u8, trimmed, " \t\n\r");
        }

        var content: []const u8 = trimmed;
        var i: usize = 0;
        while (i < trimmed.len) : (i += 1) {
            if (trimmed[i] == '<' and i + 1 < trimmed.len) {
                const next = trimmed[i + 1];
                if (std.ascii.isAlphabetic(next) or next == '/' or next == '!') {
                    content = trimmed[i..];
                    break;
                }
            }
        }

        content = std.mem.trim(u8, content, " \t\n\r");

        content = stripTrailingText(content);

        std.log.info("[INTERFACE] Extracted content ({d} bytes): {s}\n", .{ content.len, if (content.len > 200) content[0..200] else content });

        return self.allocator.dupe(u8, content);
    }

    fn stripTrailingText(html: []const u8) []const u8 {
        var i: usize = html.len;
        while (i >= 7) {
            i -= 1;
            if (std.ascii.eqlIgnoreCase(html[i - 6 .. i + 1], "</html>")) {
                var end = i + 1;
                while (end < html.len and std.ascii.isWhitespace(html[end])) end += 1;
                return html[0..end];
            }
        }
        i = html.len;
        while (i >= 6) {
            i -= 1;
            if (std.ascii.eqlIgnoreCase(html[i - 5 .. i + 1], "</body>")) {
                var end = i + 1;
                while (end < html.len and std.ascii.isWhitespace(html[end])) end += 1;
                return html[0..end];
            }
        }
        return html;
    }

    fn appendEscapedHtml(self: *Controller, buf: *std.ArrayList(u8), text: []const u8) !void {
        for (text) |c| {
            switch (c) {
                '&' => try buf.appendSlice(self.allocator, "&amp;"),
                '<' => try buf.appendSlice(self.allocator, "&lt;"),
                '>' => try buf.appendSlice(self.allocator, "&gt;"),
                '"' => try buf.appendSlice(self.allocator, "&quot;"),
                '\'' => try buf.appendSlice(self.allocator, "&#39;"),
                else => try buf.append(self.allocator, c),
            }
        }
    }

    fn renderHtmlFragment(self: *Controller, html_fragment: []const u8, target_tab_id: ?u32) !void {
        var accent: []const u8 = "#111";
        var bg: []const u8 = "#fff";
        var fg: []const u8 = "#111";
        if (self.memory) |m| {
            if (m.fingerprint) |f| {
                accent = f.accent;
                bg = f.bg;
                fg = f.fg;
            }
        }

        const tab_bar_html = self.tabs.renderTabBar(self.allocator) catch "";
        defer if (tab_bar_html.len > 0) self.allocator.free(tab_bar_html);

        const wrapped = try std.fmt.allocPrint(self.allocator,
            \\<!DOCTYPE html><html><head><meta charset="utf-8"><style>
            \\:root{{--accent:{s};--bg:{s};--fg:{s};}}
            \\*{{box-sizing:border-box;}}
            \\body{{background:var(--bg);color:var(--fg);font-family:-apple-system,BlinkMacSystemFont,system-ui,sans-serif;margin:0;line-height:1.5;}}
            \\a[data-index],button[data-index],summary[data-index],[role="button"][data-index]{{cursor:pointer;}}
            \\input[data-index],textarea[data-index],select[data-index]{{font:inherit;border:1px solid #d1d5db;border-radius:6px;padding:8px;}}
            \\img,video{{max-width:100%;height:auto;}}
            \\pre{{white-space:pre-wrap;word-break:break-word;}}
            \\.tab-bar{{position:fixed;top:0;left:0;right:0;height:36px;background:var(--bg);display:flex;align-items:center;padding:0 12px;z-index:1000;gap:18px;}}
            \\.tab{{font-size:13px;color:#6b7280;cursor:pointer;white-space:nowrap;transition:color .15s;user-select:none;}}
            \\.tab:hover{{color:var(--fg);}}
            \\.tab-active{{color:var(--fg);font-weight:500;}}
            \\.tab-dot{{color:var(--accent);margin-left:4px;font-size:8px;vertical-align:middle;}}
            \\.tab-loader{{display:inline-block;width:6px;height:6px;border:1px solid var(--fg);border-top-color:transparent;border-radius:50%;animation:spin 1s linear infinite;margin-left:4px;vertical-align:middle;}}
            \\.tab-close{{margin-left:4px;font-size:11px;color:#9ca3af;cursor:pointer;}}
            \\.tab-close:hover{{color:#ef4444;}}
            \\.content{{margin-top:36px;padding-bottom:40px;}}
            \\.bottom-btn{{position:fixed;bottom:16px;right:16px;z-index:10000;width:44px;height:44px;border-radius:50%;background:#000;border:2px solid rgba(255,255,255,.85);cursor:pointer;transition:transform .15s;box-shadow:0 4px 12px rgba(0,0,0,.25);display:flex;align-items:center;justify-content:center;}}
            \\.bottom-btn:hover{{transform:scale(1.08);}}
            \\.bottom-btn::after{{content:'+';color:#fff;font-size:20px;line-height:1;font-weight:300;}}
            \\.bottom-drawer{{position:fixed;bottom:0;left:0;right:0;height:48px;background:var(--bg);border-top:1px solid #e5e7eb;z-index:10000;display:none;align-items:center;padding:0 16px;gap:10px;}}
            \\.bottom-drawer input{{flex:1;padding:8px 12px;border:1px solid #d1d5db;border-radius:6px;font-size:14px;background:var(--bg);color:var(--fg);outline:none;}}
            \\.bottom-drawer input:focus{{border-color:var(--fg);}}
            \\.bottom-drawer button.go{{width:28px;height:28px;border-radius:50%;background:#000;border:none;cursor:pointer;flex-shrink:0;}}
            \\.bottom-drawer button.go:hover{{transform:scale(1.05);}}
            \\.bottom-drawer span.cancel{{font-size:13px;color:#9ca3af;cursor:pointer;margin-left:4px;}}
            \\.bottom-drawer span.cancel:hover{{color:var(--fg);}}
            \\.notification{{display:none;position:fixed;top:44px;right:16px;padding:10px 14px;background:#000;color:#fff;border-radius:8px;font-size:13px;z-index:1001;cursor:pointer;animation:slideIn .3s ease;}}
            \\.radar{{position:fixed;bottom:8px;left:12px;z-index:1001;font-size:12px;color:#9ca3af;display:none;align-items:center;gap:10px;}}
            \\.radar-step{{color:var(--fg);font-weight:500;}}
            \\.radar-url{{max-width:200px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}}
            \\.radar-gaps{{display:flex;gap:6px;}}
            \\.radar-gap{{padding:1px 6px;border-radius:4px;background:#f3f4f6;color:#6b7280;font-size:11px;}}
            \\.radar-gap.found{{background:#dcfce7;color:#166534;}}
            \\body.liquid-condensed .content{{font-size:13px;line-height:1.4;}}
            \\body.liquid-condensed .content h1{{font-size:18px;}}
            \\body.liquid-condensed .content h2{{font-size:16px;}}
            \\body.liquid-condensed .content h3{{font-size:14px;}}
            \\body.liquid-condensed .content p{{margin:4px 0;}}
            \\body.liquid-condensed [data-index]{{padding:2px 4px;font-size:12px;}}
            \\body.liquid-expanded .content{{font-size:17px;line-height:1.8;}}
            \\body.liquid-expanded .content h1{{font-size:24px;}}
            \\body.liquid-expanded .content h2{{font-size:20px;}}
            \\body.liquid-expanded .content h3{{font-size:18px;}}
            \\body.liquid-expanded .content p{{margin:8px 0;}}
            \\body.liquid-expanded [data-index]{{padding:6px 8px;font-size:15px;}}
            \\body:not(.liquid-condensed):not(.liquid-expanded) .content{{font-size:15px;line-height:1.6;}}
            \\[data-index]{{transition:opacity .3s ease,filter .3s ease,transform .3s ease;padding:4px 6px;border-radius:4px;cursor:pointer;}}
            \\[data-index]:hover{{background:rgba(0,0,0,.04);}}
            \\.questions-modal{{display:none;position:fixed;top:0;left:0;right:0;bottom:0;background:rgba(0,0,0,.35);z-index:2000;align-items:center;justify-content:center;}}
            \\.questions-box{{background:var(--bg);padding:24px;border-radius:12px;width:460px;max-height:70vh;overflow-y:auto;box-shadow:0 8px 32px rgba(0,0,0,.12);}}
            \\.questions-box h3{{margin:0 0 12px;font-size:16px;}}
            \\.question-item{{margin-bottom:12px;padding:10px;border:1px solid #e5e7eb;border-radius:8px;}}
            \\.question-item p{{margin:0 0 6px;font-size:13px;}}
            \\.question-item input{{width:100%;padding:8px;border:1px solid #d1d5db;border-radius:6px;font-size:13px;background:var(--bg);color:var(--fg);}}
            \\.fab-toggle{{display:flex;gap:8px;margin-bottom:12px;}}
            \\.fab-toggle span{{padding:4px 10px;border-radius:6px;cursor:pointer;font-size:13px;color:#6b7280;}}
            \\.fab-toggle span.active{{background:#000;color:#fff;}}
            \\@keyframes slideIn{{from{{opacity:0;transform:translateY(-8px);}}to{{opacity:1;transform:translateY(0);}}}}
            \\@keyframes spin{{to{{transform:rotate(360deg);}}}}
            \\</style></head><body>
            \\{s}
            \\<div class="content">{s}</div>
            \\<button class="bottom-btn" id="bottomBtn"></button>
            \\<div class="bottom-drawer" id="bottomDrawer"><input id="bdText" type="text" placeholder="Nouvelle requête..." autocomplete="off"/><button class="go" id="bdSend"></button><span class="cancel" id="bdCancel">Cancel</span></div>
            \\<div class="questions-modal" id="questionsModal"><div class="questions-box" id="questionsBox"><h3>Questions en attente</h3></div></div>
            \\<div class="radar" id="radar"><span class="radar-step" id="radarStep"></span><span class="radar-url" id="radarUrl"></span><span class="radar-gaps" id="radarGaps"></span></div>
            \\<div class="notification" id="notif"></div>
            \\<script>
            \\(function(){{
            \\const bridge=function(msg){{window.webkit.messageHandlers.zigBridge.postMessage(JSON.stringify(msg));}};
            \\let lastHover=null;
            \\document.addEventListener('click',function(e){{
            \\  const tab=e.target.closest('.tab');if(tab){{e.preventDefault();bridge({{t:'t',v:tab.dataset.tabId,ts:Date.now()}});return;}}
            \\  const close=e.target.closest('.tab-close');if(close){{e.preventDefault();e.stopPropagation();bridge({{t:'x',v:close.closest('.tab').dataset.tabId,ts:Date.now()}});return;}}
            \\  const el=e.target.closest('[data-index]');if(el&&!el.matches('input,textarea,select')){{e.preventDefault();bridge({{t:'c',v:el.dataset.index,ts:Date.now()}});}}
            \\}});
            \\document.addEventListener('change',function(e){{const el=e.target.closest('input[data-index],textarea[data-index],select[data-index]');if(el){{bridge({{t:'i',v:el.dataset.index,text:el.value,ts:Date.now()}});}}}});
            \\document.addEventListener('keydown',function(e){{const el=e.target.closest('input[data-index],textarea[data-index]');if(el&&e.key==='Enter'){{bridge({{t:'i',v:el.dataset.index,text:el.value,ts:Date.now()}});}}}});
            \\document.addEventListener('mouseover',function(e){{const el=e.target.closest('[data-index]');if(el){{const idx=el.dataset.index;if(lastHover!==idx){{if(lastHover!==null)bridge({{t:'h',v:lastHover,enter:0,ts:Date.now()}});bridge({{t:'h',v:idx,enter:1,ts:Date.now()}});lastHover=idx;}}}}}});
            \\document.addEventListener('mouseout',function(e){{const el=e.target.closest('[data-index]');if(el&&lastHover===el.dataset.index){{bridge({{t:'h',v:lastHover,enter:0,ts:Date.now()}});lastHover=null;}}}});
            \\let lastScrollY=window.scrollY,lastScrollT=Date.now();
            \\window.addEventListener('scroll',function(){{const now=Date.now();if(now-lastScrollT>50){{bridge({{t:'s',v:window.scrollY,ts:now}});lastScrollT=now;}}}},{{passive:true}});
            \\document.addEventListener('focusin',function(e){{const el=e.target.closest('[data-index]');if(el)bridge({{t:'f',v:el.dataset.index,ts:Date.now()}});}});
            \\window.addEventListener('resize',function(){{bridge({{t:'r',v:window.innerWidth+'x'+window.innerHeight,ts:Date.now()}});}});
            \\document.getElementById('bottomBtn').addEventListener('click',function(){{document.getElementById('bottomDrawer').style.display='flex';document.getElementById('bottomBtn').style.display='none';document.getElementById('bdText').focus();}});
            \\document.getElementById('bdSend').addEventListener('click',function(){{const q=document.getElementById('bdText').value.trim();if(q){{bridge({{t:'bq',v:q,ts:Date.now()}});document.getElementById('bdText').value='';document.getElementById('bottomDrawer').style.display='none';document.getElementById('bottomBtn').style.display='flex';}}}});
            \\document.getElementById('bdCancel').addEventListener('click',function(){{document.getElementById('bdText').value='';document.getElementById('bottomDrawer').style.display='none';document.getElementById('bottomBtn').style.display='flex';}});
            \\document.getElementById('bdText').addEventListener('keydown',function(e){{if(e.key==='Enter'){{const q=this.value.trim();if(q){{bridge({{t:'bq',v:q,ts:Date.now()}});this.value='';document.getElementById('bottomDrawer').style.display='none';document.getElementById('bottomBtn').style.display='flex';}}}}if(e.key==='Escape'){{document.getElementById('bdText').value='';document.getElementById('bottomDrawer').style.display='none';document.getElementById('bottomBtn').style.display='flex';}}}});
            \\window.showLoader=function(){{}};
            \\window.hideLoader=function(){{}};
            \\var _origWarn=console.warn;console.warn=function(){{var msg=Array.prototype.slice.call(arguments).join(' ');if(msg.indexOf('sendBeacon')>=0||msg.indexOf('useTranslation')>=0||msg.indexOf('DISMISS')>=0)return;_origWarn.apply(console,arguments);}};
            \\document.getElementById('notif').addEventListener('click',function(){{this.style.display='none';}});
            \\document.getElementById('questionsModal').addEventListener('click',function(e){{if(e.target===this)this.style.display='none';}});
            \\window.liquid={{
            \\promoteSection:function(idx){{const el=document.querySelector('[data-index="'+idx+'"]');if(el){{el.scrollIntoView({{behavior:'smooth',block:'center'}});el.style.transition='transform .3s ease';el.style.transform='scale(1.02)';setTimeout(function(){{el.style.transform='';}},600);}}}},
            \\fadeOthers:function(idx){{document.querySelectorAll('[data-index]').forEach(function(el){{if(el.dataset.index!=idx){{el.style.opacity='0.3';el.style.filter='blur(1px)';}}}});}},
            \\restoreOpacity:function(){{document.querySelectorAll('[data-index]').forEach(function(el){{el.style.opacity='1';el.style.filter='';}});}},
            \\condense:function(){{document.body.classList.add('liquid-condensed');document.body.classList.remove('liquid-expanded');}},
            \\expand:function(){{document.body.classList.add('liquid-expanded');document.body.classList.remove('liquid-condensed');}},
            \\restore:function(){{document.body.classList.remove('liquid-condensed');document.body.classList.remove('liquid-expanded');}},
            \\focus:function(){{document.body.classList.add('liquid-focused');}},
            \\setBadge:function(mode,pattern){{var b=document.getElementById('liquidBadge');if(!b){{b=document.createElement('div');b.id='liquidBadge';b.style.cssText='position:fixed;top:40px;right:12px;z-index:1002;font-size:11px;padding:3px 8px;border-radius:6px;background:rgba(0,0,0,.8);color:#fff;pointer-events:none;transition:opacity .5s ease;';document.body.appendChild(b);}}var labels={{condensed:'Dense',expanded:'Lecture',normal:'Normal',focused:'Focus'}};var colors={{condensed:'#f59e0b',expanded:'#10b981',normal:'#6b7280',focused:'#3b82f6'}};b.textContent=(labels[mode]||mode)+' \u00b7 '+pattern;b.style.background=colors[mode]||'#6b7280';b.style.opacity='1';clearTimeout(b._timer);b._timer=setTimeout(function(){{b.style.opacity='0';}},3000);}},
            \\highlightPath:function(sel){{document.querySelectorAll(sel).forEach(function(el){{el.style.outline='2px solid var(--accent)';}});}},
            \\clearHighlight:function(){{document.querySelectorAll('[style*="outline"]').forEach(function(el){{el.style.outline='';}});}},
            \\injectPreview:function(idx,html){{const t=document.querySelector('[data-index="'+idx+'"]');if(t){{const b=document.createElement('div');b.innerHTML=html;b.className='liquid-preview';b.style.cssText='margin:8px 0;padding:12px;border:1px solid #e5e7eb;border-radius:8px;background:#fafafa;';t.parentNode.insertBefore(b,t.nextSibling);}}}},
            \\removePreview:function(idx){{const t=document.querySelector('[data-index="'+idx+'"]');if(t){{const n=t.nextSibling;if(n&&n.className==='liquid-preview')n.remove();}}}},
            \\setAccent:function(c){{document.documentElement.style.setProperty('--accent',c);}},
            \\showNotification:function(text){{const n=document.getElementById('notif');n.textContent=text;n.style.display='block';setTimeout(function(){{n.style.display='none';}},5000);}},
            \\updateRadar:function(state){{const r=document.getElementById('radar');r.style.display='flex';document.getElementById('radarStep').textContent='Étape '+state.step+'/'+state.total;document.getElementById('radarUrl').textContent=state.url;const g=document.getElementById('radarGaps');g.innerHTML='';if(state.gaps){{state.gaps.forEach(function(gp){{const sp=document.createElement('span');sp.className='radar-gap'+(gp.found?' found':'');sp.textContent=gp.label;g.appendChild(sp);}});}}}},
            \\hideRadar:function(){{document.getElementById('radar').style.display='none';}},
            \\refreshTabBar:function(html){{const existing=document.querySelector('.tab-bar');if(existing)existing.outerHTML=html;else{{const div=document.createElement('div');div.innerHTML=html;document.body.insertBefore(div.firstChild,document.body.firstChild);}}}},
            \\showQuestions:function(list){{const box=document.getElementById('questionsBox');box.innerHTML='<h3>Questions en attente ('+list.length+')</h3>';list.forEach(function(q,i){{const div=document.createElement('div');div.className='question-item';div.innerHTML='<p>'+q+'</p><input type="text" data-qid="'+i+'" placeholder="Votre réponse..."/>';box.appendChild(div);}});const btn=document.createElement('button');btn.textContent='Envoyer';btn.style='margin-top:8px;padding:8px 14px;background:#000;color:#fff;border:none;border-radius:6px;cursor:pointer;';btn.addEventListener('click',function(){{box.querySelectorAll('input').forEach(function(inp){{const idx=inp.dataset.qid;const val=inp.value.trim();if(val)bridge({{t:'a',v:idx,text:val,ts:Date.now()}});}});document.getElementById('questionsModal').style.display='none';}});box.appendChild(btn);document.getElementById('questionsModal').style.display='flex';}}
            \\}};
            \\setInterval(function(){{bridge({{t:'n',v:'check',ts:Date.now()}});}},3000);
            \\}})();
            \\</script></body></html>
        , .{ accent, bg, fg, tab_bar_html, html_fragment });
        defer self.allocator.free(wrapped);

        self.tracker.resetSurfaceMetrics();

        const store_tab_id: u32 = if (target_tab_id) |id|
            id
        else if (self.tabs.active_id != 0)
            self.tabs.active_id
        else
            try self.tabs.create(self.current_goal orelse "Page", "");

        try self.tabs.updateHtml(store_tab_id, wrapped, html_fragment, self.current_goal);

        if (store_tab_id == self.tabs.active_id) {
            self.window.setHtmlAsync(wrapped);
            self.window.evalJs("hideLoader()");
        } else if (self.tabs.active_id != 0) {
            const fresh_bar = self.tabs.renderTabBar(self.allocator) catch "";
            defer if (fresh_bar.len > 0) self.allocator.free(fresh_bar);
            if (fresh_bar.len > 0) {
                var bar_escaped = std.ArrayList(u8).empty;
                defer bar_escaped.deinit(self.allocator);
                for (fresh_bar) |c| {
                    if (c == '\'') {
                        bar_escaped.appendSlice(self.allocator, "\\'") catch continue;
                    } else {
                        bar_escaped.append(self.allocator, c) catch continue;
                    }
                }
                const js = std.fmt.allocPrint(self.allocator, "window.liquid.refreshTabBar('{s}')", .{bar_escaped.items}) catch null;
                if (js) |j| {
                    defer self.allocator.free(j);
                    self.window.evalJs(j);
                }
            }
        }
    }

    fn processBackgroundQuery(self: *Controller, query: []const u8) void {
        std.log.info("[INTERFACE] Background query: {s}\n", .{query});
        self.work_mutex.lock();
        defer self.work_mutex.unlock();

        const tab_id = self.tabs.createLoading(query) catch |err| {
            std.log.err("[INTERFACE] Failed to create loading tab: {s}\n", .{@errorName(err)});
            self.showError(@errorName(err));
            return;
        };

        const fresh_bar = self.tabs.renderTabBar(self.allocator) catch "";
        defer if (fresh_bar.len > 0) self.allocator.free(fresh_bar);
        if (fresh_bar.len > 0) {
            var bar_escaped = std.ArrayList(u8).empty;
            defer bar_escaped.deinit(self.allocator);
            for (fresh_bar) |c| {
                if (c == '\'') {
                    bar_escaped.appendSlice(self.allocator, "\\'") catch continue;
                } else {
                    bar_escaped.append(self.allocator, c) catch continue;
                }
            }
            const js = std.fmt.allocPrint(self.allocator, "window.liquid.refreshTabBar('{s}')", .{bar_escaped.items}) catch null;
            if (js) |j| {
                defer self.allocator.free(j);
                self.window.evalJs(j);
            }
        }

        if (self.current_goal) |g| self.allocator.free(g);
        self.current_goal = self.allocator.dupe(u8, query) catch null;

        if (isUrl(query)) {
            self.is_agent_mode = false;
            self.navigateAndRender(query, tab_id) catch |err| {
                std.log.err("[INTERFACE] Background navigate failed: {s}\n", .{@errorName(err)});
                self.showError(@errorName(err));
                return;
            };
        } else {
            self.is_agent_mode = true;
            self.runAgentCollect(query) catch |err| {
                std.log.err("[INTERFACE] Background agent failed: {s}\n", .{@errorName(err)});
                self.showError(@errorName(err));
                return;
            };
            const clean_html = self.synthesizeInterface() catch |err| {
                std.log.err("[INTERFACE] Background synthesis failed: {s}\n", .{@errorName(err)});
                self.showError(@errorName(err));
                return;
            };
            defer self.allocator.free(clean_html);
            self.renderHtmlFragment(clean_html, tab_id) catch |err| {
                std.log.err("[INTERFACE] Background render failed: {s}\n", .{@errorName(err)});
                self.showError(@errorName(err));
                return;
            };
        }

        self.tabs.setNotification(tab_id);
        if (self.tabs.active_id != tab_id) {
            self.window.evalJs("window.liquid.showNotification('Nouveau résultat disponible')");
        }
    }

    fn showRenderError(self: *Controller, err: anyerror) void {
        const msg = std.fmt.allocPrint(self.allocator, "<style>body{{background:#111;color:#f87171;font-family:system-ui,sans-serif;display:flex;align-items:center;justify-content:center;height:100vh;margin:0;}}.box{{text-align:center;}}h1{{font-size:48px;margin:0;}}p{{color:#9ca3af;margin-top:8px;}}</style><div class=\"box\"><h1>Render Error</h1><p>{s}</p></div>", .{@errorName(err)}) catch return;
        defer self.allocator.free(msg);
        self.window.setHtmlAsync(msg);
        self.window.evalJs("hideLoader()");
    }

    fn showError(self: *Controller, err_msg: []const u8) void {
        std.log.err("[INTERFACE] UI Error: {s}\n", .{err_msg});
        var buf = std.ArrayList(u8).empty;
        defer buf.deinit(self.allocator);
        buf.appendSlice(self.allocator, "<!DOCTYPE html><html><head><meta charset=\"utf-8\"><style>body{background:#fff;color:#111;font-family:-apple-system,BlinkMacSystemFont,system-ui,sans-serif;margin:0;padding:32px;}</style></head><body>") catch return;
        self.appendEscapedHtml(&buf, err_msg) catch return;
        buf.appendSlice(self.allocator, "</body></html>") catch return;
        self.window.setHtmlAsync(buf.items);
        self.window.evalJs("hideLoader()");
    }
};

fn extractParamString(params: []const u8, key: []const u8) ?[]const u8 {
    var needle_buf: [128]u8 = undefined;
    const needle = std.fmt.bufPrint(&needle_buf, "\"{s}\":\"", .{key}) catch return null;
    const start = std.mem.indexOf(u8, params, needle) orelse return null;
    const val_start = start + needle.len;
    const end = std.mem.indexOfScalarPos(u8, params, val_start, '"') orelse return null;
    return params[val_start..end];
}

fn extractParamInt(params: []const u8, key: []const u8) ?i64 {
    var needle_buf: [128]u8 = undefined;
    const needle = std.fmt.bufPrint(&needle_buf, "\"{s}\":", .{key}) catch return null;
    const start = std.mem.indexOf(u8, params, needle) orelse return null;
    const val_start = start + needle.len;
    var i: usize = val_start;
    while (i < params.len and (params[i] == ' ' or params[i] == '\t')) i += 1;
    var negative = false;
    if (i < params.len and params[i] == '-') {
        negative = true;
        i += 1;
    }
    var value: i64 = 0;
    var has_digit = false;
    while (i < params.len and std.ascii.isDigit(params[i])) : (i += 1) {
        has_digit = true;
        value = value * 10 + @as(i64, params[i] - '0');
    }
    if (!has_digit) return null;
    return if (negative) -value else value;
}

fn formatTodayDate(allocator: std.mem.Allocator) ![]const u8 {
    const ts = std.time.timestamp();
    const epoch_secs = std.time.epoch.EpochSeconds{ .secs = @intCast(ts) };
    const epoch_day = epoch_secs.getEpochDay();
    const year_day = epoch_day.calculateYearDay();
    const month_day = year_day.calculateMonthDay();
    const months = [_][]const u8{ "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December" };
    const day_names = [_][]const u8{ "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday" };
    const days_since_epoch = @divFloor(ts, 86400);
    const dow = @mod(days_since_epoch + 4, 7);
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

var g_ctrl: ?*Controller = null;

pub fn setGlobalController(ctrl: *Controller) void {
    g_ctrl = ctrl;
}

pub fn getGlobalController() ?*Controller {
    return g_ctrl;
}

fn agentYield() void {
    if (getGlobalController()) |ctrl| {
        ctrl.window.flush();
    }
}
