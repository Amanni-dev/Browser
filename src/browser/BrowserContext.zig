const std = @import("std");
const am = @import("../amanni.zig");
const Allocator = std.mem.Allocator;
const SessionState = am.interactive.SessionState;

pub const BrowserContext = struct {
    allocator: Allocator,
    app: *am.App,
    browser: *am.Browser,
    notification: *am.Notification,
    session: *am.Session,
    runner: am.Session.Runner,
    state: SessionState,
    owns_browser: bool,
    owns_notification: bool,

    pub fn init(alloc: Allocator, app: *am.App) !BrowserContext {
        const browser = try alloc.create(am.Browser);
        errdefer alloc.destroy(browser);
        try browser.init(app, .{}, null);
        errdefer browser.deinit();
        try browser.http_client.setUserAgentOverride(
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
        );
        const notification = try am.Notification.init(alloc);
        errdefer notification.deinit();
        var session = try browser.newSession(notification);
        errdefer browser.closeAllSessions();
        _ = try session.createPage();
        const runner = try session.runner(.{});
        return .{
            .allocator = alloc,
            .app = app,
            .browser = browser,
            .notification = notification,
            .session = session,
            .runner = runner,
            .state = SessionState.init(alloc),
            .owns_browser = true,
            .owns_notification = true,
        };
    }

    pub fn initWithBrowser(alloc: Allocator, app: *am.App, browser: *am.Browser, notification: *am.Notification) !BrowserContext {
        var session = try browser.newSession(notification);
        errdefer browser.closeAllSessions();
        _ = try session.createPage();
        const runner = try session.runner(.{});
        return .{
            .allocator = alloc,
            .app = app,
            .browser = browser,
            .notification = notification,
            .session = session,
            .runner = runner,
            .state = SessionState.init(alloc),
            .owns_browser = false,
            .owns_notification = false,
        };
    }

    pub fn deinit(self: *BrowserContext) void {
        self.state.deinit();
        if (self.owns_browser) {
            self.browser.deinit();
            self.allocator.destroy(self.browser);
        }
        if (self.owns_notification) {
            self.notification.deinit();
        }
    }

    pub fn navigate(self: *BrowserContext, url: [:0]const u8) !void {
        const frame = self.session.currentFrame() orelse return error.NoFrame;
        const encoded = try am.URL.ensureEncoded(frame.call_arena, url, "UTF-8");
        try self.session.initiateRootNavigation(frame._frame_id, encoded, .{
            .reason = .address_bar,
            .kind = .{ .push = null },
        });
        try self.runner.wait(.{ .ms = 10000, .until = .done });
    }

    pub fn back(self: *BrowserContext) !void {
        const frame = self.session.currentFrame() orelse return error.NoFrame;
        _ = self.session.navigation.back(frame) catch |err| switch (err) {
            error.InvalidStateError => return error.NoHistory,
            else => return err,
        };
        try self.runner.wait(.{ .ms = 10000, .until = .done });
    }

    pub fn forward(self: *BrowserContext) !void {
        const frame = self.session.currentFrame() orelse return error.NoFrame;
        _ = self.session.navigation.forward(frame) catch |err| switch (err) {
            error.InvalidStateError => return error.NoHistory,
            else => return err,
        };
        try self.runner.wait(.{ .ms = 10000, .until = .done });
    }

    pub fn click(self: *BrowserContext, index: usize) !void {
        if (index >= self.state.dom_index.items.len) return error.IndexOutOfRange;
        const entry = self.state.dom_index.items[index];
        const frame = self.session.currentFrame() orelse return error.NoFrame;
        if (std.mem.eql(u8, entry.kind, "link") and entry.href != null) {
            const url = try self.allocator.dupeZ(u8, entry.href.?);
            defer self.allocator.free(url);
            try self.navigate(url);
            return;
        }
        const el = entry.node.is(am.Element) orelse return error.NotAnElement;
        const html_el = el.is(am.Element.Html) orelse return error.NotHtmlElement;
        try html_el.click(frame);
        try self.runner.wait(.{ .ms = 5000, .until = .done });
    }

    pub fn fill(self: *BrowserContext, index: usize, text: []const u8) !void {
        if (index >= self.state.dom_index.items.len) return error.IndexOutOfRange;
        const entry = self.state.dom_index.items[index];
        const frame = self.session.currentFrame() orelse return error.NoFrame;
        const el = entry.node.is(am.Element) orelse return error.NotAnElement;
        if (el.is(am.Element.Html.Input)) |input| {
            try input.setValue(text, frame);
        } else if (el.is(am.Element.Html.TextArea)) |textarea| {
            try textarea.setValue(text, frame);
        } else return error.NotFillable;
    }

    pub fn refreshState(self: *BrowserContext) !void {
        const frame = self.session.currentFrame() orelse return;
        self.state.reset();
        var aw = std.Io.Writer.Allocating.init(self.allocator);
        defer aw.deinit();
        try am.Markdown.renderPage(.{ .url = frame.url }, frame, &aw.writer, &self.state);
    }

    pub fn renderMarkdownToWriter(self: *BrowserContext, writer: *std.Io.Writer) !void {
        const frame = self.session.currentFrame() orelse return;
        self.state.reset();
        try am.Markdown.renderPage(.{ .url = frame.url }, frame, writer, &self.state);
    }

    pub fn getTitle(self: *BrowserContext) ?[]const u8 {
        const frame = self.session.currentFrame() orelse return null;
        return frame.getTitle() catch null;
    }

    pub fn getUrl(self: *BrowserContext) ?[:0]const u8 {
        const frame = self.session.currentFrame() orelse return null;
        return frame.url;
    }

    pub fn getFrame(self: *BrowserContext) ?*am.Frame {
        return self.session.currentFrame();
    }

    /// Build a BrowserContext from pre-existing components (e.g. Controller reuse).
    pub fn initFromParts(
        alloc: Allocator,
        app: *am.App,
        browser: *am.Browser,
        notification: *am.Notification,
        session: *am.Session,
        runner: am.Session.Runner,
    ) BrowserContext {
        return .{
            .allocator = alloc,
            .app = app,
            .browser = browser,
            .notification = notification,
            .session = session,
            .runner = runner,
            .state = SessionState.init(alloc),
            .owns_browser = false,
            .owns_notification = false,
        };
    }
};
