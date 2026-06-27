const std = @import("std");
const am = @import("amanni");
const interactive = am.interactive;
const Markdown = @import("../Markdown.zig");
const Intent = am.Intent.Intent;

const Allocator = std.mem.Allocator;

/// Capture the current browser state: URL, title, markdown content.
pub const BrowserContext = struct {
    url: []const u8,
    title: []const u8,
    markdown: []const u8,

    pub fn deinit(self: *BrowserContext, allocator: Allocator) void {
        allocator.free(self.url);
        allocator.free(self.title);
        allocator.free(self.markdown);
    }
};

/// Build context from the current browser frame.
pub fn buildContext(
    allocator: Allocator,
    _: *am.Session,
    frame: *am.Frame,
    intent: Intent,
) !BrowserContext {
    const url = try allocator.dupe(u8, frame.url);
    errdefer allocator.free(url);

    const title = try allocator.dupe(u8, (try frame.getTitle()) orelse "Untitled");
    errdefer allocator.free(title);

    // Build markdown
    var aw = std.Io.Writer.Allocating.init(allocator);
    defer aw.deinit();

    // Use a temporary state to collect DOM index
    var temp_state = interactive.SessionState.init(allocator);
    defer temp_state.deinit();

    Markdown.renderPage(intent, frame, &aw.writer, &temp_state) catch {};

    const markdown = try allocator.dupe(u8, aw.written());
    errdefer allocator.free(markdown);

    return .{
        .url = url,
        .title = title,
        .markdown = markdown,
    };
}
