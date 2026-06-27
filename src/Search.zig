const std = @import("std");
const am = @import("amanni");
const Frame = am.Frame;
const Node = am.Node;
const Element = am.Element;
const Selector = am.Selector;

pub const Result = struct {
    title: []const u8,
    url: []const u8,
    preview: ?[]const u8,
};

fn isQueryChar(c: u8) bool {
    return switch (c) {
        'A'...'Z', 'a'...'z', '0'...'9', '-', '.', '_', '~' => true,
        else => false,
    };
}

pub fn buildDuckDuckGoUrl(allocator: std.mem.Allocator, query: []const u8) ![]const u8 {
    var aw = try std.Io.Writer.Allocating.initCapacity(allocator, query.len * 3);
    defer aw.deinit();
    try std.Uri.Component.percentEncode(&aw.writer, query, isQueryChar);
    const encoded = aw.written();
    return try std.fmt.allocPrint(allocator, "https://duckduckgo.com/?t=h_&q={s}&ia=web", .{encoded});
}

pub fn extractResults(arena: std.mem.Allocator, frame: *Frame) ![]Result {
    var results: std.ArrayList(Result) = .empty;

    // Try DuckDuckGo result containers
    const containers = try Selector.querySelectorAll(frame.document.asNode(), ".result", frame);
    defer containers.deinit(frame._page);
    for (containers._nodes) |container| {
        const title_el = (try Selector.querySelector(container, "h2 a", frame)) orelse continue;
        const anchor = title_el.is(Element.Html.Anchor) orelse continue;
        const href = anchor.getHref(frame) catch continue;
        if (href.len == 0) continue;
        const title_text = try title_el.asNode().getTextContentAlloc(arena);

        var preview_text: ?[]const u8 = null;
        if (try Selector.querySelector(container, ".result__snippet", frame)) |snippet_el| {
            preview_text = try snippet_el.asNode().getTextContentAlloc(arena);
        }

        try results.append(arena, .{
            .title = title_text,
            .url = href,
            .preview = preview_text,
        });
    }

    // Fallback: h2 a directly
    if (results.items.len == 0) {
        const list = try Selector.querySelectorAll(frame.document.asNode(), "h2 a", frame);
        defer list.deinit(frame._page);
        for (list._nodes) |node| {
            const anchor = node.is(Element.Html.Anchor) orelse continue;
            const href = anchor.getHref(frame) catch continue;
            if (href.len == 0) continue;
            const title_text = try node.getTextContentAlloc(arena);
            try results.append(arena, .{
                .title = title_text,
                .url = href,
                .preview = null,
            });
        }
    }

    return results.items;
}
