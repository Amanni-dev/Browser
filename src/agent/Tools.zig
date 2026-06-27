const std = @import("std");
const types = @import("types.zig");

/// Available tool definitions for the LLM.
pub const tools = [_]types.ToolDef{
    .{
        .name = "navigate",
        .description = "Navigate to a URL",
        .schema =
        \\{"type":"object","properties":{"url":{"type":"string","description":"The URL to navigate to"}},"required":["url"]}
        ,
    },
    .{
        .name = "click",
        .description = "Click an element by its DOM index number",
        .schema =
        \\{"type":"object","properties":{"index":{"type":"integer","description":"The DOM index of the element to click"}},"required":["index"]}
        ,
    },
    .{
        .name = "input",
        .description = "Fill an input or textarea with text",
        .schema =
        \\{"type":"object","properties":{"index":{"type":"integer","description":"The DOM index of the input"},"text":{"type":"string","description":"The text to fill"}},"required":["index","text"]}
        ,
    },
    .{
        .name = "scroll",
        .description = "Scroll the page up or down",
        .schema =
        \\{"type":"object","properties":{"direction":{"type":"string","enum":["up","down"],"description":"Direction to scroll"}},"required":["direction"]}
        ,
    },
    .{
        .name = "search",
        .description = "Search the web using DuckDuckGo",
        .schema =
        \\{"type":"object","properties":{"query":{"type":"string","description":"The search query"}},"required":["query"]}
        ,
    },
    .{
        .name = "extract",
        .description = "Extract specific information from the current page",
        .schema =
        \\{"type":"object","properties":{"query":{"type":"string","description":"What information to extract"}},"required":["query"]}
        ,
    },
    .{
        .name = "capture",
        .description = "Save important content or interactive elements from the current page into session memory before navigating away. Use this to preserve findings.",
        .schema =
        \\{"type":"object","properties":{"snippets":{"type":"array","items":{"type":"string"},"description":"Text snippets to remember"},"artifact_indices":{"type":"array","items":{"type":"integer"},"description":"DOM indices of interactive elements to capture"},"design_note":{"type":"string","description":"Optional design mood note"}},"required":[]}
        ,
    },
    .{
        .name = "back",
        .description = "Go back one page in browser history",
        .schema =
        \\{"type":"object","properties":{},"required":[]}
        ,
    },
    .{
        .name = "forward",
        .description = "Go forward one page in browser history",
        .schema =
        \\{"type":"object","properties":{},"required":[]}
        ,
    },
    .{
        .name = "new_tab",
        .description = "Open a new browser tab to investigate a different page in parallel",
        .schema =
        \\{"type":"object","properties":{"url":{"type":"string","description":"Optional URL to open in the new tab"}},"required":[]}
        ,
    },
    .{
        .name = "switch_tab",
        .description = "Switch focus to a different browser tab by its index",
        .schema =
        \\{"type":"object","properties":{"index":{"type":"integer","description":"The tab index to switch to"}},"required":["index"]}
        ,
    },
    .{
        .name = "close_tab",
        .description = "Close a browser tab by its index (cannot close the last tab)",
        .schema =
        \\{"type":"object","properties":{"index":{"type":"integer","description":"The tab index to close"}},"required":["index"]}
        ,
    },
    .{
        .name = "done",
        .description = "Mark the task as complete",
        .schema =
        \\{"type":"object","properties":{"success":{"type":"boolean","description":"Whether the task was completed successfully"},"text":{"type":"string","description":"Summary of what was accomplished"}},"required":["success","text"]}
        ,
    },
};

/// Parse a JSON response from the LLM into a list of actions.
pub fn parseActions(allocator: std.mem.Allocator, raw_json: []const u8) ![]types.Action {
    // The LLM might return markdown code blocks. Strip them.
    const cleaned = stripMarkdownCodeBlocks(raw_json);
    std.log.info("[AGENT] Raw LLM response cleaned: {s}\n", .{cleaned});

    const parsed = std.json.parseFromSlice(std.json.Value, allocator, cleaned, .{}) catch |err| {
        std.log.err("[AGENT] JSON parse error ({s}) for: {s}\n", .{ @errorName(err), cleaned });
        return error.JsonParseError;
    };
    defer parsed.deinit();

    const root = parsed.value;

    var actions = std.ArrayList(types.Action).empty;
    errdefer {
        for (actions.items) |*a| a.deinit(allocator);
        actions.deinit(allocator);
    }

    const items: []const std.json.Value = blk: {
        if (root == .array) {
            break :blk root.array.items;
        } else if (root == .object) {
            // Single action returned as object — wrap it.
            std.log.info("[AGENT] Single action object detected, wrapping into array\n", .{});
            var single = std.ArrayList(std.json.Value).empty;
            try single.append(allocator, root);
            // Leak is OK: we own single.items until deinit, and we deinit below.
            // Actually, Parsed owns all memory. We can't easily extract a slice.
            // Just process it inline.
            const name_val = root.object.get("name") orelse return &[_]types.Action{};
            if (name_val != .string) return &[_]types.Action{};
            const name = try allocator.dupe(u8, name_val.string);
            errdefer allocator.free(name);
            const params_val = root.object.get("params") orelse .null;
            const params = try std.fmt.allocPrint(allocator, "{f}", .{std.json.fmt(params_val, .{})});
            errdefer allocator.free(params);
            try actions.append(allocator, .{ .name = name, .params = params });
            return actions.toOwnedSlice(allocator);
        } else {
            std.log.err("[AGENT] LLM response is neither array nor object\n", .{});
            return &[_]types.Action{};
        }
    };

    for (items) |item| {
        if (item != .object) continue;
        const obj = item.object;

        const name_val = obj.get("name") orelse continue;
        if (name_val != .string) continue;
        const name = try allocator.dupe(u8, name_val.string);
        errdefer allocator.free(name);

        const params_val = obj.get("params") orelse .null;
        const params = try std.fmt.allocPrint(allocator, "{f}", .{std.json.fmt(params_val, .{})});
        errdefer allocator.free(params);

        try actions.append(allocator, .{ .name = name, .params = params });
    }

    return actions.toOwnedSlice(allocator);
}

/// Strip markdown code block markers and extract JSON array from text.
fn stripMarkdownCodeBlocks(text: []const u8) []const u8 {
    var start: usize = 0;
    var end: usize = text.len;

    // Skip leading ```json or ```
    if (std.mem.startsWith(u8, text, "```")) {
        if (std.mem.startsWith(u8, text, "```json")) {
            start = 7;
        } else {
            start = 3;
        }
        if (start < end and text[start] == '\n') start += 1;
    }

    // Skip trailing ```
    if (std.mem.endsWith(u8, text[start..end], "```")) {
        end -= 3;
        if (end > start and text[end - 1] == '\n') end -= 1;
    }

    var trimmed = std.mem.trim(u8, text[start..end], " \t\r\n");

    // If the text contains a JSON array somewhere in the middle, extract it.
    // Look for the first '[' and the last ']' that form a balanced array.
    if (trimmed.len > 0 and trimmed[0] != '[') {
        if (std.mem.indexOf(u8, trimmed, "[")) |arr_start| {
            if (std.mem.lastIndexOf(u8, trimmed, "]")) |arr_end| {
                if (arr_end > arr_start) {
                    trimmed = trimmed[arr_start .. arr_end + 1];
                }
            }
        }
    }

    return trimmed;
}

/// Format tools as a JSON schema for the system prompt.
pub fn formatToolsSchema(allocator: std.mem.Allocator) ![]const u8 {
    var aw = std.Io.Writer.Allocating.init(allocator);
    defer aw.deinit();
    const w = &aw.writer;

    try w.writeAll("[\n");
    for (tools, 0..) |tool, i| {
        try w.print("  {{\"name\": \"{s}\", \"description\": \"{s}\", \"parameters\": {s}}}", .{
            tool.name, tool.description, tool.schema,
        });
        if (i < tools.len - 1) try w.writeAll(",");
        try w.writeAll("\n");
    }
    try w.writeAll("]");

    return allocator.dupe(u8, aw.written()) catch return error.OutOfMemory;
}
