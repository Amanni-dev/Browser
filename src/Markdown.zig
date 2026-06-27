const std = @import("std");
const am = @import("amanni");
const Frame = am.Frame;
const interactive = am.interactive;
const forms_mod = am.forms;
const lp_markdown = am.markdown;

const Search = am.Search;
const Intent = am.Intent.Intent;

fn writeDomSection(writer: *std.Io.Writer, frame: *Frame, state: ?*am.interactive.SessionState) !void {
    const arena = frame.call_arena;
    const elements = try interactive.collectInteractiveElements(frame.document.asNode(), arena, frame);

    var links: std.ArrayList(struct { idx: usize, name: ?[]const u8, href: ?[]const u8 }) = .empty;
    var buttons: std.ArrayList(struct { idx: usize, name: ?[]const u8 }) = .empty;
    var inputs: std.ArrayList(struct { idx: usize, name: ?[]const u8, placeholder: ?[]const u8, value: ?[]const u8 }) = .empty;
    var form_list: std.ArrayList(struct { idx: usize, name: ?[]const u8 }) = .empty;
    var others: std.ArrayList(struct { idx: usize, tag: []const u8, name: ?[]const u8 }) = .empty;

    for (elements) |el| {
        var dom_idx: ?usize = null;
        if (state) |s| {
            const kind: []const u8 = if (std.mem.eql(u8, el.tag_name, "a") and el.href != null)
                "link"
            else if (std.mem.eql(u8, el.tag_name, "button") or
                (std.mem.eql(u8, el.tag_name, "input") and el.input_type != null and
                    (std.mem.eql(u8, el.input_type.?, "button") or
                        std.mem.eql(u8, el.input_type.?, "submit") or
                        std.mem.eql(u8, el.input_type.?, "reset") or
                        std.mem.eql(u8, el.input_type.?, "image"))) or
                (el.role != null and std.mem.eql(u8, el.role.?, "button")))
                "button"
            else if (std.mem.eql(u8, el.tag_name, "input") or
                std.mem.eql(u8, el.tag_name, "textarea") or
                std.mem.eql(u8, el.tag_name, "select"))
                "input"
            else if (std.mem.eql(u8, el.tag_name, "details") or
                std.mem.eql(u8, el.tag_name, "summary"))
                "other"
            else
                "other";

            try s.dom_index.append(s.allocator, .{
                .node = el.node,
                .tag_name = try s.allocator.dupe(u8, el.tag_name),
                .label = try s.allocator.dupe(u8, el.name orelse "Untitled"),
                .href = if (el.href) |h| try s.allocator.dupe(u8, h) else null,
                .kind = try s.allocator.dupe(u8, kind),
            });
            dom_idx = s.dom_index.items.len - 1;
        }

        if (std.mem.eql(u8, el.tag_name, "a") and el.href != null) {
            try links.append(arena, .{ .idx = dom_idx orelse 0, .name = el.name, .href = el.href });
        } else if (std.mem.eql(u8, el.tag_name, "button") or
            (std.mem.eql(u8, el.tag_name, "input") and el.input_type != null and
                (std.mem.eql(u8, el.input_type.?, "button") or
                    std.mem.eql(u8, el.input_type.?, "submit") or
                    std.mem.eql(u8, el.input_type.?, "reset") or
                    std.mem.eql(u8, el.input_type.?, "image"))) or
            (el.role != null and std.mem.eql(u8, el.role.?, "button")))
        {
            try buttons.append(arena, .{ .idx = dom_idx orelse 0, .name = el.name });
        } else if (std.mem.eql(u8, el.tag_name, "input") or
            std.mem.eql(u8, el.tag_name, "textarea") or
            std.mem.eql(u8, el.tag_name, "select"))
        {
            try inputs.append(arena, .{ .idx = dom_idx orelse 0, .name = el.name, .placeholder = el.placeholder, .value = el.value });
        } else if (std.mem.eql(u8, el.tag_name, "details") or
            std.mem.eql(u8, el.tag_name, "summary"))
        {
            try others.append(arena, .{ .idx = dom_idx orelse 0, .tag = el.tag_name, .name = el.name });
        }
    }

    const forms_data = try forms_mod.collectForms(arena, frame.document.asNode(), frame);
    for (forms_data) |form| {
        var name: ?[]const u8 = null;
        if (form.fields.len > 0) {
            name = form.fields[0].name;
        }
        if (name == null and form.action != null) {
            name = form.action;
        }
        const fidx: usize = if (state) |s| s.dom_index.items.len else 0;
        if (state) |s| {
            try s.dom_index.append(s.allocator, .{
                .node = form.node,
                .tag_name = try s.allocator.dupe(u8, "form"),
                .label = try s.allocator.dupe(u8, name orelse "Untitled"),
                .href = null,
                .kind = try s.allocator.dupe(u8, "form"),
            });
        }
        try form_list.append(arena, .{ .idx = fidx, .name = name });
    }

    const has_any = links.items.len > 0 or
        buttons.items.len > 0 or
        inputs.items.len > 0 or
        form_list.items.len > 0 or
        others.items.len > 0;
    if (!has_any) return;

    try writer.writeAll("## DOM\n\n");

    var first_section = true;

    if (links.items.len > 0) {
        if (!first_section) try writer.writeByte('\n');
        first_section = false;
        try writer.writeAll("Links:\n");
        for (links.items) |item| {
            try writer.print("  [{d}] {s} — {s}\n", .{ item.idx, item.name orelse "Untitled", item.href orelse "?" });
        }
    }

    if (buttons.items.len > 0) {
        if (!first_section) try writer.writeByte('\n');
        first_section = false;
        try writer.writeAll("Buttons:\n");
        for (buttons.items) |item| {
            try writer.print("  [{d}] {s}\n", .{ item.idx, item.name orelse "Untitled" });
        }
    }

    if (inputs.items.len > 0) {
        if (!first_section) try writer.writeByte('\n');
        first_section = false;
        try writer.writeAll("Inputs:\n");
        for (inputs.items) |item| {
            try writer.print("  [{d}] {s}", .{ item.idx, item.name orelse "Untitled" });
            if (item.placeholder) |p| {
                try writer.print(" — placeholder=\"{s}\"", .{p});
            } else if (item.value) |v| {
                try writer.print(" — value=\"{s}\"", .{v});
            }
            try writer.writeByte('\n');
        }
    }

    if (form_list.items.len > 0) {
        if (!first_section) try writer.writeByte('\n');
        first_section = false;
        try writer.writeAll("Forms:\n");
        for (form_list.items) |item| {
            try writer.print("  [{d}] {s} form\n", .{ item.idx, item.name orelse "Untitled" });
        }
    }

    if (others.items.len > 0) {
        if (!first_section) try writer.writeByte('\n');
        first_section = false;
        try writer.writeAll("Other interactive elements:\n");
        for (others.items) |item| {
            try writer.print("  [{d}] {s}\n", .{ item.idx, item.name orelse "Untitled" });
        }
    }
}

fn writeDesignSection(writer: *std.Io.Writer, frame: *Frame) !void {
    const arena = frame.call_arena;
    const doc = frame.document;

    // Collect colors, fonts, classes from inline styles
    var colors = std.ArrayList([]const u8).empty;
    defer colors.deinit(arena);
    var fonts = std.ArrayList([]const u8).empty;
    defer fonts.deinit(arena);
    var classes = std.ArrayList([]const u8).empty;
    defer classes.deinit(arena);
    var animations = std.ArrayList([]const u8).empty;
    defer animations.deinit(arena);

    var tw = @import("browser/webapi/TreeWalker.zig").Full.Elements.init(doc.asNode(), .{});
    while (tw.next()) |el| {
        const class_name = el.getClassName();
        if (class_name.len > 0) {
            var it = std.mem.tokenizeScalar(u8, class_name, ' ');
            while (it.next()) |c| {
                if (c.len > 2 and !std.mem.eql(u8, c, "active") and !std.mem.eql(u8, c, "hidden")) {
                    try classes.append(arena, c);
                }
            }
        }

        if (el.getStyle(frame)) |style| {
            const decl = style.asCSSStyleDeclaration();
            const color = decl.getPropertyValue("color", frame);
            if (color.len > 0) try colors.append(arena, color);
            const bg = decl.getPropertyValue("background-color", frame);
            if (bg.len > 0) try colors.append(arena, bg);
            const font = decl.getPropertyValue("font-family", frame);
            if (font.len > 0) try fonts.append(arena, font);
        }
    }

    // Scan stylesheets for colors, fonts, animations
    const sheets = doc.getStyleSheets(frame) catch null;
    if (sheets) |s| {
        var i: usize = 0;
        while (s.item(i)) |sheet| : (i += 1) {
            const rules = sheet.getCssRules(frame) catch continue;
            var j: usize = 0;
            while (rules.item(j)) |rule| : (j += 1) {
                const text = rule.getCssText(frame);
                if (std.mem.indexOf(u8, text, "@keyframes") != null) {
                    var it = std.mem.tokenizeScalar(u8, text, ' ');
                    while (it.next()) |t| {
                        if (std.mem.eql(u8, t, "@keyframes")) {
                            if (it.next()) |name| try animations.append(arena, name);
                            break;
                        }
                    }
                }
            }
        }
    }

    const has_any = colors.items.len > 0 or fonts.items.len > 0 or classes.items.len > 0 or animations.items.len > 0;
    if (!has_any) return;

    try writer.writeAll("\n## Design\n\n");

    if (colors.items.len > 0) {
        try writer.writeAll("Palette:\n");
        var seen: std.ArrayList([]const u8) = .empty;
        defer seen.deinit(arena);
        var count: usize = 0;
        for (colors.items) |c| {
            var already = false;
            for (seen.items) |s| {
                if (std.mem.eql(u8, s, c)) {
                    already = true;
                    break;
                }
            }
            if (!already and count < 8) {
                try seen.append(arena, c);
                try writer.print("  - {s}\n", .{c});
                count += 1;
            }
        }
    }

    if (fonts.items.len > 0) {
        try writer.writeAll("Typography:\n");
        var seen: std.ArrayList([]const u8) = .empty;
        defer seen.deinit(arena);
        var count: usize = 0;
        for (fonts.items) |f| {
            var already = false;
            for (seen.items) |s| {
                if (std.mem.eql(u8, s, f)) {
                    already = true;
                    break;
                }
            }
            if (!already and count < 3) {
                try seen.append(arena, f);
                try writer.print("  - {s}\n", .{f});
                count += 1;
            }
        }
    }

    if (classes.items.len > 0) {
        try writer.writeAll("Layout classes:\n");
        var seen: std.ArrayList([]const u8) = .empty;
        defer seen.deinit(arena);
        var count: usize = 0;
        for (classes.items) |c| {
            var already = false;
            for (seen.items) |s| {
                if (std.mem.eql(u8, s, c)) {
                    already = true;
                    break;
                }
            }
            if (!already and count < 10) {
                try seen.append(arena, c);
                try writer.print("  - .{s}\n", .{c});
                count += 1;
            }
        }
    }

    if (animations.items.len > 0) {
        try writer.writeAll("Animations:\n");
        var seen: std.ArrayList([]const u8) = .empty;
        defer seen.deinit(arena);
        var count: usize = 0;
        for (animations.items) |a| {
            var already = false;
            for (seen.items) |s| {
                if (std.mem.eql(u8, s, a)) {
                    already = true;
                    break;
                }
            }
            if (!already and count < 5) {
                try seen.append(arena, a);
                try writer.print("  - {s}\n", .{a});
                count += 1;
            }
        }
    }
}

pub fn renderPage(intent: Intent, frame: *Frame, writer: *std.Io.Writer, state: ?*am.interactive.SessionState) !void {
    const title = try frame.getTitle() orelse "Untitled";
    try writer.print("# {s}\n\n", .{title});
    try writer.print("Source: {s}\n\n", .{frame.url});

    if (intent == .search) {
        const query = intent.search;
        const results = try Search.extractResults(frame.call_arena, frame);
        if (results.len == 0) {
            try writer.print("No results found for: {s}\n", .{query});
        } else {
            for (results, 1..) |res, i| {
                try writer.print("{d}. [{s}]({s})\n", .{ i, res.title, res.url });
                if (res.preview) |preview| {
                    try writer.print("   Preview: {s}\n", .{preview});
                }
                try writer.writeByte('\n');
            }
        }
    } else {
        try lp_markdown.dump(frame.window._document.asNode(), .{}, writer, frame);
    }

    try writer.writeByte('\n');
    try writeDomSection(writer, frame, state);
    try writeDesignSection(writer, frame);
    try writer.writeByte('\n');
}
