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

const Allocator = std.mem.Allocator;

const DomElement = struct {
    index: usize,
    kind: []const u8,
    tag: []const u8,
    text: []const u8,
    href: ?[]const u8 = null,
};

const DomDocument = struct {
    url: []const u8,
    title: []const u8,
    elements: []const DomElement,
};

const MAX_ELEMENTS = 20;
const MAX_LABEL_LEN = 30;
const MAX_HREF_LEN = 80;

fn truncateLabel(allocator: Allocator, label: []const u8) ![]const u8 {
    if (label.len <= MAX_LABEL_LEN) return allocator.dupe(u8, label);
    var result = try allocator.alloc(u8, MAX_LABEL_LEN + 3);
    @memcpy(result[0..MAX_LABEL_LEN], label[0..MAX_LABEL_LEN]);
    @memcpy(result[MAX_LABEL_LEN..], "...");
    return result;
}

fn truncateHref(allocator: Allocator, href: ?[]const u8) ?[]const u8 {
    if (href) |h| {
        if (h.len <= MAX_HREF_LEN) return allocator.dupe(u8, h) catch null;
        const result = allocator.alloc(u8, MAX_HREF_LEN + 3) catch return null;
        @memcpy(result[0..MAX_HREF_LEN], h[0..MAX_HREF_LEN]);
        @memcpy(result[MAX_HREF_LEN..], "...");
        return result;
    }
    return null;
}

pub fn serializeDom(
    allocator: Allocator,
    url: []const u8,
    title: []const u8,
    state: *const am.interactive.SessionState,
) ![]const u8 {
    var list = std.ArrayList(DomElement).empty;
    defer {
        for (list.items) |el| {
            allocator.free(el.text);
            if (el.href) |h| allocator.free(h);
        }
        list.deinit(allocator);
    }

    var count: usize = 0;
    for (state.dom_index.items, 0..) |entry, i| {
        if (count >= MAX_ELEMENTS) break;
        const is_interactive = std.mem.eql(u8, entry.kind, "link") or
            std.mem.eql(u8, entry.kind, "button") or
            std.mem.eql(u8, entry.kind, "input") or
            std.mem.eql(u8, entry.kind, "select") or
            std.mem.eql(u8, entry.kind, "textarea") or
            std.mem.eql(u8, entry.kind, "image");
        if (!is_interactive) continue;

        const text = try truncateLabel(allocator, entry.label);
        const href = truncateHref(allocator, entry.href);
        try list.append(allocator, .{
            .index = i,
            .kind = entry.kind,
            .tag = entry.tag_name,
            .text = text,
            .href = href,
        });
        count += 1;
    }

    const doc = DomDocument{
        .url = url,
        .title = title,
        .elements = list.items,
    };

    return std.json.Stringify.valueAlloc(allocator, doc, .{});
}
