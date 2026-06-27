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

pub const SessionReport = struct {
    goal: []const u8,
    current_location: []const u8,
    domain: []const u8,
    findings: []const []const u8,
    actions: []const ActionHint,
    page_text: []const u8,

    pub fn deinit(self: *SessionReport, allocator: Allocator) void {
        allocator.free(self.goal);
        allocator.free(self.current_location);
        allocator.free(self.domain);
        allocator.free(self.page_text);
        for (self.findings) |f| allocator.free(f);
        allocator.free(self.findings);
        for (self.actions) |a| {
            allocator.free(a.description);
            allocator.free(a.target);
        }
        allocator.free(self.actions);
    }

    pub fn toJson(self: SessionReport, allocator: Allocator) ![]const u8 {
        var buf = std.ArrayList(u8).empty;
        errdefer buf.deinit(allocator);
        const writer = buf.writer(allocator);

        try writer.writeAll("{\"goal\":\"");
        try writeJsonString(writer, self.goal);
        try writer.writeAll("\",\"current_location\":\"");
        try writeJsonString(writer, self.current_location);
        try writer.writeAll("\",\"domain\":\"");
        try writeJsonString(writer, self.domain);
        try writer.writeAll("\",\"findings\":[");
        for (self.findings, 0..) |f, i| {
            if (i > 0) try writer.writeByte(',');
            try writer.writeByte('"');
            try writeJsonString(writer, f);
            try writer.writeByte('"');
        }
        try writer.writeAll("],\"actions\":[");
        for (self.actions, 0..) |a, i| {
            if (i > 0) try writer.writeByte(',');
            try writer.writeAll("{\"description\":\"");
            try writeJsonString(writer, a.description);
            try writer.writeAll("\",\"target\":\"");
            try writeJsonString(writer, a.target);
            try writer.print("\",\"relevance\":{d}}}", .{a.relevance});
        }
        try writer.writeAll("],\"page_text\":\"");
        try writeJsonString(writer, self.page_text);
        try writer.writeByte('"');
        try writer.writeByte('}');

        return buf.toOwnedSlice(allocator);
    }
};

pub const ActionHint = struct {
    description: []const u8,
    target: []const u8,
    relevance: f32,

    pub fn deinit(self: *ActionHint, allocator: Allocator) void {
        allocator.free(self.description);
        allocator.free(self.target);
    }
};

fn writeJsonString(writer: anytype, s: []const u8) !void {
    for (s) |c| {
        switch (c) {
            '\\' => try writer.writeAll("\\\\"),
            '"' => try writer.writeAll("\\\""),
            '\n' => try writer.writeAll("\\n"),
            '\r' => try writer.writeAll("\\r"),
            '\t' => try writer.writeAll("\\t"),
            else => try writer.writeByte(c),
        }
    }
}

pub fn build(
    allocator: Allocator,
    goal: []const u8,
    url: []const u8,
    title: []const u8,
    markdown: []const u8,
    state: *const am.interactive.SessionState,
) !SessionReport {
    var findings = std.ArrayList([]const u8).empty;
    errdefer {
        for (findings.items) |f| allocator.free(f);
        findings.deinit(allocator);
    }

    if (title.len > 0) {
        try findings.append(allocator, try allocator.dupe(u8, title));
    }

    var actions = std.ArrayList(ActionHint).empty;
    errdefer {
        for (actions.items) |*a| a.deinit(allocator);
        actions.deinit(allocator);
    }

    const MAX_ACTIONS = 50;
    for (state.dom_index.items) |entry| {
        if (actions.items.len >= MAX_ACTIONS) break;

        const is_action = std.mem.eql(u8, entry.kind, "link") or
            std.mem.eql(u8, entry.kind, "button") or
            std.mem.eql(u8, entry.kind, "input");
        if (!is_action) continue;

        const desc = try allocator.dupe(u8, entry.label);
        const target = if (entry.href) |h|
            try allocator.dupe(u8, h)
        else
            try allocator.dupe(u8, "[action]");

        try actions.append(allocator, .{
            .description = desc,
            .target = target,
            .relevance = 0.5,
        });
    }

    var domain: []const u8 = url;
    if (std.mem.indexOf(u8, url, "://")) |proto_end| {
        const start = proto_end + 3;
        const end = std.mem.indexOfScalarPos(u8, url, start, '/') orelse url.len;
        domain = url[start..end];
    }

    const text = try allocator.dupe(u8, if (markdown.len > 8000) markdown[0..8000] else markdown);

    return .{
        .goal = try allocator.dupe(u8, goal),
        .current_location = try allocator.dupe(u8, url),
        .domain = try allocator.dupe(u8, domain),
        .findings = try findings.toOwnedSlice(allocator),
        .actions = try actions.toOwnedSlice(allocator),
        .page_text = text,
    };
}
