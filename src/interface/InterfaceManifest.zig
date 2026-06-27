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

pub const ManifestEntry = struct {
    index: usize,
    kind: []const u8,
    label: []const u8,
    action: []const u8,
    href: ?[]const u8,
    dom_index: ?usize = null,
};

pub const InterfaceManifest = struct {
    entries: std.ArrayList(ManifestEntry),
    allocator: Allocator,

    pub fn init(allocator: Allocator) InterfaceManifest {
        return .{
            .entries = std.ArrayList(ManifestEntry).empty,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *InterfaceManifest) void {
        for (self.entries.items) |entry| {
            self.allocator.free(entry.kind);
            self.allocator.free(entry.label);
            self.allocator.free(entry.action);
            if (entry.href) |h| self.allocator.free(h);
        }
        self.entries.deinit(self.allocator);
    }

    pub fn clear(self: *InterfaceManifest) void {
        for (self.entries.items) |entry| {
            self.allocator.free(entry.kind);
            self.allocator.free(entry.label);
            self.allocator.free(entry.action);
            if (entry.href) |h| self.allocator.free(h);
        }
        self.entries.clearRetainingCapacity();
    }

    pub fn append(self: *InterfaceManifest, kind: []const u8, label: []const u8, action: []const u8, href: ?[]const u8, dom_index: ?usize) !void {
        const idx = self.entries.items.len;
        const k = try self.allocator.dupe(u8, kind);
        const l = try self.allocator.dupe(u8, label);
        const a = try self.allocator.dupe(u8, action);
        const h = if (href) |hr| try self.allocator.dupe(u8, hr) else null;
        try self.entries.append(self.allocator, .{
            .index = idx,
            .kind = k,
            .label = l,
            .action = a,
            .href = h,
            .dom_index = dom_index,
        });
    }

    pub fn get(self: *const InterfaceManifest, index: usize) ?ManifestEntry {
        if (index >= self.entries.items.len) return null;
        return self.entries.items[index];
    }

    pub fn toJson(self: InterfaceManifest, allocator: Allocator) ![]const u8 {
        var buf = std.ArrayList(u8).empty;
        errdefer buf.deinit(allocator);
        const w = buf.writer(allocator);

        try w.writeAll("[");
        for (self.entries.items, 0..) |entry, i| {
            if (i > 0) try w.writeByte(',');
            try w.writeAll("{\"index\":");
            try w.print("{d}", .{entry.index});
            try w.writeAll(",\"kind\":\"");
            try writeJsonString(w, entry.kind);
            try w.writeAll("\",\"label\":\"");
            try writeJsonString(w, entry.label);
            try w.writeAll("\",\"action\":\"");
            try writeJsonString(w, entry.action);
            try w.writeAll("\"");
            if (entry.href) |h| {
                try w.writeAll(",\"href\":\"");
                try writeJsonString(w, h);
                try w.writeAll("\"");
            }
            try w.writeAll("}");
        }
        try w.writeAll("]");

        return buf.toOwnedSlice(allocator);
    }

    pub fn fromDomState(
        allocator: Allocator,
        state: *const am.interactive.SessionState,
    ) !InterfaceManifest {
        var manifest = InterfaceManifest.init(allocator);
        errdefer manifest.deinit();

        const MAX_ENTRIES = 80;
        for (state.dom_index.items, 0..) |entry, i| {
            if (manifest.entries.items.len >= MAX_ENTRIES) break;

            const is_interactive = std.mem.eql(u8, entry.kind, "link") or
                std.mem.eql(u8, entry.kind, "button") or
                std.mem.eql(u8, entry.kind, "input") or
                std.mem.eql(u8, entry.kind, "select") or
                std.mem.eql(u8, entry.kind, "textarea") or
                std.mem.eql(u8, entry.kind, "image") or
                std.mem.eql(u8, entry.kind, "video") or
                std.mem.eql(u8, entry.kind, "iframe");
            if (!is_interactive) continue;

            const action = if (std.mem.eql(u8, entry.kind, "link")) "navigate" else if (std.mem.eql(u8, entry.kind, "input")) "input" else if (std.mem.eql(u8, entry.kind, "image")) "display" else if (std.mem.eql(u8, entry.kind, "video")) "display" else "click";

            const resolved_href = if (entry.href) |h| blk: {
                if (std.mem.startsWith(u8, h, "http://") or std.mem.startsWith(u8, h, "https://")) {
                    break :blk h;
                }
                break :blk h;
            } else null;

            try manifest.append(
                entry.kind,
                entry.label,
                action,
                resolved_href,
                i,
            );
        }

        return manifest;
    }

    pub fn fromMemoryAndDom(
        allocator: Allocator,
        memory: *const @import("SessionMemory.zig").SessionMemory,
        state: *const am.interactive.SessionState,
        current_url: []const u8,
    ) !InterfaceManifest {
        var manifest = InterfaceManifest.init(allocator);
        errdefer manifest.deinit();

        for (memory.artifacts.items) |artifact| {
            const action = if (std.mem.eql(u8, artifact.kind, "link")) "navigate" else if (std.mem.eql(u8, artifact.kind, "input")) "input" else "click";
            if (artifact.href == null) continue;
            if (std.mem.eql(u8, artifact.href.?, current_url)) continue;
            try manifest.append(
                artifact.kind,
                artifact.label,
                action,
                artifact.href,
                null,
            );
        }

        const MAX_ENTRIES = 100;
        for (state.dom_index.items, 0..) |entry, i| {
            if (manifest.entries.items.len >= MAX_ENTRIES) break;

            const is_interactive = std.mem.eql(u8, entry.kind, "link") or
                std.mem.eql(u8, entry.kind, "button") or
                std.mem.eql(u8, entry.kind, "input") or
                std.mem.eql(u8, entry.kind, "select") or
                std.mem.eql(u8, entry.kind, "textarea") or
                std.mem.eql(u8, entry.kind, "image") or
                std.mem.eql(u8, entry.kind, "video") or
                std.mem.eql(u8, entry.kind, "iframe");
            if (!is_interactive) continue;

            const is_duplicate = blk: {
                for (manifest.entries.items) |me| {
                    if (std.mem.eql(u8, me.label, entry.label)) {
                        if ((me.href == null and entry.href == null) or
                            (me.href != null and entry.href != null and std.mem.eql(u8, me.href.?, entry.href.?)))
                        {
                            break :blk true;
                        }
                    }
                }
                break :blk false;
            };
            if (is_duplicate) continue;

            const action = if (std.mem.eql(u8, entry.kind, "link")) "navigate" else if (std.mem.eql(u8, entry.kind, "input")) "input" else if (std.mem.eql(u8, entry.kind, "image")) "display" else if (std.mem.eql(u8, entry.kind, "video")) "display" else "click";
            try manifest.append(
                entry.kind,
                entry.label,
                action,
                entry.href,
                i,
            );
        }

        return manifest;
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
