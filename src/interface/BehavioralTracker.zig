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

const Allocator = std.mem.Allocator;

pub const BehavioralTracker = struct {
    allocator: Allocator,

    last_scroll_y: f32,
    last_scroll_time_ms: i64,
    scroll_velocity: f32,

    current_hover_idx: ?usize,
    hover_enter_time_ms: i64,

    dwell_map: std.AutoHashMap(usize, u64),

    last_focus_idx: ?usize,

    viewport_w: u32,
    viewport_h: u32,

    total_clicks: u32,
    total_inputs: u32,
    total_scrolls: u32,

    last_interaction_ms: i64,

    pub fn init(allocator: Allocator) BehavioralTracker {
        return .{
            .allocator = allocator,
            .last_scroll_y = 0,
            .last_scroll_time_ms = 0,
            .scroll_velocity = 0,
            .current_hover_idx = null,
            .hover_enter_time_ms = 0,
            .dwell_map = std.AutoHashMap(usize, u64).init(allocator),
            .last_focus_idx = null,
            .viewport_w = 1024,
            .viewport_h = 768,
            .total_clicks = 0,
            .total_inputs = 0,
            .total_scrolls = 0,
            .last_interaction_ms = 0,
        };
    }

    pub fn deinit(self: *BehavioralTracker) void {
        self.dwell_map.deinit();
    }

    pub fn reset(self: *BehavioralTracker) void {
        self.last_scroll_y = 0;
        self.last_scroll_time_ms = 0;
        self.scroll_velocity = 0;
        self.current_hover_idx = null;
        self.hover_enter_time_ms = 0;
        self.dwell_map.clearRetainingCapacity();
        self.last_focus_idx = null;
        self.total_clicks = 0;
        self.total_inputs = 0;
        self.total_scrolls = 0;
        self.last_interaction_ms = 0;
    }

    pub fn resetSurfaceMetrics(self: *BehavioralTracker) void {
        self.current_hover_idx = null;
        self.hover_enter_time_ms = 0;
        self.dwell_map.clearRetainingCapacity();
        self.last_focus_idx = null;
    }

    pub fn recordScroll(self: *BehavioralTracker, y: f32, now_ms: i64) void {
        self.total_scrolls += 1;
        self.last_interaction_ms = now_ms;

        if (self.last_scroll_time_ms > 0) {
            const dt_ms: f32 = @floatFromInt(now_ms - self.last_scroll_time_ms);
            if (dt_ms > 0) {
                const dy = y - self.last_scroll_y;
                const raw_v = (dy / dt_ms) * 1000.0;
                const alpha: f32 = 0.3;
                self.scroll_velocity = (alpha * raw_v) + ((1.0 - alpha) * self.scroll_velocity);
            }
        }
        self.last_scroll_y = y;
        self.last_scroll_time_ms = now_ms;
    }

    pub fn getScrollVelocity(self: *const BehavioralTracker) f32 {
        const now = std.time.milliTimestamp();
        if (now - self.last_scroll_time_ms > 2000) return 0;
        return self.scroll_velocity;
    }

    pub fn getReadingPattern(self: *const BehavioralTracker) []const u8 {
        const v = @abs(self.scroll_velocity);
        if (v > 1200.0) return "scan";
        if (v > 400.0) return "browse";
        if (v > 50.0) return "read";
        return "idle";
    }

    pub fn recordHoverEnter(self: *BehavioralTracker, idx: usize, now_ms: i64) void {
        self.current_hover_idx = idx;
        self.hover_enter_time_ms = now_ms;
        self.last_interaction_ms = now_ms;
    }

    pub fn recordHoverExit(self: *BehavioralTracker, idx: usize, now_ms: i64) void {
        if (self.current_hover_idx) |current| {
            if (current == idx) {
                const dwell = @as(u64, @intCast(now_ms - self.hover_enter_time_ms));
                const prev = self.dwell_map.get(idx) orelse 0;
                self.dwell_map.put(idx, prev + dwell) catch {};
                self.current_hover_idx = null;
            }
        }
    }

    pub fn getDwellMs(self: *const BehavioralTracker, idx: usize) u64 {
        var total = self.dwell_map.get(idx) orelse 0;
        if (self.current_hover_idx) |current| {
            if (current == idx) {
                const now = std.time.milliTimestamp();
                total += @as(u64, @intCast(now - self.hover_enter_time_ms));
            }
        }
        return total;
    }

    pub fn topDwellIndices(self: *BehavioralTracker, allocator: Allocator, n: usize) ![]usize {
        const Item = struct { idx: usize, ms: u64 };
        var list = std.ArrayList(Item).empty;

        var it = self.dwell_map.iterator();
        while (it.next()) |entry| {
            try list.append(self.allocator, .{ .idx = entry.key_ptr.*, .ms = entry.value_ptr.* });
        }

        if (self.current_hover_idx) |current| {
            const now = std.time.milliTimestamp();
            const ongoing = @as(u64, @intCast(now - self.hover_enter_time_ms));
            var found = false;
            for (list.items) |*item| {
                if (item.idx == current) {
                    item.ms += ongoing;
                    found = true;
                    break;
                }
            }
            if (!found) {
                try list.append(self.allocator, .{ .idx = current, .ms = ongoing });
            }
        }

        std.mem.sort(Item, list.items, {}, struct {
            pub fn lessThan(_: void, a: Item, b: Item) bool {
                return a.ms > b.ms;
            }
        }.lessThan);

        const limit = @min(n, list.items.len);
        const result = try allocator.alloc(usize, limit);
        for (list.items[0..limit], 0..) |item, i| {
            result[i] = item.idx;
        }
        list.deinit(self.allocator);
        return result;
    }

    pub fn recordFocus(self: *BehavioralTracker, idx: usize, now_ms: i64) void {
        self.last_focus_idx = idx;
        self.last_interaction_ms = now_ms;
    }

    pub fn recordResize(self: *BehavioralTracker, w: u32, h: u32, now_ms: i64) void {
        self.viewport_w = w;
        self.viewport_h = h;
        self.last_interaction_ms = now_ms;
    }

    pub fn recordClick(self: *BehavioralTracker, idx: usize, now_ms: i64) void {
        self.total_clicks += 1;
        self.last_interaction_ms = now_ms;
        _ = idx;
    }

    pub fn recordInput(self: *BehavioralTracker, idx: usize, now_ms: i64) void {
        self.total_inputs += 1;
        self.last_interaction_ms = now_ms;
        _ = idx;
    }

    pub fn isIdle(self: *const BehavioralTracker, now_ms: i64) bool {
        return (now_ms - self.last_interaction_ms) > 5000;
    }

    pub fn toJson(self: *const BehavioralTracker, allocator: Allocator) ![]const u8 {
        var buf = std.ArrayList(u8).empty;
        const w = buf.writer(allocator);

        try w.print(
            "{{\"scroll_velocity\":{d:.0},\"reading_pattern\":\"{s}\",\"total_clicks\":{d},\"total_inputs\":{d},\"total_scrolls\":{d},\"idle\":{s},\"dwell_map\":{{",
            .{
                self.getScrollVelocity(),
                self.getReadingPattern(),
                self.total_clicks,
                self.total_inputs,
                self.total_scrolls,
                if (self.isIdle(std.time.milliTimestamp())) "true" else "false",
            },
        );

        var it = self.dwell_map.iterator();
        var first = true;
        while (it.next()) |entry| {
            if (!first) try w.writeByte(',');
            first = false;
            try w.print("\"{d}\":{d}", .{ entry.key_ptr.*, entry.value_ptr.* });
        }

        try w.writeAll("}}");
        try w.writeByte('}');

        return try buf.toOwnedSlice(allocator);
    }
};
