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
const BehavioralTracker = @import("BehavioralTracker.zig").BehavioralTracker;
const Window = @import("Window.zig").Window;

const Allocator = std.mem.Allocator;

const Mode = enum { normal, condensed, expanded, focused };

pub const LiquidLayout = struct {
    allocator: Allocator,
    window: Window,
    last_tick_ms: i64,
    current_mode: Mode,
    last_promoted_idx: ?usize,

    pub fn init(allocator: Allocator, window: Window) LiquidLayout {
        return .{
            .allocator = allocator,
            .window = window,
            .last_tick_ms = 0,
            .current_mode = .normal,
            .last_promoted_idx = null,
        };
    }

    pub fn deinit(self: *LiquidLayout) void {
        _ = self;
    }

    pub fn tick(self: *LiquidLayout, tracker: *BehavioralTracker) void {
        const now = std.time.milliTimestamp();
        if (now - self.last_tick_ms < 10_000) return;
        self.last_tick_ms = now;

        const v = tracker.getScrollVelocity();
        const pattern = tracker.getReadingPattern();
        const idle = tracker.isIdle(now);

        std.log.info("[LIQUID] tick v={d:.0} pattern={s} idle={s} mode={s}\n", .{
            v, pattern, if (idle) "yes" else "no", @tagName(self.current_mode),
        });

        const target_mode: Mode = blk: {
            if (v > 1200.0) break :blk .condensed;
            if (v < 100.0 and tracker.total_scrolls > 5) break :blk .expanded;
            break :blk .normal;
        };

        if (target_mode != self.current_mode) {
            self.applyMode(target_mode);
            self.current_mode = target_mode;
        }

        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const top = tracker.topDwellIndices(arena.allocator(), 1) catch return;
        defer arena.allocator().free(top);
        if (top.len > 0) {
            const dwell = tracker.getDwellMs(top[0]);
            if (dwell > 5000 and (self.last_promoted_idx == null or self.last_promoted_idx.? != top[0])) {
                const js = std.fmt.allocPrint(self.allocator, "window.liquid.promoteSection({d})", .{top[0]}) catch return;
                defer self.allocator.free(js);
                self.window.evalJs(js);
                self.last_promoted_idx = top[0];
                std.log.info("[LIQUID] promote idx={d} dwell={d}ms\n", .{ top[0], dwell });
            }
        }

        if (idle) {
            if (top.len > 0) {
                const js = std.fmt.allocPrint(self.allocator, "window.liquid.fadeOthers({d})", .{top[0]}) catch return;
                defer self.allocator.free(js);
                self.window.evalJs(js);
                std.log.info("[LIQUID] fade others, focus on idx={d}\n", .{top[0]});
            }
        } else {
            self.window.evalJs("window.liquid.restoreOpacity()");
        }

        const badge_js = std.fmt.allocPrint(self.allocator, "window.liquid.setBadge('{s}','{s}')", .{
            @tagName(self.current_mode), pattern,
        }) catch return;
        defer self.allocator.free(badge_js);
        self.window.evalJs(badge_js);

        self.window.evalJs("window.liquid.clearHighlight()");
    }

    fn applyMode(self: *LiquidLayout, mode: Mode) void {
        const js = switch (mode) {
            .condensed => "window.liquid.condense()",
            .expanded => "window.liquid.expand()",
            .normal => "window.liquid.restore()",
            .focused => "window.liquid.focus()",
        };
        self.window.evalJs(js);
        std.log.info("[LIQUID] mode → {s}\n", .{@tagName(mode)});
    }
};
