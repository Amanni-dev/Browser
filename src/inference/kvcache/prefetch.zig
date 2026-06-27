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
const Io = std.Io;
const TieredKvCache = @import("tiered.zig").TieredKvCache;

const PrefetchJob = struct {
    block_id: u32,
};

pub const Prefetcher = struct {
    cache: *TieredKvCache,
    io: Io = undefined,
    ring: [max_queue_size]PrefetchJob = undefined,
    ring_head: usize = 0,
    ring_len: usize = 0,
    mutex: Io.Mutex = Io.Mutex.init,
    generation: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    shutdown: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    thread: ?std.Thread = null,

    const prefetch_count: usize = 2;
    const max_queue_size: usize = 32;

    pub fn init(cache: *TieredKvCache) Prefetcher {
        return .{ .cache = cache };
    }

    pub fn start(self: *Prefetcher, io: Io) !void {
        self.io = io;
        self.thread = try std.Thread.spawn(.{}, workerLoop, .{self});
    }

    pub fn deinit(self: *Prefetcher) void {
        self.shutdown.store(true, .release);
        _ = self.generation.fetchAdd(1, .release);
        self.io.futexWake(u32, &self.generation.raw, 1);
        if (self.thread) |t| t.join();
    }

    pub fn prefetchNext(self: *Prefetcher, block_ids: []const u32, current_idx: usize) void {
        const start_idx = current_idx + 1;
        const end = @min(start_idx + prefetch_count, block_ids.len);
        if (start_idx >= block_ids.len) return;

        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        var queued: usize = 0;
        for (block_ids[start_idx..end]) |block_id| {
            if (self.cache.needsPromotion(block_id)) {
                if (self.ring_len >= max_queue_size) {
                    std.log.warn("Prefetch queue full — dropping oldest job (block {d})", .{self.ring[self.ring_head].block_id});
                    self.ring_head = (self.ring_head + 1) % max_queue_size;
                    self.ring_len -= 1;
                }
                const tail = (self.ring_head + self.ring_len) % max_queue_size;
                self.ring[tail] = .{ .block_id = block_id };
                self.ring_len += 1;
                queued += 1;
            }
        }

        if (queued > 0) {
            _ = self.generation.fetchAdd(1, .release);
            self.io.futexWake(u32, &self.generation.raw, 1);
        }
    }

    fn workerLoop(self: *Prefetcher) void {
        var local_gen: u32 = 0;

        while (!self.shutdown.load(.acquire)) {
            self.mutex.lockUncancelable(self.io);
            const job = if (self.ring_len > 0) blk: {
                const j = self.ring[self.ring_head];
                self.ring_head = (self.ring_head + 1) % max_queue_size;
                self.ring_len -= 1;
                break :blk j;
            } else null;
            self.mutex.unlock(self.io);

            if (job) |j| {
                self.cache.promoteFromSsd(j.block_id) catch |err| {
                    std.log.warn("Prefetch failed for block {d}: {}", .{ j.block_id, err });
                };
            } else {
                const current_gen = self.generation.load(.acquire);
                if (current_gen == local_gen) {
                    self.io.futexWaitUncancelable(u32, &self.generation.raw, current_gen);
                }
                local_gen = self.generation.load(.acquire);
            }
        }

        std.log.debug("Prefetch worker exiting", .{});
    }
};
