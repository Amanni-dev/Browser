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
const builtin = @import("builtin");
const is_freestanding = builtin.os.tag == .freestanding;
const Io = if (is_freestanding) struct {
    pub const File = void;
} else std.Io;
const SsdFile = if (is_freestanding) void else Io.File;

fn milliTimestamp() i64 {
    if (comptime is_freestanding) {
        return 0;
    } else {
        var ts: std.posix.timespec = undefined;
        _ = std.c.clock_gettime(std.c.CLOCK.REALTIME, &ts);
        return @as(i64, ts.sec) * 1000 + @divTrunc(@as(i64, ts.nsec), 1_000_000);
    }
}
const Allocator = std.mem.Allocator;

fn deleteFileByPath(path: []const u8) void {
    if (comptime is_freestanding) return;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    if (path.len >= buf.len) return;
    @memcpy(buf[0..path.len], path);
    buf[path.len] = 0;
    _ = std.c.unlink(@ptrCast(buf[0..path.len :0]));
}

fn pwriteAll(file: anytype, bytes: []const u8, offset: usize) !void {
    if (comptime is_freestanding) return error.WriteError;
    var written: usize = 0;
    while (written < bytes.len) {
        const result = std.c.pwrite(file.handle, bytes[written..].ptr, bytes[written..].len, @intCast(offset + written));
        const n: isize = @bitCast(result);
        if (n <= 0) return error.WriteError;
        written += @intCast(n);
    }
}

fn preadAll(file: anytype, buf: []u8, offset: usize) !usize {
    if (comptime is_freestanding) return 0;
    var total: usize = 0;
    while (total < buf.len) {
        const result = std.c.pread(file.handle, buf[total..].ptr, buf[total..].len, @intCast(offset + total));
        const n: isize = @bitCast(result);
        if (n <= 0) break;
        total += @intCast(n);
    }
    return total;
}
const manager = @import("manager.zig");
const CacheBlock = manager.CacheBlock;

const vram_eviction_threshold: f32 = 0.90;
const eviction_numer: usize = 9;
const eviction_denom: usize = 10;
const shared_prefix_cost: f32 = 100.0;

pub const BlockTier = enum {
    vram,
    ram,
    ssd,
};

pub const TieredBlock = struct {
    base: CacheBlock,
    tier: BlockTier = .vram,
    access_count: u32 = 0,
    last_access_ms: i64 = 0,

    ssd_offset: ?u64 = null,
};

pub const TieredKvCache = struct {
    blocks: []TieredBlock,
    vram_free_list: std.ArrayList(u32),
    ram_free_list: std.ArrayList(u32),
    ssd_free_list: std.ArrayList(u32),

    vram_block_count: usize,
    ram_block_count: usize,
    ssd_block_count: usize,

    vram_used: std.atomic.Value(usize),
    ram_used: std.atomic.Value(usize),

    block_size: u16,
    kv_dim: usize,
    n_layers: usize,
    allocator: Allocator,

    ssd_file: ?SsdFile = null,
    ssd_path: []const u8,
    block_bytes: usize,

    pub fn init(
        allocator: Allocator,
        n_layers: usize,
        kv_dim: usize,
        vram_blocks: usize,
        ram_blocks: usize,
        ssd_blocks: usize,
        block_size: u16,
        ssd_path: ?[]const u8,
    ) !TieredKvCache {
        const total_blocks = std.math.add(usize, std.math.add(usize, vram_blocks, ram_blocks) catch return error.OutOfMemory, ssd_blocks) catch return error.OutOfMemory;
        const blocks = try allocator.alloc(TieredBlock, total_blocks);
        errdefer allocator.free(blocks);

        var vram_free: std.ArrayList(u32) = .empty;
        errdefer vram_free.deinit(allocator);
        var ram_free: std.ArrayList(u32) = .empty;
        errdefer ram_free.deinit(allocator);
        var ssd_free: std.ArrayList(u32) = .empty;
        errdefer ssd_free.deinit(allocator);

        try vram_free.ensureTotalCapacity(allocator, vram_blocks);
        try ram_free.ensureTotalCapacity(allocator, ram_blocks);
        try ssd_free.ensureTotalCapacity(allocator, ssd_blocks);

        const slot_size = std.math.mul(usize, @as(usize, block_size), kv_dim) catch return error.OutOfMemory;
        const block_bytes = std.math.mul(usize, slot_size, @sizeOf(f32) * 2) catch return error.OutOfMemory;

        var ssd_file: ?SsdFile = null;
        if (ssd_path) |path| {
            if (std.mem.indexOf(u8, path, "..") != null or
                std.mem.indexOfScalar(u8, path, 0) != null or
                (path.len > 0 and (path[0] == '/' or path[0] == '\\')))
                return error.InvalidPath;
            const fd = try std.posix.openat(std.posix.AT.FDCWD, path, .{
                .ACCMODE = .RDWR,
                .CREAT = true,
            }, 0o644);
            ssd_file = .{ .handle = fd, .flags = .{ .nonblocking = false } };
            errdefer {
                _ = std.c.close(ssd_file.?.handle);
                deleteFileByPath(path);
            }

            const total_size = std.math.mul(usize, ssd_blocks, block_bytes) catch return error.OutOfMemory;
            if (total_size > 0) {
                const zero_buf: [1]u8 = .{0};
                _ = std.c.pwrite(ssd_file.?.handle, &zero_buf, 1, @intCast(total_size - 1));
            }

            std.log.debug("Created SSD sparse file: {s} ({d} blocks, {d} bytes)", .{ path, ssd_blocks, total_size });
        }

        var init_count: usize = 0;
        errdefer {
            for (0..init_count) |i| {
                allocator.free(blocks[i].base.keys);
                allocator.free(blocks[i].base.values);
            }
        }

        for (0..vram_blocks) |i| {
            const keys = try allocator.alloc(f32, slot_size);
            errdefer allocator.free(keys);
            const values = try allocator.alloc(f32, slot_size);
            errdefer allocator.free(values);
            blocks[i] = .{
                .base = .{ .keys = keys, .values = values, .ref_count = 0 },
                .tier = .vram,
            };
            vram_free.appendAssumeCapacity(@intCast(i));
            init_count = i + 1;
        }

        for (vram_blocks..(vram_blocks + ram_blocks)) |i| {
            const keys = try allocator.alloc(f32, slot_size);
            errdefer allocator.free(keys);
            const values = try allocator.alloc(f32, slot_size);
            errdefer allocator.free(values);
            blocks[i] = .{
                .base = .{ .keys = keys, .values = values, .ref_count = 0 },
                .tier = .ram,
            };
            ram_free.appendAssumeCapacity(@intCast(i));
            init_count = i + 1;
        }

        for ((vram_blocks + ram_blocks)..total_blocks) |i| {
            blocks[i] = .{
                .base = .{
                    .keys = &[_]f32{},
                    .values = &[_]f32{},
                    .ref_count = 0,
                },
                .tier = .ssd,
                .ssd_offset = null,
            };
            ssd_free.appendAssumeCapacity(@intCast(i));
            init_count = i + 1;
        }

        return .{
            .blocks = blocks,
            .vram_free_list = vram_free,
            .ram_free_list = ram_free,
            .ssd_free_list = ssd_free,
            .vram_used = std.atomic.Value(usize).init(0),
            .ram_used = std.atomic.Value(usize).init(0),
            .vram_block_count = vram_blocks,
            .ram_block_count = ram_blocks,
            .ssd_block_count = ssd_blocks,
            .block_size = block_size,
            .kv_dim = kv_dim,
            .n_layers = n_layers,
            .allocator = allocator,
            .ssd_file = ssd_file,
            .ssd_path = ssd_path orelse "",
            .block_bytes = block_bytes,
        };
    }

    pub fn deinit(self: *TieredKvCache) void {
        if (self.ssd_file) |f| {
            _ = std.c.close(f.handle);
        }

        for (self.blocks) |*blk| {
            if (blk.base.keys.len > 0) self.allocator.free(blk.base.keys);
            if (blk.base.values.len > 0) self.allocator.free(blk.base.values);
        }
        self.allocator.free(self.blocks);
        self.vram_free_list.deinit(self.allocator);
        self.ram_free_list.deinit(self.allocator);
        self.ssd_free_list.deinit(self.allocator);
    }

    pub fn allocBlock(self: *TieredKvCache) !u32 {
        var demotions: usize = 0;
        const max_demotions: usize = 16;
        while (demotions < max_demotions) : (demotions += 1) {
            if (self.vram_free_list.items.len > 0) {
                const block_id = self.vram_free_list.pop().?;
                self.blocks[block_id].tier = .vram;
                self.blocks[block_id].base.ref_count = 1;
                self.blocks[block_id].base.used = 0;
                _ = self.vram_used.fetchAdd(1, .monotonic);
                return block_id;
            }

            const vram_used = self.vram_used.load(.monotonic);
            const vram_total = self.vram_block_count;

            if (vram_used * eviction_denom > vram_total * eviction_numer) {
                const evicted = try self.demoteToRam();
                std.log.debug("Demoted block {d} from VRAM to RAM (usage: {d:.1}%)", .{
                    evicted,
                    @as(f32, @floatFromInt(vram_used)) / @as(f32, @floatFromInt(vram_total)) * 100.0,
                });
                continue;
            }
            break;
        }

        if (self.ram_free_list.items.len > 0) {
            const block_id = self.ram_free_list.pop().?;
            self.blocks[block_id].tier = .ram;
            self.blocks[block_id].base.ref_count = 1;
            self.blocks[block_id].base.used = 0;
            _ = self.ram_used.fetchAdd(1, .monotonic);
            return block_id;
        }

        if (self.ssd_free_list.items.len > 0) {
            const block_id = self.ssd_free_list.pop().?;
            try self.promoteFromSsd(block_id);
            self.blocks[block_id].base.ref_count = 1;
            self.blocks[block_id].base.used = 0;
            return block_id;
        }

        return error.OutOfKvMemory;
    }

    fn demoteToRam(self: *TieredKvCache) !u32 {
        const ram_used = self.ram_used.load(.monotonic);
        if (ram_used >= self.ram_block_count and self.ssd_block_count > 0) {
            const ram_victim = try self.selectColdestRamBlock();
            try self.demoteToSsd(ram_victim);
            std.log.debug("RAM full — demoted block {d} to SSD before VRAM→RAM demotion", .{ram_victim});
        }

        var min_score: f32 = std.math.floatMax(f32);
        var victim_id: u32 = 0;
        var found = false;

        for (self.blocks[0..self.vram_block_count], 0..) |*blk, id| {
            if (blk.tier != .vram) continue;
            if (blk.base.ref_count == 0) continue;

            const cost: f32 = if (blk.base.ref_count > 1) shared_prefix_cost else 1.0;
            const score = @as(f32, @floatFromInt(blk.access_count)) * cost;

            if (score < min_score) {
                min_score = score;
                victim_id = @intCast(id);
                found = true;
            }
        }

        if (!found) return error.NoVramBlocksToDemote;

        self.blocks[victim_id].tier = .ram;
        _ = self.vram_used.fetchSub(1, .monotonic);
        _ = self.ram_used.fetchAdd(1, .monotonic);

        return victim_id;
    }

    fn selectColdestRamBlock(self: *const TieredKvCache) !u32 {
        var min_score: f32 = std.math.floatMax(f32);
        var victim_id: u32 = 0;
        var found = false;

        const ram_start = self.vram_block_count;
        const ram_end = ram_start + self.ram_block_count;

        for (self.blocks[ram_start..ram_end], ram_start..) |*blk, id| {
            if (blk.tier != .ram) continue;
            if (blk.base.ref_count == 0) continue;

            const cost: f32 = if (blk.base.ref_count > 1) shared_prefix_cost else 1.0;
            const score = @as(f32, @floatFromInt(blk.access_count)) * cost;

            if (score < min_score) {
                min_score = score;
                victim_id = @intCast(id);
                found = true;
            }
        }

        if (!found) return error.NoRamBlocksToEvict;
        return victim_id;
    }

    fn demoteToSsd(self: *TieredKvCache, block_id: u32) !void {
        var blk = &self.blocks[block_id];
        std.debug.assert(blk.tier == .ram);

        const ssd = self.ssd_file orelse return error.SsdNotConfigured;

        const offset = std.math.mul(u64, @as(u64, block_id), @as(u64, self.block_bytes)) catch return error.Overflow;

        const keys_bytes = std.mem.sliceAsBytes(blk.base.keys);
        const values_bytes = std.mem.sliceAsBytes(blk.base.values);
        try pwriteAll(ssd, keys_bytes, @intCast(offset));
        try pwriteAll(ssd, values_bytes, @intCast(offset + keys_bytes.len));

        self.allocator.free(blk.base.keys);
        self.allocator.free(blk.base.values);
        blk.base.keys = &[_]f32{};
        blk.base.values = &[_]f32{};

        blk.tier = .ssd;
        blk.ssd_offset = offset;
        _ = self.ram_used.fetchSub(1, .monotonic);

        std.log.debug("Demoted block {d} from RAM to SSD (offset: {d})", .{ block_id, offset });
    }

    pub fn promoteFromSsd(self: *TieredKvCache, block_id: u32) !void {
        var blk = &self.blocks[block_id];
        std.debug.assert(blk.tier == .ssd);

        const ssd = self.ssd_file orelse return error.SsdNotConfigured;

        const slot_size = std.math.mul(usize, @as(usize, self.block_size), self.kv_dim) catch return error.OutOfMemory;

        blk.base.keys = try self.allocator.alloc(f32, slot_size);
        errdefer self.allocator.free(blk.base.keys);
        blk.base.values = try self.allocator.alloc(f32, slot_size);
        errdefer self.allocator.free(blk.base.values);

        const offset = blk.ssd_offset orelse return error.SsdBlockNotSpilled;
        const keys_bytes = std.mem.sliceAsBytes(blk.base.keys);
        const values_bytes = std.mem.sliceAsBytes(blk.base.values);
        _ = try preadAll(ssd, keys_bytes, @intCast(offset));
        _ = try preadAll(ssd, values_bytes, @intCast(offset + keys_bytes.len));

        blk.tier = .ram;
        blk.last_access_ms = milliTimestamp();
        _ = self.ram_used.fetchAdd(1, .monotonic);

        std.log.debug("Promoted block {d} from SSD to RAM", .{block_id});
    }

    pub fn freeBlock(self: *TieredKvCache, block_id: u32) void {
        std.debug.assert(block_id < self.blocks.len);
        var blk = &self.blocks[block_id];
        blk.base.ref_count = 0;
        blk.base.used = 0;
        blk.access_count = 0;

        switch (blk.tier) {
            .vram => {
                _ = self.vram_used.fetchSub(1, .monotonic);
                self.vram_free_list.appendAssumeCapacity(block_id);
            },
            .ram => {
                _ = self.ram_used.fetchSub(1, .monotonic);
                self.ram_free_list.appendAssumeCapacity(block_id);
            },
            .ssd => self.ssd_free_list.appendAssumeCapacity(block_id),
        }
    }

    pub fn promoteToVram(self: *TieredKvCache, block_id: u32) !void {
        var blk = &self.blocks[block_id];

        if (blk.tier == .vram) return;

        if (blk.tier == .ssd) {
            try self.promoteFromSsd(block_id);
        }

        if (self.vram_free_list.items.len == 0) {
            const evicted = try self.demoteToRam();
            std.log.debug("Evicted block {d} to make room for promotion of {d}", .{ evicted, block_id });
        }

        std.debug.assert(blk.tier == .ram);
        blk.tier = .vram;
        blk.last_access_ms = milliTimestamp();
        blk.access_count +|= 1;
        _ = self.ram_used.fetchSub(1, .monotonic);
        _ = self.vram_used.fetchAdd(1, .monotonic);

        std.log.debug("Promoted block {d} to VRAM", .{block_id});
    }

    pub fn needsPromotion(self: *const TieredKvCache, block_id: u32) bool {
        const blk = &self.blocks[block_id];
        return blk.base.ref_count > 0 and blk.tier != .vram;
    }
};

test "TieredKvCache init and deinit" {
    const allocator = std.testing.allocator;
    var cache = try TieredKvCache.init(allocator, 2, 4, 4, 2, 0, 16, null);
    defer cache.deinit();
    try std.testing.expectEqual(@as(usize, 4), cache.vram_block_count);
    try std.testing.expectEqual(@as(usize, 2), cache.ram_block_count);
    try std.testing.expectEqual(@as(usize, 0), cache.ssd_block_count);
    try std.testing.expectEqual(@as(usize, 0), cache.vram_used.load(.monotonic));
}

test "TieredKvCache allocBlock returns VRAM first" {
    const allocator = std.testing.allocator;
    var cache = try TieredKvCache.init(allocator, 1, 2, 2, 2, 0, 16, null);
    defer cache.deinit();

    const b0 = try cache.allocBlock();
    try std.testing.expectEqual(BlockTier.vram, cache.blocks[b0].tier);
    try std.testing.expectEqual(@as(usize, 1), cache.vram_used.load(.monotonic));

    const b1 = try cache.allocBlock();
    try std.testing.expectEqual(BlockTier.vram, cache.blocks[b1].tier);
    try std.testing.expectEqual(@as(usize, 2), cache.vram_used.load(.monotonic));

    cache.freeBlock(b0);
    cache.freeBlock(b1);
    try std.testing.expectEqual(@as(usize, 0), cache.vram_used.load(.monotonic));
}

test "TieredKvCache allocBlock falls back to RAM when VRAM full" {
    const allocator = std.testing.allocator;
    var cache = try TieredKvCache.init(allocator, 1, 2, 1, 1, 0, 16, null);
    defer cache.deinit();

    const b0 = try cache.allocBlock();
    try std.testing.expectEqual(BlockTier.vram, cache.blocks[b0].tier);

    const b1 = try cache.allocBlock();
    try std.testing.expectEqual(BlockTier.ram, cache.blocks[b1].tier);

    cache.freeBlock(b0);
    cache.freeBlock(b1);
}

test "TieredKvCache needsPromotion" {
    const allocator = std.testing.allocator;
    var cache = try TieredKvCache.init(allocator, 1, 2, 2, 3, 0, 16, null);
    defer cache.deinit();

    const b0 = try cache.allocBlock();
    try std.testing.expect(!cache.needsPromotion(b0));

    const b1 = try cache.allocBlock();
    try std.testing.expect(!cache.needsPromotion(b1));

    const b2 = try cache.allocBlock();
    try std.testing.expectEqual(BlockTier.ram, cache.blocks[b2].tier);
    try std.testing.expect(cache.needsPromotion(b2));

    try std.testing.expect(!cache.needsPromotion(2));

    cache.freeBlock(b0);
    cache.freeBlock(b1);
    cache.freeBlock(b2);
}

test "TieredKvCache freeBlock returns to correct tier" {
    const allocator = std.testing.allocator;
    var cache = try TieredKvCache.init(allocator, 1, 2, 2, 1, 0, 16, null);
    defer cache.deinit();

    const initial_vram_free = cache.vram_free_list.items.len;
    const b0 = try cache.allocBlock();
    try std.testing.expectEqual(initial_vram_free - 1, cache.vram_free_list.items.len);

    cache.freeBlock(b0);
    try std.testing.expectEqual(initial_vram_free, cache.vram_free_list.items.len);
    try std.testing.expectEqual(@as(u32, 0), cache.blocks[b0].base.ref_count);
}

test "TieredKvCache SSD round-trip preserves data" {
    const allocator = std.testing.allocator;
    const ts: u64 = @intCast(milliTimestamp());
    var path_buf: [128]u8 = undefined;
    const ssd_path = std.fmt.bufPrint(&path_buf, "test_ssd_{d}.tmp", .{ts}) catch unreachable;

    var cache = try TieredKvCache.init(allocator, 1, 4, 0, 1, 1, 16, ssd_path);
    defer {
        cache.deinit();
        deleteFileByPath(ssd_path);
    }

    const b0 = try cache.allocBlock();
    try std.testing.expectEqual(BlockTier.ram, cache.blocks[b0].tier);
    try std.testing.expectEqual(@as(usize, 1), cache.ram_used.load(.monotonic));

    const slot_size = @as(usize, cache.block_size) * cache.kv_dim;
    for (0..slot_size) |i| {
        cache.blocks[b0].base.keys[i] = @floatFromInt(i + 1);
        cache.blocks[b0].base.values[i] = @floatFromInt(i + 100);
    }

    try cache.demoteToSsd(b0);
    try std.testing.expectEqual(BlockTier.ssd, cache.blocks[b0].tier);
    try std.testing.expectEqual(@as(usize, 0), cache.ram_used.load(.monotonic));
    try std.testing.expectEqual(@as(usize, 0), cache.blocks[b0].base.keys.len);

    try cache.promoteFromSsd(b0);
    try std.testing.expectEqual(BlockTier.ram, cache.blocks[b0].tier);
    try std.testing.expectEqual(@as(usize, 1), cache.ram_used.load(.monotonic));

    for (0..slot_size) |i| {
        try std.testing.expectEqual(@as(f32, @floatFromInt(i + 1)), cache.blocks[b0].base.keys[i]);
        try std.testing.expectEqual(@as(f32, @floatFromInt(i + 100)), cache.blocks[b0].base.values[i]);
    }

    cache.freeBlock(b0);
}
