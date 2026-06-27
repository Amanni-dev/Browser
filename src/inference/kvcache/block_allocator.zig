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
const kvcache = @import("manager.zig");
const PagedKvCache = kvcache.PagedKvCache;
const SeqBlockTable = kvcache.SeqBlockTable;
const TieredKvCache = @import("tiered.zig").TieredKvCache;

fn allocateSeqTableImpl(allocator: Allocator, n_layers: usize) !SeqBlockTable {
    const block_table = try allocator.alloc([]u32, n_layers);
    errdefer allocator.free(block_table);

    var init_count: usize = 0;
    errdefer for (0..init_count) |i| allocator.free(block_table[i]);

    for (0..n_layers) |i| {
        block_table[i] = &[_]u32{};
        init_count = i + 1;
    }

    return .{ .block_table = block_table, .seq_len = 0 };
}

pub const BlockAllocator = struct {
    cache: *PagedKvCache,
    allocator: Allocator,

    pub fn init(cache: *PagedKvCache, allocator: Allocator) BlockAllocator {
        return .{ .cache = cache, .allocator = allocator };
    }

    pub fn setCachePtr(self: *BlockAllocator, cache: *PagedKvCache) void {
        self.cache = cache;
    }

    pub fn allocateSeqTable(self: *BlockAllocator, n_layers: usize) !SeqBlockTable {
        return allocateSeqTableImpl(self.allocator, n_layers);
    }

    pub fn appendBlock(self: *BlockAllocator, seq_table: *SeqBlockTable) !void {
        var allocated: usize = 0;
        errdefer {
            for (seq_table.block_table[0..allocated]) |*layer_table| {
                const bid = layer_table.*[layer_table.len - 1];
                self.cache.freeBlock(bid);
                if (layer_table.len > 1) {
                    layer_table.* = self.allocator.realloc(layer_table.*, layer_table.len - 1) catch layer_table.*;
                }
            }
        }

        for (seq_table.block_table) |*layer_table| {
            const block_id = self.cache.allocBlock() orelse return error.OutOfBlocks;
            const new_table = try self.allocator.realloc(layer_table.*, layer_table.len + 1);
            new_table[new_table.len - 1] = block_id;
            layer_table.* = new_table;
            allocated += 1;
        }

        seq_table.seq_len += self.cache.block_size;
    }

    pub fn freeSeqTable(self: *BlockAllocator, seq_table: *SeqBlockTable) void {
        if (seq_table.block_table.len == 0) return;

        for (seq_table.block_table) |layer_table| {
            for (layer_table) |block_id| {
                self.cache.freeBlock(block_id);
            }
        }

        for (seq_table.block_table) |layer_table| {
            if (layer_table.len > 0) self.allocator.free(layer_table);
        }
        self.allocator.free(seq_table.block_table);
    }

    pub fn getPhysicalBlock(seq_table: *const SeqBlockTable, layer: usize, logical_idx: usize) u32 {
        std.debug.assert(logical_idx < seq_table.block_table[layer].len);
        return seq_table.block_table[layer][logical_idx];
    }
};

pub const TieredBlockAllocator = struct {
    cache: *TieredKvCache,
    allocator: Allocator,

    pub fn init(cache: *TieredKvCache, allocator: Allocator) TieredBlockAllocator {
        return .{ .cache = cache, .allocator = allocator };
    }

    pub fn allocateSeqTable(self: *TieredBlockAllocator, n_layers: usize) !SeqBlockTable {
        return allocateSeqTableImpl(self.allocator, n_layers);
    }

    pub fn appendBlock(self: *TieredBlockAllocator, seq_table: *SeqBlockTable) !void {
        var allocated: usize = 0;
        errdefer {
            for (seq_table.block_table[0..allocated]) |*layer_table| {
                const bid = layer_table.*[layer_table.len - 1];
                self.cache.freeBlock(bid);
                if (layer_table.len > 1) {
                    layer_table.* = self.allocator.realloc(layer_table.*, layer_table.len - 1) catch layer_table.*;
                }
            }
        }

        for (seq_table.block_table) |*layer_table| {
            const block_id = self.cache.allocBlock() catch return error.OutOfBlocks;
            const new_table = try self.allocator.realloc(layer_table.*, layer_table.len + 1);
            new_table[new_table.len - 1] = block_id;
            layer_table.* = new_table;
            allocated += 1;
        }

        seq_table.seq_len += self.cache.block_size;
    }

    pub fn freeSeqTable(self: *TieredBlockAllocator, seq_table: *SeqBlockTable) void {
        if (seq_table.block_table.len == 0) return;

        for (seq_table.block_table) |layer_table| {
            for (layer_table) |block_id| {
                self.cache.freeBlock(block_id);
            }
        }

        for (seq_table.block_table) |layer_table| {
            if (layer_table.len > 0) self.allocator.free(layer_table);
        }
        self.allocator.free(seq_table.block_table);
    }
};

test "allocateSeqTable creates empty block tables" {
    const allocator = std.testing.allocator;
    var paged = try PagedKvCache.init(allocator, 3, 64, 16, 16);
    defer paged.deinit();

    var block_alloc = BlockAllocator.init(&paged, allocator);
    var seq_table = try block_alloc.allocateSeqTable(3);
    defer block_alloc.freeSeqTable(&seq_table);

    try std.testing.expectEqual(@as(usize, 3), seq_table.block_table.len);
    try std.testing.expectEqual(@as(usize, 0), seq_table.block_table[0].len);
    try std.testing.expectEqual(@as(usize, 0), seq_table.block_table[1].len);
    try std.testing.expectEqual(@as(usize, 0), seq_table.block_table[2].len);
    try std.testing.expectEqual(@as(usize, 0), seq_table.seq_len);
}

test "appendBlock allocates and appends to all layers" {
    const allocator = std.testing.allocator;
    var paged = try PagedKvCache.init(allocator, 2, 64, 16, 16);
    defer paged.deinit();

    var block_alloc = BlockAllocator.init(&paged, allocator);
    var seq_table = try block_alloc.allocateSeqTable(2);
    defer block_alloc.freeSeqTable(&seq_table);

    const initial_free = paged.freeCount();

    try block_alloc.appendBlock(&seq_table);

    try std.testing.expectEqual(initial_free - 2, paged.freeCount());

    try std.testing.expectEqual(@as(usize, 1), seq_table.block_table[0].len);
    try std.testing.expectEqual(@as(usize, 1), seq_table.block_table[1].len);
    try std.testing.expect(seq_table.block_table[0][0] != seq_table.block_table[1][0]);

    try std.testing.expectEqual(@as(usize, 16), seq_table.seq_len);

    try block_alloc.appendBlock(&seq_table);
    try std.testing.expectEqual(@as(usize, 2), seq_table.block_table[0].len);
    try std.testing.expectEqual(@as(usize, 32), seq_table.seq_len);
}

test "freeSeqTable returns blocks to free list" {
    const allocator = std.testing.allocator;
    var paged = try PagedKvCache.init(allocator, 2, 64, 16, 16);
    defer paged.deinit();

    var block_alloc = BlockAllocator.init(&paged, allocator);
    var seq_table = try block_alloc.allocateSeqTable(2);

    try block_alloc.appendBlock(&seq_table);
    try block_alloc.appendBlock(&seq_table);

    const free_before = paged.freeCount();
    block_alloc.freeSeqTable(&seq_table);
    const free_after = paged.freeCount();

    try std.testing.expectEqual(free_before + 4, free_after);
}

test "getPhysicalBlock returns correct block ID" {
    const allocator = std.testing.allocator;
    var paged = try PagedKvCache.init(allocator, 2, 64, 16, 16);
    defer paged.deinit();

    var block_alloc = BlockAllocator.init(&paged, allocator);
    var seq_table = try block_alloc.allocateSeqTable(2);
    defer block_alloc.freeSeqTable(&seq_table);

    try block_alloc.appendBlock(&seq_table);
    try block_alloc.appendBlock(&seq_table);

    const block0 = BlockAllocator.getPhysicalBlock(&seq_table, 0, 0);
    const block1 = BlockAllocator.getPhysicalBlock(&seq_table, 0, 1);

    try std.testing.expect(block0 != BlockAllocator.getPhysicalBlock(&seq_table, 1, 0));
    try std.testing.expect(block1 != BlockAllocator.getPhysicalBlock(&seq_table, 1, 1));
}
