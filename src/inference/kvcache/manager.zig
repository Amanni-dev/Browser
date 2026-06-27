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

pub const BlockTier = @import("tiered.zig").BlockTier;

pub const default_block_size: u16 = 16;

pub const KvCache = struct {
    keys: [][]u8,
    values: [][]u8,
};

pub fn allocKvCache(allocator: Allocator, n_layers: usize, kv_bytes_per_layer: usize) !KvCache {
    const keys = try allocator.alloc([]u8, n_layers);
    errdefer allocator.free(keys);
    const values = try allocator.alloc([]u8, n_layers);
    errdefer allocator.free(values);

    var init_count: usize = 0;
    errdefer {
        for (0..init_count) |i| {
            allocator.free(keys[i]);
            allocator.free(values[i]);
        }
    }

    for (0..n_layers) |i| {
        keys[i] = try allocator.alloc(u8, kv_bytes_per_layer);
        errdefer allocator.free(keys[i]);
        values[i] = try allocator.alloc(u8, kv_bytes_per_layer);
        init_count = i + 1;
    }

    return .{ .keys = keys, .values = values };
}

pub fn freeKvCache(allocator: Allocator, cache: KvCache) void {
    for (cache.keys, cache.values) |k, v| {
        allocator.free(k);
        allocator.free(v);
    }
    allocator.free(cache.keys);
    allocator.free(cache.values);
}

pub const CacheBlock = struct {
    keys: []f32,
    values: []f32,
    used: u16 = 0,
    ref_count: u16 = 1,
    access_count: u32 = 0,
    last_access_ms: i64 = 0,
};

pub const SeqBlockTable = struct {
    block_table: [][]u32,
    seq_len: usize = 0,
};

pub const PagedKvView = struct {
    block_table: []const u32,
    blocks: []const CacheBlock,
    block_size: u16,
    kv_dim: usize,
    seq_len: usize,

    pub inline fn keyPtr(self: PagedKvView, position: usize) [*]const f32 {
        const block_idx = position / self.block_size;
        const pos_in_block = position % self.block_size;
        const phys_id = self.block_table[block_idx];
        return self.blocks[phys_id].keys.ptr + pos_in_block * self.kv_dim;
    }

    pub inline fn valuePtr(self: PagedKvView, position: usize) [*]const f32 {
        const block_idx = position / self.block_size;
        const pos_in_block = position % self.block_size;
        const phys_id = self.block_table[block_idx];
        return self.blocks[phys_id].values.ptr + pos_in_block * self.kv_dim;
    }

    pub inline fn keyPtrMut(self: PagedKvView, position: usize) [*]f32 {
        const block_idx = position / self.block_size;
        const pos_in_block = position % self.block_size;
        const phys_id = self.block_table[block_idx];
        return self.blocks[phys_id].keys.ptr + pos_in_block * self.kv_dim;
    }

    pub inline fn valuePtrMut(self: PagedKvView, position: usize) [*]f32 {
        const block_idx = position / self.block_size;
        const pos_in_block = position % self.block_size;
        const phys_id = self.block_table[block_idx];
        return self.blocks[phys_id].values.ptr + pos_in_block * self.kv_dim;
    }
};

pub const PagedKvCache = struct {
    blocks: []CacheBlock,
    free_list: std.ArrayList(u32),
    block_size: u16,
    kv_dim: usize,
    n_layers: usize,
    allocator: Allocator,

    pub fn init(allocator: Allocator, n_layers: usize, kv_dim: usize, num_blocks: usize, block_size: u16) !PagedKvCache {
        const blocks = try allocator.alloc(CacheBlock, num_blocks);
        errdefer allocator.free(blocks);

        var init_count: usize = 0;
        errdefer {
            for (0..init_count) |i| {
                allocator.free(blocks[i].keys);
                allocator.free(blocks[i].values);
            }
        }

        for (0..num_blocks) |i| {
            const slot_size = std.math.mul(usize, @as(usize, block_size), kv_dim) catch return error.OutOfMemory;
            const block_keys = try allocator.alloc(f32, slot_size);
            errdefer allocator.free(block_keys);
            const block_values = try allocator.alloc(f32, slot_size);
            blocks[i] = .{ .keys = block_keys, .values = block_values };
            init_count = i + 1;
        }

        var free_list: std.ArrayList(u32) = .empty;
        try free_list.ensureTotalCapacity(allocator, num_blocks);
        var i: u32 = @intCast(num_blocks);
        while (i > 0) {
            i -= 1;
            free_list.appendAssumeCapacity(i);
        }

        return .{
            .blocks = blocks,
            .free_list = free_list,
            .block_size = block_size,
            .kv_dim = kv_dim,
            .n_layers = n_layers,
            .allocator = allocator,
        };
    }

    pub fn allocBlock(self: *PagedKvCache) ?u32 {
        if (self.free_list.items.len == 0) return null;
        return self.free_list.pop();
    }

    pub fn freeBlock(self: *PagedKvCache, block_id: u32) void {
        std.debug.assert(block_id < self.blocks.len);
        if (self.free_list.items.len >= self.blocks.len) {
            std.log.err("freeBlock: free list full — double-free of block {d}", .{block_id});
            return;
        }
        self.blocks[block_id].used = 0;
        self.blocks[block_id].ref_count = 1;
        self.free_list.appendAssumeCapacity(block_id);
    }

    pub fn freeCount(self: *const PagedKvCache) usize {
        return self.free_list.items.len;
    }

    pub fn deinit(self: *PagedKvCache) void {
        for (self.blocks) |blk| {
            self.allocator.free(blk.keys);
            self.allocator.free(blk.values);
        }
        self.allocator.free(self.blocks);
        self.free_list.deinit(self.allocator);
    }
};

const radix_fanout = 256;

inline fn tokenBucket(token_id: u32) u8 {
    return @truncate((token_id *% 0x9E3779B1) >> 24);
}

const RadixNode = struct {
    tokens: []u32,
    block_ids: []u32,
    children: [radix_fanout]?*RadixNode,
    ref_count: u16 = 1,
    last_access: i64 = 0,

    fn init(allocator: Allocator, tokens: []const u32, block_ids: []const u32) !*RadixNode {
        const node = try allocator.create(RadixNode);
        errdefer allocator.destroy(node);
        const duped_tokens = try allocator.dupe(u32, tokens);
        errdefer allocator.free(duped_tokens);
        const duped_blocks = try allocator.dupe(u32, block_ids);
        node.* = .{
            .tokens = duped_tokens,
            .block_ids = duped_blocks,
            .children = .{null} ** radix_fanout,
        };
        return node;
    }

    fn deinit(self: *RadixNode, allocator: Allocator) void {
        for (&self.children) |*child| {
            if (child.*) |c| {
                c.deinit(allocator);
                child.* = null;
            }
        }
        allocator.free(self.tokens);
        allocator.free(self.block_ids);
        allocator.destroy(self);
    }
};

pub const PrefixMatch = struct { matched: usize, blocks: []const u32 };

pub const RadixTree = struct {
    root: *RadixNode,
    allocator: Allocator,
    access_counter: i64 = 0,
    hash_cache: std.AutoHashMap(u64, HashCacheEntry) = undefined,
    hash_cache_inited: bool = false,

    const HashCacheEntry = struct { matched: usize, node: *RadixNode };
    const hash_cache_max_entries: usize = 64;

    pub fn init(allocator: Allocator) !RadixTree {
        var tree = RadixTree{
            .root = try RadixNode.init(allocator, &.{}, &.{}),
            .allocator = allocator,
        };
        tree.hash_cache = std.AutoHashMap(u64, HashCacheEntry).init(allocator);
        tree.hash_cache_inited = true;
        return tree;
    }

    fn touchNode(self: *RadixTree, node: *RadixNode) void {
        node.last_access = self.access_counter;
        self.access_counter +%= 1;
    }

    fn hashTokens(tokens: []const u32) u64 {
        return std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(tokens));
    }

    pub fn matchPrefix(self: *RadixTree, tokens: []const u32) PrefixMatch {
        if (self.hash_cache_inited and tokens.len > 0) {
            const h = hashTokens(tokens);
            if (self.hash_cache.get(h)) |entry| {
                if (entry.matched <= tokens.len) {
                    self.touchNode(entry.node);
                    return .{ .matched = entry.matched, .blocks = entry.node.block_ids };
                }
            }
        }

        var node = self.root;
        var pos: usize = 0;

        while (pos < tokens.len) {
            const bucket = tokenBucket(tokens[pos]);
            const child = node.children[bucket] orelse break;

            const remaining = tokens[pos..];
            if (remaining.len < child.tokens.len) break;
            if (!std.mem.eql(u32, remaining[0..child.tokens.len], child.tokens)) break;

            pos += child.tokens.len;
            self.touchNode(child);
            node = child;
        }

        if (self.hash_cache_inited and pos > 0 and tokens.len > 0) {
            const h = hashTokens(tokens);
            if (self.hash_cache.count() < hash_cache_max_entries) {
                self.hash_cache.put(h, .{ .matched = pos, .node = node }) catch |err| {
                    std.log.debug("prefix cache hash insert failed: {s}", .{@errorName(err)});
                };
            }
        }

        return .{ .matched = pos, .blocks = node.block_ids };
    }

    pub fn insert(self: *RadixTree, tokens: []const u32, block_ids: []const u32) !void {
        self.invalidateHashCache();
        var node = self.root;
        var pos: usize = 0;

        while (pos < tokens.len) {
            const bucket = tokenBucket(tokens[pos]);

            if (node.children[bucket]) |child| {
                const remaining = tokens[pos..];
                const edge = child.tokens;
                var match_len: usize = 0;
                while (match_len < edge.len and match_len < remaining.len and
                    edge[match_len] == remaining[match_len]) : (match_len += 1)
                {}

                if (match_len == edge.len) {
                    pos += match_len;
                    node = child;
                } else {
                    const prefix_blocks = if (match_len <= child.block_ids.len)
                        child.block_ids[0..match_len]
                    else
                        child.block_ids;

                    const mid = try RadixNode.init(self.allocator, edge[0..match_len], prefix_blocks);
                    errdefer mid.deinit(self.allocator);

                    const new_child_tokens = try self.allocator.dupe(u32, edge[match_len..]);
                    errdefer self.allocator.free(new_child_tokens);
                    const new_child_blocks = if (match_len < child.block_ids.len)
                        try self.allocator.dupe(u32, child.block_ids[match_len..])
                    else
                        try self.allocator.dupe(u32, &.{});
                    errdefer self.allocator.free(new_child_blocks);

                    pos += match_len;
                    const new_remaining = tokens[pos..];
                    var new_leaf: ?*RadixNode = null;
                    errdefer if (new_leaf) |nl| nl.deinit(self.allocator);
                    if (new_remaining.len > 0) {
                        const new_blocks = if (pos < block_ids.len) block_ids[pos..] else &[_]u32{};
                        const suffix_bucket = tokenBucket(new_child_tokens[0]);
                        const leaf_bucket = tokenBucket(new_remaining[0]);
                        if (leaf_bucket != suffix_bucket) {
                            new_leaf = try RadixNode.init(self.allocator, new_remaining, new_blocks);
                        }
                    }

                    self.touchNode(mid);

                    const old_tokens = child.tokens;
                    const old_blocks = child.block_ids;
                    child.tokens = new_child_tokens;
                    child.block_ids = new_child_blocks;
                    self.allocator.free(old_tokens);
                    self.allocator.free(old_blocks);

                    const child_bucket = tokenBucket(child.tokens[0]);
                    mid.children[child_bucket] = child;

                    if (new_leaf) |nl| {
                        self.touchNode(nl);
                        const leaf_bucket = tokenBucket(nl.tokens[0]);
                        mid.children[leaf_bucket] = nl;
                    }

                    node.children[bucket] = mid;
                    break;
                }
            } else {
                const remaining_tokens = tokens[pos..];
                const remaining_blocks = if (pos < block_ids.len) block_ids[pos..] else &[_]u32{};
                const child = try RadixNode.init(self.allocator, remaining_tokens, remaining_blocks);
                self.touchNode(child);
                node.children[bucket] = child;
                break;
            }
        }
    }

    pub fn invalidateHashCache(self: *RadixTree) void {
        if (self.hash_cache_inited) self.hash_cache.clearRetainingCapacity();
    }

    pub fn deinit(self: *RadixTree) void {
        if (self.hash_cache_inited) self.hash_cache.deinit();
        self.root.deinit(self.allocator);
    }
};

test "allocKvCache and freeKvCache" {
    const allocator = std.testing.allocator;
    const kv_bytes = 128 * 64 * 4;
    const cache = try allocKvCache(allocator, 4, kv_bytes);
    defer freeKvCache(allocator, cache);

    try std.testing.expectEqual(@as(usize, 4), cache.keys.len);
    try std.testing.expectEqual(@as(usize, 4), cache.values.len);
    try std.testing.expectEqual(@as(usize, kv_bytes), cache.keys[0].len);
}

test "PagedKvCache alloc and free blocks" {
    const allocator = std.testing.allocator;
    var paged = try PagedKvCache.init(allocator, 2, 64, 8, 16);
    defer paged.deinit();

    try std.testing.expectEqual(@as(usize, 8), paged.freeCount());

    const b0 = paged.allocBlock().?;
    const b1 = paged.allocBlock().?;
    try std.testing.expectEqual(@as(usize, 6), paged.freeCount());
    try std.testing.expect(b0 != b1);

    try std.testing.expectEqual(@as(usize, 16 * 64), paged.blocks[b0].keys.len);

    paged.freeBlock(b0);
    try std.testing.expectEqual(@as(usize, 7), paged.freeCount());
}

test "PagedKvCache exhaustion" {
    const allocator = std.testing.allocator;
    var paged = try PagedKvCache.init(allocator, 1, 32, 4, 8);
    defer paged.deinit();

    for (0..4) |_| {
        try std.testing.expect(paged.allocBlock() != null);
    }
    try std.testing.expectEqual(@as(?u32, null), paged.allocBlock());
    try std.testing.expectEqual(@as(usize, 0), paged.freeCount());
}

test "RadixTree insert and match" {
    const allocator = std.testing.allocator;
    var tree = try RadixTree.init(allocator);
    defer tree.deinit();

    try tree.insert(&.{ 1, 2, 3 }, &.{ 10, 11, 12 });

    const m1 = tree.matchPrefix(&.{ 1, 2, 3, 4, 5 });
    try std.testing.expectEqual(@as(usize, 3), m1.matched);
    try std.testing.expectEqual(@as(usize, 3), m1.blocks.len);
    try std.testing.expectEqual(@as(u32, 10), m1.blocks[0]);
    try std.testing.expectEqual(@as(u32, 11), m1.blocks[1]);
    try std.testing.expectEqual(@as(u32, 12), m1.blocks[2]);

    const m2 = tree.matchPrefix(&.{ 1, 2 });
    try std.testing.expectEqual(@as(usize, 0), m2.matched);

    const m3 = tree.matchPrefix(&.{ 5, 6, 7 });
    try std.testing.expectEqual(@as(usize, 0), m3.matched);
    try std.testing.expectEqual(@as(usize, 0), m3.blocks.len);
}

test "RadixTree empty match" {
    const allocator = std.testing.allocator;
    var tree = try RadixTree.init(allocator);
    defer tree.deinit();

    const m = tree.matchPrefix(&.{ 1, 2, 3 });
    try std.testing.expectEqual(@as(usize, 0), m.matched);
}

test "RadixTree edge splitting" {
    const allocator = std.testing.allocator;
    var tree = try RadixTree.init(allocator);
    defer tree.deinit();

    try tree.insert(&.{ 1, 2, 3 }, &.{ 10, 11, 12 });
    try tree.insert(&.{ 1, 2, 4 }, &.{ 10, 11, 14 });

    const m1 = tree.matchPrefix(&.{ 1, 2, 3 });
    try std.testing.expectEqual(@as(usize, 3), m1.matched);
    try std.testing.expectEqual(@as(u32, 12), m1.blocks[m1.blocks.len - 1]);

    const m2 = tree.matchPrefix(&.{ 1, 2, 4 });
    try std.testing.expectEqual(@as(usize, 3), m2.matched);
    try std.testing.expectEqual(@as(u32, 14), m2.blocks[m2.blocks.len - 1]);

    const m3 = tree.matchPrefix(&.{ 1, 2, 5 });
    try std.testing.expectEqual(@as(usize, 2), m3.matched);

    const m4 = tree.matchPrefix(&.{ 9, 8, 7 });
    try std.testing.expectEqual(@as(usize, 0), m4.matched);
}
