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
const tiered = @import("../kvcache/tiered.zig");
const TieredBlock = tiered.TieredBlock;
const Backend = @import("../backend/backend.zig").Backend;
const kv_quant = @import("kv_quant.zig");
const KvQuantType = kv_quant.KvQuantType;
const ThreadPool = @import("../thread_pool.zig").ThreadPool;
const sdpa_cpu = @import("../backend/backend.zig").CpuSdpa;

const simd_width: usize = 8;

const max_ranges: usize = 256;

const max_heads: usize = 256;

pub const SeqRange = struct {
    start: usize,
    len: usize,
};

pub const Partition = struct {
    gpu: [max_ranges]SeqRange = undefined,
    cpu: [max_ranges]SeqRange = undefined,
    gpu_count: usize = 0,
    cpu_count: usize = 0,
    total_gpu_positions: usize = 0,
    total_cpu_positions: usize = 0,
};

pub fn partitionBlocks(
    block_table: []const u32,
    tiered_blocks: []const TieredBlock,
    block_size: usize,
    seq_len: usize,
) Partition {
    var result = Partition{};
    var pos: usize = 0;

    for (block_table) |block_id| {
        if (pos >= seq_len) break;
        const block_len = @min(block_size, seq_len - pos);
        const tier = tiered_blocks[block_id].tier;

        if (tier == .vram) {
            if (result.gpu_count > 0 and result.gpu[result.gpu_count - 1].start + result.gpu[result.gpu_count - 1].len == pos) {
                result.gpu[result.gpu_count - 1].len += block_len;
            } else if (result.gpu_count < max_ranges) {
                result.gpu[result.gpu_count] = .{ .start = pos, .len = block_len };
                result.gpu_count += 1;
            }
            result.total_gpu_positions += block_len;
        } else {
            if (result.cpu_count > 0 and result.cpu[result.cpu_count - 1].start + result.cpu[result.cpu_count - 1].len == pos) {
                result.cpu[result.cpu_count - 1].len += block_len;
            } else if (result.cpu_count < max_ranges) {
                result.cpu[result.cpu_count] = .{ .start = pos, .len = block_len };
                result.cpu_count += 1;
            }
            result.total_cpu_positions += block_len;
        }
        pos += block_size;
    }
    return result;
}

const CpuSdpaNoStatsJob = struct {
    q: [*]const f32,
    keys: [*]const u8,
    values: [*]const u8,
    output: [*]f32,
    nh: usize,
    nkv: usize,
    hd: usize,
    sl: usize,
    scale: f32,
    kv_type_k: KvQuantType,
    kv_type_v: KvQuantType,

    fn work(ctx_ptr: *anyopaque, start: usize, end: usize) void {
        const job: *CpuSdpaNoStatsJob = @ptrCast(@alignCast(ctx_ptr));
        for (start..end) |h| {
            sdpa_cpu.sdpaQuantHead(job.q, job.keys, job.values, job.output, h, job.nh, job.nkv, job.hd, job.sl, job.scale, job.kv_type_k, job.kv_type_v);
        }
    }
};

const CpuSdpaJob = struct {
    q: [*]const f32,
    keys: [*]const u8,
    values: [*]const u8,
    output: [*]f32,
    head_max: [*]f32,
    head_sum: [*]f32,
    nh: usize,
    nkv: usize,
    hd: usize,
    sl: usize,
    scale: f32,
    kv_type_k: KvQuantType,
    kv_type_v: KvQuantType,

    fn work(ctx_ptr: *anyopaque, start: usize, end: usize) void {
        const job: *CpuSdpaJob = @ptrCast(@alignCast(ctx_ptr));
        for (start..end) |h| {
            sdpa_cpu.sdpaQuantHeadWithStats(
                job.q,
                job.keys,
                job.values,
                job.output,
                h,
                job.nh,
                job.nkv,
                job.hd,
                job.sl,
                job.scale,
                job.kv_type_k,
                job.kv_type_v,
                job.head_max,
                job.head_sum,
            );
        }
    }
};

pub fn splitAttention(
    q: [*]const f32,
    kv_keys: []u8,
    kv_values: []u8,
    k_new: [*]const f32,
    v_new: [*]const f32,
    output: [*]f32,
    gpu_out: [*]f32,
    cpu_out: [*]f32,
    nh: usize,
    nkv: usize,
    hd: usize,
    seq_len: usize,
    scale: f32,
    be: Backend,
    kv_type_k: KvQuantType,
    kv_type_v: KvQuantType,
    partition: Partition,
    pool: ?*ThreadPool,
) void {
    if (partition.cpu_count == 0) {
        be.sdpa(q, kv_keys, kv_values, k_new, v_new, output, nh, nkv, hd, seq_len, scale, kv_type_k, kv_type_v);
        return;
    }

    if (partition.gpu_count == 0) {
        be.sync();
        const kvd = nkv * hd;
        const k_off = kv_quant.kvByteOffset(kv_type_k, seq_len * kvd);
        const v_off = kv_quant.kvByteOffset(kv_type_v, seq_len * kvd);
        kv_quant.kvStore(kv_keys.ptr + k_off, k_new, kvd, kv_type_k);
        kv_quant.kvStore(kv_values.ptr + v_off, v_new, kvd, kv_type_v);
        if (pool) |p| {
            var ctx = CpuSdpaNoStatsJob{
                .q = q,
                .keys = kv_keys.ptr,
                .values = kv_values.ptr,
                .output = output,
                .nh = nh,
                .nkv = nkv,
                .hd = hd,
                .sl = seq_len + 1,
                .scale = scale,
                .kv_type_k = kv_type_k,
                .kv_type_v = kv_type_v,
            };
            p.parallelFor(nh, 1, @ptrCast(&ctx), CpuSdpaNoStatsJob.work);
        } else {
            sdpa_cpu.sdpaQuantHeads(q, kv_keys.ptr, kv_values.ptr, output, nh, nkv, hd, seq_len + 1, scale, kv_type_k, kv_type_v);
        }
        return;
    }

    std.debug.assert(nh <= max_heads);

    var gpu_max: [max_heads]f32 = undefined;
    var gpu_sum: [max_heads]f32 = undefined;
    var cpu_max: [max_heads]f32 = undefined;
    var cpu_sum: [max_heads]f32 = undefined;

    be.sdpaWithStats(q, kv_keys, kv_values, k_new, v_new, gpu_out, &gpu_max, &gpu_sum, nh, nkv, hd, seq_len, scale, kv_type_k, kv_type_v);

    var cpu_job = CpuSdpaJob{
        .q = q,
        .keys = kv_keys.ptr,
        .values = kv_values.ptr,
        .output = cpu_out,
        .head_max = &cpu_max,
        .head_sum = &cpu_sum,
        .nh = nh,
        .nkv = nkv,
        .hd = hd,
        .sl = seq_len + 1,
        .scale = scale,
        .kv_type_k = kv_type_k,
        .kv_type_v = kv_type_v,
    };

    if (pool) |p| {
        p.parallelFor(nh, 1, @ptrCast(&cpu_job), CpuSdpaJob.work);
    } else {
        CpuSdpaJob.work(@ptrCast(&cpu_job), 0, nh);
    }

    be.sync();

    splitSdpaMerge(gpu_out, &gpu_max, &gpu_sum, cpu_out, &cpu_max, &cpu_sum, output, nh, hd);
}

pub fn splitSdpaMerge(
    out_a: [*]const f32,
    max_a: [*]const f32,
    sum_a: [*]const f32,
    out_b: [*]const f32,
    max_b: [*]const f32,
    sum_b: [*]const f32,
    merged: [*]f32,
    nh: usize,
    hd: usize,
) void {
    for (0..nh) |h| {
        const ma = max_a[h];
        const mb = max_b[h];
        const max_all = @max(ma, mb);
        const corr_a = @exp(ma - max_all);
        const corr_b = @exp(mb - max_all);
        const sa = sum_a[h] * corr_a;
        const sb = sum_b[h] * corr_b;
        const sum_all = sa + sb;
        const inv_sum: f32 = if (sum_all > 0) 1.0 / sum_all else 0;

        const base = h * hd;
        const SimdVec = @Vector(simd_width, f32);
        const sa_v: SimdVec = @splat(sa);
        const sb_v: SimdVec = @splat(sb);
        const inv_v: SimdVec = @splat(inv_sum);
        var d: usize = 0;
        while (d + simd_width <= hd) : (d += simd_width) {
            const a_v: SimdVec = out_a[base + d ..][0..simd_width].*;
            const b_v: SimdVec = out_b[base + d ..][0..simd_width].*;
            merged[base + d ..][0..simd_width].* = @mulAdd(SimdVec, a_v, sa_v, b_v * sb_v) * inv_v;
        }
        while (d < hd) : (d += 1) {
            merged[base + d] = (out_a[base + d] * sa + out_b[base + d] * sb) * inv_sum;
        }
    }
}

test "splitSdpaMerge correctness" {
    const hd: usize = 4;
    const nh: usize = 1;

    var out_a = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var max_a = [_]f32{0.5};
    var sum_a = [_]f32{2.0};

    var out_b = [_]f32{ 5.0, 6.0, 7.0, 8.0 };
    var max_b = [_]f32{0.8};
    var sum_b = [_]f32{3.0};

    var merged = [_]f32{ 0, 0, 0, 0 };

    splitSdpaMerge(&out_a, &max_a, &sum_a, &out_b, &max_b, &sum_b, &merged, nh, hd);

    const expected = [4]f32{ 3.6777, 4.6777, 5.6777, 6.6777 };
    for (0..hd) |i| {
        try std.testing.expectApproxEqAbs(expected[i], merged[i], 1e-3);
    }
}

test "partitionBlocks mixed tiers" {
    const CacheBlock = @import("../kvcache/manager.zig").CacheBlock;
    var blocks: [4]TieredBlock = undefined;
    blocks[0] = .{ .base = CacheBlock{ .keys = &[_]f32{}, .values = &[_]f32{} }, .tier = .vram };
    blocks[1] = .{ .base = CacheBlock{ .keys = &[_]f32{}, .values = &[_]f32{} }, .tier = .ram };
    blocks[2] = .{ .base = CacheBlock{ .keys = &[_]f32{}, .values = &[_]f32{} }, .tier = .vram };
    blocks[3] = .{ .base = CacheBlock{ .keys = &[_]f32{}, .values = &[_]f32{} }, .tier = .ram };
    const table = [_]u32{ 0, 1, 2, 3 };

    const p = partitionBlocks(&table, &blocks, 16, 60);

    try std.testing.expectEqual(@as(usize, 2), p.gpu_count);
    try std.testing.expectEqual(@as(usize, 2), p.cpu_count);

    try std.testing.expectEqual(@as(usize, 0), p.gpu[0].start);
    try std.testing.expectEqual(@as(usize, 16), p.gpu[0].len);

    try std.testing.expectEqual(@as(usize, 16), p.cpu[0].start);
    try std.testing.expectEqual(@as(usize, 16), p.cpu[0].len);

    try std.testing.expectEqual(@as(usize, 32), p.gpu[1].start);
    try std.testing.expectEqual(@as(usize, 16), p.gpu[1].len);

    try std.testing.expectEqual(@as(usize, 48), p.cpu[1].start);
    try std.testing.expectEqual(@as(usize, 12), p.cpu[1].len);

    try std.testing.expectEqual(@as(usize, 32), p.total_gpu_positions);
    try std.testing.expectEqual(@as(usize, 28), p.total_cpu_positions);
}

test "partitionBlocks all gpu" {
    const CacheBlock = @import("../kvcache/manager.zig").CacheBlock;
    var blocks: [2]TieredBlock = undefined;
    blocks[0] = .{ .base = CacheBlock{ .keys = &[_]f32{}, .values = &[_]f32{} }, .tier = .vram };
    blocks[1] = .{ .base = CacheBlock{ .keys = &[_]f32{}, .values = &[_]f32{} }, .tier = .vram };
    const table = [_]u32{ 0, 1 };

    const p = partitionBlocks(&table, &blocks, 16, 32);
    try std.testing.expectEqual(@as(usize, 1), p.gpu_count);
    try std.testing.expectEqual(@as(usize, 0), p.cpu_count);
    try std.testing.expectEqual(@as(usize, 32), p.total_gpu_positions);
    try std.testing.expectEqual(@as(usize, 0), p.total_cpu_positions);
    try std.testing.expectEqual(@as(usize, 0), p.gpu[0].start);
    try std.testing.expectEqual(@as(usize, 32), p.gpu[0].len);
}

test "partitionBlocks all cpu" {
    const CacheBlock = @import("../kvcache/manager.zig").CacheBlock;
    var blocks: [3]TieredBlock = undefined;
    blocks[0] = .{ .base = CacheBlock{ .keys = &[_]f32{}, .values = &[_]f32{} }, .tier = .ram };
    blocks[1] = .{ .base = CacheBlock{ .keys = &[_]f32{}, .values = &[_]f32{} }, .tier = .ssd };
    blocks[2] = .{ .base = CacheBlock{ .keys = &[_]f32{}, .values = &[_]f32{} }, .tier = .ram };
    const table = [_]u32{ 0, 1, 2 };

    const p = partitionBlocks(&table, &blocks, 8, 20);
    try std.testing.expectEqual(@as(usize, 0), p.gpu_count);
    try std.testing.expectEqual(@as(usize, 1), p.cpu_count);
    try std.testing.expectEqual(@as(usize, 0), p.total_gpu_positions);
    try std.testing.expectEqual(@as(usize, 20), p.total_cpu_positions);
    try std.testing.expectEqual(@as(usize, 0), p.cpu[0].start);
    try std.testing.expectEqual(@as(usize, 20), p.cpu[0].len);
}

test "partitionBlocks empty" {
    const table = [_]u32{};
    const p = partitionBlocks(&table, &[_]TieredBlock{}, 16, 0);
    try std.testing.expectEqual(@as(usize, 0), p.gpu_count);
    try std.testing.expectEqual(@as(usize, 0), p.cpu_count);
}

test "splitSdpaMerge equal max scores" {
    const hd: usize = 4;
    const nh: usize = 1;

    var out_a = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var max_a = [_]f32{0.5};
    var sum_a = [_]f32{2.0};

    var out_b = [_]f32{ 5.0, 6.0, 7.0, 8.0 };
    var max_b = [_]f32{0.5};
    var sum_b = [_]f32{3.0};

    var merged = [_]f32{ 0, 0, 0, 0 };

    splitSdpaMerge(&out_a, &max_a, &sum_a, &out_b, &max_b, &sum_b, &merged, nh, hd);

    const expected = [4]f32{ 3.4, 4.4, 5.4, 6.4 };
    for (0..hd) |i| {
        try std.testing.expectApproxEqAbs(expected[i], merged[i], 1e-5);
    }
}

test "splitSdpaMerge multi-head" {
    var out_a = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var max_a = [_]f32{ 1.0, 0.5 };
    var sum_a = [_]f32{ 1.0, 2.0 };
    var out_b = [_]f32{ 5.0, 6.0, 7.0, 8.0 };
    var max_b = [_]f32{ 0.5, 1.0 };
    var sum_b = [_]f32{ 2.0, 1.0 };
    var merged = [_]f32{ 0, 0, 0, 0 };

    splitSdpaMerge(&out_a, &max_a, &sum_a, &out_b, &max_b, &sum_b, &merged, 2, 2);

    const expected = [4]f32{ 3.1935, 4.1935, 4.8065, 5.8065 };
    for (0..4) |i| {
        try std.testing.expectApproxEqAbs(expected[i], merged[i], 1e-3);
    }
    try std.testing.expect(merged[0] != merged[2]);
}

test "splitSdpaMerge one split dominates" {
    const hd: usize = 4;
    const nh: usize = 1;

    var out_a = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var max_a = [_]f32{10.0};
    var sum_a = [_]f32{1.0};

    var out_b = [_]f32{ 9.0, 9.0, 9.0, 9.0 };
    var max_b = [_]f32{0.0};
    var sum_b = [_]f32{1.0};

    var merged = [_]f32{ 0, 0, 0, 0 };

    splitSdpaMerge(&out_a, &max_a, &sum_a, &out_b, &max_b, &sum_b, &merged, nh, hd);

    for (0..hd) |i| {
        try std.testing.expectApproxEqAbs(out_a[i], merged[i], 0.01);
    }
}
