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
const Backend = @import("../backend/backend.zig").Backend;
const kv_quant = @import("kv_quant.zig");
const KvQuantType = kv_quant.KvQuantType;
const split_attn = @import("split_attention.zig");
const ThreadPool = @import("../thread_pool.zig").ThreadPool;
const softmax_kernel = @import("../backend/kernels/cpu/softmax.zig");

const simd_width: usize = 8;

const sparse_v_threshold: f32 = 1e-6;

fn cpuSoftmax(data: [*]f32, n: usize) void {
    if (n == 0) return;
    softmax_kernel.softmaxSimd(8, data, n);
}

pub fn scaledDotProductAttention(
    q: [*]const f32,
    kv_keys: []u8,
    kv_values: []u8,
    k_buf: []const f32,
    v_buf: []const f32,
    attn_out: [*]f32,
    scores: [*]f32,
    nh: usize,
    nkv: usize,
    hd: usize,
    seq_len: usize,
    scale: f32,
    be: Backend,
    window: ?struct { start: usize, len: usize },
    score_offset: usize,
    kv_type_k: KvQuantType,
    kv_type_v: KvQuantType,
) void {
    const kvd = nkv * hd;

    if (window == null and score_offset == 0) {
        be.sdpa(q, kv_keys, kv_values, k_buf.ptr, v_buf.ptr, attn_out, nh, nkv, hd, seq_len, scale, kv_type_k, kv_type_v);
        return;
    }

    be.sync();

    const k_byte_off = kv_quant.kvByteOffset(kv_type_k, seq_len * kvd);
    const v_byte_off = kv_quant.kvByteOffset(kv_type_v, seq_len * kvd);
    kv_quant.kvStore(kv_keys[k_byte_off..].ptr, k_buf.ptr, kvd, kv_type_k);
    kv_quant.kvStore(kv_values[v_byte_off..].ptr, v_buf.ptr, kvd, kv_type_v);
    const sl = seq_len + 1;

    const win_start = if (window) |w| w.start else 0;
    const win_len = if (window) |w| w.len else sl;
    const hpg = nh / nkv;

    if (kv_type_k == .f32 and kv_type_v == .f32) {
        const f32_keys: [*]const f32 = @ptrCast(@alignCast(kv_keys.ptr));
        const f32_values: [*]const f32 = @ptrCast(@alignCast(kv_values.ptr));
        const SimdVec = @Vector(simd_width, f32);

        for (0..nh) |h| {
            const kvh = h / hpg;
            const q_base = h * hd;

            for (0..win_len) |wi| {
                const t = win_start + wi;
                const k_base = t * kvd + kvh * hd;
                var acc: SimdVec = @splat(0.0);
                var d: usize = 0;
                while (d + simd_width <= hd) : (d += simd_width) {
                    const qv: SimdVec = q[q_base + d ..][0..simd_width].*;
                    const kv: SimdVec = f32_keys[k_base + d ..][0..simd_width].*;
                    acc = @mulAdd(SimdVec, qv, kv, acc);
                }
                var dot = @reduce(.Add, acc);
                while (d < hd) : (d += 1) dot = @mulAdd(f32, q[q_base + d], f32_keys[k_base + d], dot);
                scores[score_offset + wi] = dot * scale;
            }

            const n_scores = score_offset + win_len;
            cpuSoftmax(scores, n_scores);

            @memset(attn_out[q_base..][0..hd], 0);

            for (0..win_len) |wi| {
                const score = scores[score_offset + wi];
                if (score < sparse_v_threshold) continue;
                const t = win_start + wi;
                const v_base = t * kvd + kvh * hd;
                const sv: SimdVec = @splat(score);
                var d: usize = 0;
                while (d + simd_width <= hd) : (d += simd_width) {
                    const vv: SimdVec = f32_values[v_base + d ..][0..simd_width].*;
                    const cur: SimdVec = attn_out[q_base + d ..][0..simd_width].*;
                    attn_out[q_base + d ..][0..simd_width].* = @mulAdd(SimdVec, sv, vv, cur);
                }
                while (d < hd) : (d += 1) {
                    attn_out[q_base + d] = @mulAdd(f32, score, f32_values[v_base + d], attn_out[q_base + d]);
                }
            }
        }
        return;
    }

    for (0..nh) |h| {
        const kvh = h / hpg;
        const q_base = h * hd;

        for (0..win_len) |wi| {
            const t = win_start + wi;
            const elem_off = t * kvd + kvh * hd;
            const k_off = kv_quant.kvByteOffset(kv_type_k, elem_off);
            scores[score_offset + wi] = kv_quant.kvDot(q + q_base, kv_keys[k_off..].ptr, hd, kv_type_k) * scale;
        }

        const n_scores = score_offset + win_len;
        cpuSoftmax(scores, n_scores);

        @memset(attn_out[q_base..][0..hd], 0);
        for (0..win_len) |wi| {
            const score = scores[score_offset + wi];
            if (score < sparse_v_threshold) continue;
            const t = win_start + wi;
            const elem_off = t * kvd + kvh * hd;
            const v_off = kv_quant.kvByteOffset(kv_type_v, elem_off);
            kv_quant.kvMulAccum(attn_out + q_base, score, kv_values[v_off..].ptr, hd, kv_type_v);
        }
    }
}

pub const TieredSdpaInfo = struct {
    partition: split_attn.Partition,
    pool: ?*ThreadPool,
    gpu_out: [*]f32,
    cpu_out: [*]f32,
};

pub fn scaledDotProductAttentionTiered(
    q: [*]const f32,
    kv_keys: []u8,
    kv_values: []u8,
    k_buf: []const f32,
    v_buf: []const f32,
    attn_out: [*]f32,
    nh: usize,
    nkv: usize,
    hd: usize,
    seq_len: usize,
    scale: f32,
    be: Backend,
    kv_type_k: KvQuantType,
    kv_type_v: KvQuantType,
    tiered_info: TieredSdpaInfo,
) void {
    split_attn.splitAttention(
        q,
        kv_keys,
        kv_values,
        k_buf.ptr,
        v_buf.ptr,
        attn_out,
        tiered_info.gpu_out,
        tiered_info.cpu_out,
        nh,
        nkv,
        hd,
        seq_len,
        scale,
        be,
        kv_type_k,
        kv_type_v,
        tiered_info.partition,
        tiered_info.pool,
    );
}

const CacheBlock = @import("../kvcache/manager.zig").CacheBlock;

pub fn pagedAttention(
    q: [*]const f32,
    blocks: []CacheBlock,
    block_table: []const u32,
    k_buf: []const f32,
    v_buf: []const f32,
    attn_out: [*]f32,
    scores: [*]f32,
    nh: usize,
    nkv: usize,
    hd: usize,
    seq_len: usize,
    scale: f32,
    be: Backend,
    block_size: usize,
) void {
    const kvd = nkv * hd;

    const logical_block = seq_len / block_size;
    const block_offset = seq_len % block_size;
    std.debug.assert(logical_block < block_table.len);
    {
        const phys = block_table[logical_block];
        std.debug.assert(phys < blocks.len);
        const blk = &blocks[phys];
        const off = block_offset * kvd;
        @memcpy(blk.keys[off..][0..kvd], k_buf[0..kvd]);
        @memcpy(blk.values[off..][0..kvd], v_buf[0..kvd]);
        blk.used = @intCast(@min(block_offset + 1, block_size));
    }

    const sl = seq_len + 1;
    const hpg = nh / nkv;
    const SimdVec = @Vector(simd_width, f32);

    for (0..nh) |h| {
        const kvh = h / hpg;
        const q_base = h * hd;

        for (0..sl) |t| {
            const lb = t / block_size;
            const bo = t % block_size;
            const phys = block_table[lb];
            const k_start = bo * kvd + kvh * hd;

            var acc: SimdVec = @splat(0.0);
            var d: usize = 0;
            while (d + simd_width <= hd) : (d += simd_width) {
                const qv: SimdVec = q[q_base + d ..][0..simd_width].*;
                const kv: SimdVec = blocks[phys].keys[k_start + d ..][0..simd_width].*;
                acc = @mulAdd(SimdVec, qv, kv, acc);
            }
            var dot = @reduce(.Add, acc);
            while (d < hd) : (d += 1) dot = @mulAdd(f32, q[q_base + d], blocks[phys].keys[k_start + d], dot);
            scores[t] = dot * scale;
        }

        be.softmax(scores, sl);

        {
            @memset(attn_out[q_base..][0..hd], 0);

            for (0..sl) |t| {
                if (scores[t] < sparse_v_threshold) continue;
                const lb = t / block_size;
                const bo = t % block_size;
                const phys = block_table[lb];
                const v_start = bo * kvd + kvh * hd;
                const sv: SimdVec = @splat(scores[t]);
                const v_row = blocks[phys].values;

                var d: usize = 0;
                while (d + simd_width <= hd) : (d += simd_width) {
                    const vv: SimdVec = v_row[v_start + d ..][0..simd_width].*;
                    const cur: SimdVec = attn_out[q_base + d ..][0..simd_width].*;
                    attn_out[q_base + d ..][0..simd_width].* = @mulAdd(SimdVec, sv, vv, cur);
                }
                while (d < hd) : (d += 1) {
                    attn_out[q_base + d] = @mulAdd(f32, scores[t], v_row[v_start + d], attn_out[q_base + d]);
                }
            }
        }
    }
}

test "sdpa single head single token" {
    var kv_keys_f32 = [_]f32{0} ** 256;
    var kv_values_f32 = [_]f32{0} ** 256;
    const kv_keys = std.mem.sliceAsBytes(&kv_keys_f32);
    const kv_values = std.mem.sliceAsBytes(&kv_values_f32);
    var k_buf = [_]f32{1.0} ** 4;
    var v_buf = [_]f32{0.5} ** 4;
    var q = [_]f32{1.0} ** 4;
    var attn_out = [_]f32{0} ** 4;
    var scores = [_]f32{0} ** 64;

    const BackendState = @import("../backend/backend.zig").BackendState;
    var threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    var bs = BackendState{};
    bs.init(std.testing.allocator, .cpu, threaded.io(), 0);
    defer if (bs.pool) |*p| p.deinit();
    const be = bs.be;

    scaledDotProductAttention(
        &q,
        kv_keys,
        kv_values,
        &k_buf,
        &v_buf,
        &attn_out,
        &scores,
        1,
        1,
        4,
        0,
        1.0,
        be,
        null,
        0,
        .f32,
        .f32,
    );

    for (0..4) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, 0.5), attn_out[i], 1e-5);
    }
}

test "sdpa multi-token with GQA" {
    var kv_keys_f32 = [_]f32{0} ** 256;
    var kv_values_f32 = [_]f32{0} ** 256;
    const kv_keys = std.mem.sliceAsBytes(&kv_keys_f32);
    const kv_values = std.mem.sliceAsBytes(&kv_values_f32);
    var attn_out = [_]f32{0} ** 8;
    var scores = [_]f32{0} ** 64;

    const BackendState = @import("../backend/backend.zig").BackendState;
    var threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    var bs = BackendState{};
    bs.init(std.testing.allocator, .cpu, threaded.io(), 0);
    defer if (bs.pool) |*p| p.deinit();
    const be = bs.be;

    var k0 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    var v0 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    var q0 = [_]f32{ 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0 };
    scaledDotProductAttention(&q0, kv_keys, kv_values, &k0, &v0, &attn_out, &scores, 2, 1, 4, 0, 1.0, be, null, 0, .f32, .f32);

    var k1 = [_]f32{ 0.0, 0.0, 0.0, 1.0 };
    var v1 = [_]f32{ 0.0, 1.0, 0.0, 0.0 };
    var q1 = [_]f32{ 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0 };
    scaledDotProductAttention(&q1, kv_keys, kv_values, &k1, &v1, &attn_out, &scores, 2, 1, 4, 1, 1.0, be, null, 0, .f32, .f32);

    const e = @exp(@as(f32, 1.0));
    const w0 = 1.0 / (1.0 + e);
    const w1 = e / (1.0 + e);
    try std.testing.expectApproxEqAbs(w0, attn_out[0], 1e-4);
    try std.testing.expectApproxEqAbs(w1, attn_out[1], 1e-4);
    try std.testing.expectApproxEqAbs(w0, attn_out[4], 1e-4);
    try std.testing.expectApproxEqAbs(w1, attn_out[5], 1e-4);
}

test "paged attention single head single token" {
    const allocator = std.testing.allocator;
    const manager = @import("../kvcache/manager.zig");

    var paged = try manager.PagedKvCache.init(allocator, 1, 4, 2, 16);
    defer paged.deinit();

    const blk_id = paged.allocBlock() orelse return error.TestUnexpectedResult;
    var block_table = [_]u32{blk_id};

    var q = [_]f32{1.0} ** 4;
    var k_buf = [_]f32{1.0} ** 4;
    var v_buf = [_]f32{0.5} ** 4;
    var attn_out = [_]f32{0} ** 4;
    var scores = [_]f32{0} ** 64;

    const BackendState = @import("../backend/backend.zig").BackendState;
    var threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    var bs = BackendState{};
    bs.init(std.testing.allocator, .cpu, threaded.io(), 0);
    defer if (bs.pool) |*p| p.deinit();
    const be = bs.be;

    pagedAttention(
        &q,
        paged.blocks,
        &block_table,
        &k_buf,
        &v_buf,
        &attn_out,
        &scores,
        1,
        1,
        4,
        0,
        1.0,
        be,
        16,
    );

    for (0..4) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, 0.5), attn_out[i], 1e-5);
    }
}

test "sdpa asymmetric kv types" {
    const hd = 32;
    const kvd = hd;
    const max_sl = 4;

    const k_bytes = comptime kv_quant.kvSliceBytes(.f32, max_sl * kvd);
    const v_bytes = comptime kv_quant.kvSliceBytes(.q8_0, max_sl * kvd);
    var kv_keys_buf: [k_bytes]u8 = .{0} ** k_bytes;
    var kv_values_buf: [v_bytes]u8 = .{0} ** v_bytes;

    var k_buf = [_]f32{1.0} ** hd;
    var v_buf: [hd]f32 = undefined;
    for (0..hd) |i| v_buf[i] = @as(f32, @floatFromInt(i)) * 0.1;
    var q = [_]f32{1.0} ** hd;
    var attn_out: [hd]f32 = .{0} ** hd;
    var scores = [_]f32{0} ** 64;

    const BackendState = @import("../backend/backend.zig").BackendState;
    var threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    var bs = BackendState{};
    bs.init(std.testing.allocator, .cpu, threaded.io(), 0);
    defer if (bs.pool) |*p| p.deinit();
    const be = bs.be;

    scaledDotProductAttention(
        &q,
        &kv_keys_buf,
        &kv_values_buf,
        &k_buf,
        &v_buf,
        &attn_out,
        &scores,
        1,
        1,
        hd,
        0,
        1.0,
        be,
        null,
        0,
        .f32,
        .q8_0,
    );

    for (0..hd) |i| {
        try std.testing.expectApproxEqAbs(v_buf[i], attn_out[i], 0.02);
    }
}

test "sdpa exercises SIMD path with hd=16" {
    const hd = 16;
    const nh = 2;
    const nkv = 1;
    const max_sl = 4;

    var kv_keys_f32 = [_]f32{0} ** (max_sl * hd);
    var kv_values_f32 = [_]f32{0} ** (max_sl * hd);
    const kv_keys = std.mem.sliceAsBytes(&kv_keys_f32);
    const kv_values = std.mem.sliceAsBytes(&kv_values_f32);
    var attn_out = [_]f32{0} ** (nh * hd);
    var scores = [_]f32{0} ** 64;

    const BackendState = @import("../backend/backend.zig").BackendState;
    var threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    var bs = BackendState{};
    bs.init(std.testing.allocator, .cpu, threaded.io(), 0);
    defer if (bs.pool) |*p| p.deinit();
    const be = bs.be;

    var k0: [hd]f32 = undefined;
    var v0: [hd]f32 = undefined;
    for (0..hd) |i| {
        k0[i] = if (i < 8) 1.0 else 0.0;
        v0[i] = @as(f32, @floatFromInt(i)) * 0.1;
    }
    var q0 = [_]f32{0} ** (nh * hd);
    for (0..nh) |h| {
        for (0..hd) |d| q0[h * hd + d] = k0[d];
    }

    scaledDotProductAttention(&q0, kv_keys, kv_values, &k0, &v0, &attn_out, &scores, nh, nkv, hd, 0, 1.0, be, null, 0, .f32, .f32);

    for (0..nh) |h| {
        for (0..hd) |d| {
            try std.testing.expectApproxEqAbs(v0[d], attn_out[h * hd + d], 1e-5);
        }
    }
}

test "sdpa windowed attention excludes tokens outside window" {
    const hd = 4;
    const nh = 1;
    const nkv = 1;

    var kv_keys_f32 = [_]f32{0} ** 256;
    var kv_values_f32 = [_]f32{0} ** 256;
    const kv_keys = std.mem.sliceAsBytes(&kv_keys_f32);
    const kv_values = std.mem.sliceAsBytes(&kv_values_f32);
    var attn_out = [_]f32{0} ** hd;
    var scores = [_]f32{0} ** 64;

    const BackendState = @import("../backend/backend.zig").BackendState;
    var threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    var bs = BackendState{};
    bs.init(std.testing.allocator, .cpu, threaded.io(), 0);
    defer if (bs.pool) |*p| p.deinit();
    const be = bs.be;

    var k0 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    var v0 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    var q0 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    scaledDotProductAttention(&q0, kv_keys, kv_values, &k0, &v0, &attn_out, &scores, nh, nkv, hd, 0, 1.0, be, null, 0, .f32, .f32);

    var k1 = [_]f32{ 0.0, 0.0, 0.0, 1.0 };
    var v1 = [_]f32{ 0.0, 1.0, 0.0, 0.0 };
    var q1 = [_]f32{ 0.0, 0.0, 0.0, 1.0 };
    scaledDotProductAttention(&q1, kv_keys, kv_values, &k1, &v1, &attn_out, &scores, nh, nkv, hd, 1, 1.0, be, .{ .start = 1, .len = 1 }, 0, .f32, .f32);

    try std.testing.expectApproxEqAbs(@as(f32, 0.0), attn_out[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), attn_out[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), attn_out[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), attn_out[3], 1e-5);
}
