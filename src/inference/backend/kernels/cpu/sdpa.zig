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
const V8 = @Vector(8, f32);
const v8zero: V8 = @splat(0.0);

pub const max_sdpa_seq_len: usize = 8192;
pub const max_head_dim: usize = 256;

const kv_quant = @import("../../../ops/kv_quant.zig");
const KvQuantType = kv_quant.KvQuantType;

pub fn sdpa(q: [*]const f32, keys: []f32, values: []f32, k_new: [*]const f32, v_new: [*]const f32, output: [*]f32, nh: usize, nkv: usize, hd: usize, seq_len: usize, scale: f32) void {
    const kvd = nkv * hd;
    const kv_off = seq_len * kvd;
    @memcpy(keys[kv_off..][0..kvd], k_new[0..kvd]);
    @memcpy(values[kv_off..][0..kvd], v_new[0..kvd]);
    sdpaHeads(q, keys.ptr, values.ptr, output, nh, nkv, hd, seq_len + 1, scale);
}

pub fn sdpaHeads(q: [*]const f32, keys: [*]const f32, values: [*]const f32, output: [*]f32, nh: usize, nkv: usize, hd: usize, sl: usize, scale: f32) void {
    for (0..nh) |h| {
        sdpaHead(q, keys, values, output, h, nh, nkv, hd, sl, scale);
    }
}

pub fn sdpaHead(q: [*]const f32, keys: [*]const f32, values: [*]const f32, output: [*]f32, h: usize, nh: usize, nkv: usize, hd: usize, sl: usize, scale: f32) void {
    const kvd = nkv * hd;
    const hpg = nh / nkv;
    const kvh = h / hpg;
    const q_base = h * hd;
    std.debug.assert(sl <= max_sdpa_seq_len);
    var scores_buf: [max_sdpa_seq_len]f32 = undefined;

    var q_cached: [max_head_dim]f32 = undefined;
    @memcpy(q_cached[0..hd], q[q_base..][0..hd]);

    for (0..sl) |t| {
        const k_base = t * kvd + kvh * hd;
        var acc: V8 = v8zero;
        var d: usize = 0;
        while (d + 8 <= hd) : (d += 8) {
            const qv: V8 = q_cached[d..][0..8].*;
            const kv: V8 = keys[k_base + d ..][0..8].*;
            acc = @mulAdd(V8, qv, kv, acc);
        }
        var dot = @reduce(.Add, acc);
        while (d < hd) : (d += 1) dot = @mulAdd(f32, q_cached[d], keys[k_base + d], dot);
        scores_buf[t] = dot * scale;
    }

    softmax(scores_buf[0..sl]);

    {
        var d: usize = 0;
        while (d + 8 <= hd) : (d += 8) {
            output[q_base + d ..][0..8].* = v8zero;
        }
        while (d < hd) : (d += 1) output[q_base + d] = 0;

        for (0..sl) |t| {
            const v_base = t * kvd + kvh * hd;
            const sv: V8 = @splat(scores_buf[t]);
            d = 0;
            while (d + 8 <= hd) : (d += 8) {
                const vv: V8 = values[v_base + d ..][0..8].*;
                const cur: V8 = output[q_base + d ..][0..8].*;
                output[q_base + d ..][0..8].* = @mulAdd(V8, sv, vv, cur);
            }
            while (d < hd) : (d += 1) {
                output[q_base + d] = @mulAdd(f32, scores_buf[t], values[v_base + d], output[q_base + d]);
            }
        }
    }
}

pub fn sdpaQuantHeads(q: [*]const f32, keys: [*]const u8, values: [*]const u8, output: [*]f32, nh: usize, nkv: usize, hd: usize, sl: usize, scale: f32, kv_type_k: KvQuantType, kv_type_v: KvQuantType) void {
    for (0..nh) |h| {
        sdpaQuantHead(q, keys, values, output, h, nh, nkv, hd, sl, scale, kv_type_k, kv_type_v);
    }
}

pub fn sdpaQuantHead(q: [*]const f32, keys: [*]const u8, values: [*]const u8, output: [*]f32, h: usize, nh: usize, nkv: usize, hd: usize, sl: usize, scale: f32, kv_type_k: KvQuantType, kv_type_v: KvQuantType) void {
    const kvd = nkv * hd;
    const hpg = nh / nkv;
    const kvh = h / hpg;
    const q_base = h * hd;
    std.debug.assert(sl <= max_sdpa_seq_len);
    var scores_buf: [max_sdpa_seq_len]f32 = undefined;

    var q_cached: [max_head_dim]f32 = undefined;
    @memcpy(q_cached[0..hd], q[q_base..][0..hd]);

    for (0..sl) |t| {
        const k_byte_off = kv_quant.kvByteOffset(kv_type_k, t * kvd + kvh * hd);
        scores_buf[t] = kv_quant.kvDot(q_cached[0..hd].ptr, keys + k_byte_off, hd, kv_type_k) * scale;
    }

    softmax(scores_buf[0..sl]);

    @memset(output[q_base..][0..hd], 0);
    for (0..sl) |t| {
        const v_byte_off = kv_quant.kvByteOffset(kv_type_v, t * kvd + kvh * hd);
        kv_quant.kvMulAccum(output + q_base, scores_buf[t], values + v_byte_off, hd, kv_type_v);
    }
}

pub fn sdpaQuantHeadsWithStats(q: [*]const f32, keys: [*]const u8, values: [*]const u8, output: [*]f32, nh: usize, nkv: usize, hd: usize, sl: usize, scale: f32, kv_type_k: KvQuantType, kv_type_v: KvQuantType, head_max: [*]f32, head_sum: [*]f32) void {
    for (0..nh) |h| {
        sdpaQuantHeadWithStats(q, keys, values, output, h, nh, nkv, hd, sl, scale, kv_type_k, kv_type_v, head_max, head_sum);
    }
}

pub fn sdpaQuantHeadWithStats(q: [*]const f32, keys: [*]const u8, values: [*]const u8, output: [*]f32, h: usize, nh: usize, nkv: usize, hd: usize, sl: usize, scale: f32, kv_type_k: KvQuantType, kv_type_v: KvQuantType, head_max: [*]f32, head_sum: [*]f32) void {
    const kvd = nkv * hd;
    const hpg = nh / nkv;
    const kvh = h / hpg;
    const q_base = h * hd;
    std.debug.assert(sl <= max_sdpa_seq_len);
    var scores_buf: [max_sdpa_seq_len]f32 = undefined;

    var q_cached: [max_head_dim]f32 = undefined;
    @memcpy(q_cached[0..hd], q[q_base..][0..hd]);

    for (0..sl) |t| {
        const k_byte_off = kv_quant.kvByteOffset(kv_type_k, t * kvd + kvh * hd);
        scores_buf[t] = kv_quant.kvDot(q_cached[0..hd].ptr, keys + k_byte_off, hd, kv_type_k) * scale;
    }

    const scores = scores_buf[0..sl];
    const stats = softmaxWithStats(scores);

    head_max[h] = stats.max_val;
    head_sum[h] = stats.sum_val;

    if (stats.sum_val > 0) {
        softmaxNormalize(scores, stats.sum_val);
    }

    @memset(output[q_base..][0..hd], 0);
    for (0..sl) |t| {
        const v_byte_off = kv_quant.kvByteOffset(kv_type_v, t * kvd + kvh * hd);
        kv_quant.kvMulAccum(output + q_base, scores_buf[t], values + v_byte_off, hd, kv_type_v);
    }
}

const SoftmaxStats = struct { max_val: f32, sum_val: f32 };

fn softmaxWithStats(scores: []f32) SoftmaxStats {
    const n = scores.len;
    if (n == 0) return .{ .max_val = 0, .sum_val = 0 };

    var max_acc: V8 = @splat(scores[0]);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const sv: V8 = scores[i..][0..8].*;
        max_acc = @max(max_acc, sv);
    }
    var max_val: f32 = @reduce(.Max, max_acc);
    while (i < n) : (i += 1) max_val = @max(max_val, scores[i]);

    const max_v: V8 = @splat(max_val);
    var sum_acc: V8 = v8zero;
    i = 0;
    while (i + 8 <= n) : (i += 8) {
        const sv: V8 = scores[i..][0..8].*;
        const ev = @exp(sv - max_v);
        scores[i..][0..8].* = ev;
        sum_acc += ev;
    }
    var sum_val: f32 = @reduce(.Add, sum_acc);
    while (i < n) : (i += 1) {
        scores[i] = @exp(scores[i] - max_val);
        sum_val += scores[i];
    }

    return .{ .max_val = max_val, .sum_val = sum_val };
}

fn softmaxNormalize(scores: []f32, sum_val: f32) void {
    const n = scores.len;
    const inv_sum = 1.0 / sum_val;
    const inv_v: V8 = @splat(inv_sum);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        scores[i..][0..8].* = @as(V8, scores[i..][0..8].*) * inv_v;
    }
    while (i < n) : (i += 1) scores[i] *= inv_sum;
}

fn softmax(scores: []f32) void {
    const stats = softmaxWithStats(scores);
    if (stats.sum_val == 0) return;
    softmaxNormalize(scores, stats.sum_val);
}

test "sdpa single head single position" {
    var q = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    var keys: [8]f32 = undefined;
    var values: [8]f32 = undefined;
    var k_new = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    var v_new = [_]f32{ 0.5, 0.6, 0.7, 0.8 };
    var output: [4]f32 = undefined;
    sdpa(&q, &keys, &values, &k_new, &v_new, &output, 1, 1, 4, 0, 1.0);
    for (0..4) |i| try std.testing.expectApproxEqAbs(v_new[i], output[i], 1e-5);
}

test "sdpa GQA two query heads one KV head" {
    var keys = [_]f32{0} ** 24;
    var values = [_]f32{0} ** 24;
    var output: [8]f32 = undefined;

    var k0 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    var v0 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    @memcpy(keys[0..4], &k0);
    @memcpy(values[0..4], &v0);

    var k1 = [_]f32{ 0.0, 0.0, 0.0, 1.0 };
    var v1 = [_]f32{ 0.0, 1.0, 0.0, 0.0 };
    @memcpy(keys[4..8], &k1);
    @memcpy(values[4..8], &v1);

    var q = [_]f32{ 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0 };
    sdpaHeads(&q, &keys, &values, &output, 2, 1, 4, 2, 1.0);

    const e = @exp(@as(f32, 1.0));
    const w0 = 1.0 / (1.0 + e);
    const w1 = e / (1.0 + e);
    try std.testing.expectApproxEqAbs(w0, output[0], 1e-4);
    try std.testing.expectApproxEqAbs(w1, output[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), output[2], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), output[3], 1e-4);
    try std.testing.expectApproxEqAbs(w0, output[4], 1e-4);
    try std.testing.expectApproxEqAbs(w1, output[5], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), output[6], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), output[7], 1e-4);
}

test "sdpa single head two positions" {
    var keys = [_]f32{0} ** 12;
    var values = [_]f32{0} ** 12;
    var output: [4]f32 = undefined;

    var k0 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    var v0 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    var q0 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    sdpa(&q0, &keys, &values, &k0, &v0, &output, 1, 1, 4, 0, 1.0);

    var k1 = [_]f32{ 0.0, 0.0, 0.0, 1.0 };
    var v1 = [_]f32{ 0.0, 1.0, 0.0, 0.0 };
    var q1 = [_]f32{ 0.0, 0.0, 0.0, 1.0 };
    sdpa(&q1, &keys, &values, &k1, &v1, &output, 1, 1, 4, 1, 1.0);

    const e = @exp(@as(f32, 1.0));
    const w0 = 1.0 / (1.0 + e);
    const w1 = e / (1.0 + e);
    try std.testing.expectApproxEqAbs(w0 * 1.0, output[0], 1e-4);
    try std.testing.expectApproxEqAbs(w1 * 1.0, output[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), output[2], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), output[3], 1e-4);
}

test "sdpa quantized f16 roundtrip" {
    const hd = 4;
    const kvd = hd;
    const max_sl = 4;
    const kv_bytes = comptime kv_quant.kvSliceBytes(.f16, max_sl * kvd);
    var keys_buf: [kv_bytes]u8 = .{0} ** kv_bytes;
    var vals_buf: [kv_bytes]u8 = .{0} ** kv_bytes;

    var q = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    var k_new = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    var v_new = [_]f32{ 0.5, 0.6, 0.7, 0.8 };
    var output: [4]f32 = undefined;

    kv_quant.kvStore(&keys_buf, &k_new, kvd, .f16);
    kv_quant.kvStore(&vals_buf, &v_new, kvd, .f16);

    sdpaQuantHeads(&q, &keys_buf, &vals_buf, &output, 1, 1, hd, 1, 1.0, .f16, .f16);

    for (0..4) |i| try std.testing.expectApproxEqAbs(v_new[i], output[i], 1e-3);
}

test "sdpaQuantHeadWithStats returns correct softmax stats" {
    const hd = 4;
    const nkv = 1;
    const nh = 2;
    const kvd = nkv * hd;
    const sl = 2;
    const kv_bytes = comptime kv_quant.kvSliceBytes(.f16, sl * kvd);
    var keys_buf: [kv_bytes]u8 = .{0} ** kv_bytes;
    var vals_buf: [kv_bytes]u8 = .{0} ** kv_bytes;

    const k0 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    const v0_ = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    kv_quant.kvStore(&keys_buf, &k0, kvd, .f16);
    kv_quant.kvStore(&vals_buf, &v0_, kvd, .f16);
    const k1 = [_]f32{ 0.0, 0.0, 0.0, 1.0 };
    const v1_ = [_]f32{ 0.0, 1.0, 0.0, 0.0 };
    const off1 = kv_quant.kvByteOffset(.f16, kvd);
    kv_quant.kvStore(keys_buf[off1..].ptr, &k1, kvd, .f16);
    kv_quant.kvStore(vals_buf[off1..].ptr, &v1_, kvd, .f16);

    var q = [_]f32{ 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 };
    var output: [8]f32 = undefined;
    var head_max: [2]f32 = undefined;
    var head_sum: [2]f32 = undefined;

    sdpaQuantHeadsWithStats(&q, &keys_buf, &vals_buf, &output, nh, nkv, hd, sl, 1.0, .f16, .f16, &head_max, &head_sum);

    try std.testing.expectApproxEqAbs(@as(f32, 1.0), head_max[0], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0 + @exp(@as(f32, -1.0))), head_sum[0], 0.01);

    try std.testing.expectApproxEqAbs(@as(f32, 1.0), head_max[1], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0 + @exp(@as(f32, -1.0))), head_sum[1], 0.01);

    const e = @exp(@as(f32, 1.0));
    const w0 = e / (1.0 + e);
    const w1_val = 1.0 / (1.0 + e);
    try std.testing.expectApproxEqAbs(w0, output[0], 0.01);
    try std.testing.expectApproxEqAbs(w1_val, output[1], 0.01);
}

test "sdpa exercises SIMD dot product path" {
    const hd = 16;
    var keys: [2 * hd]f32 = undefined;
    var values: [2 * hd]f32 = undefined;
    var output: [hd]f32 = undefined;

    var k_new0: [hd]f32 = .{0} ** hd;
    k_new0[0] = 1.0;
    var v_new0: [hd]f32 = undefined;
    for (&v_new0) |*v| v.* = 0.5;

    var q0: [hd]f32 = .{0} ** hd;
    q0[0] = 1.0;
    sdpa(&q0, &keys, &values, &k_new0, &v_new0, &output, 1, 1, hd, 0, 1.0);
    for (0..hd) |i| try std.testing.expectApproxEqAbs(@as(f32, 0.5), output[i], 1e-5);

    var k_new1: [hd]f32 = .{0} ** hd;
    k_new1[1] = 1.0;
    var v_new1: [hd]f32 = undefined;
    for (&v_new1) |*v| v.* = 0.25;

    var q1: [hd]f32 = .{0} ** hd;
    q1[1] = 1.0;
    sdpa(&q1, &keys, &values, &k_new1, &v_new1, &output, 1, 1, hd, 1, 1.0);

    const e = @exp(@as(f32, 1.0));
    const w0 = 1.0 / (1.0 + e);
    const w1 = e / (1.0 + e);
    const expected = w0 * 0.5 + w1 * 0.25;
    for (0..hd) |i| try std.testing.expectApproxEqAbs(expected, output[i], 1e-4);
}

const PagedKvView = @import("../../../kvcache/manager.zig").PagedKvView;

pub fn sdpaPagedHeads(q: [*]const f32, kv_view: PagedKvView, k_new: [*]const f32, v_new: [*]const f32, output: [*]f32, nh: usize, nkv: usize, hd: usize, scale: f32) void {
    const kvd = nkv * hd;
    const seq_len = kv_view.seq_len;

    const k_dst = kv_view.keyPtrMut(seq_len);
    const v_dst = kv_view.valuePtrMut(seq_len);
    @memcpy(k_dst[0..kvd], k_new[0..kvd]);
    @memcpy(v_dst[0..kvd], v_new[0..kvd]);

    const sl = seq_len + 1;

    for (0..nh) |h| {
        sdpaPagedHead(q, kv_view, output, h, nh, nkv, hd, sl, scale);
    }
}

pub fn sdpaPagedHead(q: [*]const f32, kv_view: PagedKvView, output: [*]f32, h: usize, nh: usize, nkv: usize, hd: usize, sl: usize, scale: f32) void {
    const kvd = nkv * hd;
    const hpg = nh / nkv;
    const kvh = h / hpg;
    const q_base = h * hd;
    const bs: usize = kv_view.block_size;
    std.debug.assert(sl <= max_sdpa_seq_len);
    var scores_buf: [max_sdpa_seq_len]f32 = undefined;

    var q_cached: [max_head_dim]f32 = undefined;
    @memcpy(q_cached[0..hd], q[q_base..][0..hd]);

    for (0..sl) |t| {
        const block_idx = t / bs;
        const pos_in_block = t % bs;
        const phys_id = kv_view.block_table[block_idx];
        const block_keys = kv_view.blocks[phys_id].keys;
        const k_base = pos_in_block * kvd + kvh * hd;

        var acc: V8 = v8zero;
        var d: usize = 0;
        while (d + 8 <= hd) : (d += 8) {
            const qv: V8 = q_cached[d..][0..8].*;
            const kv: V8 = block_keys[k_base + d ..][0..8].*;
            acc = @mulAdd(V8, qv, kv, acc);
        }
        var dot = @reduce(.Add, acc);
        while (d < hd) : (d += 1) dot = @mulAdd(f32, q_cached[d], block_keys[k_base + d], dot);
        scores_buf[t] = dot * scale;
    }

    softmax(scores_buf[0..sl]);

    {
        var d: usize = 0;
        while (d + 8 <= hd) : (d += 8) output[q_base + d ..][0..8].* = v8zero;
        while (d < hd) : (d += 1) output[q_base + d] = 0;

        for (0..sl) |t| {
            const block_idx = t / bs;
            const pos_in_block = t % bs;
            const phys_id = kv_view.block_table[block_idx];
            const block_values = kv_view.blocks[phys_id].values;
            const v_base = pos_in_block * kvd + kvh * hd;

            const sv: V8 = @splat(scores_buf[t]);
            d = 0;
            while (d + 8 <= hd) : (d += 8) {
                const vv: V8 = block_values[v_base + d ..][0..8].*;
                const cur: V8 = output[q_base + d ..][0..8].*;
                output[q_base + d ..][0..8].* = @mulAdd(V8, sv, vv, cur);
            }
            while (d < hd) : (d += 1) {
                output[q_base + d] = @mulAdd(f32, scores_buf[t], block_values[v_base + d], output[q_base + d]);
            }
        }
    }
}
