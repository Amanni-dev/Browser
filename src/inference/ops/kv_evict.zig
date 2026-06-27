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

pub const default_sink_size: usize = 4;
pub const default_recent_window: usize = 128;

const simd_width: usize = 8;
const V8 = @Vector(simd_width, f32);

pub fn scorePositions(k_cache: [*]const f32, scores: [*]f32, seq_len: usize, kv_dim: usize) void {
    for (0..seq_len) |pos| {
        const row = k_cache + pos * kv_dim;
        var acc: V8 = @splat(0.0);
        var i: usize = 0;

        while (i + simd_width <= kv_dim) : (i += simd_width) {
            const v: V8 = row[i..][0..simd_width].*;
            acc = @mulAdd(V8, v, v, acc);
        }

        var tail_sum: f32 = @reduce(.Add, acc);
        while (i < kv_dim) : (i += 1) {
            tail_sum = @mulAdd(f32, row[i], row[i], tail_sum);
        }

        scores[pos] = @sqrt(tail_sum);
    }
}

pub fn selectVictims(
    scores: [*]const f32,
    keep: [*]bool,
    seq_len: usize,
    budget: usize,
    sink_size: usize,
    recent_window: usize,
) usize {
    if (budget >= seq_len) {
        for (0..seq_len) |i| keep[i] = true;
        return seq_len;
    }

    const effective_sink = @min(sink_size, budget / 2);
    const max_recent = if (budget > effective_sink) budget - effective_sink else 0;
    const effective_recent = @min(@min(recent_window, max_recent), seq_len -| effective_sink);
    const protected = effective_sink + effective_recent;

    const middle_start = effective_sink;
    const middle_end = seq_len -| effective_recent;
    const middle_len = middle_end -| middle_start;
    const middle_budget = budget -| protected;

    for (0..seq_len) |i| {
        if (i < effective_sink or i >= seq_len - effective_recent) {
            keep[i] = true;
        } else {
            keep[i] = false;
        }
    }

    if (middle_len == 0 or middle_budget == 0) {
        return protected;
    }

    if (middle_budget >= middle_len) {
        for (middle_start..middle_end) |i| keep[i] = true;
        return protected + middle_len;
    }

    var lo: f32 = std.math.inf(f32);
    var hi: f32 = -std.math.inf(f32);
    for (middle_start..middle_end) |i| {
        lo = @min(lo, scores[i]);
        hi = @max(hi, scores[i]);
    }

    const max_iters: usize = 64;
    var threshold: f32 = lo;
    for (0..max_iters) |_| {
        const mid = (lo + hi) * 0.5;
        var count: usize = 0;
        for (middle_start..middle_end) |i| {
            if (scores[i] >= mid) count += 1;
        }
        if (count > middle_budget) {
            lo = mid;
        } else {
            hi = mid;
            threshold = mid;
        }
        if (hi - lo < 1e-10) break;
    }

    var kept: usize = 0;
    for (middle_start..middle_end) |i| {
        if (scores[i] >= threshold and kept < middle_budget) {
            keep[i] = true;
            kept += 1;
        }
    }

    return protected + kept;
}

pub fn compactCache(cache: [*]f32, keep: [*]const bool, seq_len: usize, dim: usize) usize {
    var write_pos: usize = 0;
    for (0..seq_len) |read_pos| {
        if (keep[read_pos]) {
            if (write_pos != read_pos) {
                const src = cache + read_pos * dim;
                const dst = cache + write_pos * dim;
                @memcpy(dst[0..dim], src[0..dim]);
            }
            write_pos += 1;
        }
    }
    return write_pos;
}

pub const TriCalibration = struct {
    q_center_norm: []const f32,
    q_center_phase: []const f32,
    q_expected_norm: []const f32,
    concentration: []const f32,
    rope_freqs: []const f32,
    n_bands: usize,
};

pub const compression_interval: usize = 128;

const n_offsets: usize = 16;

pub fn triScore(
    k_vec: [*]const f32,
    head_dim: usize,
    query_pos: usize,
    key_pos: usize,
    cal: TriCalibration,
) f32 {
    const n_bands = cal.n_bands;
    std.debug.assert(n_bands == head_dim / 2);

    var s_norm: f32 = 0;
    var s_trig_sum: f32 = 0;

    for (0..n_bands) |f| {
        const k_re = k_vec[2 * f];
        const k_im = k_vec[2 * f + 1];
        const k_norm = @sqrt(k_re * k_re + k_im * k_im);
        const k_phase = std.math.atan2(k_im, k_re);

        s_norm += (1.0 - cal.concentration[f]) * cal.q_expected_norm[f] * k_norm;

        const phi = cal.q_center_phase[f] - k_phase;
        const q_cn = cal.q_center_norm[f];
        const omega = cal.rope_freqs[f];

        var trig_acc: f32 = 0;
        const base_delta: f32 = @floatFromInt(query_pos -| key_pos);
        var offset: usize = 1;
        for (0..n_offsets) |_| {
            const delta = base_delta + @as(f32, @floatFromInt(offset));
            trig_acc += q_cn * k_norm * @cos(omega * delta + phi);
            offset *= 2;
        }
        s_trig_sum += trig_acc;
    }

    return s_trig_sum / @as(f32, @floatFromInt(n_offsets)) + s_norm;
}

pub fn scorePositionsTri(
    k_cache: [*]const f32,
    scores: [*]f32,
    seq_len: usize,
    head_dim: usize,
    n_kv_heads: usize,
    n_q_heads: usize,
    query_pos: usize,
    calibrations: []const TriCalibration,
    scratch: []f32,
) void {
    const kv_dim = n_kv_heads * head_dim;
    const heads_per_group = n_q_heads / n_kv_heads;

    for (0..n_q_heads) |qh| {
        const kvh = qh / heads_per_group;
        const cal = calibrations[qh];
        const head_scores = scratch[qh * seq_len ..][0..seq_len];

        for (0..seq_len) |pos| {
            const k_off = pos * kv_dim + kvh * head_dim;
            head_scores[pos] = triScore(k_cache + k_off, head_dim, query_pos, pos, cal);
        }

        var mean: f32 = 0;
        for (0..seq_len) |i| mean += head_scores[i];
        mean /= @as(f32, @floatFromInt(seq_len));

        var variance: f32 = 0;
        for (0..seq_len) |i| {
            const d = head_scores[i] - mean;
            variance += d * d;
        }
        const std_dev = @sqrt(variance / @as(f32, @floatFromInt(seq_len)) + 1e-8);
        const inv_std = 1.0 / std_dev;
        for (0..seq_len) |i| head_scores[i] = (head_scores[i] - mean) * inv_std;
    }

    for (0..seq_len) |pos| {
        var max_score: f32 = scratch[pos];
        for (1..n_q_heads) |qh| {
            max_score = @max(max_score, scratch[qh * seq_len + pos]);
        }
        scores[pos] = max_score;
    }
}

pub fn ropeFrequencies(allocator: std.mem.Allocator, head_dim: usize, theta: f32) ![]f32 {
    const n_bands = head_dim / 2;
    const freqs = try allocator.alloc(f32, n_bands);
    const inv_dim: f32 = 1.0 / @as(f32, @floatFromInt(head_dim));
    for (0..n_bands) |f| {
        const exp = @as(f32, @floatFromInt(2 * f)) * inv_dim;
        freqs[f] = 1.0 / std.math.pow(f32, theta, exp);
    }
    return freqs;
}

test "scorePositions computes L2 norms" {
    const k_cache = [_]f32{
        1, 0, 0,
        0, 3, 4,
        1, 1, 1,
        2, 0, 0,
    };
    var scores: [4]f32 = undefined;
    scorePositions(&k_cache, &scores, 4, 3);

    const tolerance: f32 = 1e-5;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), scores[0], tolerance);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), scores[1], tolerance);
    try std.testing.expectApproxEqAbs(@sqrt(@as(f32, 3.0)), scores[2], tolerance);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), scores[3], tolerance);
}

test "selectVictims preserves sinks and recent window" {
    const scores = [_]f32{ 10, 10, 1, 2, 9, 3, 1, 10, 10, 10 };
    var keep: [10]bool = undefined;

    const kept = selectVictims(&scores, &keep, 10, 6, 2, 3);
    try std.testing.expectEqual(@as(usize, 6), kept);

    try std.testing.expect(keep[0]);
    try std.testing.expect(keep[1]);

    try std.testing.expect(keep[7]);
    try std.testing.expect(keep[8]);
    try std.testing.expect(keep[9]);

    try std.testing.expect(keep[4]);

    try std.testing.expect(!keep[2]);
    try std.testing.expect(!keep[3]);
    try std.testing.expect(!keep[5]);
    try std.testing.expect(!keep[6]);
}

test "compactCache removes evicted positions" {
    var cache = [_]f32{
        1, 2,
        3, 4,
        5, 6,
        7, 8,
    };
    const keep = [_]bool{ true, false, true, false };

    const new_len = compactCache(&cache, &keep, 4, 2);
    try std.testing.expectEqual(@as(usize, 2), new_len);

    try std.testing.expectApproxEqAbs(@as(f32, 1.0), cache[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), cache[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), cache[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), cache[3], 1e-6);
}

test "triScore returns finite value with mock calibration" {
    const q_cn = [_]f32{ 1.0, 0.5 };
    const q_cp = [_]f32{ 0.0, 0.0 };
    const q_en = [_]f32{ 1.0, 1.0 };
    const conc = [_]f32{ 0.8, 0.2 };
    const freqs = [_]f32{ 1.0, 0.01 };
    const cal = TriCalibration{
        .q_center_norm = &q_cn,
        .q_center_phase = &q_cp,
        .q_expected_norm = &q_en,
        .concentration = &conc,
        .rope_freqs = &freqs,
        .n_bands = 2,
    };
    const k = [_]f32{ 1.0, 0.0, 0.5, 0.5 };
    const score = triScore(&k, 4, 100, 50, cal);
    try std.testing.expect(std.math.isFinite(score));
    try std.testing.expect(score != 0.0);
}

test "ropeFrequencies produces decreasing values" {
    const freqs = try ropeFrequencies(std.testing.allocator, 8, 10000.0);
    defer std.testing.allocator.free(freqs);
    try std.testing.expectEqual(@as(usize, 4), freqs.len);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), freqs[0], 1e-5);
    for (1..freqs.len) |i| {
        try std.testing.expect(freqs[i] < freqs[i - 1]);
    }
}
