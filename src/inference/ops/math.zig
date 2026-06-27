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

pub const sqrt_2_over_pi: f32 = 0.7978845608028654;
pub const gelu_coeff: f32 = 0.044715;
const softplus_threshold: f32 = 20.0;
pub const gelu_clamp_hi: f32 = 10.0;
pub const gelu_clamp_lo: f32 = -10.0;
const max_top_k: usize = 1024;
const nucleus_max_candidates: usize = 1024;
const max_top_logprobs: usize = 20;

inline fn simdMaxF32(buf: []const f32) f32 {
    const V8 = @Vector(8, f32);
    var max_v: V8 = @splat(-std.math.inf(f32));
    var i: usize = 0;
    while (i + 8 <= buf.len) : (i += 8) {
        max_v = @max(max_v, @as(V8, buf[i..][0..8].*));
    }
    var m = @reduce(.Max, max_v);
    while (i < buf.len) : (i += 1) m = @max(m, buf[i]);
    return m;
}

pub fn argmax(buf: []const f32) u32 {
    const best_val = simdMaxF32(buf);
    for (buf, 0..) |v, idx| {
        if (v >= best_val) return @intCast(idx);
    }
    return 0;
}

pub fn topKExperts(
    scores: []const f32,
    k: usize,
    out_indices: []usize,
    out_scores: []f32,
) void {
    std.debug.assert(k > 0);
    std.debug.assert(out_indices.len >= k);
    std.debug.assert(out_scores.len >= k);
    for (0..k) |i| {
        out_scores[i] = -std.math.inf(f32);
        out_indices[i] = 0;
    }
    var min_idx: usize = 0;
    var min_val = out_scores[0];
    for (scores, 0..) |score, i| {
        if (score > min_val) {
            out_scores[min_idx] = score;
            out_indices[min_idx] = i;
            min_idx = 0;
            min_val = out_scores[0];
            for (1..k) |j| {
                if (out_scores[j] < min_val) {
                    min_val = out_scores[j];
                    min_idx = j;
                }
            }
        }
    }
}

pub inline fn softplus(x: f32) f32 {
    return if (x > softplus_threshold) x else @log(1.0 + @exp(x));
}

pub inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

pub inline fn silu(x: f32) f32 {
    return x * sigmoid(x);
}

pub fn applyReluSquared(x: []f32) void {
    const V8 = @Vector(8, f32);
    const zero: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const v: V8 = x[i..][0..8].*;
        const r = @max(v, zero);
        x[i..][0..8].* = r * r;
    }
    while (i < x.len) : (i += 1) {
        const v = @max(x[i], 0.0);
        x[i] = v * v;
    }
}

pub fn applyGelu(x: []f32) void {
    const V8 = @Vector(8, f32);
    const half: V8 = @splat(0.5);
    const one: V8 = @splat(1.0);
    const two: V8 = @splat(2.0);
    const coeff_v: V8 = @splat(gelu_coeff);
    const s2p_v: V8 = @splat(sqrt_2_over_pi);
    const clamp_hi: V8 = @splat(gelu_clamp_hi);
    const clamp_lo: V8 = @splat(gelu_clamp_lo);

    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const a: V8 = x[i..][0..8].*;
        const inner = s2p_v * @mulAdd(V8, coeff_v * a * a, a, a);
        const clamped = @min(clamp_hi, @max(clamp_lo, inner));
        const e2 = @exp(two * clamped);
        x[i..][0..8].* = half * a * (one + (e2 - one) / (e2 + one));
    }
    while (i < x.len) : (i += 1) {
        const a = x[i];
        const inner = sqrt_2_over_pi * @mulAdd(f32, gelu_coeff * a * a, a, a);
        const clamped = @min(gelu_clamp_hi, @max(gelu_clamp_lo, inner));
        const e2 = @exp(2.0 * clamped);
        x[i] = 0.5 * a * (1.0 + (e2 - 1.0) / (e2 + 1.0));
    }
}

pub fn applyRepeatPenalty(logits: []f32, recent_ids: []const u32, penalty: f32) void {
    std.debug.assert(penalty > 0);
    for (recent_ids) |tok_id| {
        if (tok_id < logits.len) {
            if (logits[tok_id] > 0) {
                logits[tok_id] /= penalty;
            } else {
                logits[tok_id] *= penalty;
            }
        }
    }
}

pub fn applyLogitBias(logits: []f32, ids: []const u32, biases: []const f32, count: u32) void {
    for (0..count) |i| {
        if (ids[i] < logits.len) logits[ids[i]] += biases[i];
    }
}

pub fn applyDry(logits: []f32, recent_ids: []const u32, multiplier: f32, allowed_length: u32) void {
    if (multiplier <= 0 or recent_ids.len < allowed_length + 1) return;
    const n = recent_ids.len;
    const al: usize = allowed_length;

    for (0..n - al) |search_pos| {
        var match_len: usize = 0;
        var j: usize = 0;
        while (j < al and search_pos + j < n) : (j += 1) {
            const tail_idx = n - al + j;
            if (recent_ids[search_pos + j] != recent_ids[tail_idx]) break;
            match_len += 1;
        }
        if (match_len < al) continue;

        const continuation_pos = search_pos + match_len;
        if (continuation_pos >= n) continue;
        const tid = recent_ids[continuation_pos];
        if (tid < logits.len and logits[tid] != -std.math.inf(f32)) {
            const penalty = multiplier * @as(f32, @floatFromInt(@as(u32, @intCast(match_len))));
            logits[tid] -= penalty;
        }
    }
}

pub fn applyPenalties(logits: []f32, gen_tokens: []const u32, frequency_penalty: f32, presence_penalty: f32) void {
    if (frequency_penalty == 0 and presence_penalty == 0) return;
    if (gen_tokens.len == 0) return;

    var seen: [256]u32 = undefined;
    var n_seen: usize = 0;
    for (gen_tokens) |tid| {
        if (tid >= logits.len) continue;
        if (frequency_penalty != 0) logits[tid] -= frequency_penalty;
        if (presence_penalty != 0) {
            var found = false;
            for (seen[0..n_seen]) |s| {
                if (s == tid) {
                    found = true;
                    break;
                }
            }
            if (!found and n_seen < 256) {
                seen[n_seen] = tid;
                n_seen += 1;
                logits[tid] -= presence_penalty;
            }
        }
    }
}

pub fn tokenLogProb(logits: []const f32, token_id: u32) f32 {
    if (token_id >= logits.len) return -std.math.inf(f32);
    const V8 = @Vector(8, f32);
    const n = logits.len;
    const max_val = simdMaxF32(logits);
    const log_sum: f32 = blk: {
        const max_v: V8 = @splat(max_val);
        var sum_v: V8 = @splat(@as(f32, 0.0));
        var si: usize = 0;
        while (si + 8 <= n) : (si += 8) {
            sum_v += @exp(@as(V8, logits[si..][0..8].*) - max_v);
        }
        var s = @reduce(.Add, sum_v);
        while (si < n) : (si += 1) s += @exp(logits[si] - max_val);
        break :blk s;
    };
    return (logits[token_id] - max_val) - @log(log_sum);
}

pub fn topLogProbs(logits: []const f32, n: u32, out_ids: []u32, out_logprobs: []f32) u32 {
    const V8 = @Vector(8, f32);
    const limit = @min(n, @min(@as(u32, max_top_logprobs), @as(u32, @intCast(out_ids.len))));
    if (limit == 0) return 0;
    const len = logits.len;

    const max_val = simdMaxF32(logits);
    const log_norm: f32 = blk: {
        const max_v: V8 = @splat(max_val);
        var sum_v: V8 = @splat(@as(f32, 0.0));
        var si: usize = 0;
        while (si + 8 <= len) : (si += 8) {
            sum_v += @exp(@as(V8, logits[si..][0..8].*) - max_v);
        }
        var s = @reduce(.Add, sum_v);
        while (si < len) : (si += 1) s += @exp(logits[si] - max_val);
        break :blk @log(s);
    };

    var top_vals: [max_top_logprobs]f32 = .{-std.math.inf(f32)} ** max_top_logprobs;
    var top_ids: [max_top_logprobs]u32 = .{0} ** max_top_logprobs;
    var mi: usize = 0;

    for (logits, 0..) |v, i| {
        if (v > top_vals[mi]) {
            top_vals[mi] = v;
            top_ids[mi] = @intCast(i);
            mi = 0;
            for (1..limit) |j| {
                if (top_vals[j] < top_vals[mi]) mi = j;
            }
        }
    }

    for (0..limit) |i| {
        out_ids[i] = top_ids[i];
        out_logprobs[i] = (top_vals[i] - max_val) - log_norm;
    }
    return limit;
}

pub fn applyMinP(logits: []f32, min_p: f32) void {
    if (min_p <= 0 or min_p >= 1.0) return;
    const V8 = @Vector(8, f32);
    const n = logits.len;
    const neg_inf = -std.math.inf(f32);

    const max_val = simdMaxF32(logits);
    const log_threshold = max_val + @log(min_p);

    const thresh_v: V8 = @splat(log_threshold);
    const neg_inf_v: V8 = @splat(neg_inf);
    var si: usize = 0;
    while (si + 8 <= n) : (si += 8) {
        const chunk: V8 = logits[si..][0..8].*;
        logits[si..][0..8].* = @select(f32, chunk < thresh_v, neg_inf_v, chunk);
    }
    while (si < n) : (si += 1) {
        if (logits[si] < log_threshold) logits[si] = neg_inf;
    }
}

pub fn applyXtc(logits: []f32, xtc_probability: f32, xtc_threshold: f32, rng: std.Random) void {
    if (xtc_probability <= 0 or xtc_threshold <= 0) return;
    if (rng.float(f32) > xtc_probability) return;

    const n = logits.len;
    const neg_inf = -std.math.inf(f32);

    const max_val = simdMaxF32(logits);
    const log_threshold = max_val + @log(xtc_threshold);

    var prev_above: ?usize = null;
    for (0..n) |i| {
        if (logits[i] >= log_threshold) {
            if (prev_above) |prev| logits[prev] = neg_inf;
            prev_above = i;
        }
    }
}

pub fn sampleMirostat(logits: []f32, tau: f32, eta: f32, mu: *f32, temperature: f32, rng: std.Random) u32 {
    const V8 = @Vector(8, f32);
    const n = logits.len;
    if (n == 0) return 0;

    if (temperature > 0 and temperature != 1.0) {
        const inv_temp = 1.0 / temperature;
        const inv_v: V8 = @splat(inv_temp);
        var si: usize = 0;
        while (si + 8 <= n) : (si += 8) {
            logits[si..][0..8].* = @as(V8, logits[si..][0..8].*) * inv_v;
        }
        while (si < n) : (si += 1) logits[si] *= inv_temp;
    }

    const max_val = simdMaxF32(logits);
    var sum_exp: f32 = 0;
    {
        const max_v: V8 = @splat(max_val);
        var sum_v: V8 = @splat(@as(f32, 0.0));
        var si: usize = 0;
        while (si + 8 <= n) : (si += 8) {
            const exp_v = @exp(@as(V8, logits[si..][0..8].*) - max_v);
            logits[si..][0..8].* = exp_v;
            sum_v += exp_v;
        }
        sum_exp = @reduce(.Add, sum_v);
        while (si < n) : (si += 1) {
            logits[si] = @exp(logits[si] - max_val);
            sum_exp += logits[si];
        }
    }
    if (sum_exp > 0) {
        const inv_sum = 1.0 / sum_exp;
        const inv_v: V8 = @splat(inv_sum);
        var si: usize = 0;
        while (si + 8 <= n) : (si += 8) {
            logits[si..][0..8].* = @as(V8, logits[si..][0..8].*) * inv_v;
        }
        while (si < n) : (si += 1) logits[si] *= inv_sum;
    }

    const surprise_threshold = mu.*;
    const min_prob = @exp(-surprise_threshold);
    {
        const min_v: V8 = @splat(min_prob);
        const zero_v: V8 = @splat(@as(f32, 0.0));
        var si: usize = 0;
        while (si + 8 <= n) : (si += 8) {
            const chunk: V8 = logits[si..][0..8].*;
            logits[si..][0..8].* = @select(f32, chunk < min_v, zero_v, chunk);
        }
        while (si < n) : (si += 1) {
            if (logits[si] < min_prob) logits[si] = 0;
        }
    }

    var new_sum: f32 = 0;
    {
        var sum_v: V8 = @splat(@as(f32, 0.0));
        var si: usize = 0;
        while (si + 8 <= n) : (si += 8) {
            sum_v += @as(V8, logits[si..][0..8].*);
        }
        new_sum = @reduce(.Add, sum_v);
        while (si < n) : (si += 1) new_sum += logits[si];
    }
    if (new_sum > 0) {
        const inv = 1.0 / new_sum;
        const inv_v: V8 = @splat(inv);
        var si: usize = 0;
        while (si + 8 <= n) : (si += 8) {
            logits[si..][0..8].* = @as(V8, logits[si..][0..8].*) * inv_v;
        }
        while (si < n) : (si += 1) logits[si] *= inv;
    }

    var r = rng.float(f32);
    var chosen: u32 = 0;
    for (0..n) |i| {
        r -= logits[i];
        if (r <= 0) {
            chosen = @intCast(i);
            break;
        }
    }

    const chosen_p = logits[chosen];
    const chosen_surprise = -@log(if (chosen_p > 1e-10) chosen_p else 1e-10);
    mu.* -= eta * (chosen_surprise - tau);

    return chosen;
}

pub fn sampleToken(logits: []f32, temperature: f32, top_k: u32, top_p: f32, rng: std.Random) u32 {
    if (temperature == 0) return argmax(logits);

    const V8 = @Vector(8, f32);
    const n = logits.len;
    const neg_inf = -std.math.inf(f32);

    {
        const inv_temp = 1.0 / temperature;
        const inv_v: V8 = @splat(inv_temp);
        var si: usize = 0;
        while (si + 8 <= n) : (si += 8) {
            logits[si..][0..8].* = @as(V8, logits[si..][0..8].*) * inv_v;
        }
        while (si < n) : (si += 1) logits[si] *= inv_temp;
    }

    if (top_k > 0 and top_k < n) {
        const k: usize = top_k;
        var top_buf: [max_top_k]f32 = undefined;
        const buf_k = @min(k, max_top_k);
        for (0..buf_k) |i| top_buf[i] = neg_inf;
        var mi: usize = 0;

        for (logits) |v| {
            if (v > top_buf[mi]) {
                top_buf[mi] = v;
                mi = 0;
                for (1..buf_k) |j| {
                    if (top_buf[j] < top_buf[mi]) mi = j;
                }
            }
        }
        const top_min = top_buf[mi];
        const min_v: V8 = @splat(top_min);
        const neg_inf_v: V8 = @splat(neg_inf);
        {
            var si: usize = 0;
            while (si + 8 <= n) : (si += 8) {
                const chunk: V8 = logits[si..][0..8].*;
                logits[si..][0..8].* = @select(f32, chunk < min_v, neg_inf_v, chunk);
            }
            while (si < n) : (si += 1) {
                if (logits[si] < top_min) logits[si] = neg_inf;
            }
        }
    }

    const max_val = simdMaxF32(logits);
    var sum: f32 = 0;
    {
        const max_v: V8 = @splat(max_val);
        const neg_inf_v: V8 = @splat(neg_inf);
        const zero_v: V8 = @splat(0.0);
        var sum_v: V8 = zero_v;
        var si: usize = 0;
        while (si + 8 <= n) : (si += 8) {
            const chunk: V8 = logits[si..][0..8].*;
            const is_neginf = chunk == neg_inf_v;
            const exp_vals = @exp(chunk - max_v);
            const result = @select(f32, is_neginf, zero_v, exp_vals);
            logits[si..][0..8].* = result;
            sum_v += result;
        }
        sum = @reduce(.Add, sum_v);
        while (si < n) : (si += 1) {
            logits[si] = if (logits[si] == neg_inf) 0 else @exp(logits[si] - max_val);
            sum += logits[si];
        }
    }

    if (top_p < 1.0 and top_p > 0.0) {
        var top_vals: [nucleus_max_candidates]f32 = undefined;
        var n_top: usize = 0;
        var mi2: usize = 0;

        for (logits) |v| {
            if (v <= 0) continue;
            if (n_top < nucleus_max_candidates) {
                top_vals[n_top] = v;
                n_top += 1;
                if (n_top == nucleus_max_candidates) {
                    for (1..nucleus_max_candidates) |j| {
                        if (top_vals[j] < top_vals[mi2]) mi2 = j;
                    }
                }
            } else if (v > top_vals[mi2]) {
                top_vals[mi2] = v;
                mi2 = 0;
                for (1..nucleus_max_candidates) |j| {
                    if (top_vals[j] < top_vals[mi2]) mi2 = j;
                }
            }
        }

        std.mem.sort(f32, top_vals[0..n_top], {}, std.sort.desc(f32));

        var cumsum: f32 = 0;
        var threshold: f32 = 0;
        for (top_vals[0..n_top]) |v| {
            cumsum += v;
            if (cumsum >= top_p * sum) {
                threshold = v;
                break;
            }
        }

        sum = 0;
        {
            const thresh_v: V8 = @splat(threshold);
            const zero_v: V8 = @splat(0.0);
            var sum_v: V8 = zero_v;
            var si: usize = 0;
            while (si + 8 <= n) : (si += 8) {
                const chunk: V8 = logits[si..][0..8].*;
                const keep = chunk >= thresh_v;
                const result = @select(f32, keep, chunk, zero_v);
                logits[si..][0..8].* = result;
                sum_v += result;
            }
            sum = @reduce(.Add, sum_v);
            while (si < n) : (si += 1) {
                if (logits[si] < threshold) {
                    logits[si] = 0;
                } else {
                    sum += logits[si];
                }
            }
        }
    }

    var cumulative: f32 = 0;
    const sample_threshold = rng.float(f32) * sum;
    for (logits, 0..) |p, i| {
        cumulative += p;
        if (sample_threshold < cumulative) return @intCast(i);
    }
    return @intCast(n - 1);
}

test "argmax basic" {
    const buf = [_]f32{ 1.0, 3.0, 2.0, 0.5 };
    try std.testing.expectEqual(@as(u32, 1), argmax(&buf));
}

test "argmax single element" {
    const buf = [_]f32{42.0};
    try std.testing.expectEqual(@as(u32, 0), argmax(&buf));
}

test "topKExperts basic" {
    const scores = [_]f32{ 0.1, 0.9, 0.5, 0.3, 0.7, 0.2 };
    var indices: [8]usize = undefined;
    var values: [8]f32 = undefined;
    topKExperts(&scores, 3, indices[0..3], values[0..3]);

    var found = [_]bool{false} ** 6;
    for (0..3) |i| {
        found[indices[i]] = true;
        try std.testing.expectApproxEqAbs(scores[indices[i]], values[i], 1e-6);
    }
    try std.testing.expect(found[1]);
    try std.testing.expect(found[4]);
    try std.testing.expect(found[2]);
    try std.testing.expect(!found[0]);
    try std.testing.expect(!found[3]);
    try std.testing.expect(!found[5]);
}

test "topKExperts single" {
    const scores = [_]f32{ 0.3, 0.1, 0.7 };
    var indices: [1]usize = undefined;
    var values: [1]f32 = undefined;
    topKExperts(&scores, 1, &indices, &values);
    try std.testing.expectEqual(@as(usize, 2), indices[0]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.7), values[0], 0.001);
}

test "softplus" {
    try std.testing.expectApproxEqAbs(@as(f32, 0.6931), softplus(0.0), 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), softplus(10.0), 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 100.0), softplus(100.0), 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 20.0), softplus(softplus_threshold), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 19.0), softplus(19.0), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.3133), softplus(-1.0), 0.001);
}

test "sigmoid" {
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), sigmoid(0.0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.9999546), sigmoid(10.0), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 4.5397868e-5), sigmoid(-10.0), 1e-5);
}

test "applyReluSquared" {
    var buf = [_]f32{ -2.0, 0.0, 3.0, -1.0, 0.5, 4.0, -0.1, 2.0, 1.0 };
    applyReluSquared(&buf);
    try std.testing.expectEqual(@as(f32, 0.0), buf[0]);
    try std.testing.expectEqual(@as(f32, 0.0), buf[3]);
    try std.testing.expectEqual(@as(f32, 0.0), buf[6]);
    try std.testing.expectEqual(@as(f32, 0.0), buf[1]);
    try std.testing.expectEqual(@as(f32, 9.0), buf[2]);
    try std.testing.expectEqual(@as(f32, 0.25), buf[4]);
    try std.testing.expectEqual(@as(f32, 16.0), buf[5]);
}

test "applyGelu" {
    var buf = [_]f32{ 0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 3.0, -3.0, 1.5 };
    applyGelu(&buf);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), buf[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8412), buf[1], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, -0.1588), buf[2], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 1.9546), buf[3], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, -0.0454), buf[4], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, -0.00436), buf[8], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 1.3990), buf[9], 0.001);
}

test "sampleToken greedy" {
    var logits = [_]f32{ 1.0, 5.0, 2.0, 0.5 };
    var prng = std.Random.DefaultPrng.init(42);
    try std.testing.expectEqual(@as(u32, 1), sampleToken(&logits, 0, 0, 1.0, prng.random()));
}

test "sampleToken deterministic with seed" {
    var logits1 = [_]f32{ 1.0, 2.0, 3.0, 2.0 };
    var logits2 = [_]f32{ 1.0, 2.0, 3.0, 2.0 };
    var prng1 = std.Random.DefaultPrng.init(123);
    var prng2 = std.Random.DefaultPrng.init(123);
    const result1 = sampleToken(&logits1, 1.0, 0, 1.0, prng1.random());
    const result2 = sampleToken(&logits2, 1.0, 0, 1.0, prng2.random());
    try std.testing.expectEqual(result1, result2);
    try std.testing.expect(result1 < 4);
}

test "sampleToken top_k filters" {
    var seen = [_]bool{false} ** 4;
    for (0..100) |seed| {
        var l = [_]f32{ 0.1, 3.0, 0.2, 2.5 };
        var p = std.Random.DefaultPrng.init(seed);
        seen[sampleToken(&l, 1.0, 2, 1.0, p.random())] = true;
    }
    try std.testing.expect(!seen[0]);
    try std.testing.expect(seen[1]);
    try std.testing.expect(!seen[2]);
    try std.testing.expect(seen[3]);
}

test "sampleToken top_p nucleus sampling" {
    var seen = [_]bool{false} ** 4;
    for (0..50) |seed| {
        var l = [_]f32{ 0.1, 5.0, 0.2, 0.3 };
        var p = std.Random.DefaultPrng.init(seed);
        seen[sampleToken(&l, 1.0, 0, 0.5, p.random())] = true;
    }
    try std.testing.expect(seen[1]);
    try std.testing.expect(!seen[0]);
    try std.testing.expect(!seen[2]);
    try std.testing.expect(!seen[3]);
}

test "sampleToken top_p allows multiple tokens" {
    var seen = [_]bool{false} ** 4;
    for (0..200) |seed| {
        var l = [_]f32{ 2.0, 2.1, 2.0, 2.1 };
        var p = std.Random.DefaultPrng.init(seed);
        seen[sampleToken(&l, 1.0, 0, 0.9, p.random())] = true;
    }
    var count: usize = 0;
    for (seen) |s| if (s) {
        count += 1;
    };
    try std.testing.expect(count >= 3);
}

test "applyRepeatPenalty positive logits divided" {
    var logits = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const recent = [_]u32{ 1, 3 };
    applyRepeatPenalty(&logits, &recent, 2.0);
    try std.testing.expectEqual(@as(f32, 1.0), logits[0]);
    try std.testing.expectEqual(@as(f32, 3.0), logits[2]);
    try std.testing.expectEqual(@as(f32, 1.0), logits[1]);
    try std.testing.expectEqual(@as(f32, 2.0), logits[3]);
}

test "applyRepeatPenalty negative logits multiplied" {
    var logits = [_]f32{ -1.0, 2.0, -3.0 };
    const recent = [_]u32{ 0, 2 };
    applyRepeatPenalty(&logits, &recent, 1.5);
    try std.testing.expectApproxEqAbs(@as(f32, -1.5), logits[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -4.5), logits[2], 1e-6);
    try std.testing.expectEqual(@as(f32, 2.0), logits[1]);
}

test "applyRepeatPenalty no-op at 1.0" {
    var logits = [_]f32{ 1.0, -2.0, 3.0 };
    const original = [_]f32{ 1.0, -2.0, 3.0 };
    const recent = [_]u32{ 0, 1, 2 };
    applyRepeatPenalty(&logits, &recent, 1.0);
    for (0..3) |i| {
        try std.testing.expectEqual(original[i], logits[i]);
    }
}

test "applyRepeatPenalty out-of-range token ignored" {
    var logits = [_]f32{ 1.0, 2.0 };
    const recent = [_]u32{ 0, 999 };
    applyRepeatPenalty(&logits, &recent, 2.0);
    try std.testing.expectEqual(@as(f32, 0.5), logits[0]);
    try std.testing.expectEqual(@as(f32, 2.0), logits[1]);
}

test "topKExperts bias-corrected selection vs raw weighting" {
    const raw_sigmoid = [_]f32{ 0.3, 0.7, 0.1, 0.6, 0.2 };
    const bias = [_]f32{ 0.0, 0.0, 0.9, 0.0, 0.0 };

    var biased: [5]f32 = undefined;
    for (0..5) |i| biased[i] = raw_sigmoid[i] + bias[i];

    var top_idx: [2]usize = undefined;
    var top_unused: [2]f32 = undefined;
    topKExperts(&biased, 2, &top_idx, &top_unused);

    var selected = [_]bool{false} ** 5;
    for (0..2) |i| selected[top_idx[i]] = true;
    try std.testing.expect(selected[2]);
    try std.testing.expect(selected[1]);

    var raw_weights: [2]f32 = undefined;
    for (0..2) |i| raw_weights[i] = raw_sigmoid[top_idx[i]];

    for (0..2) |i| {
        if (top_idx[i] == 2)
            try std.testing.expectApproxEqAbs(@as(f32, 0.1), raw_weights[i], 1e-6);
        if (top_idx[i] == 1)
            try std.testing.expectApproxEqAbs(@as(f32, 0.7), raw_weights[i], 1e-6);
    }

    var sum: f32 = 0;
    for (0..2) |i| sum += raw_weights[i];
    for (0..2) |i| raw_weights[i] /= sum;
    var weight_sum: f32 = 0;
    for (0..2) |i| weight_sum += raw_weights[i];
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), weight_sum, 1e-5);
}

test "topKExperts duplicate scores tie breaking" {
    const scores = [_]f32{ 0.5, 0.5, 0.1 };
    var indices: [1]usize = undefined;
    var values: [1]f32 = undefined;
    topKExperts(&scores, 1, &indices, &values);
    try std.testing.expectEqual(@as(usize, 0), indices[0]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), values[0], 1e-6);
}

test "topKExperts k equals n" {
    const scores = [_]f32{ 0.3, 0.1, 0.7 };
    var indices: [3]usize = undefined;
    var values: [3]f32 = undefined;
    topKExperts(&scores, 3, &indices, &values);
    var found = [_]bool{false} ** 3;
    for (0..3) |i| {
        found[indices[i]] = true;
        try std.testing.expectApproxEqAbs(scores[indices[i]], values[i], 1e-6);
    }
    try std.testing.expect(found[0]);
    try std.testing.expect(found[1]);
    try std.testing.expect(found[2]);
}

test "topKExperts negative scores" {
    const scores = [_]f32{ -0.5, -0.1, -0.9, -0.3 };
    var indices: [2]usize = undefined;
    var values: [2]f32 = undefined;
    topKExperts(&scores, 2, &indices, &values);
    var found = [_]bool{false} ** 4;
    for (0..2) |i| found[indices[i]] = true;
    try std.testing.expect(found[1]);
    try std.testing.expect(found[3]);
}

test "argmax all equal returns first" {
    const buf = [_]f32{ 5.0, 5.0, 5.0, 5.0 };
    try std.testing.expectEqual(@as(u32, 0), argmax(&buf));
}

test "argmax negative values" {
    const buf = [_]f32{ -10.0, -5.0, -20.0, -1.0 };
    try std.testing.expectEqual(@as(u32, 3), argmax(&buf));
}

test "argmax with inf" {
    const buf = [_]f32{ 1.0, std.math.inf(f32), 2.0, 0.5 };
    try std.testing.expectEqual(@as(u32, 1), argmax(&buf));
}

test "argmax with negative inf" {
    const buf = [_]f32{ -std.math.inf(f32), -1.0, -std.math.inf(f32) };
    try std.testing.expectEqual(@as(u32, 1), argmax(&buf));
}

test "argmax exercises SIMD path" {
    const buf = [_]f32{ 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 9.9, 1.5, 1.6 };
    try std.testing.expectEqual(@as(u32, 13), argmax(&buf));
}

test "sigmoid symmetry" {
    const x: f32 = 3.7;
    const pos = sigmoid(x);
    const neg = sigmoid(-x);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), pos + neg, 1e-6);
}

test "applyGelu extreme values clamped" {
    var buf = [_]f32{ 100.0, -100.0 };
    applyGelu(&buf);
    try std.testing.expectApproxEqAbs(@as(f32, 100.0), buf[0], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), buf[1], 0.01);
}

test "applyPenalties frequency" {
    var logits = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const tokens = [_]u32{ 1, 1, 2 };
    applyPenalties(&logits, &tokens, 0.5, 0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), logits[0], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), logits[1], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), logits[2], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), logits[3], 0.001);
}

test "applyPenalties presence" {
    var logits = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const tokens = [_]u32{ 1, 1, 2 };
    applyPenalties(&logits, &tokens, 0, 1.0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), logits[0], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), logits[1], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), logits[2], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), logits[3], 0.001);
}

test "applyRepeatPenalty positive logit" {
    var logits = [_]f32{ 1.0, 2.0, 3.0 };
    const tokens = [_]u32{1};
    applyRepeatPenalty(&logits, &tokens, 2.0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), logits[0], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), logits[1], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), logits[2], 0.001);
}

test "applyRepeatPenalty negative logit" {
    var logits = [_]f32{ -2.0, 1.0 };
    const tokens = [_]u32{0};
    applyRepeatPenalty(&logits, &tokens, 2.0);
    try std.testing.expectApproxEqAbs(@as(f32, -4.0), logits[0], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), logits[1], 0.001);
}

test "applyMinP filters low probability tokens" {
    var logits = [_]f32{ 10, 5, 0, -5 };
    applyMinP(&logits, 0.01);
    try std.testing.expectEqual(@as(f32, 10), logits[0]);
    try std.testing.expectEqual(-std.math.inf(f32), logits[1]);
    try std.testing.expectEqual(-std.math.inf(f32), logits[2]);
    try std.testing.expectEqual(-std.math.inf(f32), logits[3]);
}

test "applyMinP keeps multiple tokens" {
    var logits = [_]f32{ 10, 9, 8, 0 };
    applyMinP(&logits, 0.1);
    try std.testing.expectEqual(@as(f32, 10), logits[0]);
    try std.testing.expectEqual(@as(f32, 9), logits[1]);
    try std.testing.expectEqual(@as(f32, 8), logits[2]);
    try std.testing.expectEqual(-std.math.inf(f32), logits[3]);
}

test "tokenLogProb" {
    const logits = [_]f32{ 0, 0, 0 };
    const lp = tokenLogProb(&logits, 0);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0986), lp, 0.01);
}

test "tokenLogProb dominant" {
    const logits = [_]f32{ 10, 0, 0 };
    const lp = tokenLogProb(&logits, 0);
    try std.testing.expect(lp > -0.001);
    try std.testing.expect(lp <= 0);
}

test "topLogProbs returns correct ids" {
    const logits = [_]f32{ 1.0, 5.0, 3.0, 2.0 };
    var ids: [2]u32 = undefined;
    var probs: [2]f32 = undefined;
    const n = topLogProbs(&logits, 2, &ids, &probs);
    try std.testing.expectEqual(@as(u32, 2), n);
    var has_1 = false;
    var has_2 = false;
    for (ids[0..n]) |id| {
        if (id == 1) has_1 = true;
        if (id == 2) has_2 = true;
    }
    try std.testing.expect(has_1);
    try std.testing.expect(has_2);
    for (probs[0..n]) |p| {
        try std.testing.expect(std.math.isFinite(p));
        try std.testing.expect(p <= 0);
    }
}

test "applyXtc excludes top tokens" {
    var logits = [_]f32{ 10.0, 9.0, 1.0, 0.5 };
    var prng = std.Random.Xoshiro256.init(42);
    applyXtc(&logits, 1.0, 0.01, prng.random());
    var n_neg_inf: u32 = 0;
    for (logits) |v| {
        if (v == -std.math.inf(f32)) n_neg_inf += 1;
    }
    try std.testing.expect(n_neg_inf >= 1);
    var n_alive: u32 = 0;
    for (logits) |v| {
        if (v != -std.math.inf(f32)) n_alive += 1;
    }
    try std.testing.expect(n_alive >= 1);
}

test "applyXtc no-op at probability 0" {
    var logits = [_]f32{ 10.0, 9.0, 1.0 };
    const original = logits;
    var prng = std.Random.Xoshiro256.init(42);
    applyXtc(&logits, 0.0, 0.1, prng.random());
    try std.testing.expectEqualSlices(f32, &original, &logits);
}

test "applyDry penalizes repeated sequence" {
    var logits = [_]f32{ 0.0, 0.0, 0.0, 0.0, 0.0 };
    const history = [_]u32{ 1, 2, 3, 1, 2 };
    const hist_slice: []const u32 = &history;
    applyDry(&logits, hist_slice, 1.0, 2);
    try std.testing.expect(logits[3] < 0);
    try std.testing.expectEqual(@as(f32, 0.0), logits[0]);
    try std.testing.expectEqual(@as(f32, 0.0), logits[4]);
}

test "applyDry no-op with no repeats" {
    var logits = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    const history = [_]u32{ 1, 2, 3 };
    const hist_slice: []const u32 = &history;
    applyDry(&logits, hist_slice, 1.0, 2);
    for (logits) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
}

test "sampleMirostat returns valid token" {
    var logits = [_]f32{ 1.0, 2.0, 3.0, 0.5 };
    var mu: f32 = 10.0;
    var prng = std.Random.Xoshiro256.init(42);
    const token = sampleMirostat(&logits, 5.0, 0.1, &mu, 1.0, prng.random());
    try std.testing.expect(token < 4);
    try std.testing.expect(mu != 10.0);
    try std.testing.expect(std.math.isFinite(mu));
}
