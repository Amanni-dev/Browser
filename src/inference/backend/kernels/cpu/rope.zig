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

const max_rope_half_dim: usize = 512;

pub fn rope(x: [*]f32, pos: usize, n_heads: usize, head_dim: usize, rope_dim: usize, theta: f32) void {
    const half = rope_dim / 2;
    const p: f32 = @floatFromInt(pos);
    const inv_rd: f32 = 1.0 / @as(f32, @floatFromInt(rope_dim));
    const neg_log_theta: f32 = -@log(theta);

    std.debug.assert(half <= max_rope_half_dim);
    var cos_buf: [max_rope_half_dim]f32 = undefined;
    var sin_buf: [max_rope_half_dim]f32 = undefined;
    for (0..half) |i| {
        const freq = @exp(neg_log_theta * @as(f32, @floatFromInt(2 * i)) * inv_rd);
        const angle = p * freq;
        cos_buf[i] = @cos(angle);
        sin_buf[i] = @sin(angle);
    }

    const V8 = @Vector(8, f32);
    for (0..n_heads) |h| {
        const base = h * head_dim;
        var i: usize = 0;
        while (i + 8 <= half) : (i += 8) {
            const r: V8 = x[base + i ..][0..8].*;
            const im: V8 = x[base + i + half ..][0..8].*;
            const c: V8 = cos_buf[i..][0..8].*;
            const s: V8 = sin_buf[i..][0..8].*;
            const ims = im * s;
            x[base + i ..][0..8].* = @mulAdd(V8, r, c, -ims);
            x[base + i + half ..][0..8].* = @mulAdd(V8, r, s, im * c);
        }
        while (i < half) : (i += 1) {
            const r = x[base + i];
            const im = x[base + i + half];
            x[base + i] = @mulAdd(f32, r, cos_buf[i], -(im * sin_buf[i]));
            x[base + i + half] = @mulAdd(f32, r, sin_buf[i], im * cos_buf[i]);
        }
    }
}

test "rope pos=0 is identity" {
    var x = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    rope(&x, 0, 1, 4, 4, 10000.0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), x[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), x[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), x[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), x[3], 1e-6);
}

test "rope preserves magnitude" {
    var x = [_]f32{ 3.0, 0.0, 4.0, 0.0 };
    rope(&x, 5, 1, 4, 4, 10000.0);
    const mag0 = @sqrt(x[0] * x[0] + x[2] * x[2]);
    const mag1 = @sqrt(x[1] * x[1] + x[3] * x[3]);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), mag0, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), mag1, 1e-4);
}

test "rope pos>0 rotates values" {
    var x = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    rope(&x, 1, 1, 4, 4, 10000.0);
    try std.testing.expectApproxEqAbs(@cos(@as(f32, 1.0)), x[0], 1e-5);
    try std.testing.expectApproxEqAbs(@sin(@as(f32, 1.0)), x[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), x[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), x[3], 1e-5);
}

test "rope multi-head consistency" {
    var x = [_]f32{ 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0 };
    rope(&x, 3, 2, 4, 4, 10000.0);
    for (0..4) |i| {
        try std.testing.expectApproxEqAbs(x[i], x[4 + i], 1e-6);
    }
}

test "rope partial rope_dim leaves remainder untouched" {
    var x = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    rope(&x, 5, 1, 8, 4, 10000.0);
    try std.testing.expectEqual(@as(f32, 5.0), x[4]);
    try std.testing.expectEqual(@as(f32, 6.0), x[5]);
    try std.testing.expectEqual(@as(f32, 7.0), x[6]);
    try std.testing.expectEqual(@as(f32, 8.0), x[7]);
    try std.testing.expectApproxEqAbs(@cos(@as(f32, 5.0)) - 3.0 * @sin(@as(f32, 5.0)), x[0], 1e-4);
    try std.testing.expectApproxEqAbs(@sin(@as(f32, 5.0)) + 3.0 * @cos(@as(f32, 5.0)), x[2], 1e-4);
}

test "rope exercises SIMD path" {
    const hd = 32;
    var x: [hd]f32 = undefined;
    for (0..hd) |i| x[i] = @floatFromInt(i + 1);
    const orig = x;

    rope(&x, 1, 1, hd, hd, 10000.0);

    const half = hd / 2;
    for (0..half) |i| {
        const orig_mag = @sqrt(orig[i] * orig[i] + orig[i + half] * orig[i + half]);
        const new_mag = @sqrt(x[i] * x[i] + x[i + half] * x[i + half]);
        try std.testing.expectApproxEqAbs(orig_mag, new_mag, 1e-4);
    }
    try std.testing.expect(@abs(x[0] - orig[0]) > 0.01);
}
