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

const math = @import("std").math;

pub fn softmaxSimd(comptime W: comptime_int, data: [*]f32, n: usize) void {
    const VW = @Vector(W, f32);
    var max_v: VW = @splat(-math.inf(f32));
    var i: usize = 0;
    while (i + W <= n) : (i += W) {
        max_v = @max(max_v, @as(VW, data[i..][0..W].*));
    }
    var mx = @reduce(.Max, max_v);
    while (i < n) : (i += 1) mx = @max(mx, data[i]);

    const mx_v: VW = @splat(mx);
    var sum_v: VW = @splat(@as(f32, 0.0));
    i = 0;
    while (i + W <= n) : (i += W) {
        const v = @exp(@as(VW, data[i..][0..W].*) - mx_v);
        data[i..][0..W].* = v;
        sum_v += v;
    }
    var s = @reduce(.Add, sum_v);
    while (i < n) : (i += 1) {
        data[i] = @exp(data[i] - mx);
        s += data[i];
    }

    const inv_s = 1.0 / s;
    const inv_v: VW = @splat(inv_s);
    i = 0;
    while (i + W <= n) : (i += W) {
        data[i..][0..W].* = @as(VW, data[i..][0..W].*) * inv_v;
    }
    while (i < n) : (i += 1) data[i] *= inv_s;
}

const std = @import("std");

test "softmax uniform" {
    var data = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    softmaxSimd(4, &data, 4);
    for (&data) |v| try std.testing.expectApproxEqAbs(@as(f32, 0.25), v, 1e-6);
}

test "softmax sums to 1 with correct values" {
    var data = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    softmaxSimd(8, &data, 8);
    var sum: f32 = 0;
    for (&data) |v| sum += v;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-5);
    for (1..8) |i| try std.testing.expect(data[i] > data[i - 1]);
    const expected = [8]f32{ 0.000577, 0.001569, 0.004266, 0.011594, 0.031521, 0.085677, 0.232885, 0.632911 };
    for (0..8) |i| {
        try std.testing.expectApproxEqAbs(expected[i], data[i], 1e-3);
    }
}

test "softmax max element gets highest probability" {
    var data = [_]f32{ 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    softmaxSimd(8, &data, 8);
    try std.testing.expect(data[1] > 0.99);
    for ([_]usize{ 0, 2, 3, 4, 5, 6, 7 }) |i| {
        try std.testing.expect(data[i] < 0.01);
    }
}

test "softmax non-power-of-2 size exercises scalar tail" {
    var data = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0 };
    softmaxSimd(4, &data, 5);
    var sum: f32 = 0;
    for (0..5) |i| sum += data[i];
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-5);
    for (1..5) |i| try std.testing.expect(data[i] > data[i - 1]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.6364), data[4], 1e-3);
}

test "softmax negative values" {
    var data = [_]f32{ -3.0, -2.0, -1.0, 0.0 };
    softmaxSimd(4, &data, 4);
    var sum: f32 = 0;
    for (0..4) |i| sum += data[i];
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-5);
    for (1..4) |i| try std.testing.expect(data[i] > data[i - 1]);
}

test "softmax numerical stability with large differences" {
    var data = [_]f32{ 0.0, 0.0, 0.0, 1000.0 };
    softmaxSimd(4, &data, 4);
    for (0..4) |i| {
        try std.testing.expect(!std.math.isNan(data[i]));
        try std.testing.expect(!std.math.isInf(data[i]));
    }
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), data[3], 1e-6);
    for (0..3) |i| try std.testing.expectApproxEqAbs(@as(f32, 0.0), data[i], 1e-6);
    var sum: f32 = 0;
    for (0..4) |i| sum += data[i];
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-5);
}

test "softmax single element" {
    var data = [_]f32{42.0};
    softmaxSimd(4, &data, 1);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), data[0], 1e-6);
}

test "softmax all-negative underflow stability" {
    var data = [_]f32{ -500.0, -501.0, -502.0, -503.0 };
    softmaxSimd(4, &data, 4);
    for (0..4) |i| {
        try std.testing.expect(!std.math.isNan(data[i]));
        try std.testing.expect(!std.math.isInf(data[i]));
    }
    var sum: f32 = 0;
    for (0..4) |i| sum += data[i];
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-5);
    for (1..4) |i| try std.testing.expect(data[i] < data[i - 1]);
}

test "softmax all zeros produces uniform distribution" {
    var data = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    softmaxSimd(4, &data, 4);
    for (&data) |v| try std.testing.expectApproxEqAbs(@as(f32, 0.25), v, 1e-6);
}

test "softmax two elements verifies exact ratio" {
    var data = [_]f32{ 0.0, @log(@as(f32, 2.0)) };
    softmaxSimd(4, &data, 2);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0 / 3.0), data[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0 / 3.0), data[1], 1e-5);
}
