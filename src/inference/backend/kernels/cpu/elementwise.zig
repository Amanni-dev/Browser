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

const V8 = @Vector(8, f32);

pub fn add(a: [*]const f32, b: [*]const f32, out: [*]f32, n: usize) void {
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        out[i..][0..8].* = @as(V8, a[i..][0..8].*) + @as(V8, b[i..][0..8].*);
    }
    while (i < n) : (i += 1) out[i] = a[i] + b[i];
}

pub fn mul(a: [*]const f32, b: [*]const f32, out: [*]f32, n: usize) void {
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        out[i..][0..8].* = @as(V8, a[i..][0..8].*) * @as(V8, b[i..][0..8].*);
    }
    while (i < n) : (i += 1) out[i] = a[i] * b[i];
}

pub fn sigmoidMul(data: [*]f32, gate: [*]const f32, n: usize) void {
    const one: V8 = @splat(@as(f32, 1.0));
    const neg: V8 = @splat(@as(f32, -1.0));
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const g: V8 = gate[i..][0..8].*;
        const sig = one / (one + @exp(neg * g));
        data[i..][0..8].* = @as(V8, data[i..][0..8].*) * sig;
    }
    while (i < n) : (i += 1) {
        const g = gate[i];
        data[i] *= 1.0 / (1.0 + @exp(-g));
    }
}

pub fn deinterleave(input: [*]const f32, out_a: [*]f32, out_b: [*]f32, stride: usize, n_pairs: usize) void {
    for (0..n_pairs) |h| {
        @memcpy(out_a[h * stride ..][0..stride], input[h * 2 * stride ..][0..stride]);
        @memcpy(out_b[h * stride ..][0..stride], input[h * 2 * stride + stride ..][0..stride]);
    }
}

const std = @import("std");

test "add basic" {
    var a = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    var b = [_]f32{ 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0 };
    var out: [8]f32 = undefined;
    add(&a, &b, &out, 8);
    for (0..8) |i| try std.testing.expectApproxEqAbs(@as(f32, 9.0), out[i], 1e-6);
}

test "mul basic" {
    var a = [_]f32{ 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0 };
    var b = [_]f32{ 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5 };
    var out: [8]f32 = undefined;
    mul(&a, &b, &out, 8);
    const expected = [_]f32{ 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5 };
    for (0..8) |i| try std.testing.expectApproxEqAbs(expected[i], out[i], 1e-6);
}

test "sigmoidMul" {
    var data = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    var gate = [_]f32{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    sigmoidMul(&data, &gate, 8);
    for (0..8) |i| {
        const orig: f32 = @floatFromInt(i + 1);
        try std.testing.expectApproxEqAbs(orig * 0.5, data[i], 1e-5);
    }
}

test "deinterleave" {
    var input = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var out_a: [2]f32 = undefined;
    var out_b: [2]f32 = undefined;
    deinterleave(&input, &out_a, &out_b, 2, 1);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), out_a[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), out_a[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), out_b[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), out_b[1], 1e-6);
}

test "add non-aligned exercises scalar tail" {
    var a = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0 };
    var b = [_]f32{ 10.0, 20.0, 30.0, 40.0, 50.0 };
    var out: [5]f32 = undefined;
    add(&a, &b, &out, 5);
    const expected = [_]f32{ 11.0, 22.0, 33.0, 44.0, 55.0 };
    for (0..5) |i| try std.testing.expectApproxEqAbs(expected[i], out[i], 1e-6);
}

test "mul non-aligned exercises scalar tail" {
    var a = [_]f32{ 2.0, 3.0, 4.0, 5.0, 6.0 };
    var b = [_]f32{ 0.5, 2.0, -1.0, 0.1, 3.0 };
    var out: [5]f32 = undefined;
    mul(&a, &b, &out, 5);
    const expected = [_]f32{ 1.0, 6.0, -4.0, 0.5, 18.0 };
    for (0..5) |i| try std.testing.expectApproxEqAbs(expected[i], out[i], 1e-6);
}

test "sigmoidMul with non-zero gate" {
    var data = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    var gate = [_]f32{ 10.0, -10.0, 1.0, -1.0, 0.0, 5.0, -5.0, 2.0 };
    sigmoidMul(&data, &gate, 8);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), data[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), data[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 2.1932), data[2], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0757), data[3], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), data[4], 1e-5);
}

test "sigmoidMul non-aligned exercises scalar tail" {
    var data = [_]f32{ 2.0, 4.0, 6.0, 8.0, 10.0 };
    var gate = [_]f32{ 0.0, 10.0, -10.0, 1.0, -1.0 };
    sigmoidMul(&data, &gate, 5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), data[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), data[1], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), data[2], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 5.849), data[3], 1e-2);
    try std.testing.expectApproxEqAbs(@as(f32, 2.689), data[4], 1e-2);
}

test "deinterleave multi-pair" {
    var input = [_]f32{ 10, 11, 20, 21, 30, 31, 40, 41 };
    var out_a: [4]f32 = undefined;
    var out_b: [4]f32 = undefined;
    deinterleave(&input, &out_a, &out_b, 2, 2);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), out_a[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 11.0), out_a[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 30.0), out_a[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 31.0), out_a[3], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 20.0), out_b[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 21.0), out_b[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 40.0), out_b[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 41.0), out_b[3], 1e-6);
}
