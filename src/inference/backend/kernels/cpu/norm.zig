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
const v8zero: V8 = @splat(0.0);

pub fn rmsNorm(input: [*]const f32, weight: [*]const f32, output: [*]f32, n: usize, eps: f32) void {
    var acc0: V8 = v8zero;
    var acc1: V8 = v8zero;
    var acc2: V8 = v8zero;
    var acc3: V8 = v8zero;
    var i: usize = 0;
    while (i + 32 <= n) : (i += 32) {
        const v0: V8 = input[i..][0..8].*;
        const v1: V8 = input[i + 8 ..][0..8].*;
        const v2: V8 = input[i + 16 ..][0..8].*;
        const v3: V8 = input[i + 24 ..][0..8].*;
        acc0 = @mulAdd(V8, v0, v0, acc0);
        acc1 = @mulAdd(V8, v1, v1, acc1);
        acc2 = @mulAdd(V8, v2, v2, acc2);
        acc3 = @mulAdd(V8, v3, v3, acc3);
    }
    while (i + 8 <= n) : (i += 8) {
        const v: V8 = input[i..][0..8].*;
        acc0 = @mulAdd(V8, v, v, acc0);
    }
    var ss = @reduce(.Add, acc0 + acc1 + acc2 + acc3);
    while (i < n) : (i += 1) ss = @mulAdd(f32, input[i], input[i], ss);
    const inv: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(n)) + eps);
    const inv_v: V8 = @splat(inv);
    i = 0;
    while (i + 8 <= n) : (i += 8) {
        const vi: V8 = input[i..][0..8].*;
        const vw: V8 = weight[i..][0..8].*;
        output[i..][0..8].* = vi * inv_v * vw;
    }
    while (i < n) : (i += 1) output[i] = input[i] * inv * weight[i];
}

pub fn addRmsNorm(a: [*]f32, b: [*]const f32, weight: [*]const f32, output: [*]f32, n: usize, eps: f32) void {
    var acc0: V8 = v8zero;
    var acc1: V8 = v8zero;
    var acc2: V8 = v8zero;
    var acc3: V8 = v8zero;
    var i: usize = 0;
    while (i + 32 <= n) : (i += 32) {
        const va0: V8 = a[i..][0..8].*;
        const vb0: V8 = b[i..][0..8].*;
        const vs0 = va0 + vb0;
        a[i..][0..8].* = vs0;
        acc0 = @mulAdd(V8, vs0, vs0, acc0);
        const va1: V8 = a[i + 8 ..][0..8].*;
        const vb1: V8 = b[i + 8 ..][0..8].*;
        const vs1 = va1 + vb1;
        a[i + 8 ..][0..8].* = vs1;
        acc1 = @mulAdd(V8, vs1, vs1, acc1);
        const va2: V8 = a[i + 16 ..][0..8].*;
        const vb2: V8 = b[i + 16 ..][0..8].*;
        const vs2 = va2 + vb2;
        a[i + 16 ..][0..8].* = vs2;
        acc2 = @mulAdd(V8, vs2, vs2, acc2);
        const va3: V8 = a[i + 24 ..][0..8].*;
        const vb3: V8 = b[i + 24 ..][0..8].*;
        const vs3 = va3 + vb3;
        a[i + 24 ..][0..8].* = vs3;
        acc3 = @mulAdd(V8, vs3, vs3, acc3);
    }
    while (i + 8 <= n) : (i += 8) {
        const va: V8 = a[i..][0..8].*;
        const vb: V8 = b[i..][0..8].*;
        const vs = va + vb;
        a[i..][0..8].* = vs;
        acc0 = @mulAdd(V8, vs, vs, acc0);
    }
    var ss = @reduce(.Add, acc0 + acc1 + acc2 + acc3);
    while (i < n) : (i += 1) {
        const v = a[i] + b[i];
        a[i] = v;
        ss = @mulAdd(f32, v, v, ss);
    }
    const inv: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(n)) + eps);
    const inv_v: V8 = @splat(inv);
    i = 0;
    while (i + 8 <= n) : (i += 8) {
        const vi: V8 = a[i..][0..8].*;
        const vw: V8 = weight[i..][0..8].*;
        output[i..][0..8].* = vi * inv_v * vw;
    }
    while (i < n) : (i += 1) output[i] = a[i] * inv * weight[i];
}

pub fn l2Norm(x: [*]f32, n: usize, eps: f32) void {
    var acc0: V8 = v8zero;
    var acc1: V8 = v8zero;
    var acc2: V8 = v8zero;
    var acc3: V8 = v8zero;
    var i: usize = 0;
    while (i + 32 <= n) : (i += 32) {
        const v0: V8 = x[i..][0..8].*;
        const v1: V8 = x[i + 8 ..][0..8].*;
        const v2: V8 = x[i + 16 ..][0..8].*;
        const v3: V8 = x[i + 24 ..][0..8].*;
        acc0 = @mulAdd(V8, v0, v0, acc0);
        acc1 = @mulAdd(V8, v1, v1, acc1);
        acc2 = @mulAdd(V8, v2, v2, acc2);
        acc3 = @mulAdd(V8, v3, v3, acc3);
    }
    while (i + 8 <= n) : (i += 8) {
        const v: V8 = x[i..][0..8].*;
        acc0 = @mulAdd(V8, v, v, acc0);
    }
    var ss = @reduce(.Add, acc0 + acc1 + acc2 + acc3);
    while (i < n) : (i += 1) ss = @mulAdd(f32, x[i], x[i], ss);
    const inv: f32 = 1.0 / @sqrt(ss + eps);
    const inv_v: V8 = @splat(inv);
    i = 0;
    while (i + 8 <= n) : (i += 8) {
        x[i..][0..8].* = @as(V8, x[i..][0..8].*) * inv_v;
    }
    while (i < n) : (i += 1) x[i] *= inv;
}

const std = @import("std");

test "rmsNorm unit weight" {
    var input = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    var weight = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    var output: [8]f32 = undefined;
    rmsNorm(&input, &weight, &output, 8, 1e-6);
    const rms = @sqrt(@as(f32, 204.0 / 8.0));
    for (0..8) |i| {
        const expected = @as(f32, @floatFromInt(i + 1)) / rms;
        try std.testing.expectApproxEqAbs(expected, output[i], 1e-4);
    }
}

test "rmsNorm with non-unit weight" {
    var input = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    var weight = [_]f32{ 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0 };
    var output: [8]f32 = undefined;
    rmsNorm(&input, &weight, &output, 8, 1e-6);
    const rms = @sqrt(@as(f32, 204.0 / 8.0));
    for (0..8) |i| {
        const expected = @as(f32, @floatFromInt(i + 1)) / rms * 2.0;
        try std.testing.expectApproxEqAbs(expected, output[i], 1e-4);
    }
}

test "addRmsNorm fused" {
    var a = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    var b = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    var weight = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    var output: [8]f32 = undefined;
    addRmsNorm(&a, &b, &weight, &output, 8, 1e-6);
    const rms = @sqrt(@as(f32, 284.0 / 8.0));
    for (0..8) |i| {
        const sum_val = @as(f32, @floatFromInt(i + 2));
        try std.testing.expectApproxEqAbs(sum_val / rms, output[i], 1e-4);
    }
    for (0..8) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(i + 2)), a[i], 1e-6);
    }
}

test "rmsNorm near-zero input uses epsilon" {
    var input = [_]f32{ 1e-20, 1e-20, 1e-20, 1e-20, 1e-20, 1e-20, 1e-20, 1e-20 };
    var weight = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    var output: [8]f32 = undefined;
    rmsNorm(&input, &weight, &output, 8, 1e-6);
    for (0..8) |i| {
        try std.testing.expect(!std.math.isNan(output[i]));
        try std.testing.expect(!std.math.isInf(output[i]));
        try std.testing.expectApproxEqAbs(@as(f32, 1e-17), output[i], 1e-18);
    }
}

test "addRmsNorm matches separate add + rmsNorm" {
    var a1 = [_]f32{ 1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0 };
    var a2 = [_]f32{ 1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0 };
    var b = [_]f32{ 0.5, 1.5, -0.5, 2.0, -1.0, 0.0, 1.0, -0.5 };
    var weight = [_]f32{ 1.0, 2.0, 0.5, 1.5, 1.0, 2.0, 0.5, 1.5 };
    const eps: f32 = 1e-6;

    const elementwise_kernel = @import("elementwise.zig");
    elementwise_kernel.add(&a1, &b, &a1, 8);
    var ref_output: [8]f32 = undefined;
    rmsNorm(&a1, &weight, &ref_output, 8, eps);

    var fused_output: [8]f32 = undefined;
    addRmsNorm(&a2, &b, &weight, &fused_output, 8, eps);

    for (0..8) |i| try std.testing.expectApproxEqAbs(ref_output[i], fused_output[i], 1e-5);
    for (0..8) |i| try std.testing.expectApproxEqAbs(a1[i], a2[i], 1e-6);
}

test "addRmsNorm non-aligned size" {
    var a = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0 };
    var b = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0 };
    var weight = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0 };
    var output: [5]f32 = undefined;
    addRmsNorm(&a, &b, &weight, &output, 5, 1e-6);
    const rms = @sqrt(@as(f32, 90.0 / 5.0));
    for (0..5) |i| {
        const expected = @as(f32, @floatFromInt(i + 2)) / rms;
        try std.testing.expectApproxEqAbs(expected, output[i], 1e-4);
    }
}

test "l2Norm produces unit vector" {
    var x = [_]f32{ 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    l2Norm(&x, 8, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), x[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), x[1], 1e-5);
    for (2..8) |i| try std.testing.expectApproxEqAbs(@as(f32, 0.0), x[i], 1e-5);
    var ss: f32 = 0;
    for (&x) |v| ss += v * v;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), ss, 1e-5);
}

test "l2Norm non-aligned size exercises scalar tail" {
    var x = [_]f32{ 3.0, 4.0, 0.0, 0.0, 0.0 };
    l2Norm(&x, 5, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), x[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), x[1], 1e-5);
    for (2..5) |i| try std.testing.expectApproxEqAbs(@as(f32, 0.0), x[i], 1e-5);
    var ss: f32 = 0;
    for (x[0..5]) |v| ss += v * v;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), ss, 1e-5);
}

test "rmsNorm large input exercises 4x unroll" {
    var input: [64]f32 = undefined;
    var weight: [64]f32 = undefined;
    var output: [64]f32 = undefined;
    for (0..64) |i| {
        input[i] = @as(f32, @floatFromInt(i + 1)) * 0.1;
        weight[i] = 1.0;
    }
    rmsNorm(&input, &weight, &output, 64, 1e-6);
    var ss: f32 = 0;
    for (0..64) |i| ss += input[i] * input[i];
    const inv = 1.0 / @sqrt(ss / 64.0 + 1e-6);
    for (0..64) |i| {
        try std.testing.expectApproxEqAbs(input[i] * inv, output[i], 1e-4);
    }
}
