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

pub fn gemvF32(x: [*]const f32, w: [*]const f32, y: [*]f32, n: usize, k: usize) void {
    var row: usize = 0;
    while (row + 4 <= n) : (row += 4) {
        var acc0: V8 = v8zero;
        var acc1: V8 = v8zero;
        var acc2: V8 = v8zero;
        var acc3: V8 = v8zero;
        const r0 = row * k;
        const r1 = r0 + k;
        const r2 = r1 + k;
        const r3 = r2 + k;
        var i: usize = 0;
        while (i + 8 <= k) : (i += 8) {
            const xv: V8 = x[i..][0..8].*;
            acc0 = @mulAdd(V8, xv, @as(V8, w[r0 + i ..][0..8].*), acc0);
            acc1 = @mulAdd(V8, xv, @as(V8, w[r1 + i ..][0..8].*), acc1);
            acc2 = @mulAdd(V8, xv, @as(V8, w[r2 + i ..][0..8].*), acc2);
            acc3 = @mulAdd(V8, xv, @as(V8, w[r3 + i ..][0..8].*), acc3);
        }
        var t0: f32 = 0.0;
        var t1: f32 = 0.0;
        var t2: f32 = 0.0;
        var t3: f32 = 0.0;
        while (i < k) : (i += 1) {
            const xv = x[i];
            t0 = @mulAdd(f32, xv, w[r0 + i], t0);
            t1 = @mulAdd(f32, xv, w[r1 + i], t1);
            t2 = @mulAdd(f32, xv, w[r2 + i], t2);
            t3 = @mulAdd(f32, xv, w[r3 + i], t3);
        }
        y[row] = @reduce(.Add, acc0) + t0;
        y[row + 1] = @reduce(.Add, acc1) + t1;
        y[row + 2] = @reduce(.Add, acc2) + t2;
        y[row + 3] = @reduce(.Add, acc3) + t3;
    }
    while (row < n) : (row += 1) {
        var acc: V8 = v8zero;
        var tail: f32 = 0.0;
        const roff = row * k;
        var i: usize = 0;
        while (i + 8 <= k) : (i += 8) {
            acc = @mulAdd(V8, @as(V8, x[i..][0..8].*), @as(V8, w[roff + i ..][0..8].*), acc);
        }
        while (i < k) : (i += 1) tail = @mulAdd(f32, x[i], w[roff + i], tail);
        y[row] = @reduce(.Add, acc) + tail;
    }
}

const std = @import("std");

test "gemvF32 identity" {
    var w: [16]f32 = .{
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
    };
    var x = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var y: [4]f32 = undefined;
    gemvF32(&x, &w, &y, 4, 4);
    for (0..4) |i| try std.testing.expectApproxEqAbs(x[i], y[i], 1e-6);
}

test "gemvF32 scaling" {
    var w: [16]f32 = .{
        2, 0, 0, 0,
        0, 2, 0, 0,
        0, 0, 2, 0,
        0, 0, 0, 2,
    };
    var x = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var y: [4]f32 = undefined;
    gemvF32(&x, &w, &y, 4, 4);
    const expected = [_]f32{ 2.0, 4.0, 6.0, 8.0 };
    for (0..4) |i| try std.testing.expectApproxEqAbs(expected[i], y[i], 1e-6);
}

test "gemvF32 dense matrix" {
    var w: [16]f32 = .{
        1.0, 0.5, 2.0, 0.3,
        3.0, 1.0, 0.5, 0.7,
        0.5, 2.0, 1.0, 1.5,
        0.2, 0.8, 1.3, 2.1,
    };
    var x = [_]f32{ 2.0, 3.0, 1.0, 4.0 };
    var y: [4]f32 = undefined;
    gemvF32(&x, &w, &y, 4, 4);
    try std.testing.expectApproxEqAbs(@as(f32, 6.7), y[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 12.3), y[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 14.0), y[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 12.5), y[3], 1e-5);
}

test "gemvF32 non-aligned k exercises scalar cleanup" {
    var w: [15]f32 = .{
        1.0, 2.0, 3.0, 4.0, 5.0,
        0.5, 0.5, 0.5, 0.5, 0.5,
        0.0, 0.0, 0.0, 0.0, 10.0,
    };
    var x = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0 };
    var y: [3]f32 = undefined;
    gemvF32(&x, &w, &y, 3, 5);
    try std.testing.expectApproxEqAbs(@as(f32, 15.0), y[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), y[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), y[2], 1e-5);
}
