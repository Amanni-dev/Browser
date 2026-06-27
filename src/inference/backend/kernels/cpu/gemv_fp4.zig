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
const quant = @import("../../../ops/quant.zig");
const backend_mod = @import("../../backend.zig");

pub fn gemvMXFP4(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const bpb = backend_mod.mxfp4_block_bytes;
    const qk = backend_mod.quant_block_elems;
    const nb = (k + qk - 1) / qk;
    const row_bytes = nb * bpb;

    var row: usize = 0;
    while (row + 2 <= n) : (row += 2) {
        var sum0: f32 = 0.0;
        var sum1: f32 = 0.0;
        const rp0 = w + row * row_bytes;
        const rp1 = w + (row + 1) * row_bytes;
        for (0..nb) |b| {
            const bp0 = rp0 + b * bpb;
            const bp1 = rp1 + b * bpb;
            const d0 = quant.e8m0ToF32(bp0[0]);
            const d1 = quant.e8m0ToF32(bp1[0]);
            const bk = b * qk;
            if (bk + qk - 1 < k) {
                var block_sum0: f32 = 0.0;
                var block_sum1: f32 = 0.0;
                for (0..qk / 2) |j| {
                    const byte0 = bp0[1 + j];
                    const byte1 = bp1[1 + j];
                    const xlo = x[bk + j];
                    const xhi = x[bk + j + qk / 2];
                    block_sum0 += xlo * quant.mxfp4Lookup(byte0 & 0x0F) +
                        xhi * quant.mxfp4Lookup(byte0 >> 4);
                    block_sum1 += xlo * quant.mxfp4Lookup(byte1 & 0x0F) +
                        xhi * quant.mxfp4Lookup(byte1 >> 4);
                }
                sum0 += block_sum0 * d0;
                sum1 += block_sum1 * d1;
            } else {
                for (0..qk / 2) |j| {
                    const byte0 = bp0[1 + j];
                    const byte1 = bp1[1 + j];
                    const gi0 = bk + j;
                    const gi1 = bk + j + qk / 2;
                    if (gi0 < k) {
                        const xv = x[gi0];
                        sum0 += xv * quant.mxfp4Lookup(byte0 & 0x0F) * d0;
                        sum1 += xv * quant.mxfp4Lookup(byte1 & 0x0F) * d1;
                    }
                    if (gi1 < k) {
                        const xv = x[gi1];
                        sum0 += xv * quant.mxfp4Lookup(byte0 >> 4) * d0;
                        sum1 += xv * quant.mxfp4Lookup(byte1 >> 4) * d1;
                    }
                }
            }
        }
        y[row] = sum0;
        y[row + 1] = sum1;
    }

    while (row < n) : (row += 1) {
        var sum: f32 = 0.0;
        const rp = w + row * row_bytes;
        for (0..nb) |b| {
            const bp = rp + b * bpb;
            const d = quant.e8m0ToF32(bp[0]);
            const bk = b * qk;
            if (bk + qk - 1 < k) {
                var block_sum: f32 = 0.0;
                for (0..qk / 2) |j| {
                    const byte = bp[1 + j];
                    block_sum += x[bk + j] * quant.mxfp4Lookup(byte & 0x0F) +
                        x[bk + j + qk / 2] * quant.mxfp4Lookup(byte >> 4);
                }
                sum += block_sum * d;
            } else {
                for (0..qk / 2) |j| {
                    const byte = bp[1 + j];
                    const v0 = quant.mxfp4Lookup(byte & 0x0F);
                    const v1 = quant.mxfp4Lookup(byte >> 4);
                    const gi0 = bk + j;
                    const gi1 = bk + j + qk / 2;
                    if (gi0 < k) sum += x[gi0] * v0 * d;
                    if (gi1 < k) sum += x[gi1] * v1 * d;
                }
            }
        }
        y[row] = sum;
    }
}

pub fn gemvNVFP4(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const bpb = backend_mod.nvfp4_block_bytes;
    const qk = backend_mod.nvfp4_block_elems;
    const nb = (k + qk - 1) / qk;
    const row_bytes = nb * bpb;

    var row: usize = 0;
    while (row + 2 <= n) : (row += 2) {
        var sum0: f32 = 0.0;
        var sum1: f32 = 0.0;
        const rp0 = w + row * row_bytes;
        const rp1 = w + (row + 1) * row_bytes;
        for (0..nb) |b| {
            const bp0 = rp0 + b * bpb;
            const bp1 = rp1 + b * bpb;
            const scale0 = quant.fp8e4m3ToF32(bp0[0]);
            const scale1 = quant.fp8e4m3ToF32(bp1[0]);
            const bk = b * qk;
            if (bk + qk - 1 < k) {
                var block_sum0: f32 = 0.0;
                var block_sum1: f32 = 0.0;
                for (0..qk / 2) |j| {
                    const byte0 = bp0[1 + j];
                    const byte1 = bp1[1 + j];
                    const xlo = x[bk + j];
                    const xhi = x[bk + j + qk / 2];
                    block_sum0 += xlo * quant.mxfp4Lookup(byte0 & 0x0F) +
                        xhi * quant.mxfp4Lookup(byte0 >> 4);
                    block_sum1 += xlo * quant.mxfp4Lookup(byte1 & 0x0F) +
                        xhi * quant.mxfp4Lookup(byte1 >> 4);
                }
                sum0 += block_sum0 * scale0;
                sum1 += block_sum1 * scale1;
            } else {
                for (0..qk / 2) |j| {
                    const byte0 = bp0[1 + j];
                    const byte1 = bp1[1 + j];
                    const gi0 = bk + j;
                    const gi1 = bk + j + qk / 2;
                    if (gi0 < k) {
                        const xv = x[gi0];
                        sum0 += xv * quant.mxfp4Lookup(byte0 & 0x0F) * scale0;
                        sum1 += xv * quant.mxfp4Lookup(byte1 & 0x0F) * scale1;
                    }
                    if (gi1 < k) {
                        const xv = x[gi1];
                        sum0 += xv * quant.mxfp4Lookup(byte0 >> 4) * scale0;
                        sum1 += xv * quant.mxfp4Lookup(byte1 >> 4) * scale1;
                    }
                }
            }
        }
        y[row] = sum0;
        y[row + 1] = sum1;
    }

    while (row < n) : (row += 1) {
        var sum: f32 = 0.0;
        const rp = w + row * row_bytes;
        for (0..nb) |b| {
            const bp = rp + b * bpb;
            const scale = quant.fp8e4m3ToF32(bp[0]);
            const bk = b * qk;
            if (bk + qk - 1 < k) {
                var block_sum: f32 = 0.0;
                for (0..qk / 2) |j| {
                    const byte = bp[1 + j];
                    block_sum += x[bk + j] * quant.mxfp4Lookup(byte & 0x0F) +
                        x[bk + j + qk / 2] * quant.mxfp4Lookup(byte >> 4);
                }
                sum += block_sum * scale;
            } else {
                for (0..qk / 2) |j| {
                    const byte = bp[1 + j];
                    const v0 = quant.mxfp4Lookup(byte & 0x0F);
                    const v1 = quant.mxfp4Lookup(byte >> 4);
                    const gi0 = bk + j;
                    const gi1 = bk + j + qk / 2;
                    if (gi0 < k) sum += x[gi0] * v0 * scale;
                    if (gi1 < k) sum += x[gi1] * v1 * scale;
                }
            }
        }
        y[row] = sum;
    }
}

test "gemvMXFP4 uniform weights" {
    const bpb = backend_mod.mxfp4_block_bytes;
    var w: [2 * bpb]u8 = undefined;
    for (0..2) |r| {
        const base = r * bpb;
        w[base] = 127;
        for (1..17) |i| w[base + i] = 0x22;
    }
    var x: [32]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [2]f32 = undefined;
    gemvMXFP4(&x, &w, &y, 2, 32);
    for (0..2) |i| try std.testing.expectApproxEqAbs(@as(f32, 32.0), y[i], 1e-4);
}

test "gemvMXFP4 scale factor" {
    const bpb = backend_mod.mxfp4_block_bytes;
    var w: [bpb]u8 = undefined;
    w[0] = 128;
    for (1..17) |i| w[i] = 0x11;
    var x: [32]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvMXFP4(&x, &w, &y, 1, 32);
    try std.testing.expectApproxEqAbs(@as(f32, 32.0), y[0], 1e-4);
}

test "gemvNVFP4 uniform weights" {
    const bpb = backend_mod.nvfp4_block_bytes;
    var w: [bpb]u8 = undefined;
    w[0] = 0x38;
    for (1..9) |i| w[i] = 0x22;
    var x: [16]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvNVFP4(&x, &w, &y, 1, 16);
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), y[0], 1e-4);
}

test "gemvNVFP4 multiple rows" {
    const bpb = backend_mod.nvfp4_block_bytes;
    var w: [3 * bpb]u8 = undefined;
    for (0..3) |r| {
        const base = r * bpb;
        w[base] = if (r == 1) 0x40 else 0x38;
        for (1..9) |i| w[base + i] = 0x22;
    }
    var x: [16]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [3]f32 = undefined;
    gemvNVFP4(&x, &w, &y, 3, 16);
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), y[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 32.0), y[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), y[2], 1e-4);
}

test "gemvNVFP4 varying x" {
    const bpb = backend_mod.nvfp4_block_bytes;
    var w: [bpb]u8 = undefined;
    w[0] = 0x38;
    for (1..9) |i| w[i] = 0x22;
    var x: [16]f32 = undefined;
    for (0..16) |i| x[i] = @floatFromInt(i + 1);
    var y: [1]f32 = undefined;
    gemvNVFP4(&x, &w, &y, 1, 16);
    try std.testing.expectApproxEqAbs(@as(f32, 136.0), y[0], 1.0);
}

test "gemvMXFP4 varying x" {
    const bpb = backend_mod.mxfp4_block_bytes;
    var w: [bpb]u8 = undefined;
    w[0] = 127;
    for (1..17) |i| w[i] = 0x22;
    var x: [32]f32 = undefined;
    for (0..32) |i| x[i] = @floatFromInt(i + 1);
    var y: [1]f32 = undefined;
    gemvMXFP4(&x, &w, &y, 1, 32);
    try std.testing.expectApproxEqAbs(@as(f32, 528.0), y[0], 2.0);
}
