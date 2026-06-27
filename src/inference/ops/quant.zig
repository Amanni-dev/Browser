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
const DType = @import("../format/format.zig").DType;

const f32_exp_bias: u32 = 127;
const f32_mant_bits: u5 = 23;
const fp8_e4m3_exp_bias: u32 = 7;
const fp8_e4m3_mant_bits: u5 = 3;
const fp8_e5m2_exp_bias: u32 = 15;
const fp8_e5m2_mant_bits: u5 = 2;
const fp8_e4m3_denorm_scale: f32 = 1.0 / 512.0;
const fp8_e5m2_denorm_scale: f32 = 1.0 / 65536.0;
const scale_6bit_mask: u8 = 63;
pub const quant_block_elems: usize = 32;
pub const q8_0_block_bytes: usize = 34;
pub const q4_0_block_bytes: usize = 18;

pub inline fn bf16ToF32(val: u16) f32 {
    return @bitCast(@as(u32, val) << 16);
}

pub inline fn mxfp4Lookup(nibble: u8) f32 {
    const table = [16]f32{
        0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    return table[nibble];
}

pub inline fn e8m0ToF32(e: u8) f32 {
    if (e == 0) return 0.0;
    return @bitCast(@as(u32, @intCast(e)) << f32_mant_bits);
}

pub inline fn getScaleMinK4(j: usize, q: []const u8, sc: *u8, m: *u8) void {
    if (j < 4) {
        sc.* = q[j] & scale_6bit_mask;
        m.* = q[j + 4] & scale_6bit_mask;
    } else {
        sc.* = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m.* = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

inline fn nvfp4Dequant(nibble: u8, block_scale_fp8: u8) f32 {
    return mxfp4Lookup(nibble) * fp8e4m3ToF32(block_scale_fp8);
}

pub const iq4nl_table: [16]i8 = .{ -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

fn fp8e4m3Compute(val: u8) f32 {
    const sign: u32 = @as(u32, val >> 7) << 31;
    const exp: u32 = (val >> 3) & 0x0F;
    const mant: u32 = val & 0x07;

    if (exp == 0x0F and mant == 0x07) {
        return @bitCast(sign | 0x7FC00000);
    }

    if (exp == 0) {
        if (mant == 0) return @bitCast(sign);
        const fmant: f32 = @floatFromInt(mant);
        const val_abs: f32 = fmant * fp8_e4m3_denorm_scale;
        return @bitCast(sign | @as(u32, @bitCast(val_abs)));
    }

    const exp_f32: u32 = (exp + f32_exp_bias - fp8_e4m3_exp_bias) << f32_mant_bits;
    const mant_f32: u32 = mant << (f32_mant_bits - fp8_e4m3_mant_bits);
    return @bitCast(sign | exp_f32 | mant_f32);
}

const fp8e4m3_lut = blk: {
    var table: [256]f32 = undefined;
    for (0..256) |i| table[i] = fp8e4m3Compute(@intCast(i));
    break :blk table;
};

pub inline fn fp8e4m3ToF32(val: u8) f32 {
    return fp8e4m3_lut[val];
}

fn fp8e5m2Compute(val: u8) f32 {
    const sign: u32 = @as(u32, val >> 7) << 31;
    const exp: u32 = (val >> 2) & 0x1F;
    const mant: u32 = val & 0x03;

    if (exp == 0x1F) {
        if (mant == 0) return @bitCast(sign | 0x7F800000);
        return @bitCast(sign | 0x7FC00000);
    }

    if (exp == 0) {
        if (mant == 0) return @bitCast(sign);
        const fmant: f32 = @floatFromInt(mant);
        const val_abs: f32 = fmant * fp8_e5m2_denorm_scale;
        return @bitCast(sign | @as(u32, @bitCast(val_abs)));
    }

    const exp_f32: u32 = (exp + f32_exp_bias - fp8_e5m2_exp_bias) << f32_mant_bits;
    const mant_f32: u32 = mant << (f32_mant_bits - fp8_e5m2_mant_bits);
    return @bitCast(sign | exp_f32 | mant_f32);
}

const fp8e5m2_lut = blk: {
    var table: [256]f32 = undefined;
    for (0..256) |i| table[i] = fp8e5m2Compute(@intCast(i));
    break :blk table;
};

pub inline fn fp8e5m2ToF32(val: u8) f32 {
    return fp8e5m2_lut[val];
}

pub fn dequantToF32(output: []f32, data: [*]const u8, dtype: DType, n: usize) void {
    switch (dtype) {
        .f32 => {
            const src: [*]const f32 = @ptrCast(@alignCast(data));
            @memcpy(output[0..n], src[0..n]);
        },
        .bf16 => {
            const src: [*]const u16 = @ptrCast(@alignCast(data));
            const V8u16 = @Vector(8, u16);
            const V8u32 = @Vector(8, u32);
            const shift: V8u32 = @splat(16);
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                const raw: V8u32 = @intCast(@as(V8u16, src[i..][0..8].*));
                output[i..][0..8].* = @bitCast(raw << shift);
            }
            while (i < n) : (i += 1) output[i] = bf16ToF32(src[i]);
        },
        .f16 => {
            const src: [*]const f16 = @ptrCast(@alignCast(data));
            const V8f16 = @Vector(8, f16);
            const V8f32 = @Vector(8, f32);
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                output[i..][0..8].* = @as(V8f32, @floatCast(@as(V8f16, src[i..][0..8].*)));
            }
            while (i < n) : (i += 1) output[i] = @floatCast(src[i]);
        },
        .q8_0 => {
            const n_blocks = (n + quant_block_elems - 1) / quant_block_elems;
            for (0..n_blocks) |b| {
                const blk = data[b * q8_0_block_bytes ..];
                const scale: f32 = @floatCast(@as(*const f16, @ptrCast(@alignCast(blk))).*);
                const count = @min(quant_block_elems, n - b * quant_block_elems);
                for (0..count) |i| {
                    output[b * quant_block_elems + i] = scale * @as(f32, @floatFromInt(@as(i8, @bitCast(blk[2 + i]))));
                }
            }
        },
        .q4_0 => {
            const n_blocks = (n + quant_block_elems - 1) / quant_block_elems;
            for (0..n_blocks) |b| {
                const blk = data[b * q4_0_block_bytes ..];
                const scale: f32 = @floatCast(@as(*const f16, @ptrCast(@alignCast(blk))).*);
                const nibbles = blk[2..];
                const count = @min(quant_block_elems, n - b * quant_block_elems);
                for (0..count) |i| {
                    const byte = nibbles[i / 2];
                    const nibble: i8 = if (i % 2 == 0)
                        @as(i8, @intCast(byte & 0xF)) - 8
                    else
                        @as(i8, @intCast(byte >> 4)) - 8;
                    output[b * quant_block_elems + i] = scale * @as(f32, @floatFromInt(nibble));
                }
            }
        },
        else => {
            @panic("dequantToF32: unsupported dtype");
        },
    }
}

pub fn gemvNvfp4St(x: [*]const f32, weight: [*]const u8, scale: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    std.debug.assert(k % 16 == 0);
    const bytes_per_row = k / 2;
    const scales_per_row = k / 16;
    const V8 = @Vector(8, f32);

    for (0..n) |row| {
        var acc: V8 = @splat(0.0);
        const w_row = weight + row * bytes_per_row;
        const s_row = scale + row * scales_per_row;
        for (0..scales_per_row) |g| {
            const sv: V8 = @splat(fp8e4m3ToF32(s_row[g]));
            const base = g * 16;

            var vals: [16]f32 = undefined;
            inline for (0..8) |j| {
                const byte = w_row[g * 8 + j];
                vals[2 * j] = mxfp4Lookup(byte & 0x0F);
                vals[2 * j + 1] = mxfp4Lookup(byte >> 4);
            }

            const v0: V8 = vals[0..8].*;
            const x0: V8 = x[base..][0..8].*;
            acc = @mulAdd(V8, sv * v0, x0, acc);

            const v1: V8 = vals[8..16].*;
            const x1: V8 = x[base + 8 ..][0..8].*;
            acc = @mulAdd(V8, sv * v1, x1, acc);
        }
        y[row] = @reduce(.Add, acc);
    }
}

test "bf16ToF32" {
    try std.testing.expectEqual(@as(f32, 1.0), bf16ToF32(0x3F80));
    try std.testing.expectEqual(@as(f32, -1.0), bf16ToF32(0xBF80));
    try std.testing.expectEqual(@as(f32, 0.0), bf16ToF32(0x0000));
    try std.testing.expectEqual(@as(f32, 2.0), bf16ToF32(0x4000));
    try std.testing.expectEqual(@as(f32, 0.5), bf16ToF32(0x3F00));
    try std.testing.expectEqual(@as(f32, -0.0), bf16ToF32(0x8000));
    try std.testing.expect(std.math.isInf(bf16ToF32(0x7F80)));
    try std.testing.expect(std.math.isNan(bf16ToF32(0x7FC0)));
}

test "bf16ToF32 non-power-of-2 values" {
    try std.testing.expectEqual(@as(f32, 1.5), bf16ToF32(0x3FC0));
    try std.testing.expectEqual(@as(f32, 3.0), bf16ToF32(0x4040));
    try std.testing.expectEqual(@as(f32, -3.5), bf16ToF32(0xC060));
    const smallest = bf16ToF32(0x0080);
    try std.testing.expect(smallest > 0.0);
    try std.testing.expect(smallest < 1e-37);
}

test "mxfp4Lookup" {
    try std.testing.expectEqual(@as(f32, 0.0), mxfp4Lookup(0));
    try std.testing.expectEqual(@as(f32, 0.5), mxfp4Lookup(1));
    try std.testing.expectEqual(@as(f32, 1.0), mxfp4Lookup(2));
    try std.testing.expectEqual(@as(f32, 6.0), mxfp4Lookup(7));
    try std.testing.expectEqual(@as(f32, -0.0), mxfp4Lookup(8));
    try std.testing.expectEqual(@as(f32, -0.5), mxfp4Lookup(9));
    try std.testing.expectEqual(@as(f32, -1.0), mxfp4Lookup(10));
    try std.testing.expectEqual(@as(f32, -6.0), mxfp4Lookup(15));
}

test "e8m0ToF32" {
    try std.testing.expectEqual(@as(f32, 1.0), e8m0ToF32(127));
    try std.testing.expectEqual(@as(f32, 2.0), e8m0ToF32(128));
    try std.testing.expectEqual(@as(f32, 0.5), e8m0ToF32(126));
    try std.testing.expectEqual(@as(f32, 0.0), e8m0ToF32(0));
    try std.testing.expectEqual(@as(f32, std.math.pow(f32, 2.0, 127.0)), e8m0ToF32(254));
}

test "getScaleMinK4" {
    var scales = [_]u8{ 0x3F, 0x1F, 0x0F, 0x07, 0x3E, 0x1E, 0x0E, 0x06, 0x12, 0x34, 0x56, 0x78 };
    var sc: u8 = undefined;
    var m: u8 = undefined;
    getScaleMinK4(0, &scales, &sc, &m);
    try std.testing.expectEqual(@as(u8, 0x3F), sc);
    try std.testing.expectEqual(@as(u8, 0x3E), m);
    getScaleMinK4(4, &scales, &sc, &m);
    try std.testing.expectEqual(@as(u8, 0x02), sc);
    try std.testing.expectEqual(@as(u8, 0x01), m);
}

test "iq4nl_table" {
    const expected = [16]i8{ -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    try std.testing.expectEqual(@as(usize, 16), iq4nl_table.len);
    for (0..16) |i| {
        try std.testing.expectEqual(expected[i], iq4nl_table[i]);
    }
    for (1..16) |i| {
        try std.testing.expect(iq4nl_table[i] > iq4nl_table[i - 1]);
    }
}

test "nvfp4Dequant" {
    try std.testing.expectEqual(@as(f32, 1.0), nvfp4Dequant(2, 0x38));
    try std.testing.expectEqual(@as(f32, 0.0), nvfp4Dequant(0, 0x38));
    try std.testing.expectEqual(@as(f32, 4.0), nvfp4Dequant(4, 0x40));
    try std.testing.expectEqual(@as(f32, 0.5), nvfp4Dequant(1, 0x38));
    try std.testing.expectEqual(@as(f32, 1.5), nvfp4Dequant(3, 0x38));
    try std.testing.expectEqual(@as(f32, -0.0), nvfp4Dequant(8, 0x38));
    try std.testing.expectEqual(@as(f32, -1.0), nvfp4Dequant(10, 0x38));
    try std.testing.expectEqual(@as(f32, -4.0), nvfp4Dequant(12, 0x40));
}

test "fp8e4m3ToF32" {
    try std.testing.expectEqual(@as(f32, 0.0), fp8e4m3ToF32(0x00));
    try std.testing.expectEqual(@as(f32, 1.0), fp8e4m3ToF32(0x38));
    try std.testing.expectEqual(@as(f32, -1.0), fp8e4m3ToF32(0xB8));
    try std.testing.expectEqual(@as(f32, 1.5), fp8e4m3ToF32(0x3C));
    try std.testing.expectEqual(@as(f32, 2.0), fp8e4m3ToF32(0x40));
    try std.testing.expectEqual(@as(f32, 240.0), fp8e4m3ToF32(0x77));
    try std.testing.expect(std.math.isNan(fp8e4m3ToF32(0x7F)));
    const smallest = fp8e4m3ToF32(0x01);
    try std.testing.expectEqual(@as(f32, 1.0 / 512.0), smallest);
}

test "fp8e5m2ToF32" {
    try std.testing.expectEqual(@as(f32, 0.0), fp8e5m2ToF32(0x00));
    try std.testing.expectEqual(@as(f32, 1.0), fp8e5m2ToF32(0x3C));
    try std.testing.expectEqual(@as(f32, -1.0), fp8e5m2ToF32(0xBC));
    try std.testing.expectEqual(@as(f32, 1.5), fp8e5m2ToF32(0x3E));
    try std.testing.expectEqual(@as(f32, 2.0), fp8e5m2ToF32(0x40));
    try std.testing.expect(std.math.isInf(fp8e5m2ToF32(0x7C)));
    try std.testing.expect(std.math.isInf(fp8e5m2ToF32(0xFC)));
    try std.testing.expect(std.math.isNan(fp8e5m2ToF32(0x7D)));
    const smallest = fp8e5m2ToF32(0x01);
    try std.testing.expectEqual(@as(f32, 1.0 / 65536.0), smallest);
}

test "gemvNvfp4St basic" {
    const x = [16]f32{ 1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    const weight = [8]u8{ 0x02, 0, 0, 0, 0, 0, 0, 0 };
    const scale = [1]u8{0x38};
    var y = [1]f32{99.0};
    gemvNvfp4St(&x, &weight, &scale, &y, 1, 16);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), y[0], 1e-6);
}

test "gemvNvfp4St multi-row" {
    const x = [16]f32{ 1.0, 1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    const weight = [16]u8{ 0x42, 0, 0, 0, 0, 0, 0, 0, 0x64, 0, 0, 0, 0, 0, 0, 0 };
    const scale = [2]u8{ 0x38, 0x38 };
    var y = [2]f32{ 0, 0 };
    gemvNvfp4St(&x, &weight, &scale, &y, 2, 16);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), y[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), y[1], 1e-6);
}

test "dequantToF32 f32 pass-through" {
    const input = [_]f32{ 1.0, -2.5, 0.0, 3.14 };
    const data: [*]const u8 = @ptrCast(&input);
    var output: [4]f32 = undefined;
    dequantToF32(&output, data, .f32, 4);
    for (0..4) |i| try std.testing.expectApproxEqAbs(input[i], output[i], 1e-6);
}

test "dequantToF32 bf16" {
    const input = [_]u16{ 0x3F80, 0xBF80, 0x0000, 0x4000 };
    const data: [*]const u8 = @ptrCast(&input);
    var output: [4]f32 = undefined;
    dequantToF32(&output, data, .bf16, 4);
    try std.testing.expectEqual(@as(f32, 1.0), output[0]);
    try std.testing.expectEqual(@as(f32, -1.0), output[1]);
    try std.testing.expectEqual(@as(f32, 0.0), output[2]);
    try std.testing.expectEqual(@as(f32, 2.0), output[3]);
}

test "dequantToF32 q8_0" {
    var block: [q8_0_block_bytes]u8 align(2) = undefined;
    std.mem.writeInt(u16, block[0..2], 0x4000, .little);
    for (0..32) |i| block[2 + i] = @intCast(i + 1);
    var output: [32]f32 = undefined;
    dequantToF32(&output, &block, .q8_0, 32);
    for (0..32) |i| {
        const expected: f32 = 2.0 * @as(f32, @floatFromInt(i + 1));
        try std.testing.expectApproxEqAbs(expected, output[i], 0.01);
    }
}

test "dequantToF32 q8_0 negative values" {
    var block: [q8_0_block_bytes]u8 align(2) = undefined;
    std.mem.writeInt(u16, block[0..2], 0x3E00, .little);
    block[2] = @bitCast(@as(i8, -128));
    block[3] = @bitCast(@as(i8, -1));
    block[4] = @bitCast(@as(i8, 0));
    block[5] = @bitCast(@as(i8, 127));
    for (6..34) |i| block[i] = @bitCast(@as(i8, 1));
    var output: [32]f32 = undefined;
    dequantToF32(&output, &block, .q8_0, 32);
    try std.testing.expectApproxEqAbs(@as(f32, -192.0), output[0], 0.1);
    try std.testing.expectApproxEqAbs(@as(f32, -1.5), output[1], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), output[2], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 190.5), output[3], 0.1);
}

test "dequantToF32 q4_0" {
    var block: [q4_0_block_bytes]u8 align(2) = undefined;
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little);
    for (2..q4_0_block_bytes) |i| block[i] = 0xF3;
    var output: [quant_block_elems]f32 = undefined;
    dequantToF32(&output, &block, .q4_0, quant_block_elems);
    for (0..quant_block_elems) |i| {
        const expected: f32 = if (i % 2 == 0) -5.0 else 7.0;
        try std.testing.expectApproxEqAbs(expected, output[i], 0.01);
    }
}
