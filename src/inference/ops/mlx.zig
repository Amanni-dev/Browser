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
const quant = @import("quant.zig");

pub const mlx_group_size: usize = 64;
pub const mxfp4_group_size: usize = 32;

const bits_per_u32: usize = 32;
const nibbles_per_u32: usize = 8;
const bits_per_nibble: u32 = 4;
const bytes_per_u32: usize = 4;
const bits_per_byte: u32 = 8;
const u6_max_single_word_offset: u5 = 26;

pub fn wordsPerGroup(bits: u32) usize {
    return mlx_group_size * bits / bits_per_u32;
}

fn unpackU4(w: [*]const u32, idx: usize) u4 {
    const wi = idx / nibbles_per_u32;
    const bo: u5 = @intCast((idx % nibbles_per_u32) * bits_per_nibble);
    return @truncate(w[wi] >> bo);
}

fn unpackU6(w: [*]const u32, idx: usize) u6 {
    const bp = idx * 6;
    const wi = bp / bits_per_u32;
    const bo: u5 = @intCast(bp % bits_per_u32);
    if (bo <= u6_max_single_word_offset) return @truncate(w[wi] >> bo);
    const lo = w[wi] >> bo;
    const hi = w[wi + 1] << @intCast(bits_per_u32 - @as(u6, bo));
    return @truncate(lo | hi);
}

fn unpackU8(w: [*]const u32, idx: usize) u8 {
    const wi = idx / bytes_per_u32;
    const bo: u5 = @intCast((idx % bytes_per_u32) * bits_per_byte);
    return @truncate(w[wi] >> bo);
}

pub fn mlxGemvRaw(
    x: [*]const f32,
    pw: [*]const u32,
    sc: [*]const u16,
    bi: [*]const u16,
    y: [*]f32,
    n: usize,
    k: usize,
    bits: u32,
) void {
    mlxGemvRows(x, pw, sc, bi, y, 0, n, k, bits);
}

pub fn mlxGemvRows(
    x: [*]const f32,
    pw: [*]const u32,
    sc: [*]const u16,
    bi: [*]const u16,
    y: [*]f32,
    start_row: usize,
    n_rows: usize,
    k: usize,
    bits: u32,
) void {
    std.debug.assert(bits == 4 or bits == 6 or bits == 8);
    const gs = mlx_group_size;
    const gpr = (k + gs - 1) / gs;
    const wpg = wordsPerGroup(bits);
    const wpr = gpr * wpg;

    if (bits == 4) {
        mlxGemvQ4Rows(x, pw, sc, bi, y, start_row, n_rows, k, gpr, wpr);
    } else if (bits == 6) {
        mlxGemvQ6Rows(x, pw, sc, bi, y, start_row, n_rows, k, gpr, wpg, wpr);
    } else {
        mlxGemvQ8Rows(x, pw, sc, bi, y, start_row, n_rows, k, gpr, wpr);
    }
}

fn mlxGemvQ4Rows(
    x: [*]const f32,
    pw: [*]const u32,
    sc: [*]const u16,
    bi: [*]const u16,
    y: [*]f32,
    start_row: usize,
    n_rows: usize,
    k: usize,
    gpr: usize,
    wpr: usize,
) void {
    const gs = mlx_group_size;
    const V = nibbles_per_u32;
    const VecF32 = @Vector(V, f32);
    const VecU32 = @Vector(V, u32);
    const nibble_shifts: VecU32 = .{ 0, 4, 8, 12, 16, 20, 24, 28 };
    const mask4: VecU32 = @splat(0xF);
    const vzero: VecF32 = @splat(0.0);

    var row = start_row;
    while (row + 2 <= start_row + n_rows) : (row += 2) {
        var sum0: f32 = 0.0;
        var sum1: f32 = 0.0;
        const wr0 = pw + row * wpr;
        const wr1 = pw + (row + 1) * wpr;
        const sr0 = sc + row * gpr;
        const sr1 = sc + (row + 1) * gpr;
        const br0 = bi + row * gpr;
        const br1 = bi + (row + 1) * gpr;

        for (0..gpr) |g| {
            const scale0 = quant.bf16ToF32(sr0[g]);
            const scale1 = quant.bf16ToF32(sr1[g]);
            const bias0 = quant.bf16ToF32(br0[g]);
            const bias1 = quant.bf16ToF32(br1[g]);
            const xo = g * gs;
            const wo = g * wordsPerGroup(4);
            const elems = @min(gs, k - xo);
            const full_words = elems / V;

            var q_acc0: VecF32 = vzero;
            var q_acc1: VecF32 = vzero;
            var x_acc: VecF32 = vzero;

            for (0..full_words) |wi| {
                const xv: VecF32 = (x + xo + wi * V)[0..V].*;
                const w0: VecU32 = @splat(wr0[wo + wi]);
                const vals0: VecF32 = @floatFromInt((w0 >> nibble_shifts) & mask4);
                q_acc0 = @mulAdd(VecF32, xv, vals0, q_acc0);
                const w1: VecU32 = @splat(wr1[wo + wi]);
                const vals1: VecF32 = @floatFromInt((w1 >> nibble_shifts) & mask4);
                q_acc1 = @mulAdd(VecF32, xv, vals1, q_acc1);
                x_acc += xv;
            }
            const x_sum = @reduce(.Add, x_acc);
            sum0 += scale0 * @reduce(.Add, q_acc0) + bias0 * x_sum;
            sum1 += scale1 * @reduce(.Add, q_acc1) + bias1 * x_sum;

            const done = full_words * V;
            for (done..elems) |i| {
                const xval = x[xo + i];
                const val0: u32 = unpackU4(wr0 + wo, i);
                const val1: u32 = unpackU4(wr1 + wo, i);
                sum0 += xval * (scale0 * @as(f32, @floatFromInt(val0)) + bias0);
                sum1 += xval * (scale1 * @as(f32, @floatFromInt(val1)) + bias1);
            }
        }
        y[row] = sum0;
        y[row + 1] = sum1;
    }

    while (row < start_row + n_rows) : (row += 1) {
        var sum: f32 = 0.0;
        const wr = pw + row * wpr;
        const sr = sc + row * gpr;
        const br = bi + row * gpr;

        for (0..gpr) |g| {
            const scale = quant.bf16ToF32(sr[g]);
            const bias = quant.bf16ToF32(br[g]);
            const xo = g * gs;
            const wo = g * wordsPerGroup(4);
            const elems = @min(gs, k - xo);
            const full_words = elems / V;

            var q_acc: VecF32 = vzero;
            var x_acc: VecF32 = vzero;

            for (0..full_words) |wi| {
                const xv: VecF32 = (x + xo + wi * V)[0..V].*;
                const word: VecU32 = @splat(wr[wo + wi]);
                const vals: VecF32 = @floatFromInt((word >> nibble_shifts) & mask4);
                q_acc = @mulAdd(VecF32, xv, vals, q_acc);
                x_acc += xv;
            }
            sum += scale * @reduce(.Add, q_acc) + bias * @reduce(.Add, x_acc);

            const done = full_words * V;
            for (done..elems) |i| {
                const val: u32 = unpackU4(wr + wo, i);
                sum += x[xo + i] * (scale * @as(f32, @floatFromInt(val)) + bias);
            }
        }
        y[row] = sum;
    }
}

fn mlxGemvQ6Rows(
    x: [*]const f32,
    pw: [*]const u32,
    sc: [*]const u16,
    bi: [*]const u16,
    y: [*]f32,
    start_row: usize,
    n_rows: usize,
    k: usize,
    gpr: usize,
    wpg: usize,
    wpr: usize,
) void {
    const gs = mlx_group_size;
    for (start_row..start_row + n_rows) |row| {
        var sum: f32 = 0.0;
        const wr = pw + row * wpr;
        const sr = sc + row * gpr;
        const br = bi + row * gpr;
        for (0..gpr) |g| {
            const scale = quant.bf16ToF32(sr[g]);
            const bias = quant.bf16ToF32(br[g]);
            const xo = g * gs;
            const wo = g * wpg;
            const elems = @min(gs, k - xo);
            for (0..elems) |i| {
                const val: u32 = unpackU6(wr + wo, i);
                sum += x[xo + i] * (scale * @as(f32, @floatFromInt(val)) + bias);
            }
        }
        y[row] = sum;
    }
}

fn mlxGemvQ8Rows(
    x: [*]const f32,
    pw: [*]const u32,
    sc: [*]const u16,
    bi: [*]const u16,
    y: [*]f32,
    start_row: usize,
    n_rows: usize,
    k: usize,
    gpr: usize,
    wpr: usize,
) void {
    const gs = mlx_group_size;
    const V = bytes_per_u32;
    const VecF32 = @Vector(V, f32);
    const VecU32 = @Vector(V, u32);
    const byte_shifts: VecU32 = .{ 0, 8, 16, 24 };
    const mask8: VecU32 = @splat(0xFF);
    const vzero: VecF32 = @splat(0.0);

    for (start_row..start_row + n_rows) |row| {
        var sum: f32 = 0.0;
        const wr = pw + row * wpr;
        const sr = sc + row * gpr;
        const br = bi + row * gpr;
        for (0..gpr) |g| {
            const scale = quant.bf16ToF32(sr[g]);
            const bias = quant.bf16ToF32(br[g]);
            const xo = g * gs;
            const wo = g * wordsPerGroup(8);
            const elems = @min(gs, k - xo);
            const full_words = elems / V;

            var q_acc: VecF32 = vzero;
            var x_acc: VecF32 = vzero;

            for (0..full_words) |wi| {
                const xv: VecF32 = (x + xo + wi * V)[0..V].*;
                const word: VecU32 = @splat(wr[wo + wi]);
                const vals: VecF32 = @floatFromInt((word >> byte_shifts) & mask8);
                q_acc = @mulAdd(VecF32, xv, vals, q_acc);
                x_acc += xv;
            }
            sum += scale * @reduce(.Add, q_acc) + bias * @reduce(.Add, x_acc);

            const done = full_words * V;
            for (done..elems) |i| {
                const val: u32 = unpackU8(wr + wo, i);
                sum += x[xo + i] * (scale * @as(f32, @floatFromInt(val)) + bias);
            }
        }
        y[row] = sum;
    }
}

pub fn mlxMxfp4GemvRows(
    x: [*]const f32,
    pw: [*]const u32,
    scales_u8: [*]const u8,
    y: [*]f32,
    start_row: usize,
    n_rows: usize,
    k: usize,
) void {
    const gpr = (k + mxfp4_group_size - 1) / mxfp4_group_size;
    const wpg: usize = mxfp4_group_size * bits_per_nibble / bits_per_u32;
    const wpr = gpr * wpg;

    const V8 = @Vector(nibbles_per_u32, f32);

    for (start_row..start_row + n_rows) |row| {
        var acc: V8 = @splat(0.0);
        const wr = pw + row * wpr;
        const sr = scales_u8 + row * gpr;

        for (0..gpr) |g| {
            const scale = quant.e8m0ToF32(sr[g]);
            const sv: V8 = @splat(scale);
            const xo = g * mxfp4_group_size;
            const wo = g * wpg;
            const elems = @min(mxfp4_group_size, k - xo);

            const full_words = elems / nibbles_per_u32;
            for (0..full_words) |wi| {
                const word = wr[wo + wi];
                var vals: [nibbles_per_u32]f32 = undefined;
                inline for (0..nibbles_per_u32) |ni| {
                    const nibble: u8 = @truncate((word >> @as(u5, @intCast(ni * bits_per_nibble))) & 0xF);
                    vals[ni] = quant.mxfp4Lookup(nibble);
                }
                const v: V8 = vals;
                const xv: V8 = (x + xo + wi * nibbles_per_u32)[0..nibbles_per_u32].*;
                acc = @mulAdd(V8, sv * v, xv, acc);
            }

            const done = full_words * nibbles_per_u32;
            for (done..elems) |i| {
                const nibble = unpackU4(wr + wo, i);
                const val = quant.mxfp4Lookup(nibble);
                acc[0] += scale * val * x[xo + i];
            }
        }
        y[row] = @reduce(.Add, acc);
    }
}

pub fn mlxEmbLookup(
    out: [*]f32,
    pw: [*]const u32,
    sc: [*]const u16,
    bi: [*]const u16,
    row: usize,
    k: usize,
    bits: u32,
) void {
    std.debug.assert(bits == 4 or bits == 6 or bits == 8);
    const gs = mlx_group_size;
    const gpr = (k + gs - 1) / gs;
    const wpg = wordsPerGroup(bits);
    const wpr = gpr * wpg;
    const wr = pw + row * wpr;
    const sr = sc + row * gpr;
    const br = bi + row * gpr;
    for (0..gpr) |g| {
        const scale = quant.bf16ToF32(sr[g]);
        const bias = quant.bf16ToF32(br[g]);
        const xo = g * gs;
        const wo = g * wpg;
        const elems = @min(gs, k - xo);
        for (0..elems) |i| {
            const val: u32 = if (bits == 4) unpackU4(wr + wo, i) else if (bits == 8) unpackU8(wr + wo, i) else unpackU6(wr + wo, i);
            out[xo + i] = scale * @as(f32, @floatFromInt(val)) + bias;
        }
    }
}

test "wordsPerGroup" {
    try std.testing.expectEqual(@as(usize, 8), wordsPerGroup(4));
    try std.testing.expectEqual(@as(usize, 12), wordsPerGroup(6));
    try std.testing.expectEqual(@as(usize, 16), wordsPerGroup(8));
}

test "unpackU4" {
    const data = [_]u32{0x76543210};
    try std.testing.expectEqual(@as(u4, 0), unpackU4(&data, 0));
    try std.testing.expectEqual(@as(u4, 1), unpackU4(&data, 1));
    try std.testing.expectEqual(@as(u4, 2), unpackU4(&data, 2));
    try std.testing.expectEqual(@as(u4, 7), unpackU4(&data, 7));
}

test "unpackU6" {
    const data = [_]u32{ 0b00_111111, 0 };
    try std.testing.expectEqual(@as(u6, 63), unpackU6(&data, 0));

    const cross = [_]u32{ 0b11_000000_000000_000000_000000_000000, 0b0000_0000_0000_0000_0000_0000_0000_1010 };
    try std.testing.expectEqual(@as(u6, 43), unpackU6(&cross, 5));
}

test "mlxGemvRaw 4-bit basic" {
    var pw = [_]u32{ 0x76543210, 0, 0, 0, 0, 0, 0, 0 };
    const sc = [_]u16{0x3F80};
    const bi = [_]u16{0x0000};
    const x = [_]f32{ 1, 1, 1, 1, 1, 1, 1, 1 };
    var y = [_]f32{0};

    mlxGemvRaw(&x, &pw, &sc, &bi, &y, 1, 8, 4);

    try std.testing.expectApproxEqAbs(@as(f32, 28.0), y[0], 1e-3);
}

test "mlxGemvRaw 4-bit with bias" {
    var pw = [_]u32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    const sc = [_]u16{0x4000};
    const bi = [_]u16{0x3F80};
    const x = [_]f32{ 1, 1, 1, 1, 1, 1, 1, 1 };
    var y = [_]f32{0};

    mlxGemvRaw(&x, &pw, &sc, &bi, &y, 1, 8, 4);

    try std.testing.expectApproxEqAbs(@as(f32, 8.0), y[0], 1e-3);
}

test "mlxEmbLookup 4-bit basic" {
    var pw: [16]u32 = .{0} ** 16;
    pw[0] = 0x76543210;
    pw[8] = 0x55555555;
    const sc = [_]u16{ 0x3F80, 0x3F80 };
    const bi = [_]u16{ 0x0000, 0x0000 };
    var out: [8]f32 = undefined;

    mlxEmbLookup(&out, &pw, &sc, &bi, 1, 8, 4);

    for (0..8) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, 5.0), out[i], 1e-6);
    }
}
