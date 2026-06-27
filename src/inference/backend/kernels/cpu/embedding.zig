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
const DType = backend_mod.DType;

const quant_block_elems = backend_mod.quant_block_elems;
const quant_super_block_elems = backend_mod.quant_super_block_elems;
const q4_0_block_bytes = backend_mod.q4_0_block_bytes;
const q5_0_block_bytes = backend_mod.q5_0_block_bytes;
const q8_0_block_bytes = backend_mod.q8_0_block_bytes;
const q6_k_block_bytes = backend_mod.q6_k_block_bytes;
const q4_k_block_bytes = backend_mod.q4_k_block_bytes;
const q5_k_block_bytes = backend_mod.q5_k_block_bytes;
const mxfp4_block_bytes = backend_mod.mxfp4_block_bytes;

const q6_k_ql_chunk_bytes: usize = 64;
const q6_k_qh_offset: usize = 128;
const q6_k_qh_chunk_bytes: usize = 32;
const q6_k_sc_offset: usize = 192;
const q6_k_sc_chunk_bytes: usize = 8;
const q6_k_d_offset: usize = 208;
const q6_k_chunk_elems = quant_super_block_elems / 2;
const q4_0_dequant_bias: i8 = -8;
const q5_0_dequant_bias: i8 = -16;
const q6_k_dequant_bias: i8 = -32;
const q5_k_high_bit_value: f32 = 16.0;
const group_elems = quant_super_block_elems / 4;
const qh_2bit_mask: u8 = 3;

pub fn embLookup(data: [*]const u8, dtype: DType, token_id: u32, output: [*]f32, dim: usize) void {
    switch (dtype) {
        .q4_0 => embQ4_0(data, token_id, output, dim),
        .q5_0 => embQ5_0(data, token_id, output, dim),
        .q8_0 => embQ8_0(data, token_id, output, dim),
        .q6_k => embQ6_K(data, token_id, output, dim),
        .mxfp4 => embMXFP4(data, token_id, output, dim),
        .bf16 => {
            const w: [*]const u16 = @ptrCast(@alignCast(data));
            const base = token_id * dim;
            const V8u16 = @Vector(8, u16);
            const V8u32 = @Vector(8, u32);
            const shift: V8u32 = @splat(16);
            var i: usize = 0;
            while (i + 8 <= dim) : (i += 8) {
                const raw: V8u32 = @intCast(@as(V8u16, w[base + i ..][0..8].*));
                output[i..][0..8].* = @bitCast(raw << shift);
            }
            while (i < dim) : (i += 1) output[i] = quant.bf16ToF32(w[base + i]);
        },
        .f16 => {
            const w: [*]const f16 = @ptrCast(@alignCast(data));
            const base = token_id * dim;
            const V8f16 = @Vector(8, f16);
            const V8f32 = @Vector(8, f32);
            var i: usize = 0;
            while (i + 8 <= dim) : (i += 8) {
                output[i..][0..8].* = @as(V8f32, @floatCast(@as(V8f16, w[base + i ..][0..8].*)));
            }
            while (i < dim) : (i += 1) output[i] = @floatCast(w[base + i]);
        },
        .f32 => {
            const w: [*]const f32 = @ptrCast(@alignCast(data));
            @memcpy(output[0..dim], w[token_id * dim ..][0..dim]);
        },
        .q4_k => embQ4_K(data, token_id, output, dim),
        .q5_k => embQ5_K(data, token_id, output, dim),
        else => @panic("embLookup: unsupported embedding dtype"),
    }
}

pub fn embQ4_0(data: [*]const u8, tok: u32, out: [*]f32, dim: usize) void {
    const nb = (dim + quant_block_elems - 1) / quant_block_elems;
    const rp = data + tok * nb * q4_0_block_bytes;
    for (0..nb) |b| {
        const bp = rp + b * q4_0_block_bytes;
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little))));
        for (0..quant_block_elems / 2) |j| {
            const byte = bp[2 + j];
            const x0 = @as(i8, @intCast(byte & 0x0F)) + q4_0_dequant_bias;
            const x1 = @as(i8, @intCast(byte >> 4)) + q4_0_dequant_bias;
            const gi0 = b * quant_block_elems + j;
            const gi1 = b * quant_block_elems + j + quant_block_elems / 2;
            if (gi0 < dim) out[gi0] = @as(f32, @floatFromInt(x0)) * d;
            if (gi1 < dim) out[gi1] = @as(f32, @floatFromInt(x1)) * d;
        }
    }
}

pub fn embQ8_0(data: [*]const u8, tok: u32, out: [*]f32, dim: usize) void {
    const nb = (dim + quant_block_elems - 1) / quant_block_elems;
    const rp = data + tok * nb * q8_0_block_bytes;
    for (0..nb) |b| {
        const bp = rp + b * q8_0_block_bytes;
        const s: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little))));
        for (0..quant_block_elems) |i| {
            const idx = b * quant_block_elems + i;
            if (idx < dim) {
                out[idx] = @as(f32, @floatFromInt(@as(i8, @bitCast(bp[2 + i])))) * s;
            }
        }
    }
}

pub fn embQ5_0(data: [*]const u8, tok: u32, out: [*]f32, dim: usize) void {
    const nb = (dim + quant_block_elems - 1) / quant_block_elems;
    const rp = data + tok * nb * q5_0_block_bytes;
    for (0..nb) |b| {
        const bp = rp + b * q5_0_block_bytes;
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little))));
        const qh = std.mem.readInt(u32, bp[2..6], .little);
        const half = quant_block_elems / 2;
        for (0..half) |j| {
            const byte = bp[6 + j];
            const lo_nib: u8 = byte & 0x0F;
            const hi_nib: u8 = byte >> 4;
            const hb0: u8 = @truncate((qh >> @intCast(j)) & 1);
            const hb1: u8 = @truncate((qh >> @intCast(j + half)) & 1);
            const v0: i8 = @as(i8, @intCast(lo_nib | (hb0 << 4))) + q5_0_dequant_bias;
            const v1: i8 = @as(i8, @intCast(hi_nib | (hb1 << 4))) + q5_0_dequant_bias;
            const gi0 = b * quant_block_elems + j;
            const gi1 = b * quant_block_elems + j + half;
            if (gi0 < dim) out[gi0] = @as(f32, @floatFromInt(v0)) * d;
            if (gi1 < dim) out[gi1] = @as(f32, @floatFromInt(v1)) * d;
        }
    }
}

pub fn embQ6_K(data: [*]const u8, tok: u32, out: [*]f32, dim: usize) void {
    const nb = (dim + quant_super_block_elems - 1) / quant_super_block_elems;
    const rp = data + tok * nb * q6_k_block_bytes;
    for (0..nb) |b| {
        const bp = rp + b * q6_k_block_bytes;
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[q6_k_d_offset..][0..2], .little))));
        var chunk: usize = 0;
        while (chunk < 2) : (chunk += 1) {
            const ql = bp + chunk * q6_k_ql_chunk_bytes;
            const qh = bp + q6_k_qh_offset + chunk * q6_k_qh_chunk_bytes;
            const sc: [*]const i8 = @ptrCast(bp + q6_k_sc_offset + chunk * q6_k_sc_chunk_bytes);
            const base = b * quant_super_block_elems + chunk * q6_k_chunk_elems;
            for (0..quant_block_elems) |l| {
                const is: usize = l / 16;
                const q1: i8 = @as(i8, @intCast((ql[l] & 0x0F) | ((@as(u8, @truncate(qh[l] >> 0)) & qh_2bit_mask) << 4))) + q6_k_dequant_bias;
                const q2: i8 = @as(i8, @intCast((ql[l + 32] & 0x0F) | ((@as(u8, @truncate(qh[l] >> 2)) & qh_2bit_mask) << 4))) + q6_k_dequant_bias;
                const q3: i8 = @as(i8, @intCast((ql[l] >> 4) | ((@as(u8, @truncate(qh[l] >> 4)) & qh_2bit_mask) << 4))) + q6_k_dequant_bias;
                const q4: i8 = @as(i8, @intCast((ql[l + 32] >> 4) | ((@as(u8, @truncate(qh[l] >> 6)) & qh_2bit_mask) << 4))) + q6_k_dequant_bias;
                const gi0 = base + l;
                const gi1 = base + l + 32;
                const gi2 = base + l + 64;
                const gi3 = base + l + 96;
                if (gi0 < dim) out[gi0] = d * @as(f32, @floatFromInt(sc[is + 0])) * @as(f32, @floatFromInt(q1));
                if (gi1 < dim) out[gi1] = d * @as(f32, @floatFromInt(sc[is + 2])) * @as(f32, @floatFromInt(q2));
                if (gi2 < dim) out[gi2] = d * @as(f32, @floatFromInt(sc[is + 4])) * @as(f32, @floatFromInt(q3));
                if (gi3 < dim) out[gi3] = d * @as(f32, @floatFromInt(sc[is + 6])) * @as(f32, @floatFromInt(q4));
            }
        }
    }
}

pub fn embQ4_K(data: [*]const u8, tok: u32, out: [*]f32, dim: usize) void {
    const nb = (dim + quant_super_block_elems - 1) / quant_super_block_elems;
    const rp = data + @as(usize, tok) * nb * q4_k_block_bytes;
    for (0..nb) |b| {
        const bp = rp + b * q4_k_block_bytes;
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little))));
        const dmin: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[2..4], .little))));
        const scales = bp[4..16];
        const qs = bp + 16;
        for (0..4) |g| {
            const ql_off = g * quant_block_elems;
            var sc_lo: u8 = undefined;
            var m_lo: u8 = undefined;
            var sc_hi: u8 = undefined;
            var m_hi: u8 = undefined;
            quant.getScaleMinK4(g * 2, scales, &sc_lo, &m_lo);
            quant.getScaleMinK4(g * 2 + 1, scales, &sc_hi, &m_hi);
            const d_lo = d * @as(f32, @floatFromInt(sc_lo));
            const dm_lo = dmin * @as(f32, @floatFromInt(m_lo));
            const d_hi = d * @as(f32, @floatFromInt(sc_hi));
            const dm_hi = dmin * @as(f32, @floatFromInt(m_hi));
            for (0..quant_block_elems) |l| {
                const gi = b * quant_super_block_elems + g * group_elems + l;
                if (gi >= dim) break;
                out[gi] = d_lo * @as(f32, @floatFromInt(qs[ql_off + l] & 0x0F)) - dm_lo;
            }
            for (0..quant_block_elems) |l| {
                const gi = b * quant_super_block_elems + g * group_elems + quant_block_elems + l;
                if (gi >= dim) break;
                out[gi] = d_hi * @as(f32, @floatFromInt(qs[ql_off + l] >> 4)) - dm_hi;
            }
        }
    }
}

pub fn embQ5_K(data: [*]const u8, tok: u32, out: [*]f32, dim: usize) void {
    const nb = (dim + quant_super_block_elems - 1) / quant_super_block_elems;
    const rp = data + @as(usize, tok) * nb * q5_k_block_bytes;
    for (0..nb) |b| {
        const bp = rp + b * q5_k_block_bytes;
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little))));
        const dmin: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[2..4], .little))));
        const scales = bp[4..16];
        const qh = bp + 16;
        const qs = bp + 48;
        for (0..4) |g| {
            const ql_off = g * quant_block_elems;
            const umask1: u8 = @as(u8, 1) << @intCast(g * 2);
            const umask2: u8 = @as(u8, 2) << @intCast(g * 2);
            var sc_lo: u8 = undefined;
            var m_lo: u8 = undefined;
            var sc_hi: u8 = undefined;
            var m_hi: u8 = undefined;
            quant.getScaleMinK4(g * 2, scales, &sc_lo, &m_lo);
            quant.getScaleMinK4(g * 2 + 1, scales, &sc_hi, &m_hi);
            const d_lo = d * @as(f32, @floatFromInt(sc_lo));
            const dm_lo = dmin * @as(f32, @floatFromInt(m_lo));
            const d_hi = d * @as(f32, @floatFromInt(sc_hi));
            const dm_hi = dmin * @as(f32, @floatFromInt(m_hi));
            for (0..quant_block_elems) |l| {
                const gi = b * quant_super_block_elems + g * group_elems + l;
                if (gi >= dim) break;
                const lo: f32 = @floatFromInt(qs[ql_off + l] & 0x0F);
                const hi: f32 = if ((qh[l] & umask1) != 0) q5_k_high_bit_value else 0.0;
                out[gi] = d_lo * (lo + hi) - dm_lo;
            }
            for (0..quant_block_elems) |l| {
                const gi = b * quant_super_block_elems + g * group_elems + quant_block_elems + l;
                if (gi >= dim) break;
                const lo: f32 = @floatFromInt(qs[ql_off + l] >> 4);
                const hi: f32 = if ((qh[l] & umask2) != 0) q5_k_high_bit_value else 0.0;
                out[gi] = d_hi * (lo + hi) - dm_hi;
            }
        }
    }
}

pub fn embMXFP4(data: [*]const u8, tok: u32, out: [*]f32, dim: usize) void {
    const nb = (dim + quant_block_elems - 1) / quant_block_elems;
    const rp = data + tok * nb * mxfp4_block_bytes;
    for (0..nb) |b| {
        const bp = rp + b * mxfp4_block_bytes;
        const d = quant.e8m0ToF32(bp[0]);
        for (0..quant_block_elems / 2) |j| {
            const byte = bp[1 + j];
            const v0 = quant.mxfp4Lookup(byte & 0x0F);
            const v1 = quant.mxfp4Lookup(byte >> 4);
            const gi0 = b * quant_block_elems + j;
            const gi1 = b * quant_block_elems + j + quant_block_elems / 2;
            if (gi0 < dim) out[gi0] = v0 * d;
            if (gi1 < dim) out[gi1] = v1 * d;
        }
    }
}

test "embLookup f32 passthrough" {
    const dim = 4;
    const vocab = 3;
    var weights: [vocab * dim]f32 = .{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0 };
    var out: [dim]f32 = undefined;

    embLookup(@ptrCast(&weights), .f32, 0, &out, dim);
    for (0..dim) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(i + 1)), out[i], 1e-6);
    }

    embLookup(@ptrCast(&weights), .f32, 2, &out, dim);
    for (0..dim) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(i + 9)), out[i], 1e-6);
    }
}

test "embLookup bf16 converts correctly" {
    const dim = 4;
    var weights = [_]u16{ 0x3F80, 0x4000, 0xBF80, 0x3F00 };
    var out: [dim]f32 = undefined;

    embLookup(@ptrCast(&weights), .bf16, 0, &out, dim);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), out[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), out[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), out[3], 1e-6);
}

test "embQ8_0 dequantizes single block" {
    const dim = 32;
    var block: [q8_0_block_bytes]u8 = undefined;
    block[0] = 0x00;
    block[1] = 0x3C;
    for (0..32) |i| block[2 + i] = @bitCast(@as(i8, @intCast(i)));

    var out: [dim]f32 = undefined;
    embQ8_0(&block, 0, &out, dim);

    for (0..32) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(i)), out[i], 1e-4);
    }
}

test "embQ4_0 dequantizes single block" {
    const dim = 32;
    var block: [q4_0_block_bytes]u8 = undefined;
    block[0] = 0x00;
    block[1] = 0x40;
    for (0..16) |i| block[2 + i] = 0x88;

    var out: [dim]f32 = undefined;
    embQ4_0(&block, 0, &out, dim);

    for (0..dim) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), out[i], 1e-6);
    }

    block[2] = 0xF0;
    embQ4_0(&block, 0, &out, dim);
    try std.testing.expectApproxEqAbs(@as(f32, -16.0), out[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 14.0), out[16], 1e-4);
}

test "embLookup f16 converts correctly" {
    const dim = 4;
    var weights = [_]f16{ 1.0, -0.5, 2.0, 0.25 };
    var out: [dim]f32 = undefined;

    embLookup(@ptrCast(&weights), .f16, 0, &out, dim);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), out[0], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, -0.5), out[1], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), out[2], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), out[3], 1e-3);
}

test "embQ5_0 dequantizes single block" {
    const dim = 32;
    var block: [q5_0_block_bytes]u8 = undefined;
    block[0] = 0x00;
    block[1] = 0x3C;
    block[2] = 0;
    block[3] = 0;
    block[4] = 0;
    block[5] = 0;
    for (6..22) |i| block[i] = 0x00;

    var out: [dim]f32 = undefined;
    embQ5_0(&block, 0, &out, dim);
    for (0..dim) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, -16.0), out[i], 1e-4);
    }

    block[6] = 0x0F;
    block[2] = 0x01;
    embQ5_0(&block, 0, &out, dim);
    try std.testing.expectApproxEqAbs(@as(f32, 15.0), out[0], 1e-4);
}

test "embQ6_K dequantizes zero block" {
    const dim = quant_super_block_elems;
    var block: [q6_k_block_bytes]u8 = @splat(0);
    block[q6_k_d_offset] = 0x00;
    block[q6_k_d_offset + 1] = 0x3C;
    for (q6_k_sc_offset..q6_k_d_offset) |i| block[i] = 1;

    var out: [dim]f32 = undefined;
    embQ6_K(&block, 0, &out, dim);
    for (0..dim) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, -32.0), out[i], 1e-4);
    }
}

test "embQ4_K dequantizes zero nibbles" {
    const dim = quant_super_block_elems;
    var block: [q4_k_block_bytes]u8 = @splat(0);
    block[0] = 0x00;
    block[1] = 0x3C;
    block[4] = 1;
    block[5] = 1;
    block[6] = 1;
    block[7] = 1;
    block[12] = 1;
    block[13] = 1;
    block[14] = 1;
    block[15] = 1;

    var out: [dim]f32 = undefined;
    embQ4_K(&block, 0, &out, dim);
    for (0..dim) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), out[i], 1e-4);
    }
}

test "embQ4_K dequantizes non-zero nibbles" {
    const dim = quant_super_block_elems;
    var block: [q4_k_block_bytes]u8 = @splat(0);
    block[0] = 0x00;
    block[1] = 0x40;
    block[4] = 1;
    block[5] = 1;
    block[6] = 1;
    block[7] = 1;
    block[12] = 1;
    block[13] = 1;
    block[14] = 1;
    block[15] = 1;
    for (16..144) |i| block[i] = 0x55;

    var out: [dim]f32 = undefined;
    embQ4_K(&block, 0, &out, dim);
    for (0..dim) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, 10.0), out[i], 1e-2);
    }
}

test "embLookup f32 smoke" {
    const dim = 4;
    var dummy_data = [_]u8{0} ** 256;
    var out = [_]f32{ 99, 99, 99, 99 };
    embLookup(&dummy_data, .f32, 0, &out, dim);
    for (&out) |v| try std.testing.expectApproxEqAbs(@as(f32, 0.0), v, 1e-6);
}
