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

const iq4_xs_scale_bias: i32 = -32;
const iq4_xs_scale_hi_mask: u16 = 0x03;

pub fn gemvIQ4_NL(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const bpb = backend_mod.iq4_nl_block_bytes;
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
            const d0: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp0[0..2], .little))));
            const d1: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp1[0..2], .little))));
            const bk = b * qk;
            var block_sum0: f32 = 0.0;
            var block_sum1: f32 = 0.0;
            if (bk + qk - 1 < k) {
                for (0..qk / 2) |j| {
                    const byte0 = bp0[2 + j];
                    const byte1 = bp1[2 + j];
                    const xlo = x[bk + j];
                    const xhi = x[bk + j + qk / 2];
                    block_sum0 += xlo * @as(f32, @floatFromInt(quant.iq4nl_table[byte0 & 0x0F])) +
                        xhi * @as(f32, @floatFromInt(quant.iq4nl_table[byte0 >> 4]));
                    block_sum1 += xlo * @as(f32, @floatFromInt(quant.iq4nl_table[byte1 & 0x0F])) +
                        xhi * @as(f32, @floatFromInt(quant.iq4nl_table[byte1 >> 4]));
                }
            } else {
                for (0..qk / 2) |j| {
                    const byte0 = bp0[2 + j];
                    const byte1 = bp1[2 + j];
                    const gi0 = bk + j;
                    const gi1 = bk + j + qk / 2;
                    if (gi0 < k) {
                        const xv = x[gi0];
                        block_sum0 += xv * @as(f32, @floatFromInt(quant.iq4nl_table[byte0 & 0x0F]));
                        block_sum1 += xv * @as(f32, @floatFromInt(quant.iq4nl_table[byte1 & 0x0F]));
                    }
                    if (gi1 < k) {
                        const xv = x[gi1];
                        block_sum0 += xv * @as(f32, @floatFromInt(quant.iq4nl_table[byte0 >> 4]));
                        block_sum1 += xv * @as(f32, @floatFromInt(quant.iq4nl_table[byte1 >> 4]));
                    }
                }
            }
            sum0 += block_sum0 * d0;
            sum1 += block_sum1 * d1;
        }
        y[row] = sum0;
        y[row + 1] = sum1;
    }

    while (row < n) : (row += 1) {
        var sum: f32 = 0.0;
        const rp = w + row * row_bytes;
        for (0..nb) |b| {
            const bp = rp + b * bpb;
            const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little))));
            const bk = b * qk;
            var block_sum: f32 = 0.0;
            if (bk + qk - 1 < k) {
                for (0..qk / 2) |j| {
                    const byte = bp[2 + j];
                    block_sum += x[bk + j] * @as(f32, @floatFromInt(quant.iq4nl_table[byte & 0x0F])) +
                        x[bk + j + qk / 2] * @as(f32, @floatFromInt(quant.iq4nl_table[byte >> 4]));
                }
            } else {
                for (0..qk / 2) |j| {
                    const byte = bp[2 + j];
                    const gi0 = bk + j;
                    const gi1 = bk + j + qk / 2;
                    if (gi0 < k) block_sum += x[gi0] * @as(f32, @floatFromInt(quant.iq4nl_table[byte & 0x0F]));
                    if (gi1 < k) block_sum += x[gi1] * @as(f32, @floatFromInt(quant.iq4nl_table[byte >> 4]));
                }
            }
            sum += block_sum * d;
        }
        y[row] = sum;
    }
}

pub fn gemvIQ4_XS(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const bpb = backend_mod.iq4_xs_block_bytes;
    const super_block_size = backend_mod.quant_super_block_elems;
    const nb = (k + super_block_size - 1) / super_block_size;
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
            const d0: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp0[0..2], .little))));
            const d1: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp1[0..2], .little))));
            const scales_h0 = std.mem.readInt(u16, bp0[2..4], .little);
            const scales_h1 = std.mem.readInt(u16, bp1[2..4], .little);
            const scales_l0 = bp0[4..8];
            const scales_l1 = bp1[4..8];
            const qs0 = bp0 + 8;
            const qs1 = bp1 + 8;
            const bk = b * super_block_size;

            for (0..8) |sb| {
                const lo4_0: u8 = if (sb % 2 == 0) scales_l0[sb / 2] & 0x0F else scales_l0[sb / 2] >> 4;
                const hi2_0: u8 = @truncate((scales_h0 >> @intCast(sb * 2)) & @as(u16, iq4_xs_scale_hi_mask));
                const scale_raw0: i32 = @as(i32, lo4_0 | (@as(u8, hi2_0) << 4)) + iq4_xs_scale_bias;
                const sub_scale0: f32 = d0 * @as(f32, @floatFromInt(scale_raw0));

                const lo4_1: u8 = if (sb % 2 == 0) scales_l1[sb / 2] & 0x0F else scales_l1[sb / 2] >> 4;
                const hi2_1: u8 = @truncate((scales_h1 >> @intCast(sb * 2)) & @as(u16, iq4_xs_scale_hi_mask));
                const scale_raw1: i32 = @as(i32, lo4_1 | (@as(u8, hi2_1) << 4)) + iq4_xs_scale_bias;
                const sub_scale1: f32 = d1 * @as(f32, @floatFromInt(scale_raw1));

                const sub_qs0 = qs0 + sb * 16;
                const sub_qs1 = qs1 + sb * 16;
                const sub_bk = bk + sb * 32;
                var block_sum0: f32 = 0.0;
                var block_sum1: f32 = 0.0;

                const sub_block_elems = backend_mod.quant_block_elems;
                const half_sub = sub_block_elems / 2;
                if (sub_bk + sub_block_elems - 1 < k) {
                    for (0..half_sub) |j| {
                        const byte0 = sub_qs0[j];
                        const byte1 = sub_qs1[j];
                        const xlo = x[sub_bk + j];
                        const xhi = x[sub_bk + j + half_sub];
                        block_sum0 += xlo * @as(f32, @floatFromInt(quant.iq4nl_table[byte0 & 0x0F])) +
                            xhi * @as(f32, @floatFromInt(quant.iq4nl_table[byte0 >> 4]));
                        block_sum1 += xlo * @as(f32, @floatFromInt(quant.iq4nl_table[byte1 & 0x0F])) +
                            xhi * @as(f32, @floatFromInt(quant.iq4nl_table[byte1 >> 4]));
                    }
                } else {
                    for (0..half_sub) |j| {
                        const byte0 = sub_qs0[j];
                        const byte1 = sub_qs1[j];
                        const gi0 = sub_bk + j;
                        const gi1 = sub_bk + j + half_sub;
                        if (gi0 < k) {
                            const xv = x[gi0];
                            block_sum0 += xv * @as(f32, @floatFromInt(quant.iq4nl_table[byte0 & 0x0F]));
                            block_sum1 += xv * @as(f32, @floatFromInt(quant.iq4nl_table[byte1 & 0x0F]));
                        }
                        if (gi1 < k) {
                            const xv = x[gi1];
                            block_sum0 += xv * @as(f32, @floatFromInt(quant.iq4nl_table[byte0 >> 4]));
                            block_sum1 += xv * @as(f32, @floatFromInt(quant.iq4nl_table[byte1 >> 4]));
                        }
                    }
                }
                sum0 += block_sum0 * sub_scale0;
                sum1 += block_sum1 * sub_scale1;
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
            const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little))));
            const scales_h = std.mem.readInt(u16, bp[2..4], .little);
            const scales_l = bp[4..8];
            const qs = bp + 8;
            const bk = b * super_block_size;

            for (0..8) |sb| {
                const lo4: u8 = if (sb % 2 == 0) scales_l[sb / 2] & 0x0F else scales_l[sb / 2] >> 4;
                const hi2: u8 = @truncate((scales_h >> @intCast(sb * 2)) & @as(u16, iq4_xs_scale_hi_mask));
                const scale_raw: i32 = @as(i32, lo4 | (@as(u8, hi2) << 4)) + iq4_xs_scale_bias;
                const sub_scale: f32 = d * @as(f32, @floatFromInt(scale_raw));

                const sub_qs = qs + sb * 16;
                const sub_bk = bk + sb * 32;
                var block_sum: f32 = 0.0;

                const sub_block_elems = backend_mod.quant_block_elems;
                const half_sub = sub_block_elems / 2;
                if (sub_bk + sub_block_elems - 1 < k) {
                    for (0..half_sub) |j| {
                        const byte = sub_qs[j];
                        block_sum += x[sub_bk + j] * @as(f32, @floatFromInt(quant.iq4nl_table[byte & 0x0F])) +
                            x[sub_bk + j + half_sub] * @as(f32, @floatFromInt(quant.iq4nl_table[byte >> 4]));
                    }
                } else {
                    for (0..half_sub) |j| {
                        const byte = sub_qs[j];
                        const gi0 = sub_bk + j;
                        const gi1 = sub_bk + j + half_sub;
                        if (gi0 < k) block_sum += x[gi0] * @as(f32, @floatFromInt(quant.iq4nl_table[byte & 0x0F]));
                        if (gi1 < k) block_sum += x[gi1] * @as(f32, @floatFromInt(quant.iq4nl_table[byte >> 4]));
                    }
                }
                sum += block_sum * sub_scale;
            }
        }
        y[row] = sum;
    }
}

test "gemvIQ4_NL zero scale produces zero output" {
    const bpb = backend_mod.iq4_nl_block_bytes;
    var w: [2 * bpb]u8 = undefined;
    for (0..2) |r| {
        const base = r * bpb;
        w[base] = 0x00;
        w[base + 1] = 0x00;
        for (0..16) |i| w[base + 2 + i] = 0xFF;
    }
    var x: [32]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [2]f32 = undefined;
    gemvIQ4_NL(&x, &w, &y, 2, 32);
    for (0..2) |i| try std.testing.expectApproxEqAbs(@as(f32, 0.0), y[i], 0.01);
}

test "gemvIQ4_NL uniform nibble 8" {
    const bpb = backend_mod.iq4_nl_block_bytes;
    var w: [2 * bpb]u8 = undefined;
    for (0..2) |r| {
        const base = r * bpb;
        w[base] = 0x00;
        w[base + 1] = 0x3C;
        for (0..16) |i| w[base + 2 + i] = 0x88;
    }
    var x: [32]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [2]f32 = undefined;
    gemvIQ4_NL(&x, &w, &y, 2, 32);
    for (0..2) |i| try std.testing.expectApproxEqAbs(@as(f32, 32.0), y[i], 0.5);
}

test "gemvIQ4_NL single row" {
    const bpb = backend_mod.iq4_nl_block_bytes;
    var w: [bpb]u8 = undefined;
    w[0] = 0x00;
    w[1] = 0x38;
    for (0..16) |i| w[2 + i] = 0x99;
    var x: [32]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvIQ4_NL(&x, &w, &y, 1, 32);
    try std.testing.expectApproxEqAbs(@as(f32, 208.0), y[0], 1.0);
}

test "gemvIQ4_XS zero scale produces zero output" {
    const bpb = backend_mod.iq4_xs_block_bytes;
    const bs = backend_mod.quant_super_block_elems;
    var w: [bpb]u8 = undefined;
    @memset(&w, 0);
    for (8..136) |i| w[i] = 0xFF;
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvIQ4_XS(&x, &w, &y, 1, bs);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), y[0], 0.01);
}

test "gemvIQ4_XS uniform nibble 8" {
    const bpb = backend_mod.iq4_xs_block_bytes;
    const bs = backend_mod.quant_super_block_elems;
    var w: [bpb]u8 = undefined;
    @memset(&w, 0);
    w[0] = 0x00;
    w[1] = 0x3C;
    w[2] = 0xAA;
    w[3] = 0xAA;
    for (4..8) |i| w[i] = 0x11;
    for (8..136) |i| w[i] = 0x88;
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvIQ4_XS(&x, &w, &y, 1, bs);
    try std.testing.expectApproxEqAbs(@as(f32, 256.0), y[0], 2.0);
}
