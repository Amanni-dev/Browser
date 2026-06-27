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
const backend_mod = @import("../../backend.zig");

const q5_0_dequant_bias: i8 = -16;
const q3_k_dequant_bias: i8 = -4;
const q3_k_scale_bias: i8 = -8;
const q2_k_bit_mask: u8 = 0x03;
const q3_k_lo_mask: u8 = 0x03;

pub fn gemvQ4_1(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const bpb = backend_mod.q4_1_block_bytes;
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
            const m0: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp0[2..4], .little))));
            const m1: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp1[2..4], .little))));
            const bk = b * qk;
            if (bk + qk - 1 < k) {
                for (0..qk / 2) |j| {
                    const byte0 = bp0[4 + j];
                    const byte1 = bp1[4 + j];
                    const xlo = x[bk + j];
                    const xhi = x[bk + j + qk / 2];
                    sum0 += xlo * (@as(f32, @floatFromInt(@as(u8, byte0 & 0x0F))) * d0 + m0) +
                        xhi * (@as(f32, @floatFromInt(@as(u8, byte0 >> 4))) * d0 + m0);
                    sum1 += xlo * (@as(f32, @floatFromInt(@as(u8, byte1 & 0x0F))) * d1 + m1) +
                        xhi * (@as(f32, @floatFromInt(@as(u8, byte1 >> 4))) * d1 + m1);
                }
            } else {
                for (0..qk / 2) |j| {
                    const byte0 = bp0[4 + j];
                    const byte1 = bp1[4 + j];
                    const gi0 = bk + j;
                    const gi1 = bk + j + qk / 2;
                    if (gi0 < k) {
                        const xv = x[gi0];
                        sum0 += xv * (@as(f32, @floatFromInt(@as(u8, byte0 & 0x0F))) * d0 + m0);
                        sum1 += xv * (@as(f32, @floatFromInt(@as(u8, byte1 & 0x0F))) * d1 + m1);
                    }
                    if (gi1 < k) {
                        const xv = x[gi1];
                        sum0 += xv * (@as(f32, @floatFromInt(@as(u8, byte0 >> 4))) * d0 + m0);
                        sum1 += xv * (@as(f32, @floatFromInt(@as(u8, byte1 >> 4))) * d1 + m1);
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
            const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little))));
            const m: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[2..4], .little))));
            const bk = b * qk;
            if (bk + qk - 1 < k) {
                for (0..qk / 2) |j| {
                    const byte = bp[4 + j];
                    sum += x[bk + j] * (@as(f32, @floatFromInt(@as(u8, byte & 0x0F))) * d + m) +
                        x[bk + j + qk / 2] * (@as(f32, @floatFromInt(@as(u8, byte >> 4))) * d + m);
                }
            } else {
                for (0..qk / 2) |j| {
                    const byte = bp[4 + j];
                    const gi0 = bk + j;
                    const gi1 = bk + j + qk / 2;
                    if (gi0 < k) sum += x[gi0] * (@as(f32, @floatFromInt(@as(u8, byte & 0x0F))) * d + m);
                    if (gi1 < k) sum += x[gi1] * (@as(f32, @floatFromInt(@as(u8, byte >> 4))) * d + m);
                }
            }
        }
        y[row] = sum;
    }
}

pub fn gemvQ5_0(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const bpb = backend_mod.q5_0_block_bytes;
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
            const qh0 = std.mem.readInt(u32, bp0[2..6], .little);
            const qh1 = std.mem.readInt(u32, bp1[2..6], .little);
            const bk = b * qk;
            var block_sum0: f32 = 0.0;
            var block_sum1: f32 = 0.0;
            if (bk + qk - 1 < k) {
                for (0..16) |j| {
                    const byte0 = bp0[6 + j];
                    const byte1 = bp1[6 + j];
                    const hb0_0: u8 = @truncate((qh0 >> @intCast(j)) & 1);
                    const hb1_0: u8 = @truncate((qh0 >> @intCast(j + 16)) & 1);
                    const hb0_1: u8 = @truncate((qh1 >> @intCast(j)) & 1);
                    const hb1_1: u8 = @truncate((qh1 >> @intCast(j + 16)) & 1);
                    const v0_0: i8 = @as(i8, @intCast((byte0 & 0x0F) | (hb0_0 << 4))) + q5_0_dequant_bias;
                    const v1_0: i8 = @as(i8, @intCast((byte0 >> 4) | (hb1_0 << 4))) + q5_0_dequant_bias;
                    const v0_1: i8 = @as(i8, @intCast((byte1 & 0x0F) | (hb0_1 << 4))) + q5_0_dequant_bias;
                    const v1_1: i8 = @as(i8, @intCast((byte1 >> 4) | (hb1_1 << 4))) + q5_0_dequant_bias;
                    const xlo = x[bk + j];
                    const xhi = x[bk + j + 16];
                    block_sum0 += xlo * @as(f32, @floatFromInt(v0_0)) +
                        xhi * @as(f32, @floatFromInt(v1_0));
                    block_sum1 += xlo * @as(f32, @floatFromInt(v0_1)) +
                        xhi * @as(f32, @floatFromInt(v1_1));
                }
            } else {
                for (0..16) |j| {
                    const byte0 = bp0[6 + j];
                    const byte1 = bp1[6 + j];
                    const hb0_0: u8 = @truncate((qh0 >> @intCast(j)) & 1);
                    const hb1_0: u8 = @truncate((qh0 >> @intCast(j + 16)) & 1);
                    const hb0_1: u8 = @truncate((qh1 >> @intCast(j)) & 1);
                    const hb1_1: u8 = @truncate((qh1 >> @intCast(j + 16)) & 1);
                    const v0_0: i8 = @as(i8, @intCast((byte0 & 0x0F) | (hb0_0 << 4))) + q5_0_dequant_bias;
                    const v1_0: i8 = @as(i8, @intCast((byte0 >> 4) | (hb1_0 << 4))) + q5_0_dequant_bias;
                    const v0_1: i8 = @as(i8, @intCast((byte1 & 0x0F) | (hb0_1 << 4))) + q5_0_dequant_bias;
                    const v1_1: i8 = @as(i8, @intCast((byte1 >> 4) | (hb1_1 << 4))) + q5_0_dequant_bias;
                    const gi0 = bk + j;
                    const gi1 = bk + j + 16;
                    if (gi0 < k) {
                        const xv = x[gi0];
                        block_sum0 += xv * @as(f32, @floatFromInt(v0_0));
                        block_sum1 += xv * @as(f32, @floatFromInt(v0_1));
                    }
                    if (gi1 < k) {
                        const xv = x[gi1];
                        block_sum0 += xv * @as(f32, @floatFromInt(v1_0));
                        block_sum1 += xv * @as(f32, @floatFromInt(v1_1));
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
            const qh = std.mem.readInt(u32, bp[2..6], .little);
            const bk = b * qk;
            var block_sum: f32 = 0.0;
            if (bk + qk - 1 < k) {
                for (0..16) |j| {
                    const byte = bp[6 + j];
                    const hb0: u8 = @truncate((qh >> @intCast(j)) & 1);
                    const hb1: u8 = @truncate((qh >> @intCast(j + 16)) & 1);
                    const v0: i8 = @as(i8, @intCast((byte & 0x0F) | (hb0 << 4))) + q5_0_dequant_bias;
                    const v1: i8 = @as(i8, @intCast((byte >> 4) | (hb1 << 4))) + q5_0_dequant_bias;
                    block_sum += x[bk + j] * @as(f32, @floatFromInt(v0)) +
                        x[bk + j + 16] * @as(f32, @floatFromInt(v1));
                }
            } else {
                for (0..16) |j| {
                    const byte = bp[6 + j];
                    const hb0: u8 = @truncate((qh >> @intCast(j)) & 1);
                    const hb1: u8 = @truncate((qh >> @intCast(j + 16)) & 1);
                    const v0: i8 = @as(i8, @intCast((byte & 0x0F) | (hb0 << 4))) + q5_0_dequant_bias;
                    const v1: i8 = @as(i8, @intCast((byte >> 4) | (hb1 << 4))) + q5_0_dequant_bias;
                    const gi0 = bk + j;
                    const gi1 = bk + j + 16;
                    if (gi0 < k) block_sum += x[gi0] * @as(f32, @floatFromInt(v0));
                    if (gi1 < k) block_sum += x[gi1] * @as(f32, @floatFromInt(v1));
                }
            }
            sum += block_sum * d;
        }
        y[row] = sum;
    }
}

pub fn gemvQ2_K(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const bpb = backend_mod.q2_k_block_bytes;
    const bs = backend_mod.quant_super_block_elems;
    const nb = (k + bs - 1) / bs;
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
            const scales0 = bp0[0..16];
            const scales1 = bp1[0..16];
            const qs0 = bp0 + 16;
            const qs1 = bp1 + 16;
            const d_0: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp0[80..82], .little))));
            const d_1: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp1[80..82], .little))));
            const dmin_0: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp0[82..84], .little))));
            const dmin_1: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp1[82..84], .little))));
            const bk = b * bs;
            if (bk + bs - 1 < k) {
                for (0..16) |sb| {
                    const sc0: f32 = @floatFromInt(scales0[sb] & 0x0F);
                    const m_val0: f32 = @floatFromInt(scales0[sb] >> 4);
                    const sc1: f32 = @floatFromInt(scales1[sb] & 0x0F);
                    const m_val1: f32 = @floatFromInt(scales1[sb] >> 4);
                    const d_sc0 = d_0 * sc0;
                    const dm_m0 = dmin_0 * m_val0;
                    const d_sc1 = d_1 * sc1;
                    const dm_m1 = dmin_1 * m_val1;
                    const sb_base = sb * 4;
                    for (0..16) |l| {
                        const shift: u3 = @intCast((l % 4) * 2);
                        const q0: f32 = @floatFromInt((qs0[sb_base + l / 4] >> shift) & q2_k_bit_mask);
                        const q1: f32 = @floatFromInt((qs1[sb_base + l / 4] >> shift) & q2_k_bit_mask);
                        const xv = x[bk + sb * 16 + l];
                        sum0 += xv * (d_sc0 * q0 - dm_m0);
                        sum1 += xv * (d_sc1 * q1 - dm_m1);
                    }
                }
            } else {
                for (0..16) |sb| {
                    const sc0: f32 = @floatFromInt(scales0[sb] & 0x0F);
                    const m_val0: f32 = @floatFromInt(scales0[sb] >> 4);
                    const sc1: f32 = @floatFromInt(scales1[sb] & 0x0F);
                    const m_val1: f32 = @floatFromInt(scales1[sb] >> 4);
                    const d_sc0 = d_0 * sc0;
                    const dm_m0 = dmin_0 * m_val0;
                    const d_sc1 = d_1 * sc1;
                    const dm_m1 = dmin_1 * m_val1;
                    for (0..16) |l| {
                        const gi = bk + sb * 16 + l;
                        if (gi >= k) break;
                        const qi = sb * 16 + l;
                        const byte_idx = qi / 4;
                        const shift: u3 = @intCast((qi % 4) * 2);
                        const q0: f32 = @floatFromInt((qs0[byte_idx] >> shift) & q2_k_bit_mask);
                        const q1: f32 = @floatFromInt((qs1[byte_idx] >> shift) & q2_k_bit_mask);
                        const xv = x[gi];
                        sum0 += xv * (d_sc0 * q0 - dm_m0);
                        sum1 += xv * (d_sc1 * q1 - dm_m1);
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
            const scales = bp[0..16];
            const qs = bp + 16;
            const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[80..82], .little))));
            const dmin: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[82..84], .little))));
            const bk = b * bs;
            if (bk + bs - 1 < k) {
                for (0..16) |sb| {
                    const sc: f32 = @floatFromInt(scales[sb] & 0x0F);
                    const m_val: f32 = @floatFromInt(scales[sb] >> 4);
                    const d_sc = d * sc;
                    const dm_m = dmin * m_val;
                    const sb_base = sb * 4;
                    for (0..16) |l| {
                        const shift: u3 = @intCast((l % 4) * 2);
                        const q: f32 = @floatFromInt((qs[sb_base + l / 4] >> shift) & q2_k_bit_mask);
                        sum += x[bk + sb * 16 + l] * (d_sc * q - dm_m);
                    }
                }
            } else {
                for (0..16) |sb| {
                    const sc: f32 = @floatFromInt(scales[sb] & 0x0F);
                    const m_val: f32 = @floatFromInt(scales[sb] >> 4);
                    const d_sc = d * sc;
                    const dm_m = dmin * m_val;
                    for (0..16) |l| {
                        const gi = bk + sb * 16 + l;
                        if (gi >= k) break;
                        const qi = sb * 16 + l;
                        const byte_idx = qi / 4;
                        const shift: u3 = @intCast((qi % 4) * 2);
                        const q: f32 = @floatFromInt((qs[byte_idx] >> shift) & q2_k_bit_mask);
                        sum += x[gi] * (d_sc * q - dm_m);
                    }
                }
            }
        }
        y[row] = sum;
    }
}

pub fn gemvQ3_K(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const bpb = backend_mod.q3_k_block_bytes;
    const bs = backend_mod.quant_super_block_elems;
    const nb = (k + bs - 1) / bs;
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
            const hmask0 = bp0[0..32];
            const hmask1 = bp1[0..32];
            const qs0 = bp0 + 32;
            const qs1 = bp1 + 32;
            const raw_scales0 = bp0[96..108];
            const raw_scales1 = bp1[96..108];
            const d_0: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp0[108..110], .little))));
            const d_1: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp1[108..110], .little))));
            const bk = b * bs;

            var scales0: [16]i8 = undefined;
            var scales1: [16]i8 = undefined;
            for (0..8) |j| {
                scales0[j] = @as(i8, @intCast(raw_scales0[j] & 0x0F)) + q3_k_scale_bias;
                scales1[j] = @as(i8, @intCast(raw_scales1[j] & 0x0F)) + q3_k_scale_bias;
            }
            for (0..8) |j| {
                scales0[8 + j] = @as(i8, @intCast(raw_scales0[j] >> 4)) + q3_k_scale_bias;
                scales1[8 + j] = @as(i8, @intCast(raw_scales1[j] >> 4)) + q3_k_scale_bias;
            }

            if (bk + bs - 1 < k) {
                for (0..16) |sb| {
                    const sc0: f32 = d_0 * @as(f32, @floatFromInt(scales0[sb]));
                    const sc1: f32 = d_1 * @as(f32, @floatFromInt(scales1[sb]));
                    const hm_bit: u3 = @intCast(sb / 2);
                    const hm_base: usize = (sb % 2) * 16;
                    const qs_base: usize = sb * 4;
                    var block_sum0: f32 = 0.0;
                    var block_sum1: f32 = 0.0;
                    for (0..16) |l| {
                        const shift: u3 = @intCast((l % 4) * 2);
                        const q_lo0: u8 = (qs0[qs_base + l / 4] >> shift) & q3_k_lo_mask;
                        const q_hi0: u8 = (hmask0[hm_base + l] >> hm_bit) & 1;
                        const q_lo1: u8 = (qs1[qs_base + l / 4] >> shift) & q3_k_lo_mask;
                        const q_hi1: u8 = (hmask1[hm_base + l] >> hm_bit) & 1;
                        const q3_0: i8 = @as(i8, @intCast(q_lo0 | (q_hi0 << 2))) + q3_k_dequant_bias;
                        const q3_1: i8 = @as(i8, @intCast(q_lo1 | (q_hi1 << 2))) + q3_k_dequant_bias;
                        const xv = x[bk + sb * 16 + l];
                        block_sum0 += xv * @as(f32, @floatFromInt(q3_0));
                        block_sum1 += xv * @as(f32, @floatFromInt(q3_1));
                    }
                    sum0 += block_sum0 * sc0;
                    sum1 += block_sum1 * sc1;
                }
            } else {
                for (0..16) |sb| {
                    const sub_bk = bk + sb * 16;
                    if (sub_bk >= k) break;
                    const sc0: f32 = d_0 * @as(f32, @floatFromInt(scales0[sb]));
                    const sc1: f32 = d_1 * @as(f32, @floatFromInt(scales1[sb]));
                    const hm_bit: u3 = @intCast(sb / 2);
                    const hm_base: usize = (sb % 2) * 16;
                    const qs_base: usize = sb * 4;
                    var block_sum0: f32 = 0.0;
                    var block_sum1: f32 = 0.0;
                    for (0..16) |l| {
                        if (sub_bk + l >= k) break;
                        const shift: u3 = @intCast((l % 4) * 2);
                        const q_lo0: u8 = (qs0[qs_base + l / 4] >> shift) & q3_k_lo_mask;
                        const q_hi0: u8 = (hmask0[hm_base + l] >> hm_bit) & 1;
                        const q_lo1: u8 = (qs1[qs_base + l / 4] >> shift) & q3_k_lo_mask;
                        const q_hi1: u8 = (hmask1[hm_base + l] >> hm_bit) & 1;
                        const q3_0: i8 = @as(i8, @intCast(q_lo0 | (q_hi0 << 2))) + q3_k_dequant_bias;
                        const q3_1: i8 = @as(i8, @intCast(q_lo1 | (q_hi1 << 2))) + q3_k_dequant_bias;
                        const xv = x[sub_bk + l];
                        block_sum0 += xv * @as(f32, @floatFromInt(q3_0));
                        block_sum1 += xv * @as(f32, @floatFromInt(q3_1));
                    }
                    sum0 += block_sum0 * sc0;
                    sum1 += block_sum1 * sc1;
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
            const hmask = bp[0..32];
            const qs = bp + 32;
            const raw_scales = bp[96..108];
            const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[108..110], .little))));
            const bk = b * bs;

            var scales: [16]i8 = undefined;
            for (0..8) |j| {
                scales[j] = @as(i8, @intCast(raw_scales[j] & 0x0F)) + q3_k_scale_bias;
            }
            for (0..8) |j| {
                scales[8 + j] = @as(i8, @intCast(raw_scales[j] >> 4)) + q3_k_scale_bias;
            }

            if (bk + bs - 1 < k) {
                for (0..16) |sb| {
                    const sc: f32 = d * @as(f32, @floatFromInt(scales[sb]));
                    const hm_bit: u3 = @intCast(sb / 2);
                    const hm_base: usize = (sb % 2) * 16;
                    const qs_base: usize = sb * 4;
                    var block_sum: f32 = 0.0;
                    for (0..16) |l| {
                        const shift: u3 = @intCast((l % 4) * 2);
                        const q_lo: u8 = (qs[qs_base + l / 4] >> shift) & q3_k_lo_mask;
                        const q_hi: u8 = (hmask[hm_base + l] >> hm_bit) & 1;
                        const q3: i8 = @as(i8, @intCast(q_lo | (q_hi << 2))) + q3_k_dequant_bias;
                        block_sum += x[bk + sb * 16 + l] * @as(f32, @floatFromInt(q3));
                    }
                    sum += block_sum * sc;
                }
            } else {
                for (0..16) |sb| {
                    const sub_bk = bk + sb * 16;
                    if (sub_bk >= k) break;
                    const sc: f32 = d * @as(f32, @floatFromInt(scales[sb]));
                    const hm_bit: u3 = @intCast(sb / 2);
                    const hm_base: usize = (sb % 2) * 16;
                    const qs_base: usize = sb * 4;
                    var block_sum: f32 = 0.0;
                    for (0..16) |l| {
                        if (sub_bk + l >= k) break;
                        const shift: u3 = @intCast((l % 4) * 2);
                        const q_lo: u8 = (qs[qs_base + l / 4] >> shift) & q3_k_lo_mask;
                        const q_hi: u8 = (hmask[hm_base + l] >> hm_bit) & 1;
                        const q3: i8 = @as(i8, @intCast(q_lo | (q_hi << 2))) + q3_k_dequant_bias;
                        block_sum += x[sub_bk + l] * @as(f32, @floatFromInt(q3));
                    }
                    sum += block_sum * sc;
                }
            }
        }
        y[row] = sum;
    }
}

test "gemvQ4_1 all zeros" {
    const bpb = backend_mod.q4_1_block_bytes;
    var w: [2 * bpb]u8 = undefined;
    for (0..2) |r| {
        const base = r * bpb;
        w[base] = 0x00;
        w[base + 1] = 0x3C;
        w[base + 2] = 0x00;
        w[base + 3] = 0x00;
        for (0..16) |i| w[base + 4 + i] = 0x00;
    }
    var x: [32]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [2]f32 = undefined;
    gemvQ4_1(&x, &w, &y, 2, 32);
    for (0..2) |i| try std.testing.expectApproxEqAbs(@as(f32, 0.0), y[i], 0.01);
}

test "gemvQ4_1 uniform with min offset" {
    const bpb = backend_mod.q4_1_block_bytes;
    var w: [bpb]u8 = undefined;
    w[0] = 0x00;
    w[1] = 0x3C;
    w[2] = 0x00;
    w[3] = 0x38;
    for (0..16) |i| w[4 + i] = 0x11;
    var x: [32]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvQ4_1(&x, &w, &y, 1, 32);
    try std.testing.expectApproxEqAbs(@as(f32, 48.0), y[0], 0.5);
}

test "gemvQ5_0 all zeros" {
    const bpb = backend_mod.q5_0_block_bytes;
    var w: [2 * bpb]u8 = undefined;
    for (0..2) |r| {
        const base = r * bpb;
        w[base] = 0x00;
        w[base + 1] = 0x3C;
        w[base + 2] = 0xFF;
        w[base + 3] = 0xFF;
        w[base + 4] = 0xFF;
        w[base + 5] = 0xFF;
        for (0..16) |i| w[base + 6 + i] = 0x00;
    }
    var x: [32]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [2]f32 = undefined;
    gemvQ5_0(&x, &w, &y, 2, 32);
    for (0..2) |i| try std.testing.expectApproxEqAbs(@as(f32, 0.0), y[i], 0.01);
}

test "gemvQ5_0 uniform positive" {
    const bpb = backend_mod.q5_0_block_bytes;
    var w: [bpb]u8 = undefined;
    w[0] = 0x00;
    w[1] = 0x3C;
    w[2] = 0xFF;
    w[3] = 0xFF;
    w[4] = 0xFF;
    w[5] = 0xFF;
    for (0..16) |i| w[6 + i] = 0x11;
    var x: [32]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvQ5_0(&x, &w, &y, 1, 32);
    try std.testing.expectApproxEqAbs(@as(f32, 32.0), y[0], 0.5);
}

test "gemvQ2_K all zeros" {
    const bpb = backend_mod.q2_k_block_bytes;
    const bs = backend_mod.quant_super_block_elems;
    var w: [bpb]u8 = undefined;
    @memset(&w, 0);
    w[80] = 0x00;
    w[81] = 0x3C;
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvQ2_K(&x, &w, &y, 1, bs);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), y[0], 0.01);
}

test "gemvQ2_K uniform positive" {
    const bpb = backend_mod.q2_k_block_bytes;
    const bs = backend_mod.quant_super_block_elems;
    var w: [bpb]u8 = undefined;
    @memset(&w, 0);
    for (0..16) |i| w[i] = 0x01;
    for (16..80) |i| w[i] = 0x55;
    w[80] = 0x00;
    w[81] = 0x3C;
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvQ2_K(&x, &w, &y, 1, bs);
    try std.testing.expectApproxEqAbs(@as(f32, 256.0), y[0], 1.0);
}

test "gemvQ3_K zero scale produces zero output" {
    const bpb = backend_mod.q3_k_block_bytes;
    const bs = backend_mod.quant_super_block_elems;
    var w: [bpb]u8 = undefined;
    @memset(&w, 0);
    for (0..32) |i| w[i] = 0xFF;
    for (32..96) |i| w[i] = 0xFF;
    for (96..108) |i| w[i] = 0xFF;
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvQ3_K(&x, &w, &y, 1, bs);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), y[0], 0.01);
}

test "gemvQ3_K uniform positive" {
    const bpb = backend_mod.q3_k_block_bytes;
    const bs = backend_mod.quant_super_block_elems;
    var w: [bpb]u8 = undefined;
    @memset(&w, 0);
    for (0..32) |i| w[i] = 0xFF;
    for (32..96) |i| w[i] = 0x55;
    for (96..108) |i| w[i] = 0x99;
    w[108] = 0x00;
    w[109] = 0x3C;
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvQ3_K(&x, &w, &y, 1, bs);
    try std.testing.expectApproxEqAbs(@as(f32, 256.0), y[0], 2.0);
}
