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
const V8 = @Vector(8, f32);
const v8zero: V8 = @splat(0.0);
const V8u = @Vector(8, u8);
const V8u16 = @Vector(8, u16);
const nib_mask: V8u = @splat(0x0F);
const shift4: @Vector(8, u3) = @splat(4);

const group_elems = backend_mod.quant_super_block_elems / 4;
const group_qs_bytes = group_elems / 2;
const q5_k_high_bit_value: f32 = 16.0;
const q5_k_high_bit_int: u8 = 16;

pub fn gemvQ5_K(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const bpb = backend_mod.q5_k_block_bytes;
    const bs = backend_mod.quant_super_block_elems;
    const nb = (k + bs - 1) / bs;
    const row_bytes = nb * bpb;

    var row: usize = 0;
    while (row + 2 <= n) : (row += 2) {
        var sum0: V8 = v8zero;
        var sum1: V8 = v8zero;
        const rp0 = w + row * row_bytes;
        const rp1 = w + (row + 1) * row_bytes;

        for (0..nb) |b| {
            const bp0 = rp0 + b * bpb;
            const bp1 = rp1 + b * bpb;
            const d_0: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp0[0..2], .little))));
            const d_1: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp1[0..2], .little))));
            const dmin_0: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp0[2..4], .little))));
            const dmin_1: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp1[2..4], .little))));
            const scales0 = bp0[4..16];
            const scales1 = bp1[4..16];
            const qh0: [*]const u8 = bp0 + 16;
            const qh1: [*]const u8 = bp1 + 16;
            const qs0 = bp0 + 48;
            const qs1 = bp1 + 48;
            const bk = b * bs;

            inline for (0..4) |group| {
                const j = group * group_elems;
                const is = group * 2;
                const umask1: u8 = @as(u8, 1) << (group * 2);
                const umask2: u8 = @as(u8, 2) << (group * 2);
                const ql_off = group * group_qs_bytes;

                var sc_a0: u8 = undefined;
                var m_a0: u8 = undefined;
                var sc_b0: u8 = undefined;
                var m_b0: u8 = undefined;
                var sc_a1: u8 = undefined;
                var m_a1: u8 = undefined;
                var sc_b1: u8 = undefined;
                var m_b1: u8 = undefined;
                quant.getScaleMinK4(is + 0, scales0, &sc_a0, &m_a0);
                quant.getScaleMinK4(is + 1, scales0, &sc_b0, &m_b0);
                quant.getScaleMinK4(is + 0, scales1, &sc_a1, &m_a1);
                quant.getScaleMinK4(is + 1, scales1, &sc_b1, &m_b1);

                const gi_base = bk + j;
                if (gi_base + group_elems - 1 < k) {
                    const d_sc_a0: V8 = @splat(d_0 * @as(f32, @floatFromInt(sc_a0)));
                    const dm_m_a0: V8 = @splat(dmin_0 * @as(f32, @floatFromInt(m_a0)));
                    const d_sc_b0: V8 = @splat(d_0 * @as(f32, @floatFromInt(sc_b0)));
                    const dm_m_b0: V8 = @splat(dmin_0 * @as(f32, @floatFromInt(m_b0)));
                    const d_sc_a1: V8 = @splat(d_1 * @as(f32, @floatFromInt(sc_a1)));
                    const dm_m_a1: V8 = @splat(dmin_1 * @as(f32, @floatFromInt(m_a1)));
                    const d_sc_b1: V8 = @splat(d_1 * @as(f32, @floatFromInt(sc_b1)));
                    const dm_m_b1: V8 = @splat(dmin_1 * @as(f32, @floatFromInt(m_b1)));

                    inline for (0..4) |chunk| {
                        const off = chunk * 8;
                        const xv: V8 = x[gi_base + off ..][0..8].*;
                        const raw_lo0: V8u = qs0[ql_off + off ..][0..8].*;
                        const raw_lo1: V8u = qs1[ql_off + off ..][0..8].*;
                        const lo_v0: V8 = @floatFromInt(@as(V8u16, @intCast(raw_lo0 & nib_mask)));
                        const lo_v1: V8 = @floatFromInt(@as(V8u16, @intCast(raw_lo1 & nib_mask)));
                        const qh_c0: V8u = qh0[off..][0..8].*;
                        const qh_c1: V8u = qh1[off..][0..8].*;
                        const hi_shr: @Vector(8, u3) = @splat(group * 2);
                        const hi_b0: V8u = (qh_c0 >> hi_shr) & @as(V8u, @splat(1));
                        const hi_b1: V8u = (qh_c1 >> hi_shr) & @as(V8u, @splat(1));
                        const qv0 = lo_v0 + @as(V8, @splat(q5_k_high_bit_value)) * @as(V8, @floatFromInt(@as(V8u16, @intCast(hi_b0))));
                        const qv1 = lo_v1 + @as(V8, @splat(q5_k_high_bit_value)) * @as(V8, @floatFromInt(@as(V8u16, @intCast(hi_b1))));
                        sum0 += xv * (d_sc_a0 * qv0 - dm_m_a0);
                        sum1 += xv * (d_sc_a1 * qv1 - dm_m_a1);
                    }
                    inline for (0..4) |chunk| {
                        const off = chunk * 8;
                        const xv: V8 = x[gi_base + 32 + off ..][0..8].*;
                        const raw_hi0: V8u = qs0[ql_off + off ..][0..8].*;
                        const raw_hi1: V8u = qs1[ql_off + off ..][0..8].*;
                        const lo_v0: V8 = @floatFromInt(@as(V8u16, @intCast(raw_hi0 >> shift4)));
                        const lo_v1: V8 = @floatFromInt(@as(V8u16, @intCast(raw_hi1 >> shift4)));
                        const qh_c0: V8u = qh0[off..][0..8].*;
                        const qh_c1: V8u = qh1[off..][0..8].*;
                        const hi_shr: @Vector(8, u3) = @splat(group * 2 + 1);
                        const hi_b0: V8u = (qh_c0 >> hi_shr) & @as(V8u, @splat(1));
                        const hi_b1: V8u = (qh_c1 >> hi_shr) & @as(V8u, @splat(1));
                        const qv0 = lo_v0 + @as(V8, @splat(q5_k_high_bit_value)) * @as(V8, @floatFromInt(@as(V8u16, @intCast(hi_b0))));
                        const qv1 = lo_v1 + @as(V8, @splat(q5_k_high_bit_value)) * @as(V8, @floatFromInt(@as(V8u16, @intCast(hi_b1))));
                        sum0 += xv * (d_sc_b0 * qv0 - dm_m_b0);
                        sum1 += xv * (d_sc_b1 * qv1 - dm_m_b1);
                    }
                } else {
                    var s0: f32 = 0.0;
                    var s1: f32 = 0.0;
                    const d1_0 = d_0 * @as(f32, @floatFromInt(sc_a0));
                    const dm1_0 = dmin_0 * @as(f32, @floatFromInt(m_a0));
                    const d2_0 = d_0 * @as(f32, @floatFromInt(sc_b0));
                    const dm2_0 = dmin_0 * @as(f32, @floatFromInt(m_b0));
                    const d1_1 = d_1 * @as(f32, @floatFromInt(sc_a1));
                    const dm1_1 = dmin_1 * @as(f32, @floatFromInt(m_a1));
                    const d2_1 = d_1 * @as(f32, @floatFromInt(sc_b1));
                    const dm2_1 = dmin_1 * @as(f32, @floatFromInt(m_b1));
                    for (0..32) |l| {
                        const gi = gi_base + l;
                        if (gi >= k) break;
                        const q0: f32 = @floatFromInt((qs0[ql_off + l] & 0x0F) + (if ((qh0[l] & umask1) != 0) q5_k_high_bit_int else 0));
                        const q1: f32 = @floatFromInt((qs1[ql_off + l] & 0x0F) + (if ((qh1[l] & umask1) != 0) q5_k_high_bit_int else 0));
                        s0 += x[gi] * (q0 * d1_0 - dm1_0);
                        s1 += x[gi] * (q1 * d1_1 - dm1_1);
                    }
                    for (0..32) |l| {
                        const gi = gi_base + 32 + l;
                        if (gi >= k) break;
                        const q0: f32 = @floatFromInt((qs0[ql_off + l] >> 4) + (if ((qh0[l] & umask2) != 0) q5_k_high_bit_int else 0));
                        const q1: f32 = @floatFromInt((qs1[ql_off + l] >> 4) + (if ((qh1[l] & umask2) != 0) q5_k_high_bit_int else 0));
                        s0 += x[gi] * (q0 * d2_0 - dm2_0);
                        s1 += x[gi] * (q1 * d2_1 - dm2_1);
                    }
                    sum0[0] += s0;
                    sum1[0] += s1;
                }
            }
        }
        y[row] = @reduce(.Add, sum0);
        y[row + 1] = @reduce(.Add, sum1);
    }

    while (row < n) : (row += 1) {
        var sum: V8 = v8zero;
        const rp = w + row * row_bytes;
        for (0..nb) |b| {
            const bp = rp + b * bpb;
            const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little))));
            const dmin: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[2..4], .little))));
            const scales = bp[4..16];
            const qh: [*]const u8 = bp + 16;
            const qs = bp + 48;
            const bk = b * bs;

            inline for (0..4) |group| {
                const j = group * group_elems;
                const is = group * 2;
                const umask1: u8 = @as(u8, 1) << (group * 2);
                const umask2: u8 = @as(u8, 2) << (group * 2);
                const ql_off = group * group_qs_bytes;

                var sc1: u8 = undefined;
                var m1: u8 = undefined;
                var sc2: u8 = undefined;
                var m2: u8 = undefined;
                quant.getScaleMinK4(is + 0, scales, &sc1, &m1);
                quant.getScaleMinK4(is + 1, scales, &sc2, &m2);

                const gi_base = bk + j;
                if (gi_base + group_elems - 1 < k) {
                    const d_sc1: V8 = @splat(d * @as(f32, @floatFromInt(sc1)));
                    const dm_m1: V8 = @splat(dmin * @as(f32, @floatFromInt(m1)));
                    const d_sc2: V8 = @splat(d * @as(f32, @floatFromInt(sc2)));
                    const dm_m2: V8 = @splat(dmin * @as(f32, @floatFromInt(m2)));

                    inline for (0..4) |chunk| {
                        const off = chunk * 8;
                        const xv: V8 = x[gi_base + off ..][0..8].*;
                        const raw_lo: V8u = qs[ql_off + off ..][0..8].*;
                        const lo_v: V8 = @floatFromInt(@as(V8u16, @intCast(raw_lo & nib_mask)));
                        const qh_c: V8u = qh[off..][0..8].*;
                        const hi_shr: @Vector(8, u3) = @splat(group * 2);
                        const hi_b: V8u = (qh_c >> hi_shr) & @as(V8u, @splat(1));
                        const qv = lo_v + @as(V8, @splat(q5_k_high_bit_value)) * @as(V8, @floatFromInt(@as(V8u16, @intCast(hi_b))));
                        sum += xv * (d_sc1 * qv - dm_m1);
                    }
                    inline for (0..4) |chunk| {
                        const off = chunk * 8;
                        const xv: V8 = x[gi_base + 32 + off ..][0..8].*;
                        const raw_hi: V8u = qs[ql_off + off ..][0..8].*;
                        const lo_v: V8 = @floatFromInt(@as(V8u16, @intCast(raw_hi >> shift4)));
                        const qh_c: V8u = qh[off..][0..8].*;
                        const hi_shr: @Vector(8, u3) = @splat(group * 2 + 1);
                        const hi_b: V8u = (qh_c >> hi_shr) & @as(V8u, @splat(1));
                        const qv = lo_v + @as(V8, @splat(q5_k_high_bit_value)) * @as(V8, @floatFromInt(@as(V8u16, @intCast(hi_b))));
                        sum += xv * (d_sc2 * qv - dm_m2);
                    }
                } else {
                    var s: f32 = 0.0;
                    const d1 = d * @as(f32, @floatFromInt(sc1));
                    const dm1 = dmin * @as(f32, @floatFromInt(m1));
                    const d2 = d * @as(f32, @floatFromInt(sc2));
                    const dm2 = dmin * @as(f32, @floatFromInt(m2));
                    for (0..32) |l| {
                        const gi = gi_base + l;
                        if (gi >= k) break;
                        s += x[gi] * (@as(f32, @floatFromInt((qs[ql_off + l] & 0x0F) + (if ((qh[l] & umask1) != 0) q5_k_high_bit_int else 0))) * d1 - dm1);
                    }
                    for (0..32) |l| {
                        const gi = gi_base + 32 + l;
                        if (gi >= k) break;
                        s += x[gi] * (@as(f32, @floatFromInt((qs[ql_off + l] >> 4) + (if ((qh[l] & umask2) != 0) q5_k_high_bit_int else 0))) * d2 - dm2);
                    }
                    sum[0] += s;
                }
            }
        }
        y[row] = @reduce(.Add, sum);
    }
}

test "gemvQ5_K uniform weights" {
    const bpb = backend_mod.q5_k_block_bytes;
    var w: [2 * bpb]u8 = undefined;
    for (0..2) |r| {
        const base = r * bpb;
        w[base + 0] = 0x00;
        w[base + 1] = 0x3C;
        w[base + 2] = 0x00;
        w[base + 3] = 0x00;
        for (4..16) |i| w[base + i] = 0;
        w[base + 4] = 1;
        w[base + 5] = 1;
        w[base + 6] = 1;
        w[base + 7] = 1;
        w[base + 12] = 1;
        w[base + 13] = 1;
        w[base + 14] = 1;
        w[base + 15] = 1;
        for (16..48) |i| w[base + i] = 0x00;
        for (48..176) |i| w[base + i] = 0x11;
    }
    const bs = backend_mod.quant_super_block_elems;
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [2]f32 = undefined;
    gemvQ5_K(&x, &w, &y, 2, bs);
    for (0..2) |i| try std.testing.expectApproxEqAbs(@as(f32, 256.0), y[i], 0.01);
}

test "gemvQ5_K with high bits" {
    const bpb = backend_mod.q5_k_block_bytes;
    const bs = backend_mod.quant_super_block_elems;
    var w: [2 * bpb]u8 = undefined;
    for (0..2) |r| {
        const base = r * bpb;
        w[base + 0] = 0x00;
        w[base + 1] = 0x3C;
        w[base + 2] = 0x00;
        w[base + 3] = 0x00;
        for (4..16) |i| w[base + i] = 0;
        w[base + 4] = 1;
        w[base + 5] = 1;
        w[base + 6] = 1;
        w[base + 7] = 1;
        w[base + 12] = 1;
        w[base + 13] = 1;
        w[base + 14] = 1;
        w[base + 15] = 1;
        for (16..48) |i| w[base + i] = 0xFF;
        for (48..176) |i| w[base + i] = 0x11;
    }
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [2]f32 = undefined;
    gemvQ5_K(&x, &w, &y, 2, bs);
    for (0..2) |i| try std.testing.expectApproxEqAbs(@as(f32, 4352.0), y[i], 0.1);
}

test "gemvQ5_K single row" {
    const bpb = backend_mod.q5_k_block_bytes;
    const bs = backend_mod.quant_super_block_elems;
    var w: [bpb]u8 = undefined;
    w[0] = 0x00;
    w[1] = 0x40;
    w[2] = 0x00;
    w[3] = 0x00;
    for (4..16) |i| w[i] = 0;
    w[4] = 1;
    w[5] = 1;
    w[6] = 1;
    w[7] = 1;
    w[12] = 1;
    w[13] = 1;
    w[14] = 1;
    w[15] = 1;
    for (16..48) |i| w[i] = 0x00;
    for (48..176) |i| w[i] = 0x11;
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvQ5_K(&x, &w, &y, 1, bs);
    try std.testing.expectApproxEqAbs(@as(f32, 512.0), y[0], 0.5);
}
