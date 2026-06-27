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
const group_elems = backend_mod.quant_super_block_elems / 4;
const group_qs_bytes = group_elems / 2;
const nib_mask: V8u = @splat(0x0F);
const shift4: @Vector(8, u3) = @splat(4);

pub fn gemvQ4_K(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const bpb = backend_mod.q4_k_block_bytes;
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
            const d_0: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp0[0..2], .little))));
            const d_1: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp1[0..2], .little))));
            const dmin_0: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp0[2..4], .little))));
            const dmin_1: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp1[2..4], .little))));
            const scales0 = bp0[4..16];
            const scales1 = bp1[4..16];
            const qs0 = bp0 + 16;
            const qs1 = bp1 + 16;
            const bk = b * bs;

            inline for (0..4) |g| {
                const ql_off = g * group_qs_bytes;
                const gi_lo = bk + g * group_elems;
                const gi_hi = gi_lo + 32;

                var sc_lo0: u8 = undefined;
                var m_lo0: u8 = undefined;
                var sc_hi0: u8 = undefined;
                var m_hi0: u8 = undefined;
                var sc_lo1: u8 = undefined;
                var m_lo1: u8 = undefined;
                var sc_hi1: u8 = undefined;
                var m_hi1: u8 = undefined;
                quant.getScaleMinK4(g * 2 + 0, scales0, &sc_lo0, &m_lo0);
                quant.getScaleMinK4(g * 2 + 1, scales0, &sc_hi0, &m_hi0);
                quant.getScaleMinK4(g * 2 + 0, scales1, &sc_lo1, &m_lo1);
                quant.getScaleMinK4(g * 2 + 1, scales1, &sc_hi1, &m_hi1);

                if (gi_lo + group_elems - 1 < k) {
                    var q_lo0: V8 = v8zero;
                    var q_lo1: V8 = v8zero;
                    var x_lo_acc: V8 = v8zero;
                    inline for (0..4) |chunk| {
                        const off = chunk * 8;
                        const xv: V8 = x[gi_lo + off ..][0..8].*;
                        const raw_lo0: V8u = qs0[ql_off + off ..][0..8].*;
                        const raw_lo1: V8u = qs1[ql_off + off ..][0..8].*;
                        const qv0: V8 = @floatFromInt(@as(V8u16, @intCast(raw_lo0 & nib_mask)));
                        const qv1: V8 = @floatFromInt(@as(V8u16, @intCast(raw_lo1 & nib_mask)));
                        q_lo0 = @mulAdd(V8, xv, qv0, q_lo0);
                        q_lo1 = @mulAdd(V8, xv, qv1, q_lo1);
                        x_lo_acc += xv;
                    }
                    const d_sc_lo0 = d_0 * @as(f32, @floatFromInt(sc_lo0));
                    const d_sc_lo1 = d_1 * @as(f32, @floatFromInt(sc_lo1));
                    const dm_m_lo0 = dmin_0 * @as(f32, @floatFromInt(m_lo0));
                    const dm_m_lo1 = dmin_1 * @as(f32, @floatFromInt(m_lo1));
                    const x_lo_sum = @reduce(.Add, x_lo_acc);
                    sum0 += @reduce(.Add, q_lo0) * d_sc_lo0 - x_lo_sum * dm_m_lo0;
                    sum1 += @reduce(.Add, q_lo1) * d_sc_lo1 - x_lo_sum * dm_m_lo1;

                    var q_hi0: V8 = v8zero;
                    var q_hi1: V8 = v8zero;
                    var x_hi_acc: V8 = v8zero;
                    inline for (0..4) |chunk| {
                        const off = chunk * 8;
                        const xv: V8 = x[gi_hi + off ..][0..8].*;
                        const raw_hi0: V8u = qs0[ql_off + off ..][0..8].*;
                        const raw_hi1: V8u = qs1[ql_off + off ..][0..8].*;
                        const qv0: V8 = @floatFromInt(@as(V8u16, @intCast(raw_hi0 >> shift4)));
                        const qv1: V8 = @floatFromInt(@as(V8u16, @intCast(raw_hi1 >> shift4)));
                        q_hi0 = @mulAdd(V8, xv, qv0, q_hi0);
                        q_hi1 = @mulAdd(V8, xv, qv1, q_hi1);
                        x_hi_acc += xv;
                    }
                    const d_sc_hi0 = d_0 * @as(f32, @floatFromInt(sc_hi0));
                    const d_sc_hi1 = d_1 * @as(f32, @floatFromInt(sc_hi1));
                    const dm_m_hi0 = dmin_0 * @as(f32, @floatFromInt(m_hi0));
                    const dm_m_hi1 = dmin_1 * @as(f32, @floatFromInt(m_hi1));
                    const x_hi_sum = @reduce(.Add, x_hi_acc);
                    sum0 += @reduce(.Add, q_hi0) * d_sc_hi0 - x_hi_sum * dm_m_hi0;
                    sum1 += @reduce(.Add, q_hi1) * d_sc_hi1 - x_hi_sum * dm_m_hi1;
                } else {
                    var s0: f32 = 0.0;
                    var s1: f32 = 0.0;
                    const d1_0 = d_0 * @as(f32, @floatFromInt(sc_lo0));
                    const dm1_0 = dmin_0 * @as(f32, @floatFromInt(m_lo0));
                    const d2_0 = d_0 * @as(f32, @floatFromInt(sc_hi0));
                    const dm2_0 = dmin_0 * @as(f32, @floatFromInt(m_hi0));
                    const d1_1 = d_1 * @as(f32, @floatFromInt(sc_lo1));
                    const dm1_1 = dmin_1 * @as(f32, @floatFromInt(m_lo1));
                    const d2_1 = d_1 * @as(f32, @floatFromInt(sc_hi1));
                    const dm2_1 = dmin_1 * @as(f32, @floatFromInt(m_hi1));
                    for (0..32) |l| {
                        const gi = gi_lo + l;
                        if (gi >= k) break;
                        const q0: f32 = @floatFromInt(qs0[ql_off + l] & 0x0F);
                        const q1: f32 = @floatFromInt(qs1[ql_off + l] & 0x0F);
                        s0 += x[gi] * (d1_0 * q0 - dm1_0);
                        s1 += x[gi] * (d1_1 * q1 - dm1_1);
                    }
                    for (0..32) |l| {
                        const gi = gi_hi + l;
                        if (gi >= k) break;
                        const q0: f32 = @floatFromInt(qs0[ql_off + l] >> 4);
                        const q1: f32 = @floatFromInt(qs1[ql_off + l] >> 4);
                        s0 += x[gi] * (d2_0 * q0 - dm2_0);
                        s1 += x[gi] * (d2_1 * q1 - dm2_1);
                    }
                    sum0 += s0;
                    sum1 += s1;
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
            const dmin: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[2..4], .little))));
            const scales = bp[4..16];
            const qs = bp + 16;
            const bk = b * bs;

            inline for (0..4) |g| {
                const ql_off = g * 32;
                const gi_lo = bk + g * 64;
                const gi_hi = gi_lo + 32;

                var sc_lo: u8 = undefined;
                var m_lo: u8 = undefined;
                var sc_hi: u8 = undefined;
                var m_hi: u8 = undefined;
                quant.getScaleMinK4(g * 2 + 0, scales, &sc_lo, &m_lo);
                quant.getScaleMinK4(g * 2 + 1, scales, &sc_hi, &m_hi);

                if (gi_lo + group_elems - 1 < k) {
                    var q_lo: V8 = v8zero;
                    var x_lo_acc: V8 = v8zero;
                    inline for (0..4) |chunk| {
                        const off = chunk * 8;
                        const xv: V8 = x[gi_lo + off ..][0..8].*;
                        const raw_lo: V8u = qs[ql_off + off ..][0..8].*;
                        const qv: V8 = @floatFromInt(@as(V8u16, @intCast(raw_lo & nib_mask)));
                        q_lo = @mulAdd(V8, xv, qv, q_lo);
                        x_lo_acc += xv;
                    }
                    const d_sc_lo = d * @as(f32, @floatFromInt(sc_lo));
                    const dm_m_lo = dmin * @as(f32, @floatFromInt(m_lo));
                    sum += @reduce(.Add, q_lo) * d_sc_lo - @reduce(.Add, x_lo_acc) * dm_m_lo;

                    var q_hi: V8 = v8zero;
                    var x_hi_acc: V8 = v8zero;
                    inline for (0..4) |chunk| {
                        const off = chunk * 8;
                        const xv: V8 = x[gi_hi + off ..][0..8].*;
                        const raw_hi: V8u = qs[ql_off + off ..][0..8].*;
                        const qv: V8 = @floatFromInt(@as(V8u16, @intCast(raw_hi >> shift4)));
                        q_hi = @mulAdd(V8, xv, qv, q_hi);
                        x_hi_acc += xv;
                    }
                    const d_sc_hi = d * @as(f32, @floatFromInt(sc_hi));
                    const dm_m_hi = dmin * @as(f32, @floatFromInt(m_hi));
                    sum += @reduce(.Add, q_hi) * d_sc_hi - @reduce(.Add, x_hi_acc) * dm_m_hi;
                } else {
                    var s: f32 = 0.0;
                    const d1 = d * @as(f32, @floatFromInt(sc_lo));
                    const dm1 = dmin * @as(f32, @floatFromInt(m_lo));
                    const d2 = d * @as(f32, @floatFromInt(sc_hi));
                    const dm2 = dmin * @as(f32, @floatFromInt(m_hi));
                    for (0..32) |l| {
                        const gi = gi_lo + l;
                        if (gi >= k) break;
                        s += x[gi] * (@as(f32, @floatFromInt(qs[ql_off + l] & 0x0F)) * d1 - dm1);
                    }
                    for (0..32) |l| {
                        const gi = gi_hi + l;
                        if (gi >= k) break;
                        s += x[gi] * (@as(f32, @floatFromInt(qs[ql_off + l] >> 4)) * d2 - dm2);
                    }
                    sum += s;
                }
            }
        }
        y[row] = sum;
    }
}

test "gemvQ4_K uniform weights" {
    const bpb = backend_mod.q4_k_block_bytes;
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
        for (16..144) |i| w[base + i] = 0x11;
    }
    const bs = backend_mod.quant_super_block_elems;
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [2]f32 = undefined;
    gemvQ4_K(&x, &w, &y, 2, bs);
    for (0..2) |i| try std.testing.expectApproxEqAbs(@as(f32, 256.0), y[i], 0.01);
}

test "gemvQ4_K all zeros" {
    const bpb = backend_mod.q4_k_block_bytes;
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
        for (16..144) |i| w[base + i] = 0x00;
    }
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [2]f32 = undefined;
    gemvQ4_K(&x, &w, &y, 2, bs);
    for (0..2) |i| try std.testing.expectApproxEqAbs(@as(f32, 0.0), y[i], 0.01);
}

test "gemvQ4_K dmin subtraction" {
    const bpb = backend_mod.q4_k_block_bytes;
    const bs = backend_mod.quant_super_block_elems;
    var w: [bpb]u8 = undefined;
    w[0] = 0x00;
    w[1] = 0x3C;
    w[2] = 0x00;
    w[3] = 0x38;
    for (4..16) |i| w[i] = 0;
    w[4] = 1;
    w[5] = 1;
    w[6] = 1;
    w[7] = 1;
    w[8] = 1;
    w[9] = 1;
    w[10] = 1;
    w[11] = 1;
    w[12] = 0x11;
    w[13] = 0x11;
    w[14] = 0x11;
    w[15] = 0x11;
    for (16..144) |i| w[i] = 0x11;
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvQ4_K(&x, &w, &y, 1, bs);
    try std.testing.expectApproxEqAbs(@as(f32, 128.0), y[0], 0.1);
}

test "gemvQ4_K single row" {
    const bpb = backend_mod.q4_k_block_bytes;
    const bs = backend_mod.quant_super_block_elems;
    var w: [bpb]u8 = undefined;
    w[0] = 0x00;
    w[1] = 0x38;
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
    for (16..144) |i| w[i] = 0x22;
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvQ4_K(&x, &w, &y, 1, bs);
    try std.testing.expectApproxEqAbs(@as(f32, 256.0), y[0], 0.1);
}
