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

const gptq_nibbles_per_u32: usize = 8;

pub fn gptqGemv(
    x: [*]const f32,
    qweight: [*]const u32,
    scales: [*]const u16,
    qzeros: [*]const u32,
    y: [*]f32,
    n: usize,
    k: usize,
    group_size: u32,
) void {
    gptqGemvRows(x, qweight, scales, qzeros, y, 0, n, k, group_size);
}

pub fn gptqGemvRows(
    x: [*]const f32,
    qweight: [*]const u32,
    scales: [*]const u16,
    qzeros: [*]const u32,
    y: [*]f32,
    start_row: usize,
    n_rows: usize,
    k: usize,
    group_size: u32,
) void {
    const gs: usize = group_size;
    const n_groups = (k + gs - 1) / gs;
    const words_per_row = k / gptq_nibbles_per_u32;

    for (start_row..start_row + n_rows) |row| {
        var sum: f32 = 0.0;
        const w_row = qweight + row * words_per_row;
        const s_row = scales + row * n_groups;

        for (0..n_groups) |g| {
            const scale = f16ToF32(s_row[g]);

            const total_rows = start_row + n_rows;
            const z_word_idx = g * ((total_rows + gptq_nibbles_per_u32 - 1) / gptq_nibbles_per_u32) + row / gptq_nibbles_per_u32;
            const z_nibble = row % gptq_nibbles_per_u32;
            const z_word = qzeros[z_word_idx];
            const zero: f32 = @floatFromInt(@as(i32, @intCast((z_word >> @as(u5, @intCast(z_nibble * 4))) & 0xF)));

            const base = g * gs;
            const elems = @min(gs, k - base);
            const full_words = elems / gptq_nibbles_per_u32;

            var group_sum: f32 = 0.0;
            for (0..full_words) |wi| {
                const word = w_row[base / gptq_nibbles_per_u32 + wi];
                inline for (0..8) |ni| {
                    const nibble: u4 = @truncate(word >> @as(u5, ni * 4));
                    const val = (@as(f32, @floatFromInt(@as(i32, nibble))) - zero) * scale;
                    group_sum += val * x[base + wi * 8 + ni];
                }
            }
            sum += group_sum;
        }
        y[row] = sum;
    }
}

inline fn f16ToF32(val: u16) f32 {
    return @floatCast(@as(f16, @bitCast(val)));
}

test "gptq dequant basic" {
    const word: u32 = 0x07654321;
    const nibble0: u4 = @truncate(word >> 0);
    const nibble1: u4 = @truncate(word >> 4);
    try std.testing.expectEqual(@as(u4, 1), nibble0);
    try std.testing.expectEqual(@as(u4, 2), nibble1);
}
