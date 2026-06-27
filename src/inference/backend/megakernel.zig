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
const format_mod = @import("../format/format.zig");
const Format = format_mod.Format;

const max_layers: usize = 64;

pub const LayerOffsets = struct {
    attn_norm: usize = 0,
    attn_q: usize = 0,
    attn_k: usize = 0,
    attn_v: usize = 0,
    attn_q_norm: usize = 0,
    attn_k_norm: usize = 0,
    attn_output: usize = 0,
    attn_qkv: usize = 0,
    attn_gate: usize = 0,
    ssm_alpha: usize = 0,
    ssm_beta: usize = 0,
    ssm_a: usize = 0,
    ssm_dt_bias: usize = 0,
    ssm_conv1d: usize = 0,
    ssm_norm: usize = 0,
    ssm_out: usize = 0,
    post_attn_norm: usize = 0,
    ffn_gate: usize = 0,
    ffn_up: usize = 0,
    ffn_down: usize = 0,
};

pub const WeightPack = struct {
    base_ptr: [*]const u8,
    layer_offsets: [max_layers]LayerOffsets,
    output_norm: usize,
    output_weight: usize,
    token_embd: usize,
    n_layers: u32,
};

pub fn computeOffsets(fmt: Format, n_layers: u32) WeightPack {
    std.debug.assert(n_layers <= max_layers);
    var pack = WeightPack{
        .base_ptr = undefined,
        .layer_offsets = undefined,
        .output_norm = 0,
        .output_weight = 0,
        .token_embd = 0,
        .n_layers = n_layers,
    };
    @memset(&pack.layer_offsets, LayerOffsets{});

    var base_addr: usize = std.math.maxInt(usize);

    const layer_names = .{
        "attn_norm.weight",   "attn_q.weight",              "attn_k.weight",
        "attn_v.weight",      "attn_q_norm.weight",         "attn_k_norm.weight",
        "attn_output.weight", "attn_qkv.weight",            "attn_gate.weight",
        "ssm_alpha.weight",   "ssm_beta.weight",            "ssm_a",
        "ssm_dt.bias",        "ssm_conv1d.weight",          "ssm_norm.weight",
        "ssm_out.weight",     "post_attention_norm.weight", "ffn_gate.weight",
        "ffn_up.weight",      "ffn_down.weight",
    };

    for (0..n_layers) |li| {
        const l: u32 = @intCast(li);
        for (layer_names) |name| {
            if (fmt.layerTensor(l, name)) |t| {
                base_addr = @min(base_addr, @intFromPtr(t.data_ptr));
            }
        }
    }
    for (.{ "output_norm.weight", "token_embd.weight" }) |name| {
        if (fmt.getTensor(name)) |t| {
            base_addr = @min(base_addr, @intFromPtr(t.data_ptr));
        }
    }
    if (fmt.getTensor("output.weight")) |t| {
        base_addr = @min(base_addr, @intFromPtr(t.data_ptr));
    }

    if (base_addr == std.math.maxInt(usize)) {
        @panic("megakernel: no weight tensors found — wrong model format?");
    }
    pack.base_ptr = @ptrFromInt(base_addr);

    for (0..n_layers) |li| {
        const l: u32 = @intCast(li);
        const lo = &pack.layer_offsets[li];
        if (fmt.layerTensor(l, "attn_norm.weight")) |t| lo.attn_norm = @intFromPtr(t.data_ptr) - base_addr;
        if (fmt.layerTensor(l, "attn_q.weight")) |t| lo.attn_q = @intFromPtr(t.data_ptr) - base_addr;
        if (fmt.layerTensor(l, "attn_k.weight")) |t| lo.attn_k = @intFromPtr(t.data_ptr) - base_addr;
        if (fmt.layerTensor(l, "attn_v.weight")) |t| lo.attn_v = @intFromPtr(t.data_ptr) - base_addr;
        if (fmt.layerTensor(l, "attn_q_norm.weight")) |t| lo.attn_q_norm = @intFromPtr(t.data_ptr) - base_addr;
        if (fmt.layerTensor(l, "attn_k_norm.weight")) |t| lo.attn_k_norm = @intFromPtr(t.data_ptr) - base_addr;
        if (fmt.layerTensor(l, "attn_output.weight")) |t| lo.attn_output = @intFromPtr(t.data_ptr) - base_addr;
        if (fmt.layerTensor(l, "attn_qkv.weight")) |t| lo.attn_qkv = @intFromPtr(t.data_ptr) - base_addr;
        if (fmt.layerTensor(l, "attn_gate.weight")) |t| lo.attn_gate = @intFromPtr(t.data_ptr) - base_addr;
        if (fmt.layerTensor(l, "ssm_alpha.weight")) |t| lo.ssm_alpha = @intFromPtr(t.data_ptr) - base_addr;
        if (fmt.layerTensor(l, "ssm_beta.weight")) |t| lo.ssm_beta = @intFromPtr(t.data_ptr) - base_addr;
        if (fmt.layerTensor(l, "ssm_a")) |t| lo.ssm_a = @intFromPtr(t.data_ptr) - base_addr;
        if (fmt.layerTensor(l, "ssm_dt.bias")) |t| lo.ssm_dt_bias = @intFromPtr(t.data_ptr) - base_addr;
        if (fmt.layerTensor(l, "ssm_conv1d.weight")) |t| lo.ssm_conv1d = @intFromPtr(t.data_ptr) - base_addr;
        if (fmt.layerTensor(l, "ssm_norm.weight")) |t| lo.ssm_norm = @intFromPtr(t.data_ptr) - base_addr;
        if (fmt.layerTensor(l, "ssm_out.weight")) |t| lo.ssm_out = @intFromPtr(t.data_ptr) - base_addr;
        if (fmt.layerTensor(l, "post_attention_norm.weight")) |t| lo.post_attn_norm = @intFromPtr(t.data_ptr) - base_addr;
        if (fmt.layerTensor(l, "ffn_gate.weight")) |t| lo.ffn_gate = @intFromPtr(t.data_ptr) - base_addr;
        if (fmt.layerTensor(l, "ffn_up.weight")) |t| lo.ffn_up = @intFromPtr(t.data_ptr) - base_addr;
        if (fmt.layerTensor(l, "ffn_down.weight")) |t| lo.ffn_down = @intFromPtr(t.data_ptr) - base_addr;
    }

    if (fmt.getTensor("output_norm.weight")) |t| pack.output_norm = @intFromPtr(t.data_ptr) - base_addr;
    if (fmt.getTensor("output.weight") orelse fmt.getTensor("token_embd.weight")) |t| pack.output_weight = @intFromPtr(t.data_ptr) - base_addr;
    if (fmt.getTensor("token_embd.weight")) |t| pack.token_embd = @intFromPtr(t.data_ptr) - base_addr;

    return pack;
}

test "LayerOffsets default zero" {
    const lo = LayerOffsets{};
    try std.testing.expectEqual(@as(usize, 0), lo.attn_norm);
    try std.testing.expectEqual(@as(usize, 0), lo.ffn_down);
}
