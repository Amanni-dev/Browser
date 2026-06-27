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

pub const LayerKind = enum {
    attention,
    deltanet,
    moe,
    ffn_only,
};

pub const Activation = enum {
    silu,
    gelu,
    relu_squared,
};

pub const QuantKind = enum {
    q8_0,
    q4_k,
    q5_k,
    q6_k,
    q4_0,
};

const max_layers: usize = 64;

pub const ModelDesc = struct {
    name: []const u8,
    n_layers: u32,
    n_embd: u32,
    n_ff: u32,
    n_head: u32,
    n_kv: u32,
    head_dim: u32,
    rope_dim: u32,
    rope_theta: f32,
    rms_eps: f32,
    max_seq_len: u32,
    sliding_window: u32 = 0,
    activation: Activation,
    quant: QuantKind,
    layer_types: [max_layers]LayerKind,

    layer_n_head: [max_layers]u32 = [_]u32{0} ** max_layers,
    layer_n_kv: [max_layers]u32 = [_]u32{0} ** max_layers,
    layer_head_dim: [max_layers]u32 = [_]u32{0} ** max_layers,
    layer_n_ff: [max_layers]u32 = [_]u32{0} ** max_layers,
    layer_rope_theta: [max_layers]f32 = [_]f32{0} ** max_layers,
    layer_sliding_window: [max_layers]u32 = [_]u32{0} ** max_layers,

    has_gate: bool = false,
    has_qk_norm: bool = false,
    has_post_attn_norm: bool = false,
    fuse_residual: bool = false,
    embd_scale: bool = false,
    logit_softcap: f32 = 0,

    pub fn layerNHead(self: ModelDesc, li: usize) u32 {
        return if (self.layer_n_head[li] != 0) self.layer_n_head[li] else self.n_head;
    }
    pub fn layerNKv(self: ModelDesc, li: usize) u32 {
        return if (self.layer_n_kv[li] != 0) self.layer_n_kv[li] else self.n_kv;
    }
    pub fn layerHeadDim(self: ModelDesc, li: usize) u32 {
        return if (self.layer_head_dim[li] != 0) self.layer_head_dim[li] else self.head_dim;
    }
    pub fn layerNFf(self: ModelDesc, li: usize) u32 {
        return if (self.layer_n_ff[li] != 0) self.layer_n_ff[li] else self.n_ff;
    }
    pub fn layerRopeTheta(self: ModelDesc, li: usize) f32 {
        return if (self.layer_rope_theta[li] != 0) self.layer_rope_theta[li] else self.rope_theta;
    }
    pub fn layerWindow(self: ModelDesc, li: usize) u32 {
        return if (self.layer_sliding_window[li] != 0) self.layer_sliding_window[li] else self.sliding_window;
    }
    pub fn hasPerLayerVariation(self: ModelDesc) bool {
        for (0..self.n_layers) |i| {
            if (self.layer_n_head[i] != 0 or self.layer_head_dim[i] != 0 or
                self.layer_rope_theta[i] != 0 or self.layer_n_ff[i] != 0) return true;
        }
        return false;
    }

    pub fn uniform(n_layers: u32, kind: LayerKind) [max_layers]LayerKind {
        var types: [max_layers]LayerKind = undefined;
        for (0..max_layers) |i| {
            types[i] = if (i < n_layers) kind else .attention;
        }
        return types;
    }

    pub fn qwenHybrid(n_layers: u32, full_attn_interval: u32) [max_layers]LayerKind {
        var types: [max_layers]LayerKind = undefined;
        for (0..max_layers) |i| {
            if (i >= n_layers) {
                types[i] = .attention;
            } else if (full_attn_interval > 0 and ((i + 1) % full_attn_interval) == 0) {
                types[i] = .attention;
            } else {
                types[i] = .deltanet;
            }
        }
        return types;
    }
};

const msl_header =
    \\
    \\
    \\
    \\
;

fn emitParamsStruct(buf: []u8, desc: ModelDesc) []const u8 {
    var fbs = std.io.fixedBufferStream(buf);
    const w = fbs.writer();
    w.writeAll(
        \\struct MegaAutoParams {
        \\    uint n_layers;
        \\    uint n_embd;
        \\    uint n_head;
        \\    uint n_kv;
        \\    uint head_dim;
        \\    uint n_ff;
        \\    uint rope_dim;
        \\    float rope_theta;
        \\    float rms_eps;
        \\    float embd_scale;
        \\    float logit_softcap;
        \\    uint sliding_window;
        \\    uint max_seq_len;
        \\    uint seq_pos;
        \\    uint n_tgs;
        \\};
        \\
        \\
    ) catch return "";

    if (desc.hasPerLayerVariation()) {
        w.writeAll("// Per-layer dimension overrides (baked at compile time)\n") catch return "";
        w.writeAll("constant uint layer_n_head[] = {") catch return "";
        for (0..desc.n_layers) |i| {
            if (i > 0) w.writeAll(",") catch {};
            std.fmt.format(w, "{d}", .{desc.layerNHead(i)}) catch {};
        }
        w.writeAll("};\n") catch return "";

        w.writeAll("constant uint layer_n_kv[] = {") catch return "";
        for (0..desc.n_layers) |i| {
            if (i > 0) w.writeAll(",") catch {};
            std.fmt.format(w, "{d}", .{desc.layerNKv(i)}) catch {};
        }
        w.writeAll("};\n") catch return "";

        w.writeAll("constant uint layer_head_dim[] = {") catch return "";
        for (0..desc.n_layers) |i| {
            if (i > 0) w.writeAll(",") catch {};
            std.fmt.format(w, "{d}", .{desc.layerHeadDim(i)}) catch {};
        }
        w.writeAll("};\n") catch return "";

        w.writeAll("constant uint layer_n_ff[] = {") catch return "";
        for (0..desc.n_layers) |i| {
            if (i > 0) w.writeAll(",") catch {};
            std.fmt.format(w, "{d}", .{desc.layerNFf(i)}) catch {};
        }
        w.writeAll("};\n") catch return "";

        w.writeAll("constant float layer_rope_theta[] = {") catch return "";
        for (0..desc.n_layers) |i| {
            if (i > 0) w.writeAll(",") catch {};
            std.fmt.format(w, "{d:.1}", .{desc.layerRopeTheta(i)}) catch {};
        }
        w.writeAll("};\n") catch return "";

        w.writeAll("constant uint layer_window[] = {") catch return "";
        for (0..desc.n_layers) |i| {
            if (i > 0) w.writeAll(",") catch {};
            std.fmt.format(w, "{d}", .{desc.layerWindow(i)}) catch {};
        }
        w.writeAll("};\n\n") catch return "";
    }

    return fbs.getWritten();
    _ = desc;
}

fn gemvFn(quant: QuantKind) []const u8 {
    return switch (quant) {
        .q8_0 => "mega_gemv_q8",
        .q4_k => "mega_gemv_q4k",
        .q5_k => "mega_gemv_q5k",
        .q6_k => "mega_gemv_q6k",
        .q4_0 => "mega_gemv_q4_0",
    };
}

fn weightCast(quant: QuantKind) []const u8 {
    return switch (quant) {
        .q8_0 => "(device const block_q8_0*)(weights + lo.{s})",
        .q4_k, .q5_k, .q6_k => "weights + lo.{s}",
        .q4_0 => "(device const block_q4_0*)(weights + lo.{s})",
    };
}

fn activationFn(activation: Activation) []const u8 {
    return switch (activation) {
        .silu => "mega_silu_mul",
        .gelu => "mega_gelu_mul",
        .relu_squared => "mega_relu_squared",
    };
}

pub fn composeMSL(buf: []u8, desc: ModelDesc) []const u8 {
    var pos: usize = 0;

    const append = struct {
        fn f(b: []u8, p: *usize, s: []const u8) void {
            if (p.* + s.len > b.len) return;
            @memcpy(b[p.*..][0..s.len], s);
            p.* += s.len;
        }
    }.f;

    append(buf, &pos, msl_header);

    const sig =
        \\kernel void megakernel_auto(
        \\    device const uchar*             weights     [[buffer(0)]],
        \\    device const MegaLayerOffsets*   layer_off   [[buffer(1)]],
        \\    device float*                    kv_keys     [[buffer(2)]],
        \\    device float*                    kv_values   [[buffer(3)]],
        \\    device float*                    hidden      [[buffer(4)]],
        \\    device float*                    scratch     [[buffer(5)]],
        \\    device atomic_uint*              sync_ctrs   [[buffer(6)]],
        \\    constant MegaAutoParams&         p           [[buffer(7)]],
        \\    uint tgid    [[threadgroup_position_in_grid]],
        \\    uint tid     [[thread_index_in_threadgroup]],
        \\    uint tg_size [[threads_per_threadgroup]])
        \\{
        \\    threadgroup float shared[8];
        \\    device float* hidden2    = scratch;
        \\    device float* ff_gate    = scratch + p.n_embd;
        \\    device float* ff_up      = scratch + p.n_embd + p.n_ff;
        \\    device float* qkv_buf    = scratch + p.n_embd + 2 * p.n_ff;
        \\    device float* ss_scratch = scratch + p.n_embd + 2 * p.n_ff +
        \\                               (p.n_head + 2 * p.n_kv) * p.head_dim;
        \\    uint sync_idx = 0;
        \\
        \\
    ;
    append(buf, &pos, sig);

    append(buf, &pos, "    for (uint li = 0; li < p.n_layers; li++) {\n");
    append(buf, &pos, "        device const MegaLayerOffsets& lo = layer_off[li];\n");

    if (desc.hasPerLayerVariation()) {
        append(buf, &pos,
            \\        uint cur_n_head = layer_n_head[li];
            \\        uint cur_n_kv = layer_n_kv[li];
            \\        uint cur_head_dim = layer_head_dim[li];
            \\        uint cur_n_ff = layer_n_ff[li];
            \\        float cur_rope_theta = layer_rope_theta[li];
            \\        uint cur_window = layer_window[li];
            \\
            \\
        );
    } else {
        append(buf, &pos,
            \\        uint cur_n_head = p.n_head;
            \\        uint cur_n_kv = p.n_kv;
            \\        uint cur_head_dim = p.head_dim;
            \\        uint cur_n_ff = p.n_ff;
            \\        float cur_rope_theta = p.rope_theta;
            \\        uint cur_window = p.sliding_window;
            \\
            \\
        );
    }

    if (desc.fuse_residual) {
        append(buf, &pos,
            \\        device const float* norm_w = (device const float*)(weights + lo.attn_norm);
            \\        if (li > 0) {
            \\            mega_add_rms_norm(hidden, hidden2, norm_w, hidden2,
            \\                ss_scratch, &sync_ctrs[sync_idx++ % 32],
            \\                p.n_embd, p.n_tgs, p.rms_eps, shared, tgid, tid, tg_size);
            \\        } else {
            \\            mega_rms_norm(hidden, norm_w, hidden2,
            \\                ss_scratch, &sync_ctrs[sync_idx++ % 32],
            \\                p.n_embd, p.n_tgs, p.rms_eps, shared, tgid, tid, tg_size);
            \\        }
            \\
            \\
        );
    } else {
        append(buf, &pos,
            \\        device const float* norm_w = (device const float*)(weights + lo.attn_norm);
            \\        mega_rms_norm(hidden, norm_w, hidden2,
            \\            ss_scratch, &sync_ctrs[sync_idx++ % 32],
            \\            p.n_embd, p.n_tgs, p.rms_eps, shared, tgid, tid, tg_size);
            \\
            \\
        );
    }

    var has_attn = false;
    for (0..desc.n_layers) |i| {
        if (desc.layer_types[i] == .attention) {
            has_attn = true;
            break;
        }
    }

    if (has_attn) {
        const gemv = gemvFn(desc.quant);
        _ = gemv;

        append(buf, &pos,
            \\
            \\        if (lo.attn_q != 0) {
            \\            uint qd = cur_n_head * cur_head_dim;
            \\            uint kvd = cur_n_kv * cur_head_dim;
            \\            device float* q_buf = qkv_buf;
            \\            device float* k_buf = qkv_buf + qd;
            \\            device float* v_buf = qkv_buf + qd + kvd;
            \\
            \\
        );

        const q_gemv = switch (desc.quant) {
            .q8_0 =>
            \\            mega_gemv_q8(hidden2, (device const block_q8_0*)(weights + lo.attn_q),
            \\                q_buf, qd, p.n_embd, shared, tgid, tid, tg_size);
            ,
            .q4_k =>
            \\            mega_gemv_q4k(hidden2, weights + lo.attn_q,
            \\                q_buf, qd, p.n_embd, shared, tgid, tid, tg_size);
            ,
            .q5_k =>
            \\            mega_gemv_q5k(hidden2, weights + lo.attn_q,
            \\                q_buf, qd, p.n_embd, shared, tgid, tid, tg_size);
            ,
            .q6_k =>
            \\            mega_gemv_q6k(hidden2, weights + lo.attn_q,
            \\                q_buf, qd, p.n_embd, shared, tgid, tid, tg_size);
            ,
            .q4_0 =>
            \\            mega_gemv_q4_0(hidden2, (device const block_q4_0*)(weights + lo.attn_q),
            \\                q_buf, qd, p.n_embd, shared, tgid, tid, tg_size);
            ,
        };
        append(buf, &pos, q_gemv);
        append(buf, &pos, "\n            mega_grid_sync(&sync_ctrs[sync_idx++ % 32], p.n_tgs, tgid, tid);\n            mega_sync_reset(&sync_ctrs[(sync_idx-1) % 32], tgid, tid);\n\n");

        const k_gemv = switch (desc.quant) {
            .q8_0 =>
            \\            mega_gemv_q8(hidden2, (device const block_q8_0*)(weights + lo.attn_k),
            \\                k_buf, kvd, p.n_embd, shared, tgid, tid, tg_size);
            ,
            .q4_k =>
            \\            mega_gemv_q4k(hidden2, weights + lo.attn_k,
            \\                k_buf, kvd, p.n_embd, shared, tgid, tid, tg_size);
            ,
            .q5_k =>
            \\            mega_gemv_q5k(hidden2, weights + lo.attn_k,
            \\                k_buf, kvd, p.n_embd, shared, tgid, tid, tg_size);
            ,
            .q6_k =>
            \\            mega_gemv_q6k(hidden2, weights + lo.attn_k,
            \\                k_buf, kvd, p.n_embd, shared, tgid, tid, tg_size);
            ,
            .q4_0 =>
            \\            mega_gemv_q4_0(hidden2, (device const block_q4_0*)(weights + lo.attn_k),
            \\                k_buf, kvd, p.n_embd, shared, tgid, tid, tg_size);
            ,
        };
        append(buf, &pos, k_gemv);
        append(buf, &pos, "\n            mega_grid_sync(&sync_ctrs[sync_idx++ % 32], p.n_tgs, tgid, tid);\n            mega_sync_reset(&sync_ctrs[(sync_idx-1) % 32], tgid, tid);\n\n");

        const v_gemv = switch (desc.quant) {
            .q8_0 =>
            \\            mega_gemv_q8(hidden2, (device const block_q8_0*)(weights + lo.attn_v),
            \\                v_buf, kvd, p.n_embd, shared, tgid, tid, tg_size);
            ,
            .q4_k =>
            \\            mega_gemv_q4k(hidden2, weights + lo.attn_v,
            \\                v_buf, kvd, p.n_embd, shared, tgid, tid, tg_size);
            ,
            .q5_k =>
            \\            mega_gemv_q5k(hidden2, weights + lo.attn_v,
            \\                v_buf, kvd, p.n_embd, shared, tgid, tid, tg_size);
            ,
            .q6_k =>
            \\            mega_gemv_q6k(hidden2, weights + lo.attn_v,
            \\                v_buf, kvd, p.n_embd, shared, tgid, tid, tg_size);
            ,
            .q4_0 =>
            \\            mega_gemv_q4_0(hidden2, (device const block_q4_0*)(weights + lo.attn_v),
            \\                v_buf, kvd, p.n_embd, shared, tgid, tid, tg_size);
            ,
        };
        append(buf, &pos, v_gemv);
        append(buf, &pos, "\n            mega_grid_sync(&sync_ctrs[sync_idx++ % 32], p.n_tgs, tgid, tid);\n            mega_sync_reset(&sync_ctrs[(sync_idx-1) % 32], tgid, tid);\n\n");

        append(buf, &pos,
            \\            mega_rope(q_buf, cur_n_head, cur_head_dim, p.rope_dim, cur_rope_theta, p.seq_pos,
            \\                tgid, tid, tg_size);
            \\            mega_rope(k_buf, cur_n_kv, cur_head_dim, p.rope_dim, cur_rope_theta, p.seq_pos,
            \\                tgid, tid, tg_size);
            \\            mega_grid_sync(&sync_ctrs[sync_idx++ % 32], p.n_tgs, tgid, tid);
            \\            mega_sync_reset(&sync_ctrs[(sync_idx-1) % 32], tgid, tid);
            \\
            \\
        );

        append(buf, &pos,
            \\            uint kv_layer_stride = p.max_seq_len * cur_n_kv * cur_head_dim;
            \\            device float* layer_keys = kv_keys + li * kv_layer_stride;
            \\            device float* layer_values = kv_values + li * kv_layer_stride;
            \\            mega_kv_append_f32(k_buf, v_buf, layer_keys, layer_values,
            \\                cur_n_kv * cur_head_dim, p.seq_pos, tgid, tid, tg_size);
            \\            mega_grid_sync(&sync_ctrs[sync_idx++ % 32], p.n_tgs, tgid, tid);
            \\            mega_sync_reset(&sync_ctrs[(sync_idx-1) % 32], tgid, tid);
            \\
            \\            device float* attn_out_buf = qkv_buf;
            \\            mega_sdpa_inline(q_buf, (device const uchar*)layer_keys,
            \\                (device const uchar*)layer_values, attn_out_buf,
            \\                cur_n_head, cur_n_kv, cur_head_dim, p.seq_pos + 1,
            \\                1.0f / sqrt(float(cur_head_dim)),
            \\                0, 0, 0, 0, shared, tgid, tid, tg_size);
            \\            mega_grid_sync(&sync_ctrs[sync_idx++ % 32], p.n_tgs, tgid, tid);
            \\            mega_sync_reset(&sync_ctrs[(sync_idx-1) % 32], tgid, tid);
            \\
            \\
        );

        const out_gemv = switch (desc.quant) {
            .q8_0 =>
            \\            mega_gemv_q8(attn_out_buf, (device const block_q8_0*)(weights + lo.attn_output),
            \\                hidden2, p.n_embd, cur_n_head * cur_head_dim, shared, tgid, tid, tg_size);
            ,
            .q4_k =>
            \\            mega_gemv_q4k(attn_out_buf, weights + lo.attn_output,
            \\                hidden2, p.n_embd, cur_n_head * cur_head_dim, shared, tgid, tid, tg_size);
            ,
            .q5_k =>
            \\            mega_gemv_q5k(attn_out_buf, weights + lo.attn_output,
            \\                hidden2, p.n_embd, cur_n_head * cur_head_dim, shared, tgid, tid, tg_size);
            ,
            .q6_k =>
            \\            mega_gemv_q6k(attn_out_buf, weights + lo.attn_output,
            \\                hidden2, p.n_embd, cur_n_head * cur_head_dim, shared, tgid, tid, tg_size);
            ,
            .q4_0 =>
            \\            mega_gemv_q4_0(attn_out_buf, (device const block_q4_0*)(weights + lo.attn_output),
            \\                hidden2, p.n_embd, cur_n_head * cur_head_dim, shared, tgid, tid, tg_size);
            ,
        };
        append(buf, &pos, out_gemv);
        append(buf, &pos, "\n            mega_grid_sync(&sync_ctrs[sync_idx++ % 32], p.n_tgs, tgid, tid);\n            mega_sync_reset(&sync_ctrs[(sync_idx-1) % 32], tgid, tid);\n");

        append(buf, &pos, "        }\n\n");
    }

    if (desc.has_post_attn_norm) {
        append(buf, &pos,
            \\        device const float* post_norm_w = (device const float*)(weights + lo.post_attn_norm);
            \\        mega_add_rms_norm(hidden, hidden2, post_norm_w, hidden2,
            \\            ss_scratch, &sync_ctrs[sync_idx++ % 32],
            \\            p.n_embd, p.n_tgs, p.rms_eps, shared, tgid, tid, tg_size);
            \\
            \\
        );
    } else {
        append(buf, &pos,
            \\        mega_add(hidden, hidden2, p.n_embd, tgid, tid, tg_size);
            \\        mega_grid_sync(&sync_ctrs[sync_idx++ % 32], p.n_tgs, tgid, tid);
            \\        mega_sync_reset(&sync_ctrs[(sync_idx-1) % 32], tgid, tid);
            \\
            \\
        );
    }

    if (desc.activation != .relu_squared) {
        const gate_gemv = switch (desc.quant) {
            .q8_0 =>
            \\        mega_gemv_q8(hidden2, (device const block_q8_0*)(weights + lo.ffn_gate),
            \\            ff_gate, cur_n_ff, p.n_embd, shared, tgid, tid, tg_size);
            ,
            .q4_k =>
            \\        mega_gemv_q4k(hidden2, weights + lo.ffn_gate,
            \\            ff_gate, cur_n_ff, p.n_embd, shared, tgid, tid, tg_size);
            ,
            .q5_k =>
            \\        mega_gemv_q5k(hidden2, weights + lo.ffn_gate,
            \\            ff_gate, cur_n_ff, p.n_embd, shared, tgid, tid, tg_size);
            ,
            .q6_k =>
            \\        mega_gemv_q6k(hidden2, weights + lo.ffn_gate,
            \\            ff_gate, cur_n_ff, p.n_embd, shared, tgid, tid, tg_size);
            ,
            .q4_0 =>
            \\        mega_gemv_q4_0(hidden2, (device const block_q4_0*)(weights + lo.ffn_gate),
            \\            ff_gate, cur_n_ff, p.n_embd, shared, tgid, tid, tg_size);
            ,
        };
        append(buf, &pos, gate_gemv);
        append(buf, &pos, "\n        mega_grid_sync(&sync_ctrs[sync_idx++ % 32], p.n_tgs, tgid, tid);\n        mega_sync_reset(&sync_ctrs[(sync_idx-1) % 32], tgid, tid);\n\n");

        const up_gemv = switch (desc.quant) {
            .q8_0 =>
            \\        mega_gemv_q8(hidden2, (device const block_q8_0*)(weights + lo.ffn_up),
            \\            ff_up, cur_n_ff, p.n_embd, shared, tgid, tid, tg_size);
            ,
            .q4_k =>
            \\        mega_gemv_q4k(hidden2, weights + lo.ffn_up,
            \\            ff_up, cur_n_ff, p.n_embd, shared, tgid, tid, tg_size);
            ,
            .q5_k =>
            \\        mega_gemv_q5k(hidden2, weights + lo.ffn_up,
            \\            ff_up, cur_n_ff, p.n_embd, shared, tgid, tid, tg_size);
            ,
            .q6_k =>
            \\        mega_gemv_q6k(hidden2, weights + lo.ffn_up,
            \\            ff_up, cur_n_ff, p.n_embd, shared, tgid, tid, tg_size);
            ,
            .q4_0 =>
            \\        mega_gemv_q4_0(hidden2, (device const block_q4_0*)(weights + lo.ffn_up),
            \\            ff_up, cur_n_ff, p.n_embd, shared, tgid, tid, tg_size);
            ,
        };
        append(buf, &pos, up_gemv);
        append(buf, &pos, "\n        mega_grid_sync(&sync_ctrs[sync_idx++ % 32], p.n_tgs, tgid, tid);\n        mega_sync_reset(&sync_ctrs[(sync_idx-1) % 32], tgid, tid);\n\n");

        const act_call = switch (desc.activation) {
            .silu => "        mega_silu_mul(ff_gate, ff_up, cur_n_ff, tgid, tid, tg_size);\n",
            .gelu => "        mega_gelu_mul(ff_gate, ff_up, cur_n_ff, tgid, tid, tg_size);\n",
            .relu_squared => unreachable,
        };
        append(buf, &pos, act_call);
        append(buf, &pos, "        mega_grid_sync(&sync_ctrs[sync_idx++ % 32], p.n_tgs, tgid, tid);\n        mega_sync_reset(&sync_ctrs[(sync_idx-1) % 32], tgid, tid);\n\n");
    } else {
        const up_gemv = switch (desc.quant) {
            .q8_0 =>
            \\        mega_gemv_q8(hidden2, (device const block_q8_0*)(weights + lo.ffn_up),
            \\            ff_gate, cur_n_ff, p.n_embd, shared, tgid, tid, tg_size);
            ,
            else =>
            \\        mega_gemv_q4k(hidden2, weights + lo.ffn_up,
            \\            ff_gate, cur_n_ff, p.n_embd, shared, tgid, tid, tg_size);
            ,
        };
        append(buf, &pos, up_gemv);
        append(buf, &pos, "\n        mega_grid_sync(&sync_ctrs[sync_idx++ % 32], p.n_tgs, tgid, tid);\n        mega_sync_reset(&sync_ctrs[(sync_idx-1) % 32], tgid, tid);\n");
        append(buf, &pos, "        mega_relu_squared(ff_gate, cur_n_ff, tgid, tid, tg_size);\n");
        append(buf, &pos, "        mega_grid_sync(&sync_ctrs[sync_idx++ % 32], p.n_tgs, tgid, tid);\n        mega_sync_reset(&sync_ctrs[(sync_idx-1) % 32], tgid, tid);\n\n");
    }

    const down_gemv = switch (desc.quant) {
        .q8_0 =>
        \\        mega_gemv_q8(ff_gate, (device const block_q8_0*)(weights + lo.ffn_down),
        \\            hidden2, p.n_embd, cur_n_ff, shared, tgid, tid, tg_size);
        ,
        .q4_k =>
        \\        mega_gemv_q4k(ff_gate, weights + lo.ffn_down,
        \\            hidden2, p.n_embd, cur_n_ff, shared, tgid, tid, tg_size);
        ,
        .q5_k =>
        \\        mega_gemv_q5k(ff_gate, weights + lo.ffn_down,
        \\            hidden2, p.n_embd, cur_n_ff, shared, tgid, tid, tg_size);
        ,
        .q6_k =>
        \\        mega_gemv_q6k(ff_gate, weights + lo.ffn_down,
        \\            hidden2, p.n_embd, cur_n_ff, shared, tgid, tid, tg_size);
        ,
        .q4_0 =>
        \\        mega_gemv_q4_0(ff_gate, (device const block_q4_0*)(weights + lo.ffn_down),
        \\            hidden2, p.n_embd, cur_n_ff, shared, tgid, tid, tg_size);
        ,
    };
    append(buf, &pos, down_gemv);
    append(buf, &pos, "\n        mega_grid_sync(&sync_ctrs[sync_idx++ % 32], p.n_tgs, tgid, tid);\n        mega_sync_reset(&sync_ctrs[(sync_idx-1) % 32], tgid, tid);\n");

    if (!desc.fuse_residual) {
        append(buf, &pos, "\n        mega_add(hidden, hidden2, p.n_embd, tgid, tid, tg_size);\n");
        append(buf, &pos, "        mega_grid_sync(&sync_ctrs[sync_idx++ % 32], p.n_tgs, tgid, tid);\n        mega_sync_reset(&sync_ctrs[(sync_idx-1) % 32], tgid, tid);\n");
    }
    append(buf, &pos, "    }\n");

    if (desc.fuse_residual) {
        append(buf, &pos, "    mega_add(hidden, hidden2, p.n_embd, tgid, tid, tg_size);\n");
    }

    append(buf, &pos, "}\n");

    return buf[0..pos];
}

test "composeMSL generates valid kernel for Gemma Q4_K" {
    var buf: [32768]u8 = undefined;
    const desc = ModelDesc{
        .name = "gemma",
        .n_layers = 28,
        .n_embd = 2304,
        .n_ff = 9216,
        .n_head = 8,
        .n_kv = 4,
        .head_dim = 256,
        .rope_dim = 256,
        .rope_theta = 10000.0,
        .rms_eps = 1e-6,
        .max_seq_len = 4096,
        .activation = .gelu,
        .quant = .q4_k,
        .layer_types = ModelDesc.uniform(28, .attention),
    };
    const msl = composeMSL(&buf, desc);
    try std.testing.expect(std.mem.indexOf(u8, msl, "kernel void megakernel_auto") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl, "mega_gelu_mul") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl, "mega_gemv_q4k") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl, "mega_sdpa_inline") != null);
}

test "composeMSL generates Qwen SiLU with fused residual" {
    var buf: [32768]u8 = undefined;
    const desc = ModelDesc{
        .name = "qwen35",
        .n_layers = 24,
        .n_embd = 1536,
        .n_ff = 4096,
        .n_head = 16,
        .n_kv = 4,
        .head_dim = 128,
        .rope_dim = 64,
        .rope_theta = 10000000.0,
        .rms_eps = 1e-6,
        .max_seq_len = 4096,
        .activation = .silu,
        .quant = .q8_0,
        .has_post_attn_norm = true,
        .fuse_residual = true,
        .layer_types = ModelDesc.qwenHybrid(24, 4),
    };
    const msl = composeMSL(&buf, desc);
    try std.testing.expect(std.mem.indexOf(u8, msl, "mega_silu_mul") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl, "mega_add_rms_norm") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl, "mega_gemv_q8") != null);
}

test "composeMSL generates Nemotron-H ReLU² FFN" {
    var buf: [32768]u8 = undefined;
    var layer_types: [max_layers]LayerKind = undefined;
    for (0..42) |i| layer_types[i] = .ffn_only;
    layer_types[5] = .attention;
    layer_types[12] = .attention;

    const desc = ModelDesc{
        .name = "nemotron_h",
        .n_layers = 42,
        .n_embd = 3136,
        .n_ff = 12544,
        .n_head = 40,
        .n_kv = 8,
        .head_dim = 128,
        .rope_dim = 78,
        .rope_theta = 10000.0,
        .rms_eps = 1e-6,
        .max_seq_len = 4096,
        .activation = .relu_squared,
        .quant = .q8_0,
        .layer_types = layer_types,
    };
    const msl = composeMSL(&buf, desc);
    try std.testing.expect(std.mem.indexOf(u8, msl, "mega_relu_squared") != null);
}
