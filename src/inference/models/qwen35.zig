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
const builtin = @import("builtin");
const math = std.math;
const backend_mod = @import("../backend/backend.zig");
const format_mod = @import("../format/format.zig");
const model_mod = @import("model.zig");
const math_ops = @import("../ops/math.zig");
const attn_ops = @import("../ops/attention.zig");
const quant = @import("../ops/quant.zig");
const mlx_ops = @import("../ops/mlx.zig");
const perf = @import("../perf.zig");
const kv_quant = @import("../ops/kv_quant.zig");
const kvcache = @import("../kvcache/manager.zig");
const block_alloc_mod = @import("../kvcache/block_allocator.zig");
const BlockAllocator = block_alloc_mod.BlockAllocator;
const TieredBlockAllocator = block_alloc_mod.TieredBlockAllocator;
const TieredKvCache = @import("../kvcache/tiered.zig").TieredKvCache;
const Backend = backend_mod.Backend;
const Format = format_mod.Format;
const TensorInfo = format_mod.TensorInfo;
const Model = model_mod.Model;
const Allocator = std.mem.Allocator;
const PagedKvCache = kvcache.PagedKvCache;
const SeqBlockTable = kvcache.SeqBlockTable;

const max_ssm_v_heads: usize = 128;

const max_active_experts: usize = 16;

const default_moe_experts_active: u32 = 8;
const default_moe_expert_ff_dim: u32 = 512;
const default_mlx_bits = model_mod.default_mlx_bits;

pub const Qwen35Model = struct {
    const max_norm_entries: usize = 256;
    const NormCacheEntry = model_mod.NormCacheEntry;

    fmt: Format,
    be: Backend,
    allocator: Allocator,

    n_layers: u32 = 32,
    n_embd: u32 = 4096,
    n_head: u32 = 16,
    n_head_kv: u32 = 4,
    head_dim: u32 = 256,
    n_ff: u32 = 12288,
    vocab_size: u32 = 248320,
    rope_theta: f32 = 10000000.0,
    rope_dim: u32 = 64,
    rms_eps: f32 = 1e-6,
    full_attn_interval: u32 = 4,
    eos_token_id: u32 = 248046,
    max_seq_len: usize = 4096,

    ssm_d_conv: u32 = 4,
    ssm_d_state: u32 = 128,
    ssm_n_group: u32 = 16,
    ssm_dt_rank: u32 = 16,
    ssm_d_inner: u32 = 2048,

    has_gate: bool = true,
    has_qk_norm: bool = true,
    has_post_attn_norm: bool = true,
    has_attn_bias: bool = false,

    tp_rank: u32 = 0,
    tp_degree: u32 = 1,
    tp_peer_buf: ?[*]const f32 = null,
    tp_row_shard_buf: []u8 = &.{},
    tp_transport: ?*@import("../parallel/transport.zig").Transport = null,
    pp_rank: u32 = 0,
    pp_degree: u32 = 1,
    pp_transport: ?*@import("../parallel/transport.zig").Transport = null,
    tp_kv_cache_rank1: ?PagedKvCache = null,
    tp_seq_table_rank1: ?kvcache.SeqBlockTable = null,

    is_mlx: bool = false,
    is_safetensors: bool = false,

    is_moe: bool = false,
    n_experts: u32 = 0,
    n_experts_active: u32 = 0,
    expert_ff_dim: u32 = 0,
    shared_expert_ff_dim: u32 = 0,

    hidden: []f32 = &.{},
    hidden2: []f32 = &.{},
    q_buf: []f32 = &.{},
    k_buf: []f32 = &.{},
    v_buf: []f32 = &.{},
    attn_out: []f32 = &.{},
    ff_buf1: []f32 = &.{},
    ff_buf2: []f32 = &.{},
    logits_buf: []f32 = &.{},
    scores_buf: []f32 = &.{},
    ssm_qkv_buf: []f32 = &.{},
    ssm_z_buf: []f32 = &.{},
    ssm_conv_out: []f32 = &.{},
    ssm_alpha_buf: []f32 = &.{},
    ssm_beta_buf: []f32 = &.{},
    dequant_buf: []f32 = &.{},
    norm_cache: [max_norm_entries]NormCacheEntry = undefined,
    norm_cache_len: usize = 0,

    router_logits: []f32 = &.{},
    moe_out: []f32 = &.{},

    dn_ssm_a: [][]f32 = &.{},
    dn_dt_bias: [][]f32 = &.{},
    dn_conv_w: [][]f32 = &.{},
    dn_ssm_norm_w: [][]f32 = &.{},

    conv_states: [][]f32 = &.{},
    ssm_states: [][]f32 = &.{},

    paged_cache: PagedKvCache = undefined,
    seq_table: SeqBlockTable = undefined,
    block_allocator: BlockAllocator = undefined,
    tiered_cache: ?*TieredKvCache = null,
    tiered_block_allocator: ?TieredBlockAllocator = null,
    kv_type_k: kv_quant.KvQuantType = .f32,
    kv_type_v: kv_quant.KvQuantType = .f32,
    kv_boundary_v: u32 = 0,
    kv_seq_len: usize = 0,
    layer_skip_start: u32 = 0,
    layer_skip_end: u32 = 0,
    cancelled: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    perf: perf.PerfCounters = .{},

    image_embeddings: ?[]const f32 = null,
    n_visual_tokens: u32 = 0,
    image_pad_token_id: u32 = 0,
    visual_token_idx: u32 = 0,

    megakernel_enabled: bool = false,

    pub fn model(self: *Qwen35Model) Model {
        return Model.from(Qwen35Model, self);
    }

    pub fn init(allocator: Allocator, f: Format, be: Backend, ctx_size: u32, kv_type_k: kv_quant.KvQuantType, kv_type_v: kv_quant.KvQuantType, tiered_cache: ?*TieredKvCache) !Qwen35Model {
        var self = Qwen35Model{ .fmt = f, .be = be, .allocator = allocator, .is_safetensors = f.is_safetensors };
        self.kv_type_k = kv_type_k;
        self.kv_type_v = kv_type_v;
        const arch = f.getMetaStr("general.architecture") orelse "qwen35";
        if (f.getArchU32(arch, "block_count")) |v| self.n_layers = v;
        if (f.getArchU32(arch, "embedding_length")) |v| self.n_embd = v;
        if (f.getArchU32(arch, "attention.head_count")) |v| self.n_head = v;
        if (f.getArchU32(arch, "attention.head_count_kv")) |v| self.n_head_kv = v;
        if (f.getArchU32(arch, "attention.key_length")) |v| {
            self.head_dim = v;
        } else if (self.n_embd > 0 and self.n_head > 0) {
            self.head_dim = self.n_embd / self.n_head;
        }
        if (f.getArchU32(arch, "feed_forward_length")) |v| {
            self.n_ff = v;
        } else if (f.layerTensor(0, "ffn_up.weight")) |t| {
            self.n_ff = @intCast(t.dims[0]);
        } else {
            self.n_ff = 0;
        }
        if (f.getArchU32(arch, "full_attention_interval")) |v| self.full_attn_interval = v;
        if (f.getArchU32(arch, "ssm.conv_kernel")) |v| self.ssm_d_conv = v;
        if (f.getArchU32(arch, "ssm.state_size")) |v| self.ssm_d_state = v;
        if (f.getArchU32(arch, "ssm.group_count")) |v| self.ssm_n_group = v;
        if (f.getArchU32(arch, "ssm.time_step_rank")) |v| self.ssm_dt_rank = v;
        self.ssm_d_inner = f.getArchU32(arch, "ssm.inner_size") orelse blk: {
            if (f.getMetaU32("linear_value_head_dim")) |vhd| {
                break :blk self.ssm_dt_rank * vhd;
            }
            break :blk self.ssm_dt_rank * self.ssm_d_state;
        };
        self.rope_dim = f.getArchU32(arch, "rope.dimension_count") orelse blk: {
            if (f.getArchF32(arch, "partial_rotary_factor")) |prf| {
                break :blk @intFromFloat(@as(f32, @floatFromInt(self.head_dim)) * prf);
            }
            break :blk self.head_dim;
        };

        const expert_count_meta = f.getArchU32(arch, "expert_count") orelse
            if (f.layerTensor(0, "ffn_gate_exps.weight") != null) @as(u32, 256) else null;
        if (expert_count_meta) |ec| {
            self.is_moe = true;
            self.n_experts = ec;
            self.n_experts_active = f.getArchU32(arch, "expert_used_count") orelse default_moe_experts_active;
            self.expert_ff_dim = f.getArchU32(arch, "expert_feed_forward_length") orelse default_moe_expert_ff_dim;
            self.shared_expert_ff_dim = f.getArchU32(arch, "expert_shared_feed_forward_length") orelse self.expert_ff_dim;
            self.n_ff = @max(self.expert_ff_dim, self.n_head * self.head_dim);
        }
        if (f.getArchF32(arch, "rope.freq_base")) |v| self.rope_theta = v;
        if (f.getArchF32(arch, "attention.layer_norm_rms_epsilon")) |v| self.rms_eps = v;

        if (f.getMetaU32("tokenizer.ggml.eos_token_id")) |v| self.eos_token_id = v;
        if (f.getVocab()) |v| self.vocab_size = @intCast(v.len);
        if (f.getArchU32(arch, "context_length")) |cl| self.max_seq_len = cl;
        if (ctx_size > 0) self.max_seq_len = ctx_size;

        if (self.full_attn_interval > 1) {
            if (f.layerTensor(0, "attn_qkv.weight") == null) {
                self.full_attn_interval = 1;
            }
        }

        var check_layer: u32 = 0;
        for (0..self.n_layers) |i| {
            if (self.isFullAttn(@intCast(i))) {
                check_layer = @intCast(i);
                break;
            }
        }

        if (f.layerTensor(check_layer, "attn_q.weight")) |qw| {
            const q_out_dim: usize = if (qw.n_dims >= 1) @intCast(qw.dims[0]) else 0;
            const expected_gate = @as(usize, self.n_head) * @as(usize, self.head_dim) * 2;
            self.has_gate = (q_out_dim == expected_gate);
        }

        self.has_qk_norm = f.layerTensor(check_layer, "attn_q_norm.weight") != null;

        self.has_attn_bias = f.layerTensor(check_layer, "attn_q.bias") != null;

        self.has_post_attn_norm = f.layerTensor(check_layer, "post_attention_norm.weight") != null;

        const mlx_check_names = [_][]const u8{ "attn_q.weight", "ffn_gate.weight", "ffn_up.weight" };
        for (mlx_check_names) |name| {
            for (0..self.n_layers) |li| {
                if (f.layerTensor(@intCast(li), name)) |tw| {
                    if (tw.dtype == .mlx_q) self.is_mlx = true;
                    break;
                }
            }
            if (self.is_mlx) break;
        }

        std.debug.assert(self.n_head % self.n_head_kv == 0);
        std.debug.assert(self.ssm_d_inner % self.ssm_dt_rank == 0);
        std.debug.assert(self.rope_dim <= self.head_dim);
        std.debug.assert(self.rope_dim % 2 == 0);
        if (self.is_moe) {
            std.debug.assert(self.n_experts_active <= self.n_experts);
            std.debug.assert(self.n_experts_active <= max_active_experts);
        }

        const qd: usize = self.n_head * self.head_dim;
        const kvd: usize = self.n_head_kv * self.head_dim;
        const conv_ch = self.ssmConvChannels();
        self.hidden = try allocator.alloc(f32, self.n_embd);
        errdefer allocator.free(self.hidden);
        self.hidden2 = try allocator.alloc(f32, self.n_embd);
        errdefer allocator.free(self.hidden2);
        self.q_buf = try allocator.alloc(f32, if (self.has_gate) qd * 2 else qd);
        errdefer allocator.free(self.q_buf);
        self.k_buf = try allocator.alloc(f32, kvd);
        errdefer allocator.free(self.k_buf);
        self.v_buf = try allocator.alloc(f32, kvd);
        errdefer allocator.free(self.v_buf);
        self.attn_out = try allocator.alloc(f32, @max(qd, self.ssm_d_inner));
        errdefer allocator.free(self.attn_out);
        self.ff_buf1 = try allocator.alloc(f32, self.n_ff);
        errdefer allocator.free(self.ff_buf1);
        self.ff_buf2 = try allocator.alloc(f32, self.n_ff);
        errdefer allocator.free(self.ff_buf2);
        self.logits_buf = try allocator.alloc(f32, self.vocab_size);
        errdefer allocator.free(self.logits_buf);
        self.scores_buf = try allocator.alloc(f32, self.max_seq_len);
        errdefer allocator.free(self.scores_buf);
        self.ssm_qkv_buf = try allocator.alloc(f32, conv_ch);
        errdefer allocator.free(self.ssm_qkv_buf);
        self.ssm_z_buf = try allocator.alloc(f32, self.ssm_d_inner);
        errdefer allocator.free(self.ssm_z_buf);
        self.ssm_conv_out = try allocator.alloc(f32, conv_ch);
        errdefer allocator.free(self.ssm_conv_out);
        self.ssm_alpha_buf = try allocator.alloc(f32, self.ssm_dt_rank);
        errdefer allocator.free(self.ssm_alpha_buf);
        self.ssm_beta_buf = try allocator.alloc(f32, self.ssm_dt_rank);
        errdefer allocator.free(self.ssm_beta_buf);
        const dequant_size = @max(self.ssm_d_conv * conv_ch, self.n_embd);
        self.dequant_buf = try allocator.alloc(f32, dequant_size);
        errdefer allocator.free(self.dequant_buf);

        if (self.is_moe) {
            self.router_logits = try allocator.alloc(f32, self.n_experts);
            errdefer allocator.free(self.router_logits);
            self.moe_out = try allocator.alloc(f32, self.n_embd);
            errdefer allocator.free(self.moe_out);
        }

        const nl: usize = self.n_layers;
        const num_v_heads: usize = self.ssm_dt_rank;
        const head_v_dim: usize = self.ssm_d_inner / num_v_heads;
        const head_k_dim: usize = self.ssm_d_state;
        const nkv_dim: usize = @as(usize, self.n_head_kv) * @as(usize, self.head_dim);

        if (tiered_cache) |tc| {
            var ta = TieredBlockAllocator.init(tc, allocator);
            self.seq_table = try ta.allocateSeqTable(nl);
            errdefer ta.freeSeqTable(&self.seq_table);
            try ta.appendBlock(&self.seq_table);
            self.tiered_cache = tc;
            self.tiered_block_allocator = ta;
        } else {
            const paged_block_size: u16 = 256;
            const blocks_per_layer = (self.max_seq_len + paged_block_size - 1) / paged_block_size;
            const num_blocks = nl * blocks_per_layer;
            const block_size = paged_block_size;
            self.paged_cache = try PagedKvCache.init(allocator, nl, nkv_dim, num_blocks, block_size);
            errdefer self.paged_cache.deinit();
            self.block_allocator = BlockAllocator.init(&self.paged_cache, allocator);
            self.seq_table = try self.block_allocator.allocateSeqTable(nl);
            errdefer self.block_allocator.freeSeqTable(&self.seq_table);
            try self.block_allocator.appendBlock(&self.seq_table);
        }

        self.conv_states = try allocator.alloc([]f32, nl);
        errdefer allocator.free(self.conv_states);
        self.ssm_states = try allocator.alloc([]f32, nl);
        errdefer allocator.free(self.ssm_states);

        var layer_init_count: usize = 0;
        errdefer {
            for (0..layer_init_count) |i| {
                if (self.conv_states[i].len > 0) allocator.free(self.conv_states[i]);
                if (self.ssm_states[i].len > 0) allocator.free(self.ssm_states[i]);
            }
        }
        for (0..nl) |i| {
            if (!self.isFullAttn(@intCast(i))) {
                self.conv_states[i] = try allocator.alloc(f32, (self.ssm_d_conv - 1) * conv_ch);
                @memset(self.conv_states[i], 0);
                self.ssm_states[i] = try allocator.alloc(f32, num_v_heads * head_v_dim * head_k_dim);
                @memset(self.ssm_states[i], 0);
            } else {
                self.conv_states[i] = &.{};
                self.ssm_states[i] = &.{};
            }
            layer_init_count = i + 1;
        }

        self.dn_ssm_a = try allocator.alloc([]f32, nl);
        errdefer allocator.free(self.dn_ssm_a);
        self.dn_dt_bias = try allocator.alloc([]f32, nl);
        errdefer allocator.free(self.dn_dt_bias);
        self.dn_conv_w = try allocator.alloc([]f32, nl);
        errdefer allocator.free(self.dn_conv_w);
        self.dn_ssm_norm_w = try allocator.alloc([]f32, nl);
        errdefer allocator.free(self.dn_ssm_norm_w);
        @memset(self.dn_ssm_a, &.{});
        @memset(self.dn_dt_bias, &.{});
        @memset(self.dn_conv_w, &.{});
        @memset(self.dn_ssm_norm_w, &.{});

        var dn_init_count: usize = 0;
        errdefer {
            for (0..dn_init_count) |i| {
                if (self.dn_ssm_a[i].len > 0) allocator.free(self.dn_ssm_a[i]);
                if (self.dn_dt_bias[i].len > 0) allocator.free(self.dn_dt_bias[i]);
                if (self.dn_conv_w[i].len > 0) allocator.free(self.dn_conv_w[i]);
                if (self.dn_ssm_norm_w[i].len > 0) allocator.free(self.dn_ssm_norm_w[i]);
            }
        }
        for (0..nl) |i| {
            if (self.isFullAttn(@intCast(i))) {
                dn_init_count = i + 1;
                continue;
            }
            const li: u32 = @intCast(i);
            const ssm_a_t = f.layerTensor(li, "ssm_a") orelse return error.MissingTensor;
            const dt_bias_t = f.layerTensor(li, "ssm_dt.bias") orelse return error.MissingTensor;
            const conv_w_t = f.layerTensor(li, "ssm_conv1d.weight") orelse return error.MissingTensor;
            const ssm_norm_t = f.layerTensor(li, "ssm_norm.weight") orelse return error.MissingTensor;
            dn_init_count = i + 1;
            self.dn_ssm_a[i] = try allocator.alloc(f32, num_v_heads);
            self.dn_dt_bias[i] = try allocator.alloc(f32, num_v_heads);
            self.dn_conv_w[i] = try allocator.alloc(f32, conv_ch * self.ssm_d_conv);
            self.dn_ssm_norm_w[i] = try allocator.alloc(f32, head_v_dim);
            quant.dequantToF32(self.dn_ssm_a[i], ssm_a_t.data_ptr, ssm_a_t.dtype, num_v_heads);
            if (self.is_safetensors) {
                for (self.dn_ssm_a[i]) |*v| v.* = -@exp(v.*);
            }
            quant.dequantToF32(self.dn_dt_bias[i], dt_bias_t.data_ptr, dt_bias_t.dtype, num_v_heads);
            quant.dequantToF32(self.dn_conv_w[i], conv_w_t.data_ptr, conv_w_t.dtype, conv_ch * self.ssm_d_conv);
            quant.dequantToF32(self.dn_ssm_norm_w[i], ssm_norm_t.data_ptr, ssm_norm_t.dtype, head_v_dim);
        }

        self.warmNormCache();

        return self;
    }

    fn ssmConvChannels(self: *const Qwen35Model) usize {
        return self.ssm_d_inner + 2 * @as(usize, self.ssm_n_group) * @as(usize, self.ssm_d_state);
    }

    pub fn deinit(self: *Qwen35Model) void {
        for (self.norm_cache[0..self.norm_cache_len]) |entry| self.allocator.free(entry.data);
        self.allocator.free(self.hidden);
        self.allocator.free(self.hidden2);
        self.allocator.free(self.q_buf);
        self.allocator.free(self.k_buf);
        self.allocator.free(self.v_buf);
        self.allocator.free(self.attn_out);
        self.allocator.free(self.ff_buf1);
        self.allocator.free(self.ff_buf2);
        self.allocator.free(self.logits_buf);
        self.allocator.free(self.scores_buf);
        self.allocator.free(self.ssm_qkv_buf);
        self.allocator.free(self.ssm_z_buf);
        self.allocator.free(self.ssm_conv_out);
        self.allocator.free(self.ssm_alpha_buf);
        self.allocator.free(self.ssm_beta_buf);
        self.allocator.free(self.dequant_buf);
        if (self.is_moe) {
            self.allocator.free(self.router_logits);
            self.allocator.free(self.moe_out);
        }
        for (0..self.n_layers) |i| {
            if (self.conv_states[i].len > 0) self.allocator.free(self.conv_states[i]);
            if (self.ssm_states[i].len > 0) self.allocator.free(self.ssm_states[i]);
            if (self.dn_ssm_a[i].len > 0) self.allocator.free(self.dn_ssm_a[i]);
            if (self.dn_dt_bias[i].len > 0) self.allocator.free(self.dn_dt_bias[i]);
            if (self.dn_conv_w[i].len > 0) self.allocator.free(self.dn_conv_w[i]);
            if (self.dn_ssm_norm_w[i].len > 0) self.allocator.free(self.dn_ssm_norm_w[i]);
        }
        self.allocator.free(self.conv_states);
        self.allocator.free(self.ssm_states);
        self.allocator.free(self.dn_ssm_a);
        self.allocator.free(self.dn_dt_bias);
        self.allocator.free(self.dn_conv_w);
        self.allocator.free(self.dn_ssm_norm_w);

        if (self.tiered_block_allocator) |*ta| {
            ta.freeSeqTable(&self.seq_table);
        } else {
            self.block_allocator.freeSeqTable(&self.seq_table);
            self.paged_cache.deinit();
        }
    }

    fn warmNormCache(self: *Qwen35Model) void {
        const e: usize = self.n_embd;
        const hd: usize = self.head_dim;
        if (self.fmt.getTensor("output_norm.weight")) |t| _ = self.normAsF32(t, e);
        for (0..self.n_layers) |i| {
            const li: u32 = @intCast(i);
            if (self.fmt.layerTensor(li, "attn_norm.weight")) |t| _ = self.normAsF32(t, e);
            if (self.fmt.layerTensor(li, "attn_q_norm.weight")) |t| _ = self.normAsF32(t, hd);
            if (self.fmt.layerTensor(li, "attn_k_norm.weight")) |t| _ = self.normAsF32(t, hd);
            if (self.fmt.layerTensor(li, "post_attention_norm.weight")) |t| _ = self.normAsF32(t, e);
            if (self.fmt.layerTensor(li, "ffn_norm.weight")) |t| _ = self.normAsF32(t, e);
        }
    }

    fn normAsF32(self: *Qwen35Model, t: TensorInfo, n: usize) [*]const f32 {
        if (t.dtype == .f32) return @ptrCast(@alignCast(t.data_ptr));

        const key = @intFromPtr(t.data_ptr);
        for (self.norm_cache[0..self.norm_cache_len]) |entry| {
            if (entry.key == key) return entry.data.ptr;
        }

        if (self.norm_cache_len >= max_norm_entries) {
            quant.dequantToF32(self.dequant_buf, t.data_ptr, t.dtype, n);
            return self.dequant_buf.ptr;
        }
        const buf = self.allocator.alloc(f32, n) catch {
            quant.dequantToF32(self.dequant_buf, t.data_ptr, t.dtype, n);
            return self.dequant_buf.ptr;
        };
        quant.dequantToF32(buf, t.data_ptr, t.dtype, n);
        self.norm_cache[self.norm_cache_len] = .{ .key = key, .data = buf };
        self.norm_cache_len += 1;
        return buf.ptr;
    }

    fn embLookup(self: *Qwen35Model, tok: u32) !void {
        const t = self.fmt.getTensor("token_embd.weight") orelse return error.MissingTensor;
        if (t.dtype == .mlx_q) {
            const st = self.fmt.getTensor("token_embd.scales") orelse return error.MissingTensor;
            const bt = self.fmt.getTensor("token_embd.biases") orelse return error.MissingTensor;
            const bits: u32 = if (st.dtype == .unknown) default_mlx_bits else (self.fmt.getMetaU32("bits") orelse default_mlx_bits);
            mlx_ops.mlxEmbLookup(self.hidden.ptr, @ptrCast(@alignCast(t.data_ptr)), @ptrCast(@alignCast(st.data_ptr)), @ptrCast(@alignCast(bt.data_ptr)), tok, self.n_embd, bits);
        } else {
            self.be.embLookup(.{ .data = t.data_ptr, .dtype = t.dtype }, tok, self.hidden.ptr, self.n_embd);
        }
    }
    fn isFullAttn(self: *const Qwen35Model, layer: u32) bool {
        if (self.full_attn_interval == 0) return true;
        return ((layer + 1) % self.full_attn_interval) == 0;
    }

    inline fn layerVType(self: *const Qwen35Model, li: u32) kv_quant.KvQuantType {
        if (self.kv_boundary_v == 0) return self.kv_type_v;
        const b = self.kv_boundary_v;
        if (li < b or li >= self.n_layers - b) return .f16;
        return self.kv_type_v;
    }

    fn syncProfile(self: *Qwen35Model) void {
        if (self.perf.enabled) self.be.sync();
    }

    fn getLayerKvView(self: *Qwen35Model, layer: usize) struct { keys: []u8, values: []u8 } {
        const num_blocks = self.seq_table.block_table[layer].len;
        if (num_blocks == 0) return .{ .keys = &[_]u8{}, .values = &[_]u8{} };

        const block_id = self.seq_table.block_table[layer][0];
        if (self.tiered_cache) |tc| {
            return .{
                .keys = std.mem.sliceAsBytes(tc.blocks[block_id].base.keys),
                .values = std.mem.sliceAsBytes(tc.blocks[block_id].base.values),
            };
        }
        const keys_f32 = self.paged_cache.blocks[block_id].keys;
        const values_f32 = self.paged_cache.blocks[block_id].values;
        return .{
            .keys = std.mem.sliceAsBytes(keys_f32),
            .values = std.mem.sliceAsBytes(values_f32),
        };
    }

    const PagedKvView = @import("../kvcache/manager.zig").PagedKvView;

    fn getPagedKvView(self: *Qwen35Model, layer: usize) PagedKvView {
        return .{
            .block_table = self.seq_table.block_table[layer],
            .blocks = self.paged_cache.blocks,
            .block_size = self.paged_cache.block_size,
            .kv_dim = self.paged_cache.kv_dim,
            .seq_len = self.kv_seq_len,
        };
    }

    fn isMultiBlock(self: *Qwen35Model, layer: usize) bool {
        return self.seq_table.block_table[layer].len > 1;
    }

    fn doGemv(self: *Qwen35Model, x: [*]const f32, t: TensorInfo, y: [*]f32, n: usize, k: usize) void {
        model_mod.dispatchGemv(self.be, self.fmt, x, t, y, n, k);
    }

    const gemv_kernel = @import("../backend/kernels/cpu/gemv.zig");

    fn shardColumnWeight(self: *const Qwen35Model, t: TensorInfo, n_total: usize, k: usize) TensorInfo {
        if (self.tp_degree <= 1) return t;
        const n_local = n_total / self.tp_degree;
        const row_bytes = gemv_kernel.gemvRowBytes(t.dtype, k);
        if (row_bytes == 0) return t;
        var shard = t;
        shard.data_ptr = t.data_ptr + self.tp_rank * n_local * row_bytes;
        return shard;
    }

    fn shardRowWeight(self: *Qwen35Model, t: TensorInfo, n: usize, k_total: usize, shard_buf: []u8) TensorInfo {
        if (self.tp_degree <= 1) return t;
        const local_k = k_total / self.tp_degree;
        const full_row_bytes = gemv_kernel.gemvRowBytes(t.dtype, k_total);
        const local_row_bytes = gemv_kernel.gemvRowBytes(t.dtype, local_k);
        if (full_row_bytes == 0 or local_row_bytes == 0) return t;
        const col_offset = self.tp_rank * local_row_bytes;
        for (0..n) |row| {
            const src = t.data_ptr + row * full_row_bytes + col_offset;
            const dst_off = row * local_row_bytes;
            @memcpy(shard_buf[dst_off..][0..local_row_bytes], src[0..local_row_bytes]);
        }
        self.be.invalidateWeight(shard_buf.ptr);
        var shard = t;
        shard.data_ptr = shard_buf.ptr;
        return shard;
    }

    fn makeOp(self: *Qwen35Model, t: TensorInfo, y: [*]f32, n: usize, k: usize) backend_mod.GemvOp {
        var op = backend_mod.GemvOp{ .w = .{ .data = t.data_ptr, .dtype = t.dtype }, .y = y, .n = n };
        if (t.dtype == .mlx_q) {
            const comp = model_mod.findMlxCompanion(self.fmt, t, k);
            if (comp) |c| {
                op.mlx_scales = c.scales;
                op.mlx_biases = c.biases;
                op.mlx_bits = c.bits;
            }
        }
        return op;
    }

    fn doGemvBatch2(self: *Qwen35Model, x: [*]const f32, t0: TensorInfo, y0: [*]f32, n0: usize, t1: TensorInfo, y1: [*]f32, n1: usize, k: usize) void {
        if (t0.dtype == .nvfp4 or t1.dtype == .nvfp4) {
            self.doGemv(x, t0, y0, n0, k);
            self.doGemv(x, t1, y1, n1, k);
            return;
        }
        const ops = [_]backend_mod.GemvOp{
            self.makeOp(t0, y0, n0, k),
            self.makeOp(t1, y1, n1, k),
        };
        self.be.gemvMulti(x, &ops, k);
    }

    fn doGemvBatch3(self: *Qwen35Model, x: [*]const f32, t0: TensorInfo, y0: [*]f32, n0: usize, t1: TensorInfo, y1: [*]f32, n1: usize, t2: TensorInfo, y2: [*]f32, n2: usize, k: usize) void {
        if (t0.dtype == .nvfp4 or t1.dtype == .nvfp4 or t2.dtype == .nvfp4) {
            self.doGemv(x, t0, y0, n0, k);
            self.doGemv(x, t1, y1, n1, k);
            self.doGemv(x, t2, y2, n2, k);
            return;
        }
        const ops = [_]backend_mod.GemvOp{
            self.makeOp(t0, y0, n0, k),
            self.makeOp(t1, y1, n1, k),
            self.makeOp(t2, y2, n2, k),
        };
        self.be.gemvMulti(x, &ops, k);
    }

    fn doGemvExpert(self: *Qwen35Model, x: [*]const f32, exp_t: TensorInfo, ei: usize, stride: usize, y: [*]f32, n: usize, k: usize) void {
        const data = exp_t.data_ptr + ei * stride;
        if (exp_t.dtype != .mlx_q) {
            self.be.gemv(x, .{ .data = data, .dtype = exp_t.dtype }, y, n, k);
            return;
        }
        const wi = std.mem.lastIndexOf(u8, exp_t.name, ".weight") orelse return;
        var sbuf: [model_mod.tensor_name_buf_size]u8 = undefined;
        const prefix = exp_t.name[0..wi];
        const s_name = std.fmt.bufPrint(&sbuf, "{s}.scales", .{prefix}) catch return;
        const st = self.fmt.getTensor(s_name) orelse return;
        if (st.dtype == .unknown) {
            const s_stride = if (st.n_dims >= 3) @as(usize, @intCast(st.dims[1])) * @as(usize, @intCast(st.dims[2])) else st.numElements();
            self.be.gemvMxfp4St(x, data, st.data_ptr + ei * s_stride, y, n, k);
        } else {
            var bbuf: [model_mod.tensor_name_buf_size]u8 = undefined;
            const b_name = std.fmt.bufPrint(&bbuf, "{s}.biases", .{prefix}) catch return;
            const bt = self.fmt.getTensor(b_name) orelse return;
            const s_stride = if (st.n_dims >= 3) @as(usize, @intCast(st.dims[1])) * @as(usize, @intCast(st.dims[2])) * 2 else st.numElements() * 2;
            self.be.gemvMlxQ(x, data, st.data_ptr + ei * s_stride, bt.data_ptr + ei * s_stride, y, n, k, 8);
        }
    }

    fn fullAttnLayer(self: *Qwen35Model, li: u32, fuse_ffn_residual: bool) !void {
        const e: usize = self.n_embd;
        const nh: usize = if (self.tp_degree > 1) self.n_head / self.tp_degree else self.n_head;
        const nkv: usize = if (self.tp_degree > 1) self.n_head_kv / self.tp_degree else self.n_head_kv;
        const hd: usize = self.head_dim;
        const qd: usize = nh * hd;

        var t = self.perf.start();
        const nw = self.fmt.layerTensor(li, "attn_norm.weight") orelse return;
        if (fuse_ffn_residual) {
            self.be.addRmsNorm(self.hidden.ptr, self.hidden2.ptr, self.normAsF32(nw, e), self.hidden2.ptr, e, self.rms_eps);
        } else {
            self.be.rmsNorm(self.hidden.ptr, self.normAsF32(nw, e), self.hidden2.ptr, e, self.rms_eps);
        }
        self.syncProfile();
        self.perf.end(.rms_norm, t);

        t = self.perf.start();
        const qw = self.fmt.layerTensor(li, "attn_q.weight") orelse return;
        const kw = self.fmt.layerTensor(li, "attn_k.weight") orelse return;
        const vw = self.fmt.layerTensor(li, "attn_v.weight") orelse return;

        const q_out: usize = if (self.has_gate) qd * 2 else qd;
        const qw_s = self.shardColumnWeight(qw, if (self.has_gate) self.n_head * hd * 2 else self.n_head * hd, e);
        const kw_s = self.shardColumnWeight(kw, self.n_head_kv * hd, e);
        const vw_s = self.shardColumnWeight(vw, self.n_head_kv * hd, e);
        self.doGemvBatch3(self.hidden2.ptr, qw_s, self.q_buf.ptr, q_out, kw_s, self.k_buf.ptr, nkv * hd, vw_s, self.v_buf.ptr, nkv * hd, e);
        self.syncProfile();
        self.perf.end(.gemv_qkv, t);

        if (self.has_attn_bias) {
            const kvd = nkv * hd;
            if (self.fmt.layerTensor(li, "attn_q.bias")) |qb|
                self.be.addScaled(self.normAsF32(qb, q_out), self.q_buf.ptr, 1.0, q_out);
            if (self.fmt.layerTensor(li, "attn_k.bias")) |kb|
                self.be.addScaled(self.normAsF32(kb, kvd), self.k_buf.ptr, 1.0, kvd);
            if (self.fmt.layerTensor(li, "attn_v.bias")) |vb|
                self.be.addScaled(self.normAsF32(vb, kvd), self.v_buf.ptr, 1.0, kvd);
        }

        const q_ptr: [*]f32 = if (self.has_gate) blk: {
            t = self.perf.start();
            const gate_buf = self.ff_buf1.ptr;
            const q_deint = self.ff_buf2.ptr;
            if (self.is_safetensors) {
                self.be.splitQGate(self.q_buf.ptr, q_deint, gate_buf, hd, nh);
            } else {
                self.be.deinterleave(self.q_buf.ptr, q_deint, gate_buf, hd, nh);
            }
            self.syncProfile();
            self.perf.end(.deinterleave, t);
            break :blk q_deint;
        } else self.q_buf.ptr;

        if (self.has_qk_norm) {
            t = self.perf.start();
            const qnw = self.fmt.layerTensor(li, "attn_q_norm.weight") orelse return;
            const qnd = self.normAsF32(qnw, hd);
            const knw = self.fmt.layerTensor(li, "attn_k_norm.weight") orelse return;
            const knd = self.normAsF32(knw, hd);
            self.be.beginBatch();
            self.be.rmsNormMulti(q_ptr, qnd, nh, hd, self.rms_eps);
            self.be.rmsNormMulti(self.k_buf.ptr, knd, nkv, hd, self.rms_eps);
            self.be.endBatch();
            self.syncProfile();
            self.perf.end(.rms_norm, t);
        }

        t = self.perf.start();
        self.be.beginBatch();
        self.be.rope(q_ptr, self.kv_seq_len, nh, hd, self.rope_dim, self.rope_theta);
        self.be.rope(self.k_buf.ptr, self.kv_seq_len, nkv, hd, self.rope_dim, self.rope_theta);
        self.be.endBatch();
        self.syncProfile();
        self.perf.end(.rope, t);

        t = self.perf.start();
        const kv_view = self.getLayerKvView(li);
        if (self.isMultiBlock(li)) {
            self.be.sdpaPaged(
                q_ptr,
                self.getPagedKvView(li),
                self.k_buf.ptr,
                self.v_buf.ptr,
                self.attn_out.ptr,
                nh,
                nkv,
                hd,
                1.0 / @sqrt(@as(f32, @floatFromInt(hd))),
                .f32,
                .f32,
            );
        } else {
            attn_ops.scaledDotProductAttention(
                q_ptr,
                kv_view.keys,
                kv_view.values,
                self.k_buf,
                self.v_buf,
                self.attn_out.ptr,
                self.scores_buf.ptr,
                nh,
                nkv,
                hd,
                self.kv_seq_len,
                1.0 / @sqrt(@as(f32, @floatFromInt(hd))),
                self.be,
                null,
                0,
                .f32,
                .f32,
            );
        }
        self.syncProfile();
        self.perf.end(.sdpa, t);

        if (self.has_gate) {
            t = self.perf.start();
            self.be.sigmoidMul(self.attn_out.ptr, self.ff_buf1.ptr, qd);
            self.syncProfile();
            self.perf.end(.sigmoid_mul, t);
        }

        t = self.perf.start();
        const ow_raw = self.fmt.layerTensor(li, "attn_output.weight") orelse return;
        if (self.tp_degree > 1 and self.tp_row_shard_buf.len > 0) {
            const ow_s = self.shardRowWeight(ow_raw, e, self.n_head * hd, self.tp_row_shard_buf);
            self.doGemv(self.attn_out.ptr, ow_s, self.hidden2.ptr, e, qd);
        } else {
            self.doGemv(self.attn_out.ptr, ow_raw, self.hidden2.ptr, e, qd);
        }
        self.syncProfile();
        self.perf.end(.gemv_out, t);

        if (!self.has_post_attn_norm) {
            t = self.perf.start();
            self.be.add(self.hidden.ptr, self.hidden2.ptr, self.hidden.ptr, e);
            self.syncProfile();
            self.perf.end(.add, t);
        }
    }

    fn deltaNetLayer(self: *Qwen35Model, li: u32, fuse_ffn_residual: bool) !void {
        const e: usize = self.n_embd;
        const d_inner: usize = self.ssm_d_inner;
        const num_k_heads: usize = self.ssm_n_group;
        const head_k_dim: usize = self.ssm_d_state;
        const num_v_heads: usize = self.ssm_dt_rank;
        const head_v_dim: usize = d_inner / num_v_heads;
        const conv_ch: usize = self.ssmConvChannels();
        const d_conv: usize = self.ssm_d_conv;

        std.debug.assert(num_v_heads <= max_ssm_v_heads);

        var t = self.perf.start();
        const nw = self.fmt.layerTensor(li, "attn_norm.weight") orelse return error.MissingTensor;
        if (fuse_ffn_residual) {
            self.be.addRmsNorm(self.hidden.ptr, self.hidden2.ptr, self.normAsF32(nw, e), self.hidden2.ptr, e, self.rms_eps);
        } else {
            self.be.rmsNorm(self.hidden.ptr, self.normAsF32(nw, e), self.hidden2.ptr, e, self.rms_eps);
        }
        self.syncProfile();
        self.perf.end(.rms_norm, t);

        t = self.perf.start();
        const qkv_w = self.fmt.layerTensor(li, "attn_qkv.weight") orelse return error.MissingTensor;
        const gate_w = self.fmt.layerTensor(li, "attn_gate.weight") orelse return error.MissingTensor;
        const alpha_w = self.fmt.layerTensor(li, "ssm_alpha.weight") orelse return error.MissingTensor;
        const beta_w = self.fmt.layerTensor(li, "ssm_beta.weight") orelse return error.MissingTensor;
        {
            const delta_ops = [_]backend_mod.GemvOp{
                self.makeOp(qkv_w, self.ssm_qkv_buf.ptr, conv_ch, e),
                self.makeOp(gate_w, self.ssm_z_buf.ptr, d_inner, e),
                self.makeOp(alpha_w, self.ssm_alpha_buf.ptr, num_v_heads, e),
                self.makeOp(beta_w, self.ssm_beta_buf.ptr, num_v_heads, e),
            };
            self.be.gemvMulti(self.hidden2.ptr, &delta_ops, e);
        }
        self.syncProfile();
        self.perf.end(.gemv_qkv, t);

        t = self.perf.start();
        const q_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_k_dim)));
        self.be.deltaNet(
            self.ssm_qkv_buf.ptr,
            self.ssm_conv_out.ptr,
            self.ssm_z_buf.ptr,
            self.ssm_alpha_buf.ptr,
            self.ssm_beta_buf.ptr,
            self.attn_out.ptr,
            self.conv_states[li].ptr,
            self.ssm_states[li],
            self.dn_ssm_a[li].ptr,
            self.dn_dt_bias[li].ptr,
            self.dn_conv_w[li].ptr,
            self.dn_ssm_norm_w[li].ptr,
            .{
                .conv_ch = @intCast(conv_ch),
                .d_conv = @intCast(d_conv),
                .d_inner = @intCast(d_inner),
                .num_k_heads = @intCast(num_k_heads),
                .head_k_dim = @intCast(head_k_dim),
                .num_v_heads = @intCast(num_v_heads),
                .head_v_dim = @intCast(head_v_dim),
                .q_scale = q_scale,
                .rms_eps = self.rms_eps,
                .kqv_order = false,
            },
        );
        self.syncProfile();
        self.perf.end(.deltanet, t);

        t = self.perf.start();
        const out_w = self.fmt.layerTensor(li, "ssm_out.weight") orelse return error.MissingTensor;
        self.doGemv(self.attn_out.ptr, out_w, self.hidden2.ptr, e, d_inner);
        self.syncProfile();
        self.perf.end(.gemv_out, t);
    }

    fn ffnCompute(self: *Qwen35Model, li: u32) !void {
        const e: usize = self.n_embd;
        const ff: usize = if (self.tp_degree > 1) self.n_ff / self.tp_degree else self.n_ff;

        const gw_raw = self.fmt.layerTensor(li, "ffn_gate.weight") orelse return error.MissingTensor;
        const uw_raw = self.fmt.layerTensor(li, "ffn_up.weight") orelse return error.MissingTensor;
        const gw = self.shardColumnWeight(gw_raw, self.n_ff, e);
        const uw = self.shardColumnWeight(uw_raw, self.n_ff, e);

        self.doGemvBatch2(self.hidden2.ptr, gw, self.ff_buf1.ptr, ff, uw, self.ff_buf2.ptr, ff, e);
        self.be.siluMul(self.ff_buf1.ptr, self.ff_buf2.ptr, self.ff_buf1.ptr, ff);

        const dw_raw = self.fmt.layerTensor(li, "ffn_down.weight") orelse return error.MissingTensor;
        if (self.tp_degree > 1 and self.tp_row_shard_buf.len > 0) {
            const dw = self.shardRowWeight(dw_raw, e, self.n_ff, self.tp_row_shard_buf);
            self.doGemv(self.ff_buf1.ptr, dw, self.hidden2.ptr, e, ff);
        } else {
            self.doGemv(self.ff_buf1.ptr, dw_raw, self.hidden2.ptr, e, ff);
        }
    }

    fn mlpLayer(self: *Qwen35Model, li: u32, defer_residual: bool) !void {
        const e: usize = self.n_embd;
        const ff: usize = if (self.tp_degree > 1) self.n_ff / self.tp_degree else self.n_ff;

        var t = self.perf.start();
        if (self.has_post_attn_norm) {
            const nw = self.fmt.layerTensor(li, "post_attention_norm.weight") orelse return error.MissingTensor;
            self.be.addRmsNorm(self.hidden.ptr, self.hidden2.ptr, self.normAsF32(nw, e), self.hidden2.ptr, e, self.rms_eps);
        } else {
            const nw = self.fmt.layerTensor(li, "ffn_norm.weight") orelse return error.MissingTensor;
            self.be.rmsNorm(self.hidden.ptr, self.normAsF32(nw, e), self.hidden2.ptr, e, self.rms_eps);
        }
        self.syncProfile();
        self.perf.end(.rms_norm, t);

        t = self.perf.start();
        const gw_raw = self.fmt.layerTensor(li, "ffn_gate.weight") orelse return error.MissingTensor;
        const uw_raw = self.fmt.layerTensor(li, "ffn_up.weight") orelse return error.MissingTensor;
        const gw = self.shardColumnWeight(gw_raw, self.n_ff, e);
        const uw = self.shardColumnWeight(uw_raw, self.n_ff, e);
        if (self.megakernel_enabled and self.tp_degree <= 1 and (gw.dtype == .q8_0 or gw.dtype == .q4_k or gw.dtype == .q4_0 or gw.dtype == .q5_k or gw.dtype == .q6_k)) {
            switch (self.be) {
                inline else => |be| {
                    if (comptime @hasDecl(@TypeOf(be.*), "fusedFfnGateUpSiluQ8")) {
                        switch (gw.dtype) {
                            .q8_0 => be.fusedFfnGateUpSiluQ8(self.hidden2.ptr, gw.data_ptr, uw.data_ptr, self.ff_buf1.ptr, ff, e),
                            .q4_k => if (comptime @hasDecl(@TypeOf(be.*), "fusedFfnGateUpSiluQ4K"))
                                be.fusedFfnGateUpSiluQ4K(self.hidden2.ptr, gw.data_ptr, uw.data_ptr, self.ff_buf1.ptr, ff, e),
                            .q5_k => if (comptime @hasDecl(@TypeOf(be.*), "fusedFfnGateUpSiluQ5K"))
                                be.fusedFfnGateUpSiluQ5K(self.hidden2.ptr, gw.data_ptr, uw.data_ptr, self.ff_buf1.ptr, ff, e),
                            .q6_k => if (comptime @hasDecl(@TypeOf(be.*), "fusedFfnGateUpSiluQ6K"))
                                be.fusedFfnGateUpSiluQ6K(self.hidden2.ptr, gw.data_ptr, uw.data_ptr, self.ff_buf1.ptr, ff, e),
                            .q4_0 => if (comptime @hasDecl(@TypeOf(be.*), "fusedFfnGateUpSiluQ40"))
                                be.fusedFfnGateUpSiluQ40(self.hidden2.ptr, gw.data_ptr, uw.data_ptr, self.ff_buf1.ptr, ff, e),
                            else => {},
                        }
                    }
                },
            }
        } else {
            self.doGemvBatch2(self.hidden2.ptr, gw, self.ff_buf1.ptr, ff, uw, self.ff_buf2.ptr, ff, e);
            self.syncProfile();
            self.perf.end(.gemv_ffn, t);
            t = self.perf.start();
            self.be.siluMul(self.ff_buf1.ptr, self.ff_buf2.ptr, self.ff_buf1.ptr, ff);
        }
        self.syncProfile();
        self.perf.end(.gemv_ffn, t);

        t = self.perf.start();
        const dw_raw = self.fmt.layerTensor(li, "ffn_down.weight") orelse return error.MissingTensor;
        if (self.tp_degree > 1 and self.tp_row_shard_buf.len > 0) {
            const dw = self.shardRowWeight(dw_raw, e, self.n_ff, self.tp_row_shard_buf);
            self.doGemv(self.ff_buf1.ptr, dw, self.hidden2.ptr, e, ff);
        } else {
            self.doGemv(self.ff_buf1.ptr, dw_raw, self.hidden2.ptr, e, ff);
        }
        self.syncProfile();
        self.perf.end(.gemv_ffn, t);

        if (defer_residual) return;

        t = self.perf.start();
        self.be.add(self.hidden.ptr, self.hidden2.ptr, self.hidden.ptr, e);
        self.syncProfile();
        self.perf.end(.add, t);
    }

    fn moeLayer(self: *Qwen35Model, li: u32) !void {
        const e: usize = self.n_embd;
        const ff: usize = self.expert_ff_dim;
        const n_exp: usize = self.n_experts;
        const n_active: usize = self.n_experts_active;

        var t = self.perf.start();
        if (self.has_post_attn_norm) {
            const nw = self.fmt.layerTensor(li, "post_attention_norm.weight") orelse return error.MissingTensor;
            self.be.addRmsNorm(self.hidden.ptr, self.hidden2.ptr, self.normAsF32(nw, e), self.hidden2.ptr, e, self.rms_eps);
        } else {
            const nw = self.fmt.layerTensor(li, "ffn_norm.weight") orelse return error.MissingTensor;
            self.be.rmsNorm(self.hidden.ptr, self.normAsF32(nw, e), self.hidden2.ptr, e, self.rms_eps);
        }
        self.syncProfile();
        self.perf.end(.rms_norm, t);

        t = self.perf.start();
        const rw = self.fmt.layerTensor(li, "ffn_gate_inp.weight") orelse return error.MissingTensor;
        self.doGemv(self.hidden2.ptr, rw, self.router_logits.ptr, n_exp, e);
        self.be.sync();
        self.perf.end(.gemv_ffn, t);

        {
            var max_logit: f32 = self.router_logits[0];
            for (1..n_exp) |i| if (self.router_logits[i] > max_logit) {
                max_logit = self.router_logits[i];
            };
            var sum_e: f32 = 0.0;
            for (0..n_exp) |i| {
                self.router_logits[i] = @exp(self.router_logits[i] - max_logit);
                sum_e += self.router_logits[i];
            }
            const inv = if (sum_e > 0.0) 1.0 / sum_e else 0.0;
            for (0..n_exp) |i| self.router_logits[i] *= inv;
        }

        var top_experts: [max_active_experts]usize = undefined;
        var top_scores: [max_active_experts]f32 = undefined;
        math_ops.topKExperts(self.router_logits[0..n_exp], n_active, top_experts[0..n_active], top_scores[0..n_active]);

        {
            var sel_sum: f32 = 0.0;
            for (0..n_active) |i| sel_sum += top_scores[i];
            const inv = if (sel_sum > 0.0) 1.0 / sel_sum else 0.0;
            for (0..n_active) |i| top_scores[i] *= inv;
        }

        const gate_exps = self.fmt.layerTensor(li, "ffn_gate_exps.weight") orelse return error.MissingTensor;
        const up_exps = self.fmt.layerTensor(li, "ffn_up_exps.weight") orelse return error.MissingTensor;
        const down_exps = self.fmt.layerTensor(li, "ffn_down_exps.weight") orelse return error.MissingTensor;
        const gate_stride = expertWeightStride(gate_exps);
        const up_stride = expertWeightStride(up_exps);
        const down_stride = expertWeightStride(down_exps);

        @memset(self.moe_out[0..e], 0);

        for (0..n_active) |ti| {
            const ei = top_experts[ti];
            const mix_weight = top_scores[ti];

            t = self.perf.start();
            const gate_data = gate_exps.data_ptr + ei * gate_stride;
            if (self.is_mlx and gate_exps.dtype == .mlx_q) {
                self.doGemvExpert(self.hidden2.ptr, gate_exps, ei, gate_stride, self.ff_buf1.ptr, ff, e);
                self.doGemvExpert(self.hidden2.ptr, up_exps, ei, up_stride, self.ff_buf2.ptr, ff, e);
            } else if (gate_exps.dtype == .nvfp4) {
                const gate_scales = self.fmt.layerTensor(li, "ffn_gate_exps.scales") orelse return error.MissingTensor;
                const up_scales = self.fmt.layerTensor(li, "ffn_up_exps.scales") orelse return error.MissingTensor;
                const gate_s_stride = model_mod.expertStride(.{ .dtype = .fp8_e4m3, .n_dims = gate_scales.n_dims, .dims = gate_scales.dims, .name = "", .data_ptr = undefined });
                const up_s_stride = model_mod.expertStride(.{ .dtype = .fp8_e4m3, .n_dims = up_scales.n_dims, .dims = up_scales.dims, .name = "", .data_ptr = undefined });
                self.be.gemvNvfp4St(self.hidden2.ptr, gate_data, gate_scales.data_ptr + ei * gate_s_stride, self.ff_buf1.ptr, ff, e);
                const up_data = up_exps.data_ptr + ei * up_stride;
                self.be.gemvNvfp4St(self.hidden2.ptr, up_data, up_scales.data_ptr + ei * up_s_stride, self.ff_buf2.ptr, ff, e);
                self.be.sync();
                applyNvfp4Scale(self.fmt, self.ff_buf1[0..ff], li, ei, "gate_proj");
                applyNvfp4Scale(self.fmt, self.ff_buf2[0..ff], li, ei, "up_proj");
            } else {
                const up_data = up_exps.data_ptr + ei * up_stride;
                const GemvOp = backend_mod.GemvOp;
                const exp_ops = [_]GemvOp{
                    .{ .w = .{ .data = gate_data, .dtype = gate_exps.dtype }, .y = self.ff_buf1.ptr, .n = ff },
                    .{ .w = .{ .data = up_data, .dtype = up_exps.dtype }, .y = self.ff_buf2.ptr, .n = ff },
                };
                self.be.gemvMulti(self.hidden2.ptr, &exp_ops, e);
            }
            self.perf.end(.gemv_ffn, t);

            t = self.perf.start();
            self.be.siluMul(self.ff_buf1.ptr, self.ff_buf2.ptr, self.ff_buf1.ptr, ff);

            const down_data = down_exps.data_ptr + ei * down_stride;
            if (self.is_mlx and down_exps.dtype == .mlx_q) {
                self.doGemvExpert(self.ff_buf1.ptr, down_exps, ei, down_stride, self.attn_out.ptr, e, ff);
            } else if (down_exps.dtype == .nvfp4) {
                const down_scales = self.fmt.layerTensor(li, "ffn_down_exps.scales") orelse return error.MissingTensor;
                const down_s_stride = model_mod.expertStride(.{ .dtype = .fp8_e4m3, .n_dims = down_scales.n_dims, .dims = down_scales.dims, .name = "", .data_ptr = undefined });
                self.be.gemvNvfp4St(self.ff_buf1.ptr, down_data, down_scales.data_ptr + ei * down_s_stride, self.attn_out.ptr, e, ff);
                self.be.sync();
                applyNvfp4Scale(self.fmt, self.attn_out[0..e], li, ei, "down_proj");
            } else {
                self.be.gemv(self.ff_buf1.ptr, .{ .data = down_data, .dtype = down_exps.dtype }, self.attn_out.ptr, e, ff);
            }
            self.be.sync();
            self.perf.end(.gemv_ffn, t);

            self.be.addScaled(self.attn_out.ptr, self.moe_out.ptr, mix_weight, e);
        }

        t = self.perf.start();
        const sg = self.fmt.layerTensor(li, "ffn_gate_shexp.weight") orelse return error.MissingTensor;
        const su = self.fmt.layerTensor(li, "ffn_up_shexp.weight") orelse return error.MissingTensor;
        const shared_ff: usize = self.shared_expert_ff_dim;
        self.doGemvBatch2(self.hidden2.ptr, sg, self.ff_buf1.ptr, shared_ff, su, self.ff_buf2.ptr, shared_ff, e);
        self.perf.end(.gemv_ffn, t);

        t = self.perf.start();
        self.be.siluMul(self.ff_buf1.ptr, self.ff_buf2.ptr, self.ff_buf1.ptr, shared_ff);

        const sd = self.fmt.layerTensor(li, "ffn_down_shexp.weight") orelse return error.MissingTensor;
        self.doGemv(self.ff_buf1.ptr, sd, self.attn_out.ptr, e, shared_ff);
        self.be.sync();
        self.perf.end(.gemv_ffn, t);

        if (self.fmt.layerTensor(li, "ffn_gate_inp_shexp.weight")) |gw| {
            const gate_ptr: [*]const f32 = @ptrCast(@alignCast(gw.data_ptr));
            var dot: f32 = 0.0;
            for (0..e) |i| dot += gate_ptr[i] * self.hidden2[i];
            const gate_val = math_ops.sigmoid(dot);
            self.be.addScaled(self.attn_out.ptr, self.moe_out.ptr, gate_val, e);
        } else {
            self.be.addScaled(self.attn_out.ptr, self.moe_out.ptr, 1.0, e);
        }

        t = self.perf.start();
        self.be.add(self.hidden.ptr, self.moe_out.ptr, self.hidden.ptr, e);
        self.syncProfile();
        self.perf.end(.add, t);
    }

    pub fn cancel(self: *Qwen35Model) void {
        model_mod.signalCancel(&self.cancelled);
    }

    pub fn getBlockTable(self: *Qwen35Model) []const u32 {
        return self.seq_table.block_table[0];
    }

    pub fn forward(self: *Qwen35Model, token_id: u32) !u32 {
        if (self.kv_seq_len >= self.max_seq_len) return error.KVCacheFull;

        try model_mod.ensureKvBlock(self);

        if (self.perf.enabled) {
            if (comptime builtin.os.tag == .macos) switch (self.be) {
                .metal => |be| be.resetCounters(),
                else => {},
            };
        }

        const t = self.perf.start();
        var is_image_token = false;
        if (self.image_embeddings) |vis_embd| {
            if (self.image_pad_token_id != 0 and token_id == self.image_pad_token_id) {
                const idx = self.visual_token_idx;
                if (idx < self.n_visual_tokens) {
                    const offset = @as(usize, idx) * self.n_embd;
                    const end = offset + self.n_embd;
                    if (end <= vis_embd.len) {
                        @memcpy(self.hidden, vis_embd[offset..end]);
                        is_image_token = true;
                    }
                    self.visual_token_idx = idx + 1;
                }
            }
        }
        if (!is_image_token) {
            try self.embLookup(token_id);
        }
        self.syncProfile();
        self.perf.end(.emb_lookup, t);

        const pp_layers_per_rank = if (self.pp_degree > 1) self.n_layers / self.pp_degree else self.n_layers;
        const pp_layer_start = self.pp_rank * pp_layers_per_rank;
        const pp_layer_end = if (self.pp_rank == self.pp_degree - 1) self.n_layers else pp_layer_start + pp_layers_per_rank;

        if (self.pp_degree > 1 and self.pp_rank > 0) {
            if (self.pp_transport) |transport| {
                const e = self.n_embd;
                const recv_bufs = [_][*]f32{ self.hidden.ptr, self.hidden2.ptr };
                const recv_lens = [_]usize{ e, e };
                transport.recvBufs(&recv_bufs, &recv_lens);
            }
        }

        for (0..self.n_layers) |li| {
            if (self.cancelled.load(.monotonic)) return error.Cancelled;
            const l: u32 = @intCast(li);
            if (l >= self.layer_skip_start and l < self.layer_skip_end) continue;
            if (self.pp_degree > 1 and (li < pp_layer_start or li >= pp_layer_end)) continue;
            self.fmt.prefetchLayer(@intCast(li + 1));
            const fuse = li > 0 and !self.is_moe;

            if (self.tp_degree > 1 and self.tp_row_shard_buf.len > 0 and !self.is_moe) {
                const e = self.n_embd;

                const saved_tp = self.tp_degree;
                self.tp_degree = 1;
                if (self.isFullAttn(l)) try self.fullAttnLayer(l, fuse) else try self.deltaNetLayer(l, fuse);
                self.tp_degree = saved_tp;

                if (self.tp_transport) |transport| {
                    if (self.has_post_attn_norm) {
                        const nw = self.fmt.layerTensor(l, "post_attention_norm.weight") orelse return error.MissingTensor;
                        self.be.addRmsNorm(self.hidden.ptr, self.hidden2.ptr, self.normAsF32(nw, e), self.hidden2.ptr, e, self.rms_eps);
                    } else {
                        const nw = self.fmt.layerTensor(l, "ffn_norm.weight") orelse return error.MissingTensor;
                        self.be.rmsNorm(self.hidden.ptr, self.normAsF32(nw, e), self.hidden2.ptr, e, self.rms_eps);
                    }
                    self.be.sync();
                    try self.ffnCompute(l);
                    transport.allReduceAdd(self.hidden2.ptr, e) catch |err| {
                        std.log.err("allReduceAdd failed: {}", .{err});
                        return error.MissingTensor;
                    };
                    continue;
                }

                {
                    const nt = self.perf.start();
                    if (self.has_post_attn_norm) {
                        const nw = self.fmt.layerTensor(l, "post_attention_norm.weight") orelse return error.MissingTensor;
                        self.be.addRmsNorm(self.hidden.ptr, self.hidden2.ptr, self.normAsF32(nw, e), self.hidden2.ptr, e, self.rms_eps);
                    } else {
                        const nw = self.fmt.layerTensor(l, "ffn_norm.weight") orelse return error.MissingTensor;
                        self.be.rmsNorm(self.hidden.ptr, self.normAsF32(nw, e), self.hidden2.ptr, e, self.rms_eps);
                    }
                    self.syncProfile();
                    self.perf.end(.rms_norm, nt);
                }
                self.be.sync();

                @memcpy(self.scores_buf[0..e], self.hidden2[0..e]);

                self.tp_rank = 0;
                try self.ffnCompute(l);
                self.be.sync();
                @memcpy(self.attn_out[0..e], self.hidden2[0..e]);

                @memcpy(self.hidden2[0..e], self.scores_buf[0..e]);
                self.be.invalidateActivation(self.hidden2.ptr);

                self.tp_rank = 1;
                try self.ffnCompute(l);
                self.be.sync();

                for (0..e) |i| self.hidden2[i] += self.attn_out[i];
                self.be.invalidateActivation(self.hidden2.ptr);
                self.tp_rank = 0;
            } else {
                if (self.isFullAttn(l)) try self.fullAttnLayer(l, fuse) else try self.deltaNetLayer(l, fuse);
                if (self.is_moe) {
                    try self.moeLayer(l);
                } else {
                    try self.mlpLayer(l, true);
                }
            }
        }

        if (self.pp_degree > 1 and self.pp_transport != null) {
            const transport = self.pp_transport.?;
            const e = self.n_embd;
            self.be.sync();
            if (self.pp_rank < self.pp_degree - 1) {
                const send_bufs = [_][*]const f32{ self.hidden.ptr, self.hidden2.ptr };
                const send_lens = [_]usize{ e, e };
                transport.sendBufs(&send_bufs, &send_lens);
                var result_token: [1]f32 = undefined;
                transport.recvBuf(&result_token, 1);
                self.kv_seq_len += 1;
                return @intFromFloat(result_token[0]);
            }
        }

        const nw = self.fmt.getTensor("output_norm.weight") orelse return error.MissingTensor;
        const ow = self.fmt.getTensor("output.weight") orelse self.fmt.getTensor("token_embd.weight") orelse return error.MissingTensor;
        self.kv_seq_len += 1;
        self.perf.addToken();
        const e = self.n_embd;
        const norm_w = self.normAsF32(nw, e);
        if (self.is_moe) {
            self.be.rmsNorm(self.hidden.ptr, norm_w, self.hidden.ptr, e, self.rms_eps);
        } else {
            self.be.addRmsNorm(self.hidden.ptr, self.hidden2.ptr, norm_w, self.hidden.ptr, e, self.rms_eps);
        }
        self.be.sync();
        if (ow.dtype == .mlx_q) {
            self.doGemv(self.hidden.ptr, ow, self.logits_buf.ptr, self.vocab_size, e);
        } else {
            self.be.gemv(self.hidden.ptr, .{ .data = ow.data_ptr, .dtype = ow.dtype }, self.logits_buf.ptr, self.vocab_size, e);
        }
        self.be.sync();
        if (self.perf.enabled and self.kv_seq_len == 1) {
            if (comptime builtin.os.tag == .macos) switch (self.be) {
                .metal => |be| std.log.warn("Metal stats: {d} dispatches, {d} barriers, {d} syncs", .{
                    be.dispatch_count, be.barrier_count, be.sync_count,
                }),
                else => {},
            };
        }
        const result = math_ops.argmax(self.logits_buf);
        if (self.pp_degree > 1 and self.pp_rank == self.pp_degree - 1) {
            if (self.pp_transport) |transport| {
                var tok_f32 = [1]f32{@floatFromInt(result)};
                transport.sendBuf(&tok_f32, 1);
            }
        }
        return result;
    }

    pub fn prefill(self: *Qwen35Model, token_ids: []const u32) !u32 {
        var last: u32 = 0;
        for (token_ids) |tid| last = try self.forward(tid);
        return last;
    }

    pub fn sendKvCache(self: *Qwen35Model, transport: *@import("../parallel/transport.zig").Transport) void {
        const kvd = self.paged_cache.kv_dim;
        const bs = self.paged_cache.block_size;
        const elems_per_block = @as(usize, bs) * kvd;
        var meta = [3]f32{ @floatFromInt(self.kv_seq_len), @floatFromInt(self.n_layers), 0 };
        transport.sendBuf(&meta, 3);
        for (0..self.n_layers) |li| {
            const bt = self.seq_table.block_table[li];
            const n_blocks = (self.kv_seq_len + bs - 1) / bs;
            for (0..n_blocks) |bi| {
                const block_id = bt[bi];
                const blk = self.paged_cache.blocks[block_id];
                transport.sendBuf(blk.keys.ptr, elems_per_block);
                transport.sendBuf(blk.values.ptr, elems_per_block);
            }
        }
    }

    pub fn recvKvCache(self: *Qwen35Model, transport: *@import("../parallel/transport.zig").Transport) void {
        const kvd = self.paged_cache.kv_dim;
        const bs = self.paged_cache.block_size;
        const elems_per_block = @as(usize, bs) * kvd;
        var meta: [3]f32 = undefined;
        transport.recvBuf(&meta, 3);
        const seq_len: usize = @intFromFloat(meta[0]);
        const n_blocks = (seq_len + bs - 1) / bs;
        while (self.kv_seq_len < seq_len) {
            if (self.kv_seq_len > 0 and self.kv_seq_len % bs == 0) {
                self.block_allocator.appendBlock(&self.seq_table) catch break;
            }
            self.kv_seq_len += 1;
        }
        self.kv_seq_len = seq_len;
        for (0..self.n_layers) |li| {
            const bt = self.seq_table.block_table[li];
            for (0..n_blocks) |bi| {
                const block_id = bt[bi];
                const blk = &self.paged_cache.blocks[block_id];
                transport.recvBuf(blk.keys.ptr, elems_per_block);
                transport.recvBuf(blk.values.ptr, elems_per_block);
                blk.used = if (bi < n_blocks - 1) bs else @intCast(seq_len % bs);
            }
        }
    }

    pub fn saveSsmState(self: *const Qwen35Model, allocator: std.mem.Allocator) ![]u8 {
        var total_bytes: usize = 0;
        for (0..self.n_layers) |i| {
            total_bytes += self.conv_states[i].len * @sizeOf(f32);
            total_bytes += self.ssm_states[i].len * @sizeOf(f32);
        }
        if (total_bytes == 0) return &.{};
        const buf = try allocator.alloc(u8, total_bytes);
        var pos: usize = 0;
        for (0..self.n_layers) |i| {
            const conv_bytes = self.conv_states[i].len * @sizeOf(f32);
            if (conv_bytes > 0) {
                @memcpy(buf[pos..][0..conv_bytes], std.mem.sliceAsBytes(self.conv_states[i]));
                pos += conv_bytes;
            }
            const ssm_bytes = self.ssm_states[i].len * @sizeOf(f32);
            if (ssm_bytes > 0) {
                @memcpy(buf[pos..][0..ssm_bytes], std.mem.sliceAsBytes(self.ssm_states[i]));
                pos += ssm_bytes;
            }
        }
        return buf;
    }

    pub fn restoreSsmState(self: *Qwen35Model, snapshot: []const u8) void {
        var pos: usize = 0;
        for (0..self.n_layers) |i| {
            const conv_bytes = self.conv_states[i].len * @sizeOf(f32);
            if (conv_bytes > 0 and pos + conv_bytes <= snapshot.len) {
                @memcpy(std.mem.sliceAsBytes(self.conv_states[i]), snapshot[pos..][0..conv_bytes]);
                pos += conv_bytes;
            }
            const ssm_bytes = self.ssm_states[i].len * @sizeOf(f32);
            if (ssm_bytes > 0 and pos + ssm_bytes <= snapshot.len) {
                @memcpy(std.mem.sliceAsBytes(self.ssm_states[i]), snapshot[pos..][0..ssm_bytes]);
                pos += ssm_bytes;
            }
        }
    }

    pub fn resetCache(self: *Qwen35Model) void {
        for (0..self.n_layers) |i| {
            if (self.conv_states[i].len > 0) @memset(self.conv_states[i], 0);
            if (self.ssm_states[i].len > 0) @memset(self.ssm_states[i], 0);
        }
        model_mod.resetKvCache(self);
    }
};

const expertWeightStride = model_mod.expertWeightStride;

fn applyNvfp4Scale(fmt: Format, buf: []f32, layer: u32, expert: usize, proj: []const u8) void {
    var nb: [256]u8 = undefined;
    const n = std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.experts.{d}.{s}.weight_global_scale", .{ layer, expert, proj }) catch return;
    const t = fmt.getTensor(n) orelse return;
    const gs = @as(*const f32, @ptrCast(@alignCast(t.data_ptr))).*;
    if (gs != 1.0 and gs != 0.0) {
        const inv = 1.0 / gs;
        for (buf) |*v| {
            v.* *= inv;
        }
    }
}
