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
const backend_mod = @import("../backend/backend.zig");
const format_mod = @import("../format/format.zig");
const model_mod = @import("model.zig");
const math_ops = @import("../ops/math.zig");
const attn_ops = @import("../ops/attention.zig");
const ssm_ops = @import("../ops/ssm.zig");
const kvcache = @import("../kvcache/manager.zig");
const block_alloc_mod = @import("../kvcache/block_allocator.zig");
const BlockAllocator = block_alloc_mod.BlockAllocator;
const TieredBlockAllocator = block_alloc_mod.TieredBlockAllocator;
const TieredKvCache = @import("../kvcache/tiered.zig").TieredKvCache;

const Backend = backend_mod.Backend;
const Format = format_mod.Format;
const Model = model_mod.Model;
const Allocator = std.mem.Allocator;
const kv_quant = @import("../ops/kv_quant.zig");
const PagedKvCache = kvcache.PagedKvCache;
const SeqBlockTable = kvcache.SeqBlockTable;

pub const LayerType = enum { ssm, attention, ffn_only };

const max_layers: usize = 128;

const name_buf_size: usize = model_mod.tensor_name_buf_size;

pub const NemotronHModel = struct {
    fmt: Format,
    be: Backend,
    allocator: Allocator,

    n_layers: u32 = 42,
    n_embd: u32 = 3136,
    n_head: u32 = 40,
    n_head_kv: u32 = 8,
    head_dim: u32 = 128,
    n_ff: u32 = 12544,
    vocab_size: u32 = 131072,
    rope_theta: f32 = 10000.0,
    rope_dim: u32 = 78,
    rms_eps: f32 = 1e-5,
    eos_token_id: u32 = 11,
    max_seq_len: usize = 4096,

    ssm_d_conv: u32 = 4,
    ssm_d_state: u32 = 128,
    ssm_n_group: u32 = 8,
    ssm_dt_rank: u32 = 96,
    ssm_d_inner: u32 = 7680,

    layer_types: [max_layers]LayerType = [_]LayerType{.ffn_only} ** max_layers,

    hidden: []f32 = &.{},
    hidden2: []f32 = &.{},
    q_buf: []f32 = &.{},
    k_buf: []f32 = &.{},
    v_buf: []f32 = &.{},
    attn_out: []f32 = &.{},
    scores_buf: []f32 = &.{},
    ff_buf1: []f32 = &.{},
    ff_buf2: []f32 = &.{},
    ssm_proj_buf: []f32 = &.{},
    ssm_conv_out: []f32 = &.{},
    ssm_y_buf: []f32 = &.{},
    logits_buf: []f32 = &.{},

    conv_states: [][]f32 = &.{},
    ssm_states: [][]f32 = &.{},

    paged_cache: PagedKvCache = undefined,
    seq_table: SeqBlockTable = undefined,
    block_allocator: BlockAllocator = undefined,
    tiered_cache: ?*TieredKvCache = null,
    tiered_block_allocator: ?TieredBlockAllocator = null,
    kv_type_k: kv_quant.KvQuantType = .f32,
    kv_type_v: kv_quant.KvQuantType = .f32,
    kv_seq_len: usize = 0,
    layer_skip_start: u32 = 0,
    layer_skip_end: u32 = 0,
    cancelled: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    megakernel_enabled: bool = false,

    pub fn init(allocator: Allocator, f: Format, be: Backend, ctx_size: u32, kv_type_k: kv_quant.KvQuantType, kv_type_v: kv_quant.KvQuantType, tiered_cache: ?*TieredKvCache) !NemotronHModel {
        var self = NemotronHModel{ .fmt = f, .be = be, .allocator = allocator };
        self.kv_type_k = kv_type_k;
        self.kv_type_v = kv_type_v;

        const arch = f.getMetaStr("general.architecture") orelse "nemotron-h";
        if (f.getArchU32(arch, "block_count")) |v| self.n_layers = v;
        if (f.getArchU32(arch, "embedding_length")) |v| self.n_embd = v;
        if (f.getArchU32(arch, "attention.head_count")) |v| self.n_head = v;
        if (f.getArchU32(arch, "attention.head_count_kv")) |v| {
            if (v > 0) self.n_head_kv = v;
        }
        if (f.getArchU32(arch, "attention.key_length")) |v| self.head_dim = v;
        if (f.getArchU32(arch, "feed_forward_length")) |v| {
            if (v > 0) self.n_ff = v;
        }
        if (f.getArchU32(arch, "ssm.conv_kernel")) |v| self.ssm_d_conv = v;
        if (f.getArchU32(arch, "ssm.state_size")) |v| self.ssm_d_state = v;
        if (f.getArchU32(arch, "ssm.group_count")) |v| self.ssm_n_group = v;
        if (f.getArchU32(arch, "ssm.time_step_rank")) |v| self.ssm_dt_rank = v;
        if (f.getArchU32(arch, "ssm.inner_size")) |v| self.ssm_d_inner = v;
        if (f.getArchU32(arch, "rope.dimension_count")) |v| self.rope_dim = v;
        if (f.getArchF32(arch, "rope.freq_base")) |v| self.rope_theta = v;
        if (f.getArchF32(arch, "attention.layer_norm_rms_epsilon")) |v| self.rms_eps = v;
        if (f.getMetaU32("tokenizer.ggml.eos_token_id")) |v| self.eos_token_id = v;
        if (f.getVocab()) |v| self.vocab_size = @intCast(v.len);
        if (f.getArchU32(arch, "context_length")) |cl| self.max_seq_len = cl;
        if (ctx_size > 0) self.max_seq_len = ctx_size;

        std.debug.assert(self.n_head % self.n_head_kv == 0);
        std.debug.assert(self.ssm_d_inner % self.ssm_dt_rank == 0);
        std.debug.assert(self.rope_dim <= self.head_dim);
        std.debug.assert(self.rope_dim % 2 == 0);
        std.debug.assert(self.n_layers <= max_layers);

        var nb: [name_buf_size]u8 = undefined;
        var n_ssm: usize = 0;
        var n_attn: usize = 0;
        var n_ffn: usize = 0;

        for (0..self.n_layers) |li| {
            const l: u32 = @intCast(li);
            const ssm_name = std.fmt.bufPrint(&nb, "blk.{d}.ssm_in.weight", .{l}) catch break;
            if (f.getTensor(ssm_name) != null) {
                self.layer_types[li] = .ssm;
                n_ssm += 1;
                continue;
            }
            const attn_name = std.fmt.bufPrint(&nb, "blk.{d}.attn_q.weight", .{l}) catch break;
            if (f.getTensor(attn_name) != null) {
                self.layer_types[li] = .attention;
                n_attn += 1;
                continue;
            }
            self.layer_types[li] = .ffn_only;
            n_ffn += 1;
        }

        std.log.info("[nemotron_h] Detected {} SSM, {} attention, {} ffn_only layers", .{ n_ssm, n_attn, n_ffn });

        const qd: usize = @as(usize, self.n_head) * self.head_dim;
        const kvd: usize = @as(usize, self.n_head_kv) * self.head_dim;
        const conv_ch: usize = self.convChannels();
        const proj_size: usize = @as(usize, self.ssm_d_inner) + conv_ch + self.ssm_dt_rank;
        const nl: usize = self.n_layers;

        self.hidden = try allocator.alloc(f32, self.n_embd);
        errdefer allocator.free(self.hidden);
        self.hidden2 = try allocator.alloc(f32, self.n_embd);
        errdefer allocator.free(self.hidden2);
        self.q_buf = try allocator.alloc(f32, qd);
        errdefer allocator.free(self.q_buf);
        self.k_buf = try allocator.alloc(f32, kvd);
        errdefer allocator.free(self.k_buf);
        self.v_buf = try allocator.alloc(f32, kvd);
        errdefer allocator.free(self.v_buf);
        self.attn_out = try allocator.alloc(f32, @max(qd, self.ssm_d_inner));
        errdefer allocator.free(self.attn_out);
        self.scores_buf = try allocator.alloc(f32, self.max_seq_len);
        errdefer allocator.free(self.scores_buf);
        self.ff_buf1 = try allocator.alloc(f32, self.n_ff);
        errdefer allocator.free(self.ff_buf1);
        self.ff_buf2 = try allocator.alloc(f32, self.n_ff);
        errdefer allocator.free(self.ff_buf2);
        self.ssm_proj_buf = try allocator.alloc(f32, proj_size);
        errdefer allocator.free(self.ssm_proj_buf);
        self.ssm_conv_out = try allocator.alloc(f32, conv_ch);
        errdefer allocator.free(self.ssm_conv_out);
        self.ssm_y_buf = try allocator.alloc(f32, self.ssm_d_inner);
        errdefer allocator.free(self.ssm_y_buf);
        self.logits_buf = try allocator.alloc(f32, self.vocab_size);
        errdefer allocator.free(self.logits_buf);

        const mamba_head_dim: usize = @as(usize, self.ssm_d_inner) / self.ssm_dt_rank;
        const state_per_layer: usize = @as(usize, self.ssm_dt_rank) * mamba_head_dim * self.ssm_d_state;
        const conv_state_len: usize = (@as(usize, self.ssm_d_conv) - 1) * conv_ch;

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
            self.paged_cache = try PagedKvCache.init(allocator, nl, kvd, num_blocks, block_size);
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
            switch (self.layer_types[i]) {
                .ssm => {
                    self.conv_states[i] = try allocator.alloc(f32, conv_state_len);
                    @memset(self.conv_states[i], 0);
                    self.ssm_states[i] = try allocator.alloc(f32, state_per_layer);
                    @memset(self.ssm_states[i], 0);
                },
                .attention, .ffn_only => {
                    self.conv_states[i] = &.{};
                    self.ssm_states[i] = &.{};
                },
            }
            layer_init_count = i + 1;
        }

        return self;
    }

    pub fn deinit(self: *NemotronHModel) void {
        const nl: usize = self.n_layers;
        for (0..nl) |i| {
            if (self.conv_states[i].len > 0) self.allocator.free(self.conv_states[i]);
            if (self.ssm_states[i].len > 0) self.allocator.free(self.ssm_states[i]);
        }
        self.allocator.free(self.conv_states);
        self.allocator.free(self.ssm_states);

        if (self.tiered_block_allocator) |*ta| {
            ta.freeSeqTable(&self.seq_table);
        } else {
            self.block_allocator.freeSeqTable(&self.seq_table);
            self.paged_cache.deinit();
        }

        const bufs = .{
            &self.hidden,       &self.hidden2,      &self.q_buf,
            &self.k_buf,        &self.v_buf,        &self.attn_out,
            &self.scores_buf,   &self.ff_buf1,      &self.ff_buf2,
            &self.ssm_proj_buf, &self.ssm_conv_out, &self.ssm_y_buf,
            &self.logits_buf,
        };
        inline for (bufs) |buf| self.allocator.free(buf.*);
    }

    pub fn model(self: *NemotronHModel) Model {
        return Model.from(NemotronHModel, self);
    }

    pub fn forward(self: *NemotronHModel, token_id: u32) !u32 {
        if (self.kv_seq_len >= self.max_seq_len) return error.KVCacheFull;

        try model_mod.ensureKvBlock(self);

        const emb_t = self.fmt.getTensor("token_embd.weight") orelse return error.MissingTensor;
        self.be.embLookup(
            .{ .data = emb_t.data_ptr, .dtype = emb_t.dtype },
            token_id,
            self.hidden.ptr,
            self.n_embd,
        );

        for (0..self.n_layers) |li| {
            if (self.cancelled.load(.monotonic)) return error.Cancelled;
            const l: u32 = @intCast(li);
            if (l >= self.layer_skip_start and l < self.layer_skip_end) continue;
            self.fmt.prefetchLayer(@intCast(li + 1));

            switch (self.layer_types[li]) {
                .ssm => try self.ssmLayer(l),
                .attention => try self.attentionLayer(l),
                .ffn_only => try self.ffnLayer(l),
            }
        }

        const nw = self.fmt.getTensor("output_norm.weight") orelse return error.MissingTensor;
        const ow = self.fmt.getTensor("output.weight") orelse
            self.fmt.getTensor("token_embd.weight") orelse return error.MissingTensor;
        self.kv_seq_len += 1;

        self.be.rmsNorm(self.hidden.ptr, @ptrCast(@alignCast(nw.data_ptr)), self.hidden.ptr, self.n_embd, self.rms_eps);
        self.be.gemv(self.hidden.ptr, .{ .data = ow.data_ptr, .dtype = ow.dtype }, self.logits_buf.ptr, self.vocab_size, self.n_embd);
        self.be.sync();
        return math_ops.argmax(self.logits_buf);
    }

    pub fn prefill(self: *NemotronHModel, token_ids: []const u32) !u32 {
        var last: u32 = 0;
        for (token_ids) |tid| last = try self.forward(tid);
        return last;
    }

    pub fn resetCache(self: *NemotronHModel) void {
        for (0..self.n_layers) |i| {
            if (self.conv_states[i].len > 0) @memset(self.conv_states[i], 0);
            if (self.ssm_states[i].len > 0) @memset(self.ssm_states[i], 0);
        }
        model_mod.resetKvCache(self);
    }

    pub fn cancel(self: *NemotronHModel) void {
        model_mod.signalCancel(&self.cancelled);
    }

    pub fn getBlockTable(self: *NemotronHModel) []const u32 {
        return self.seq_table.block_table[0];
    }

    fn getLayerKvView(self: *NemotronHModel, layer: usize) struct { keys: []u8, values: []u8 } {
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

    fn getPagedKvView(self: *NemotronHModel, layer: usize) PagedKvView {
        return .{
            .block_table = self.seq_table.block_table[layer],
            .blocks = self.paged_cache.blocks,
            .block_size = self.paged_cache.block_size,
            .kv_dim = self.paged_cache.kv_dim,
            .seq_len = self.kv_seq_len,
        };
    }

    fn isMultiBlock(self: *NemotronHModel, layer: usize) bool {
        return self.seq_table.block_table[layer].len > 1;
    }

    fn ssmLayer(self: *NemotronHModel, li: u32) !void {
        const e: usize = self.n_embd;
        const d_inner: usize = self.ssm_d_inner;
        const num_heads: usize = self.ssm_dt_rank;
        const mamba_head_dim: usize = d_inner / num_heads;
        const d_state: usize = self.ssm_d_state;
        const n_group: usize = self.ssm_n_group;
        const heads_per_group: usize = num_heads / n_group;
        const group_state: usize = d_state;
        const conv_ch: usize = self.convChannels();
        const d_conv: usize = self.ssm_d_conv;

        std.debug.assert(num_heads % n_group == 0);

        const nw = self.fmt.layerTensor(li, "attn_norm.weight") orelse return error.MissingTensor;

        self.be.rmsNorm(
            self.hidden.ptr,
            @ptrCast(@alignCast(nw.data_ptr)),
            self.hidden2.ptr,
            e,
            self.rms_eps,
        );

        const iw = self.fmt.layerTensor(li, "ssm_in.weight") orelse return error.MissingTensor;
        const proj_size: usize = d_inner + conv_ch + num_heads;
        self.be.gemv(
            self.hidden2.ptr,
            .{ .data = iw.data_ptr, .dtype = iw.dtype },
            self.ssm_proj_buf.ptr,
            proj_size,
            e,
        );

        self.be.sync();
        const z_ptr = self.ssm_proj_buf.ptr;
        const conv_in_ptr = self.ssm_proj_buf.ptr + d_inner;
        const dt_raw_ptr = self.ssm_proj_buf.ptr + d_inner + conv_ch;

        const cs = self.conv_states[li];
        const conv_w_t = self.fmt.layerTensor(li, "ssm_conv1d.weight") orelse return error.MissingTensor;
        const conv_b_t = self.fmt.layerTensor(li, "ssm_conv1d.bias") orelse return error.MissingTensor;
        const conv_w: [*]const f32 = @ptrCast(@alignCast(conv_w_t.data_ptr));
        const conv_b: [*]const f32 = @ptrCast(@alignCast(conv_b_t.data_ptr));
        ssm_ops.causalConv1dSilu(self.ssm_conv_out.ptr, cs.ptr, conv_in_ptr, conv_w, conv_b, conv_ch, d_conv);

        const x_ptr = self.ssm_conv_out.ptr;
        const B_ptr = self.ssm_conv_out.ptr + d_inner;
        const C_ptr = self.ssm_conv_out.ptr + d_inner + n_group * group_state;

        const ssm_a_t = self.fmt.layerTensor(li, "ssm_a") orelse return error.MissingTensor;
        const ssm_d_t = self.fmt.layerTensor(li, "ssm_d") orelse return error.MissingTensor;
        const dt_bias_t = self.fmt.layerTensor(li, "ssm_dt.bias") orelse return error.MissingTensor;
        const ssm_a: [*]const f32 = @ptrCast(@alignCast(ssm_a_t.data_ptr));
        const ssm_d: [*]const f32 = @ptrCast(@alignCast(ssm_d_t.data_ptr));
        const dt_bias: [*]const f32 = @ptrCast(@alignCast(dt_bias_t.data_ptr));

        const state = self.ssm_states[li];
        const y_ptr = self.ssm_y_buf.ptr;

        ssm_ops.mamba2Recurrence(y_ptr, state, x_ptr, B_ptr, C_ptr, dt_raw_ptr, dt_bias, ssm_a, ssm_d, num_heads, mamba_head_dim, d_state, heads_per_group);

        const norm_w_t = self.fmt.layerTensor(li, "ssm_norm.weight") orelse return error.MissingTensor;
        const norm_w: [*]const f32 = @ptrCast(@alignCast(norm_w_t.data_ptr));

        ssm_ops.groupRmsNormSiluGate(y_ptr, z_ptr, norm_w, d_inner, n_group, self.rms_eps);

        const out_w = self.fmt.layerTensor(li, "ssm_out.weight") orelse return error.MissingTensor;
        self.be.gemv(
            y_ptr,
            .{ .data = out_w.data_ptr, .dtype = out_w.dtype },
            self.hidden2.ptr,
            e,
            d_inner,
        );

        self.be.add(self.hidden.ptr, self.hidden2.ptr, self.hidden.ptr, e);
    }

    fn attentionLayer(self: *NemotronHModel, li: u32) !void {
        const e: usize = self.n_embd;
        const nh: usize = self.n_head;
        const nkv: usize = self.n_head_kv;
        const hd: usize = self.head_dim;
        const qd: usize = nh * hd;
        const kvd: usize = nkv * hd;

        const nw = self.fmt.layerTensor(li, "attn_norm.weight") orelse return error.MissingTensor;
        self.be.rmsNorm(
            self.hidden.ptr,
            @ptrCast(@alignCast(nw.data_ptr)),
            self.hidden2.ptr,
            e,
            self.rms_eps,
        );

        const qw = self.fmt.layerTensor(li, "attn_q.weight") orelse return error.MissingTensor;
        const kw = self.fmt.layerTensor(li, "attn_k.weight") orelse return error.MissingTensor;
        const vw = self.fmt.layerTensor(li, "attn_v.weight") orelse return error.MissingTensor;
        self.be.beginBatch();
        self.be.gemv(self.hidden2.ptr, .{ .data = qw.data_ptr, .dtype = qw.dtype }, self.q_buf.ptr, qd, e);
        self.be.gemv(self.hidden2.ptr, .{ .data = kw.data_ptr, .dtype = kw.dtype }, self.k_buf.ptr, kvd, e);
        self.be.gemv(self.hidden2.ptr, .{ .data = vw.data_ptr, .dtype = vw.dtype }, self.v_buf.ptr, kvd, e);
        self.be.endBatch();

        self.be.beginBatch();
        self.be.rope(self.q_buf.ptr, self.kv_seq_len, nh, hd, self.rope_dim, self.rope_theta);
        self.be.rope(self.k_buf.ptr, self.kv_seq_len, nkv, hd, self.rope_dim, self.rope_theta);
        self.be.endBatch();

        const kv_view = self.getLayerKvView(li);
        if (self.isMultiBlock(li)) {
            self.be.sdpaPaged(
                self.q_buf.ptr,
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
                self.q_buf.ptr,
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

        const ow = self.fmt.layerTensor(li, "attn_output.weight") orelse return error.MissingTensor;
        self.be.gemv(
            self.attn_out.ptr,
            .{ .data = ow.data_ptr, .dtype = ow.dtype },
            self.hidden2.ptr,
            e,
            qd,
        );

        self.be.add(self.hidden.ptr, self.hidden2.ptr, self.hidden.ptr, e);
    }

    fn ffnLayer(self: *NemotronHModel, li: u32) !void {
        const e: usize = self.n_embd;
        const ff: usize = self.n_ff;

        const nw = self.fmt.layerTensor(li, "attn_norm.weight") orelse return error.MissingTensor;
        self.be.rmsNorm(
            self.hidden.ptr,
            @ptrCast(@alignCast(nw.data_ptr)),
            self.hidden2.ptr,
            e,
            self.rms_eps,
        );

        const uw = self.fmt.layerTensor(li, "ffn_up.weight") orelse return error.MissingTensor;
        self.be.gemv(self.hidden2.ptr, .{ .data = uw.data_ptr, .dtype = uw.dtype }, self.ff_buf1.ptr, ff, e);
        self.be.sync();
        math_ops.applyReluSquared(self.ff_buf1[0..ff]);

        const dw = self.fmt.layerTensor(li, "ffn_down.weight") orelse return error.MissingTensor;
        self.be.gemv(self.ff_buf1.ptr, .{ .data = dw.data_ptr, .dtype = dw.dtype }, self.hidden2.ptr, e, ff);

        self.be.add(self.hidden.ptr, self.hidden2.ptr, self.hidden.ptr, e);
    }

    fn convChannels(self: *const NemotronHModel) usize {
        return @as(usize, self.ssm_d_inner) +
            2 * @as(usize, self.ssm_n_group) * @as(usize, self.ssm_d_state);
    }
};

test "NemotronHModel convChannels default" {
    const ch: usize = 7680 + 2 * 8 * 128;
    try std.testing.expectEqual(@as(usize, 9728), ch);
    const proj: usize = 7680 + ch + 96;
    try std.testing.expectEqual(@as(usize, 17504), proj);
}
