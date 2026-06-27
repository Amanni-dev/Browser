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
const quant = @import("../ops/quant.zig");
const kv_quant = @import("../ops/kv_quant.zig");
const mlx_ops = @import("../ops/mlx.zig");
const PagedKvCache = kvcache.PagedKvCache;
const SeqBlockTable = kvcache.SeqBlockTable;

const max_active_experts: usize = 8;
const max_sink_heads: usize = 64;
const max_norm_entries: usize = 128;
const NormCacheEntry = model_mod.NormCacheEntry;

const expertStride = model_mod.expertStride;

const attention_sink_slots: usize = 1;
const min_mlx_bits: u64 = 1;
const max_mlx_bits: u64 = 32;
const default_mlx_bits = model_mod.default_mlx_bits;
const bits_per_u32_word: u64 = 32;

pub const GptOssModel = struct {
    fmt: Format,
    be: Backend,
    allocator: Allocator,

    n_layers: u32 = 24,
    n_embd: u32 = 2880,
    n_head: u32 = 64,
    n_head_kv: u32 = 8,
    head_dim: u32 = 64,
    n_ff: u32 = 2880,
    vocab_size: u32 = 201088,
    n_experts: u32 = 32,
    n_experts_active: u32 = 4,
    rope_theta: f32 = 150000.0,
    rms_eps: f32 = 1e-5,
    sliding_window: u32 = 128,
    swiglu_limit: f32 = 7.0,
    mlx_bits: u32 = 0,
    eos_token_id: u32 = 200002,
    max_seq_len: usize = 4096,

    hidden: []f32 = &.{},
    hidden2: []f32 = &.{},
    q_buf: []f32 = &.{},
    k_buf: []f32 = &.{},
    v_buf: []f32 = &.{},
    attn_out: []f32 = &.{},
    scores_buf: []f32 = &.{},
    router_logits: []f32 = &.{},
    expert_gate: []f32 = &.{},
    expert_up: []f32 = &.{},
    expert_down: []f32 = &.{},
    moe_out: []f32 = &.{},
    logits_buf: []f32 = &.{},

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

    norm_cache: [max_norm_entries]NormCacheEntry = undefined,
    norm_cache_len: usize = 0,

    pub fn init(allocator: Allocator, f: Format, be: Backend, ctx_size: u32, kv_type_k: kv_quant.KvQuantType, kv_type_v: kv_quant.KvQuantType, tiered_cache: ?*TieredKvCache) !GptOssModel {
        var self = GptOssModel{ .fmt = f, .be = be, .allocator = allocator };
        self.kv_type_k = kv_type_k;
        self.kv_type_v = kv_type_v;

        const arch = f.getMetaStr("general.architecture") orelse "gpt-oss";
        if (f.getArchU32(arch, "block_count")) |v| self.n_layers = v;
        if (f.getArchU32(arch, "embedding_length")) |v| self.n_embd = v;
        if (f.getArchU32(arch, "attention.head_count")) |v| self.n_head = v;
        if (f.getArchU32(arch, "attention.head_count_kv")) |v| self.n_head_kv = v;
        if (f.getArchU32(arch, "attention.key_length")) |v| self.head_dim = v;
        self.n_ff = f.getArchU32(arch, "expert_feed_forward_length") orelse
            f.getArchU32(arch, "feed_forward_length") orelse self.n_ff;
        if (f.getArchU32(arch, "expert_count")) |v| self.n_experts = v;
        if (f.getArchU32(arch, "expert_used_count")) |v| self.n_experts_active = v;
        if (f.getArchU32(arch, "attention.sliding_window")) |v| self.sliding_window = v;
        if (f.getArchF32(arch, "rope.freq_base")) |v| self.rope_theta = v;
        if (f.getArchF32(arch, "attention.layer_norm_rms_epsilon")) |v| self.rms_eps = v;
        if (f.getMetaU32("tokenizer.ggml.eos_token_id")) |v| self.eos_token_id = v;
        if (f.getVocab()) |v| self.vocab_size = @intCast(v.len);
        if (f.getMetaU32("bits")) |b| self.mlx_bits = b;
        if (f.getArchU32(arch, "context_length")) |cl| self.max_seq_len = cl;
        if (ctx_size > 0) self.max_seq_len = ctx_size;

        std.debug.assert(self.n_head % self.n_head_kv == 0);
        std.debug.assert(self.n_experts_active <= self.n_experts);
        std.debug.assert(self.n_experts_active <= max_active_experts);
        std.debug.assert(self.head_dim % 2 == 0);

        const qd: usize = @as(usize, self.n_head) * self.head_dim;
        const kvd: usize = @as(usize, self.n_head_kv) * self.head_dim;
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
        self.attn_out = try allocator.alloc(f32, qd);
        errdefer allocator.free(self.attn_out);
        self.scores_buf = try allocator.alloc(f32, self.max_seq_len + attention_sink_slots);
        errdefer allocator.free(self.scores_buf);
        self.router_logits = try allocator.alloc(f32, self.n_experts);
        errdefer allocator.free(self.router_logits);
        self.expert_gate = try allocator.alloc(f32, self.n_ff);
        errdefer allocator.free(self.expert_gate);
        self.expert_up = try allocator.alloc(f32, self.n_ff);
        errdefer allocator.free(self.expert_up);
        self.expert_down = try allocator.alloc(f32, self.n_embd);
        errdefer allocator.free(self.expert_down);
        self.moe_out = try allocator.alloc(f32, self.n_embd);
        errdefer allocator.free(self.moe_out);
        const lm_head_rows = if (f.getTensor("output.weight")) |ow| blk: {
            break :blk if (ow.n_dims >= 1) @as(usize, @intCast(ow.dims[0])) else self.vocab_size;
        } else self.vocab_size;
        self.logits_buf = try allocator.alloc(f32, @max(lm_head_rows, self.vocab_size));
        errdefer allocator.free(self.logits_buf);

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

        self.warmNormCache();

        return self;
    }

    pub fn deinit(self: *GptOssModel) void {
        self.be.sync();
        if (self.tiered_block_allocator) |*ta| {
            ta.freeSeqTable(&self.seq_table);
        } else {
            self.block_allocator.freeSeqTable(&self.seq_table);
            self.paged_cache.deinit();
        }
        for (self.norm_cache[0..self.norm_cache_len]) |entry| self.allocator.free(entry.data);
        const bufs = .{
            &self.hidden,     &self.hidden2,       &self.q_buf,
            &self.k_buf,      &self.v_buf,         &self.attn_out,
            &self.scores_buf, &self.router_logits, &self.expert_gate,
            &self.expert_up,  &self.expert_down,   &self.moe_out,
            &self.logits_buf,
        };
        inline for (bufs) |buf| self.allocator.free(buf.*);
    }

    pub fn model(self: *GptOssModel) Model {
        return Model.from(GptOssModel, self);
    }

    pub fn forward(self: *GptOssModel, token_id: u32) !u32 {
        if (self.kv_seq_len >= self.max_seq_len) return error.KVCacheFull;

        try model_mod.ensureKvBlock(self);

        const emb_t = self.fmt.getTensor("token_embd.weight") orelse return error.MissingTensor;
        if (emb_t.dtype == .mlx_q) {
            const emb_s = self.fmt.getTensor("token_embd.scales") orelse return error.MissingTensor;
            const emb_b = self.fmt.getTensor("token_embd.biases") orelse return error.MissingTensor;
            const bits: u32 = if (emb_s.dtype == .unknown) 4 else 8;
            mlx_ops.mlxEmbLookup(
                self.hidden.ptr,
                @ptrCast(@alignCast(emb_t.data_ptr)),
                @ptrCast(@alignCast(emb_s.data_ptr)),
                @ptrCast(@alignCast(emb_b.data_ptr)),
                token_id,
                self.n_embd,
                bits,
            );
        } else {
            self.be.embLookup(
                .{ .data = emb_t.data_ptr, .dtype = emb_t.dtype },
                token_id,
                self.hidden.ptr,
                self.n_embd,
            );
        }

        for (0..self.n_layers) |li| {
            if (self.cancelled.load(.monotonic)) return error.Cancelled;
            const l: u32 = @intCast(li);
            if (l >= self.layer_skip_start and l < self.layer_skip_end) continue;
            self.fmt.prefetchLayer(@intCast(li + 1));
            try self.attentionLayer(l);
            try self.moeLayer(l);
        }

        const nw = self.fmt.getTensor("output_norm.weight") orelse return error.MissingTensor;
        const ow = self.fmt.getTensor("output.weight") orelse return error.MissingTensor;
        self.kv_seq_len += 1;
        self.be.rmsNorm(self.hidden.ptr, self.normAsF32(nw, self.n_embd), self.hidden.ptr, self.n_embd, self.rms_eps);
        self.doGemv(self.hidden.ptr, ow, self.logits_buf.ptr, self.vocab_size, self.n_embd);
        self.be.sync();
        return math_ops.argmax(self.logits_buf);
    }

    pub fn prefill(self: *GptOssModel, token_ids: []const u32) !u32 {
        var last: u32 = 0;
        for (token_ids) |tid| last = try self.forward(tid);
        return last;
    }

    pub fn resetCache(self: *GptOssModel) void {
        model_mod.resetKvCache(self);
    }

    pub fn cancel(self: *GptOssModel) void {
        model_mod.signalCancel(&self.cancelled);
    }

    pub fn getBlockTable(self: *GptOssModel) []const u32 {
        return self.seq_table.block_table[0];
    }

    fn getLayerKvView(self: *GptOssModel, layer: usize) struct { keys: []f32, values: []f32 } {
        const num_blocks = self.seq_table.block_table[layer].len;
        if (num_blocks == 0) return .{ .keys = &[_]f32{}, .values = &[_]f32{} };

        const block_id = self.seq_table.block_table[layer][0];
        if (self.tiered_cache) |tc| {
            return .{
                .keys = tc.blocks[block_id].base.keys,
                .values = tc.blocks[block_id].base.values,
            };
        }
        return .{
            .keys = self.paged_cache.blocks[block_id].keys,
            .values = self.paged_cache.blocks[block_id].values,
        };
    }

    const PagedKvView = @import("../kvcache/manager.zig").PagedKvView;

    fn getPagedKvView(self: *GptOssModel, layer: usize) PagedKvView {
        return .{
            .block_table = self.seq_table.block_table[layer],
            .blocks = self.paged_cache.blocks,
            .block_size = self.paged_cache.block_size,
            .kv_dim = self.paged_cache.kv_dim,
            .seq_len = self.kv_seq_len,
        };
    }

    fn isMultiBlock(self: *GptOssModel, layer: usize) bool {
        return self.seq_table.block_table[layer].len > 1;
    }

    fn doGemv(self: *GptOssModel, x: [*]const f32, t: TensorInfo, y: [*]f32, n: usize, k: usize) void {
        if (t.dtype != .mlx_q) {
            self.be.gemv(x, .{ .data = t.data_ptr, .dtype = t.dtype }, y, n, k);
            return;
        }
        var comp = self.findCompanion(t) orelse return;
        if (!comp.is_mxfp4) comp.bits = inferMlxBits(t, @intCast(k));
        if (comp.is_mxfp4) {
            self.be.gemvMxfp4St(x, t.data_ptr, comp.scales, y, n, k);
        } else {
            self.be.gemvMlxQ(x, t.data_ptr, comp.scales, comp.biases, y, n, k, comp.bits);
        }
    }

    fn doGemvExpert(self: *GptOssModel, x: [*]const f32, exp_t: TensorInfo, ei: usize, stride: usize, y: [*]f32, n: usize, k: usize) void {
        const data = exp_t.data_ptr + ei * stride;
        if (exp_t.dtype != .mlx_q) {
            self.be.gemv(x, .{ .data = data, .dtype = exp_t.dtype }, y, n, k);
            return;
        }
        const comp = self.findCompanion(exp_t) orelse return;
        if (comp.is_mxfp4) {
            const s_stride = comp.expertScaleStrideMxfp4();
            self.be.gemvMxfp4St(x, data, comp.scales + ei * s_stride, y, n, k);
        } else {
            const s_stride = comp.expertScaleStrideAffine();
            self.be.gemvMlxQ(x, data, comp.scales + ei * s_stride, comp.biases + ei * s_stride, y, n, k, comp.bits);
        }
    }

    const Companion = struct {
        scales: [*]const u8,
        biases: [*]const u8,
        scale_t: TensorInfo,
        bias_t: TensorInfo,
        is_mxfp4: bool,
        bits: u32,

        fn expertScaleStrideMxfp4(self: Companion) usize {
            if (self.scale_t.n_dims >= 3)
                return @as(usize, @intCast(self.scale_t.dims[1])) * @as(usize, @intCast(self.scale_t.dims[2]));
            return self.scale_t.numElements();
        }
        fn expertScaleStrideAffine(self: Companion) usize {
            if (self.scale_t.n_dims >= 3)
                return @as(usize, @intCast(self.scale_t.dims[1])) * @as(usize, @intCast(self.scale_t.dims[2])) * 2;
            return self.scale_t.numElements() * 2;
        }
    };

    fn findCompanion(self: *const GptOssModel, t: TensorInfo) ?Companion {
        const wi = std.mem.lastIndexOf(u8, t.name, ".weight") orelse return null;
        var sbuf: [model_mod.tensor_name_buf_size]u8 = undefined;
        const prefix = t.name[0..wi];
        const s_name = std.fmt.bufPrint(&sbuf, "{s}.scales", .{prefix}) catch return null;
        const st = self.fmt.getTensor(s_name) orelse return null;
        const is_mxfp4 = (st.dtype == .unknown);
        if (is_mxfp4) {
            return .{
                .scales = st.data_ptr,
                .biases = undefined,
                .scale_t = st,
                .bias_t = undefined,
                .is_mxfp4 = true,
                .bits = 4,
            };
        }
        var bbuf: [model_mod.tensor_name_buf_size]u8 = undefined;
        const b_name = std.fmt.bufPrint(&bbuf, "{s}.biases", .{prefix}) catch return null;
        const bt = self.fmt.getTensor(b_name) orelse return null;
        return .{
            .scales = st.data_ptr,
            .biases = bt.data_ptr,
            .scale_t = st,
            .bias_t = bt,
            .is_mxfp4 = false,
            .bits = inferMlxBits(t, self.n_embd),
        };
    }

    fn attentionLayer(self: *GptOssModel, li: u32) !void {
        const e: usize = self.n_embd;
        const nh: usize = self.n_head;
        const nkv: usize = self.n_head_kv;
        const hd: usize = self.head_dim;
        const qd: usize = nh * hd;
        const kvd: usize = nkv * hd;

        const nw = self.fmt.layerTensor(li, "attn_norm.weight") orelse return error.MissingTensor;
        self.be.rmsNorm(self.hidden.ptr, self.normAsF32(nw, e), self.hidden2.ptr, e, self.rms_eps);
        const qw = self.fmt.layerTensor(li, "attn_q.weight") orelse return error.MissingTensor;
        const kw = self.fmt.layerTensor(li, "attn_k.weight") orelse return error.MissingTensor;
        const vw = self.fmt.layerTensor(li, "attn_v.weight") orelse return error.MissingTensor;
        self.be.beginBatch();
        self.doGemv(self.hidden2.ptr, qw, self.q_buf.ptr, qd, e);
        self.doGemv(self.hidden2.ptr, kw, self.k_buf.ptr, kvd, e);
        self.doGemv(self.hidden2.ptr, vw, self.v_buf.ptr, kvd, e);
        self.be.endBatch();

        const qb = self.fmt.layerTensor(li, "attn_q.bias") orelse return error.MissingTensor;
        const kb = self.fmt.layerTensor(li, "attn_k.bias") orelse return error.MissingTensor;
        const vb = self.fmt.layerTensor(li, "attn_v.bias") orelse return error.MissingTensor;
        self.be.sync();
        addBiasTyped(self.q_buf[0..qd], qb.data_ptr, qd, qb.dtype);
        addBiasTyped(self.k_buf[0..kvd], kb.data_ptr, kvd, kb.dtype);
        addBiasTyped(self.v_buf[0..kvd], vb.data_ptr, kvd, vb.dtype);

        self.be.beginBatch();
        self.be.rope(self.q_buf.ptr, self.kv_seq_len, nh, hd, hd, self.rope_theta);
        self.be.rope(self.k_buf.ptr, self.kv_seq_len, nkv, hd, hd, self.rope_theta);
        self.be.endBatch();

        self.be.sync();
        const kv_view = self.getLayerKvView(li);
        const pos = self.kv_seq_len;
        @memcpy(kv_view.keys[pos * kvd ..][0..kvd], self.k_buf[0..kvd]);
        @memcpy(kv_view.values[pos * kvd ..][0..kvd], self.v_buf[0..kvd]);

        const sl = self.kv_seq_len + 1;
        const is_sliding = (li % 2 == 0);
        const win: usize = if (is_sliding) @min(sl, self.sliding_window) else sl;
        const start: usize = if (is_sliding and sl > self.sliding_window) sl - self.sliding_window else 0;

        const sinks_t = self.fmt.layerTensor(li, "attn_sinks.weight");
        var sinks_f32: [max_sink_heads]f32 = undefined;
        const sinks: ?[*]const f32 = if (sinks_t) |st| blk: {
            if (st.dtype == .bf16) {
                const bf16_ptr: [*]const u16 = @ptrCast(@alignCast(st.data_ptr));
                for (0..nh) |i| sinks_f32[i] = quant.bf16ToF32(bf16_ptr[i]);
                break :blk &sinks_f32;
            }
            break :blk @ptrCast(@alignCast(st.data_ptr));
        } else null;

        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const hpg = nh / nkv;
        const ck = kv_view.keys.ptr;
        const cv = kv_view.values.ptr;

        for (0..nh) |h| {
            const kvh = h / hpg;
            var score_off: usize = 0;

            if (sinks) |s| {
                self.scores_buf[0] = s[h];
                score_off = 1;
            }

            const V8 = @Vector(8, f32);
            const q_base = h * hd;
            for (0..win) |wi| {
                const t = start + wi;
                const elem_off = t * kvd + kvh * hd;
                const k_ptr: [*]const f32 = ck + elem_off;
                var acc: V8 = @splat(@as(f32, 0.0));
                var vi: usize = 0;
                while (vi + 8 <= hd) : (vi += 8) {
                    const qv: V8 = self.q_buf[q_base + vi ..][0..8].*;
                    const kv: V8 = k_ptr[vi..][0..8].*;
                    acc = @mulAdd(V8, qv, kv, acc);
                }
                var dot = @reduce(.Add, acc);
                while (vi < hd) : (vi += 1) dot += self.q_buf[q_base + vi] * k_ptr[vi];
                self.scores_buf[score_off + wi] = dot * scale;
            }

            const n_scores = score_off + win;
            {
                var max_val: f32 = self.scores_buf[0];
                for (1..n_scores) |i| if (self.scores_buf[i] > max_val) {
                    max_val = self.scores_buf[i];
                };
                var sm_sum: f32 = 0;
                for (0..n_scores) |i| {
                    self.scores_buf[i] = @exp(self.scores_buf[i] - max_val);
                    sm_sum += self.scores_buf[i];
                }
                const inv_sum = 1.0 / sm_sum;
                for (0..n_scores) |i| self.scores_buf[i] *= inv_sum;
            }

            @memset(self.attn_out[q_base..][0..hd], 0);
            for (0..win) |wi| {
                const t = start + wi;
                const elem_off = t * kvd + kvh * hd;
                const v_ptr: [*]const f32 = cv + elem_off;
                const weight = self.scores_buf[score_off + wi];
                const w_v: V8 = @splat(weight);
                var vi: usize = 0;
                while (vi + 8 <= hd) : (vi += 8) {
                    const vv: V8 = v_ptr[vi..][0..8].*;
                    const cur: V8 = self.attn_out[q_base + vi ..][0..8].*;
                    self.attn_out[q_base + vi ..][0..8].* = @mulAdd(V8, w_v, vv, cur);
                }
                while (vi < hd) : (vi += 1) self.attn_out[q_base + vi] += weight * v_ptr[vi];
            }
        }

        const ow = self.fmt.layerTensor(li, "attn_output.weight") orelse return error.MissingTensor;
        self.doGemv(self.attn_out.ptr, ow, self.hidden2.ptr, e, qd);
        const ob = self.fmt.layerTensor(li, "attn_output.bias") orelse return error.MissingTensor;
        self.be.sync();
        addBiasTyped(self.hidden2[0..e], ob.data_ptr, e, ob.dtype);

        const pan = self.fmt.layerTensor(li, "post_attention_norm.weight") orelse return error.MissingTensor;
        self.be.rmsNorm(self.hidden2.ptr, self.normAsF32(pan, e), self.hidden2.ptr, e, self.rms_eps);

        self.be.add(self.hidden.ptr, self.hidden2.ptr, self.hidden.ptr, e);
    }

    fn moeLayer(self: *GptOssModel, li: u32) !void {
        const e: usize = self.n_embd;
        const ff: usize = self.n_ff;
        const n_exp: usize = self.n_experts;
        const n_active: usize = self.n_experts_active;

        if (self.fmt.layerTensor(li, "ffn_norm.weight")) |fnw| {
            self.be.rmsNorm(self.hidden.ptr, self.normAsF32(fnw, e), self.hidden2.ptr, e, self.rms_eps);
        } else {
            @memcpy(self.hidden2[0..e], self.hidden[0..e]);
        }

        const rw = self.fmt.layerTensor(li, "ffn_gate_inp.weight") orelse return error.MissingTensor;
        self.doGemv(self.hidden2.ptr, rw, self.router_logits.ptr, n_exp, e);
        self.be.sync();
        if (self.fmt.layerTensor(li, "ffn_gate_inp.bias")) |rb| {
            addBiasTyped(self.router_logits[0..n_exp], rb.data_ptr, n_exp, rb.dtype);
        }

        var top_experts: [max_active_experts]usize = undefined;
        var top_scores: [max_active_experts]f32 = undefined;
        std.debug.assert(n_active <= max_active_experts);
        math_ops.topKExperts(self.router_logits[0..n_exp], n_active, top_experts[0..n_active], top_scores[0..n_active]);

        var max_score = top_scores[0];
        for (1..n_active) |i| if (top_scores[i] > max_score) {
            max_score = top_scores[i];
        };
        var sum_exp: f32 = 0.0;
        for (0..n_active) |i| {
            top_scores[i] = @exp(top_scores[i] - max_score);
            sum_exp += top_scores[i];
        }
        const inv_sum = 1.0 / sum_exp;
        for (0..n_active) |i| top_scores[i] *= inv_sum;

        const gate_exps = self.fmt.layerTensor(li, "ffn_gate_exps.weight") orelse return error.MissingTensor;
        const up_exps = self.fmt.layerTensor(li, "ffn_up_exps.weight") orelse return error.MissingTensor;
        const down_exps = self.fmt.layerTensor(li, "ffn_down_exps.weight") orelse return error.MissingTensor;
        const gate_bias_t = self.fmt.layerTensor(li, "ffn_gate_exps.bias");
        const up_bias_t = self.fmt.layerTensor(li, "ffn_up_exps.bias");
        const down_bias_t = self.fmt.layerTensor(li, "ffn_down_exps.bias");

        const gate_stride = expertStride(gate_exps);
        const up_stride = expertStride(up_exps);
        const down_stride = expertStride(down_exps);

        @memset(self.moe_out[0..e], 0);

        for (0..n_active) |ti| {
            const ei = top_experts[ti];
            const mix_weight = top_scores[ti];

            if (gate_exps.dtype == .mlx_q and self.mlx_bits > 0) {
                self.be.beginBatch();
                self.doGemvExpert(self.hidden2.ptr, gate_exps, ei, gate_stride, self.expert_gate.ptr, ff, e);
                self.doGemvExpert(self.hidden2.ptr, up_exps, ei, up_stride, self.expert_up.ptr, ff, e);
                self.be.endBatch();
            } else {
                const gate_data = gate_exps.data_ptr + ei * gate_stride;
                const up_data = up_exps.data_ptr + ei * up_stride;
                const GemvOp = backend_mod.GemvOp;
                const exp_ops = [_]GemvOp{
                    .{ .w = .{ .data = gate_data, .dtype = gate_exps.dtype }, .y = self.expert_gate.ptr, .n = ff },
                    .{ .w = .{ .data = up_data, .dtype = up_exps.dtype }, .y = self.expert_up.ptr, .n = ff },
                };
                self.be.gemvMulti(self.hidden2.ptr, &exp_ops, e);
            }
            self.be.sync();
            if (gate_bias_t) |gbt| {
                const bpe: usize = if (gbt.dtype == .bf16) backend_mod.f16_elem_bytes else @sizeOf(f32);
                addBiasTyped(self.expert_gate[0..ff], gbt.data_ptr + ei * ff * bpe, ff, gbt.dtype);
            }
            if (up_bias_t) |ubt| {
                const bpe: usize = if (ubt.dtype == .bf16) backend_mod.f16_elem_bytes else @sizeOf(f32);
                addBiasTyped(self.expert_up[0..ff], ubt.data_ptr + ei * ff * bpe, ff, ubt.dtype);
            }

            const limit = self.swiglu_limit;
            for (0..ff) |i| {
                const g = self.expert_gate[i];
                const silu_g = math_ops.silu(g);
                const prod = silu_g * self.expert_up[i];
                self.expert_gate[i] = @min(@max(prod, -limit), limit);
            }

            self.doGemvExpert(self.expert_gate.ptr, down_exps, ei, down_stride, self.expert_down.ptr, e, ff);
            self.be.sync();
            if (down_bias_t) |dbt| {
                const bpe: usize = if (dbt.dtype == .bf16) backend_mod.f16_elem_bytes else @sizeOf(f32);
                addBiasTyped(self.expert_down[0..e], dbt.data_ptr + ei * e * bpe, e, dbt.dtype);
            }

            self.be.addScaled(self.expert_down.ptr, self.moe_out.ptr, mix_weight, e);
        }

        self.be.add(self.hidden.ptr, self.moe_out.ptr, self.hidden.ptr, e);
    }

    fn warmNormCache(self: *GptOssModel) void {
        const e: usize = self.n_embd;
        if (self.fmt.getTensor("output_norm.weight")) |t| _ = self.normAsF32(t, e);
        for (0..self.n_layers) |i| {
            const li: u32 = @intCast(i);
            if (self.fmt.layerTensor(li, "attn_norm.weight")) |t| _ = self.normAsF32(t, e);
            if (self.fmt.layerTensor(li, "post_attention_norm.weight")) |t| _ = self.normAsF32(t, e);
            if (self.fmt.layerTensor(li, "ffn_norm.weight")) |t| _ = self.normAsF32(t, e);
        }
    }

    fn normAsF32(self: *GptOssModel, t: TensorInfo, n: usize) [*]const f32 {
        if (t.dtype != .bf16) return @ptrCast(@alignCast(t.data_ptr));

        const key = @intFromPtr(t.data_ptr);
        for (self.norm_cache[0..self.norm_cache_len]) |entry| {
            if (entry.key == key) return entry.data.ptr;
        }

        if (self.norm_cache_len >= max_norm_entries)
            @panic("normAsF32: norm cache overflow — increase max_norm_entries");
        const buf = self.allocator.alloc(f32, n) catch |err| {
            std.log.warn("normAsF32: alloc failed ({s}), using unconverted weights", .{@errorName(err)});
            return @ptrCast(@alignCast(t.data_ptr));
        };
        const src: [*]const u16 = @ptrCast(@alignCast(t.data_ptr));
        for (0..n) |i| buf[i] = quant.bf16ToF32(src[i]);
        self.norm_cache[self.norm_cache_len] = .{ .key = key, .data = buf };
        self.norm_cache_len += 1;
        return buf.ptr;
    }
};

inline fn addBiasTyped(dst: []f32, bias_bytes: [*]const u8, n: usize, dtype: format_mod.DType) void {
    if (dtype == .bf16) {
        const bias_bf16: [*]const u16 = @ptrCast(@alignCast(bias_bytes));
        for (0..n) |i| dst[i] += quant.bf16ToF32(bias_bf16[i]);
    } else {
        const bias: [*]const f32 = @ptrCast(@alignCast(bias_bytes));
        for (0..n) |i| dst[i] += bias[i];
    }
}

fn inferMlxBits(t: TensorInfo, k: u32) u32 {
    if (t.n_dims < 2 or k == 0) return 4;
    const words_dim = @as(u64, @intCast(t.dims[t.n_dims - 1]));
    const result = words_dim * bits_per_u32_word / @as(u64, k);
    return if (result >= min_mlx_bits and result <= max_mlx_bits) @intCast(result) else default_mlx_bits;
}
