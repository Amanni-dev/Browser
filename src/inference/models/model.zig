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
const build_options = @import("build_options");
const backend_mod = @import("../backend/backend.zig");
const format_mod = @import("../format/format.zig");
const Arch = @import("../arch.zig").Arch;
const ThreadPool = @import("../thread_pool.zig").ThreadPool;
const kv_quant = @import("../ops/kv_quant.zig");
const KvQuantType = kv_quant.KvQuantType;
const TieredKvCache = @import("../kvcache/tiered.zig").TieredKvCache;

pub const VisionEncoder = @import("vision.zig").VisionEncoder;

pub const tensor_name_buf_size: usize = 256;
const bits_per_u32_word: u64 = 32;
pub const default_mlx_bits: u32 = 4;
pub const NormCacheEntry = struct { key: usize, data: []f32 };

pub const ForwardError = error{
    MissingTensor,
    KVCacheFull,
    Cancelled,
    OutOfMemory,
    OutOfBlocks,
};

pub const Model = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        forward: *const fn (self: *anyopaque, token_id: u32) ForwardError!u32,
        prefill: *const fn (self: *anyopaque, token_ids: []const u32) ForwardError!u32,
        forward_tree: *const fn (self: *anyopaque, token_ids: []const u32, position_ids: []const u32, ancestor_masks: [*]const [8]u64, n_nodes: u32) ForwardError!void,
        tree_logits: *const fn (self: *anyopaque, node_i: u32) u32,
        reset_cache: *const fn (self: *anyopaque) void,
        cancel: *const fn (self: *anyopaque) void,
        get_eos_id: *const fn (self: *anyopaque) u32,
        get_vocab_size: *const fn (self: *anyopaque) u32,
        get_n_layers: *const fn (self: *anyopaque) u32,
        get_n_embd: *const fn (self: *anyopaque) u32,
        get_n_head: *const fn (self: *anyopaque) u32,
        get_n_head_kv: *const fn (self: *anyopaque) u32,
        get_logits: *const fn (self: *anyopaque) []f32,
        get_block_table: *const fn (self: *anyopaque) []const u32,
        get_kv_seq_len: *const fn (self: *anyopaque) usize,
        set_kv_seq_len: *const fn (self: *anyopaque, len: usize) void,
        set_layer_skip: *const fn (self: *anyopaque, start: u32, end: u32) void,
        set_image_embeddings: *const fn (self: *anyopaque, embeddings: ?[]const f32, n_tokens: u32, pad_token_id: u32) void,
        set_thread_context: *const fn (self: *anyopaque) void,
        save_ssm_state: *const fn (self: *anyopaque, allocator: std.mem.Allocator) ?[]u8,
        restore_ssm_state: *const fn (self: *anyopaque, snapshot: []const u8) void,
    };

    pub fn from(comptime T: type, ptr: *T) Model {
        const vtable = comptime genVTable(T);
        return .{ .ptr = ptr, .vtable = vtable };
    }

    fn genVTable(comptime T: type) *const VTable {
        return &comptime .{
            .forward = @ptrCast(&struct {
                fn call(self: *T, token_id: u32) ForwardError!u32 {
                    return self.forward(token_id);
                }
            }.call),
            .prefill = @ptrCast(&struct {
                fn call(self: *T, token_ids: []const u32) ForwardError!u32 {
                    return self.prefill(token_ids);
                }
            }.call),
            .forward_tree = @ptrCast(&struct {
                fn call(self: *T, token_ids: []const u32, position_ids: []const u32, ancestor_masks: [*]const [8]u64, n_nodes: u32) ForwardError!void {
                    if (comptime @hasDecl(T, "forwardTree"))
                        return self.forwardTree(token_ids, position_ids, ancestor_masks, n_nodes);
                    return error.MissingTensor;
                }
            }.call),
            .tree_logits = @ptrCast(&struct {
                fn call(self: *T, node_i: u32) u32 {
                    if (comptime @hasDecl(T, "treeLogits"))
                        return self.treeLogits(node_i);
                    return 0;
                }
            }.call),
            .reset_cache = @ptrCast(&struct {
                fn call(self: *T) void {
                    self.resetCache();
                }
            }.call),
            .cancel = @ptrCast(&struct {
                fn call(self: *T) void {
                    self.cancel();
                }
            }.call),
            .get_eos_id = @ptrCast(&struct {
                fn call(self: *T) u32 {
                    return self.eos_token_id;
                }
            }.call),
            .get_vocab_size = @ptrCast(&struct {
                fn call(self: *T) u32 {
                    return self.vocab_size;
                }
            }.call),
            .get_n_layers = @ptrCast(&struct {
                fn call(self: *T) u32 {
                    return self.n_layers;
                }
            }.call),
            .get_n_embd = @ptrCast(&struct {
                fn call(self: *T) u32 {
                    return self.n_embd;
                }
            }.call),
            .get_n_head = @ptrCast(&struct {
                fn call(self: *T) u32 {
                    return self.n_head;
                }
            }.call),
            .get_n_head_kv = @ptrCast(&struct {
                fn call(self: *T) u32 {
                    return self.n_head_kv;
                }
            }.call),
            .get_logits = @ptrCast(&struct {
                fn call(self: *T) []f32 {
                    return self.logits_buf;
                }
            }.call),
            .get_block_table = @ptrCast(&struct {
                fn call(self: *T) []const u32 {
                    return self.getBlockTable();
                }
            }.call),
            .get_kv_seq_len = @ptrCast(&struct {
                fn call(self: *T) usize {
                    return self.kv_seq_len;
                }
            }.call),
            .set_kv_seq_len = @ptrCast(&struct {
                fn call(self: *T, len: usize) void {
                    self.kv_seq_len = len;
                }
            }.call),
            .set_layer_skip = @ptrCast(&struct {
                fn call(self: *T, start: u32, end: u32) void {
                    if (comptime @hasField(T, "layer_skip_start")) {
                        self.layer_skip_start = start;
                        self.layer_skip_end = end;
                    }
                }
            }.call),
            .set_image_embeddings = @ptrCast(&struct {
                fn call(self: *T, embeddings: ?[]const f32, n_tokens: u32, pad_token_id: u32) void {
                    if (comptime @hasField(T, "image_embeddings")) {
                        self.image_embeddings = embeddings;
                        self.n_visual_tokens = n_tokens;
                        if (comptime @hasField(T, "image_pad_token_id")) {
                            self.image_pad_token_id = pad_token_id;
                        }
                        if (comptime @hasField(T, "visual_token_idx")) {
                            self.visual_token_idx = 0;
                        }
                    }
                }
            }.call),
            .set_thread_context = @ptrCast(&struct {
                fn call(self: *T) void {
                    self.be.setThreadContext();
                }
            }.call),
            .save_ssm_state = @ptrCast(&struct {
                fn call(self: *T, allocator: std.mem.Allocator) ?[]u8 {
                    if (comptime @hasDecl(T, "saveSsmState"))
                        return self.saveSsmState(allocator) catch null;
                    return null;
                }
            }.call),
            .restore_ssm_state = @ptrCast(&struct {
                fn call(self: *T, snapshot: []const u8) void {
                    if (comptime @hasDecl(T, "restoreSsmState"))
                        self.restoreSsmState(snapshot);
                }
            }.call),
        };
    }

    pub fn forward(self: Model, token_id: u32) ForwardError!u32 {
        return self.vtable.forward(self.ptr, token_id);
    }

    pub fn prefill(self: Model, token_ids: []const u32) ForwardError!u32 {
        return self.vtable.prefill(self.ptr, token_ids);
    }

    pub fn forwardTree(self: Model, token_ids: []const u32, position_ids: []const u32, ancestor_masks: [*]const [8]u64, n_nodes: u32) ForwardError!void {
        return self.vtable.forward_tree(self.ptr, token_ids, position_ids, ancestor_masks, n_nodes);
    }

    pub fn treeLogits(self: Model, node_i: u32) u32 {
        return self.vtable.tree_logits(self.ptr, node_i);
    }

    pub fn getLogits(self: Model) []f32 {
        return self.vtable.get_logits(self.ptr);
    }

    pub fn resetCache(self: Model) void {
        self.vtable.reset_cache(self.ptr);
    }

    pub fn setThreadContext(self: Model) void {
        self.vtable.set_thread_context(self.ptr);
    }

    pub fn saveSsmState(self: Model, allocator: std.mem.Allocator) ?[]u8 {
        return self.vtable.save_ssm_state(self.ptr, allocator);
    }

    pub fn restoreSsmState(self: Model, snapshot: []const u8) void {
        self.vtable.restore_ssm_state(self.ptr, snapshot);
    }

    pub fn cancel(self: Model) void {
        self.vtable.cancel(self.ptr);
    }

    pub fn eosId(self: Model) u32 {
        return self.vtable.get_eos_id(self.ptr);
    }

    pub fn vocabSize(self: Model) u32 {
        return self.vtable.get_vocab_size(self.ptr);
    }

    pub fn nLayers(self: Model) u32 {
        return self.vtable.get_n_layers(self.ptr);
    }

    pub fn nEmbd(self: Model) u32 {
        return self.vtable.get_n_embd(self.ptr);
    }

    pub fn nHead(self: Model) u32 {
        return self.vtable.get_n_head(self.ptr);
    }

    pub fn nHeadKv(self: Model) u32 {
        return self.vtable.get_n_head_kv(self.ptr);
    }

    pub fn getBlockTable(self: Model) []const u32 {
        return self.vtable.get_block_table(self.ptr);
    }

    pub fn kvSeqLen(self: Model) usize {
        return self.vtable.get_kv_seq_len(self.ptr);
    }

    pub fn setKvSeqLen(self: Model, len: usize) void {
        self.vtable.set_kv_seq_len(self.ptr, len);
    }

    pub fn setLayerSkip(self: Model, start: u32, end: u32) void {
        self.vtable.set_layer_skip(self.ptr, start, end);
    }

    pub fn setImageEmbeddings(self: Model, embeddings: ?[]const f32, n_tokens: u32, pad_token_id: u32) void {
        self.vtable.set_image_embeddings(self.ptr, embeddings, n_tokens, pad_token_id);
    }
};

pub inline fn resetInferenceState(kv_seq_len: *usize, cancelled: *std.atomic.Value(bool)) void {
    kv_seq_len.* = 0;
    cancelled.store(false, .release);
}

pub fn expertWeightStride(t: format_mod.TensorInfo) usize {
    std.debug.assert(t.n_dims >= 3);
    if (t.dtype == .nvfp4) {
        return @as(usize, @intCast(t.dims[0])) * @as(usize, @intCast(t.dims[1]));
    }
    const elems: usize = @as(usize, @intCast(t.dims[0])) * @as(usize, @intCast(t.dims[1]));
    return backend_mod.weightBytes(t.dtype, 1, elems);
}

pub fn expertStride(t: format_mod.TensorInfo) usize {
    if (t.dtype == .mlx_q) {
        std.debug.assert(t.n_dims >= 3);
        return @as(usize, @intCast(t.dims[1])) * @as(usize, @intCast(t.dims[2])) * @sizeOf(u32);
    }
    return expertWeightStride(t);
}

pub fn mlxGemv(be: backend_mod.Backend, fmt: format_mod.Format, x: [*]const f32, t: format_mod.TensorInfo, y: [*]f32, n: usize, k: usize) bool {
    if (t.dtype != .mlx_q) return false;
    const wi = std.mem.lastIndexOf(u8, t.name, ".weight") orelse return false;
    var sbuf: [tensor_name_buf_size]u8 = undefined;
    var bbuf: [tensor_name_buf_size]u8 = undefined;
    const prefix = t.name[0..wi];
    const s_name = std.fmt.bufPrint(&sbuf, "{s}.scales", .{prefix}) catch return false;
    const st = fmt.getTensor(s_name) orelse return false;

    if (st.dtype == .unknown) {
        be.gemvMxfp4St(x, t.data_ptr, st.data_ptr, y, n, k);
    } else {
        const b_name = std.fmt.bufPrint(&bbuf, "{s}.biases", .{prefix}) catch return false;
        const bt = fmt.getTensor(b_name) orelse return false;
        const bits: u32 = if (t.n_dims >= 2 and k > 0)
            @intCast(@as(u64, t.dims[t.n_dims - 1]) * bits_per_u32_word / @as(u64, @intCast(k)))
        else
            fmt.getMetaU32("bits") orelse default_mlx_bits;
        be.gemvMlxQ(x, t.data_ptr, st.data_ptr, bt.data_ptr, y, n, k, bits);
    }
    return true;
}

pub const MlxCompanion = struct { scales: [*]const u8, biases: [*]const u8, bits: u32 };

pub fn findMlxCompanion(fmt: format_mod.Format, t: format_mod.TensorInfo, k: usize) ?MlxCompanion {
    if (t.dtype != .mlx_q) return null;
    const wi = std.mem.lastIndexOf(u8, t.name, ".weight") orelse return null;
    var sbuf: [tensor_name_buf_size]u8 = undefined;
    var bbuf: [tensor_name_buf_size]u8 = undefined;
    const prefix = t.name[0..wi];
    const s_name = std.fmt.bufPrint(&sbuf, "{s}.scales", .{prefix}) catch return null;
    const st = fmt.getTensor(s_name) orelse return null;
    if (st.dtype == .unknown) return null;
    const b_name = std.fmt.bufPrint(&bbuf, "{s}.biases", .{prefix}) catch return null;
    const bt = fmt.getTensor(b_name) orelse return null;
    const bits: u32 = if (t.n_dims >= 2 and k > 0)
        @intCast(@as(u64, t.dims[t.n_dims - 1]) * bits_per_u32_word / @as(u64, @intCast(k)))
    else
        fmt.getMetaU32("bits") orelse default_mlx_bits;
    return .{ .scales = st.data_ptr, .biases = bt.data_ptr, .bits = bits };
}

pub fn dispatchGemv(be: backend_mod.Backend, fmt: format_mod.Format, x: [*]const f32, t: format_mod.TensorInfo, y: [*]f32, n: usize, k: usize) void {
    if (mlxGemv(be, fmt, x, t, y, n, k)) return;
    if (t.dtype == .nvfp4) {
        var name_buf: [tensor_name_buf_size]u8 = undefined;
        const dot_pos = std.mem.lastIndexOfScalar(u8, t.name, '.') orelse {
            be.gemv(x, .{ .data = t.data_ptr, .dtype = t.dtype }, y, n, k);
            return;
        };
        const s_name = std.fmt.bufPrint(&name_buf, "{s}.scales", .{t.name[0..dot_pos]}) catch {
            be.gemv(x, .{ .data = t.data_ptr, .dtype = t.dtype }, y, n, k);
            return;
        };
        if (fmt.getTensor(s_name)) |scales| {
            be.gemvNvfp4St(x, t.data_ptr, scales.data_ptr, y, n, k);
            be.sync();
            const gs_name = std.fmt.bufPrint(&name_buf, "{s}.global_scale", .{t.name[0..dot_pos]}) catch "";
            if (gs_name.len > 0) {
                if (fmt.getTensor(gs_name)) |gs_t| {
                    const gs = @as(*const f32, @ptrCast(@alignCast(gs_t.data_ptr))).*;
                    if (gs != 1.0 and gs != 0.0) {
                        const inv = 1.0 / gs;
                        var yi: usize = 0;
                        while (yi < n) : (yi += 1) {
                            y[yi] *= inv;
                        }
                    }
                }
            }
        } else {
            be.gemv(x, .{ .data = t.data_ptr, .dtype = t.dtype }, y, n, k);
        }
        return;
    }
    if (t.dtype == .gptq) {
        const base_name = blk: {
            if (std.mem.endsWith(u8, t.name, ".qweight")) {
                break :blk t.name[0 .. t.name.len - ".qweight".len];
            }
            break :blk t.name[0..(std.mem.lastIndexOfScalar(u8, t.name, '.') orelse t.name.len)];
        };
        var s_buf: [tensor_name_buf_size]u8 = undefined;
        var z_buf: [tensor_name_buf_size]u8 = undefined;
        const s_name = std.fmt.bufPrint(&s_buf, "{s}.scales", .{base_name}) catch "";
        const z_name = std.fmt.bufPrint(&z_buf, "{s}.qzeros", .{base_name}) catch "";
        const scales_t = if (s_name.len > 0) fmt.getTensor(s_name) else null;
        const zeros_t = if (z_name.len > 0) fmt.getTensor(z_name) else null;
        if (scales_t) |st| {
            const group_size = fmt.getMetaU32("group_size") orelse 128;
            const zeros_ptr: [*]const u32 = if (zeros_t) |zt|
                @ptrCast(@alignCast(zt.data_ptr))
            else
                @ptrCast(@alignCast(st.data_ptr));
            be.gemvGptq(
                x,
                @ptrCast(@alignCast(t.data_ptr)),
                @ptrCast(@alignCast(st.data_ptr)),
                zeros_ptr,
                y,
                n,
                k,
                group_size,
            );
            return;
        }
    }
    be.gemv(x, .{ .data = t.data_ptr, .dtype = t.dtype }, y, n, k);
}

pub inline fn signalCancel(cancelled: *std.atomic.Value(bool)) void {
    cancelled.store(true, .release);
}

pub fn ensureKvBlock(self: anytype) !void {
    const bs: usize = if (self.tiered_cache) |tc| tc.block_size else self.paged_cache.block_size;
    const current_blocks = self.seq_table.block_table[0].len;
    const needed_blocks = (self.kv_seq_len + 1 + bs - 1) / bs;
    if (needed_blocks > current_blocks) {
        if (self.tiered_block_allocator) |*ta| {
            try ta.appendBlock(&self.seq_table);
        } else {
            try self.block_allocator.appendBlock(&self.seq_table);
        }
    }
}

pub fn resetKvCache(self: anytype) void {
    if (self.tiered_block_allocator) |*ta| {
        ta.freeSeqTable(&self.seq_table);
        self.seq_table = ta.allocateSeqTable(self.n_layers) catch return;
        ta.appendBlock(&self.seq_table) catch return;
    } else {
        self.block_allocator.freeSeqTable(&self.seq_table);
        self.seq_table = self.block_allocator.allocateSeqTable(self.n_layers) catch return;
        self.block_allocator.appendBlock(&self.seq_table) catch return;
    }
    resetInferenceState(&self.kv_seq_len, &self.cancelled);
}

pub const ModelStorage = union(enum) {
    gemma3: Gemma3Model,
    gemma4: Gemma4Model,
    qwen35: Qwen35Model,
    gpt_oss: GptOssModel,
    nemotron_h: NemotronHModel,
    nemotron_nano: NemotronNanoModel,
    glm4: Glm4Model,

    pub fn initFromArch(arch: Arch, allocator: std.mem.Allocator, fmt: format_mod.Format, be: backend_mod.Backend, ctx_size: u32, kv_type_k: KvQuantType, kv_type_v: KvQuantType, kv_boundary_v: u32, kv_eviction_budget: u32, tiered_cache: ?*TieredKvCache, tp_rank: u32, tp_degree: u32) !ModelStorage {
        switch (arch) {
            inline .gemma3, .gemma4, .qwen35, .gpt_oss, .nemotron_h, .nemotron_nano, .glm4 => |a| {
                if (comptime !a.isEnabled()) unreachable;
                const M = comptime modelType(a);
                var mdl = try M.init(allocator, fmt, be, ctx_size, kv_type_k, kv_type_v, tiered_cache);
                if (comptime @hasField(M, "kv_boundary_v")) {
                    mdl.kv_boundary_v = kv_boundary_v;
                }
                if (comptime @hasField(M, "kv_eviction_budget")) {
                    mdl.kv_eviction_budget = kv_eviction_budget;
                }
                if (comptime @hasField(M, "tp_rank")) {
                    mdl.tp_rank = tp_rank;
                    mdl.tp_degree = tp_degree;
                }
                return @unionInit(ModelStorage, @tagName(a), mdl);
            },
        }
    }

    fn modelType(comptime a: Arch) type {
        return switch (a) {
            .gemma3 => Gemma3Model,
            .gemma4 => Gemma4Model,
            .qwen35 => Qwen35Model,
            .gpt_oss => GptOssModel,
            .nemotron_h => NemotronHModel,
            .nemotron_nano => NemotronNanoModel,
            .glm4 => Glm4Model,
        };
    }

    pub fn model(self: *ModelStorage) Model {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) == void) unreachable;
                return Model.from(@TypeOf(m.*), m);
            },
        }
    }

    pub fn deinit(self: *ModelStorage) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) m.deinit();
            },
        }
    }

    pub fn setPool(self: *ModelStorage, pool: ?*ThreadPool) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasField(@TypeOf(m.*), "pool")) m.pool = pool;
                }
            },
        }
    }

    pub fn setTpRowShardBuf(self: *ModelStorage, buf: []u8) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasField(@TypeOf(m.*), "tp_row_shard_buf")) m.tp_row_shard_buf = buf;
                }
            },
        }
    }

    pub fn setTpTransport(self: *ModelStorage, transport: *@import("../parallel/transport.zig").Transport) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasField(@TypeOf(m.*), "tp_transport")) m.tp_transport = transport;
                }
            },
        }
    }

    pub fn sendKvCache(self: *ModelStorage, transport: *@import("../parallel/transport.zig").Transport) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasDecl(@TypeOf(m.*), "sendKvCache")) m.sendKvCache(transport);
                }
            },
        }
    }

    pub fn recvKvCache(self: *ModelStorage, transport: *@import("../parallel/transport.zig").Transport) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasDecl(@TypeOf(m.*), "recvKvCache")) m.recvKvCache(transport);
                }
            },
        }
    }

    pub fn setPpConfig(self: *ModelStorage, rank: u32, degree: u32, transport: ?*@import("../parallel/transport.zig").Transport) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasField(@TypeOf(m.*), "pp_rank")) {
                        m.pp_rank = rank;
                        m.pp_degree = degree;
                        m.pp_transport = transport;
                    }
                }
            },
        }
    }

    pub fn fixBlockAllocator(self: *ModelStorage) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasField(@TypeOf(m.*), "block_allocator")) {
                        m.block_allocator.setCachePtr(&m.paged_cache);
                    }
                }
            },
        }
    }

    pub fn setChunkSize(self: *ModelStorage, size: u32) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasField(@TypeOf(m.*), "chunk_size")) m.chunk_size = size;
                }
            },
        }
    }

    pub fn setMegakernel(self: *ModelStorage, enabled: bool) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasField(@TypeOf(m.*), "megakernel_enabled")) m.megakernel_enabled = enabled;
                }
            },
        }
    }

    const TriCalibration = @import("../ops/kv_evict.zig").TriCalibration;

    pub fn setTriCalibration(self: *ModelStorage, cals: []const TriCalibration) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasField(@TypeOf(m.*), "tri_calibrations")) {
                        m.tri_calibrations = cals;
                    }
                }
            },
        }
    }

    pub fn enableProfiling(self: *ModelStorage) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasField(@TypeOf(m.*), "perf")) m.perf.enabled = true;
                }
            },
        }
    }

    pub fn reportPerf(self: *ModelStorage) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasField(@TypeOf(m.*), "perf")) m.perf.report();
                }
            },
        }
    }
};

const Gemma3Model = if (build_options.enable_gemma3) @import("gemma3.zig").Gemma3Model else void;
const Gemma4Model = if (build_options.enable_gemma4) @import("gemma4.zig").Gemma4Model else void;
const Qwen35Model = if (build_options.enable_qwen35) @import("qwen35.zig").Qwen35Model else void;
const GptOssModel = if (build_options.enable_gpt_oss) @import("gpt_oss.zig").GptOssModel else void;
const NemotronHModel = if (build_options.enable_nemotron_h) @import("nemotron_h.zig").NemotronHModel else void;
const Glm4Model = if (build_options.enable_glm4) @import("glm4.zig").Glm4Model else void;
const NemotronNanoModel = if (build_options.enable_nemotron_nano) @import("nemotron_nano.zig").NemotronNanoModel else void;

test "expertWeightStride f32 2x2 layout" {
    const t = format_mod.TensorInfo{
        .name = "test",
        .n_dims = 3,
        .dims = .{ 4, 4, 2, 0 },
        .dtype = .f32,
        .data_ptr = undefined,
    };
    try std.testing.expectEqual(@as(usize, 64), expertWeightStride(t));
}
