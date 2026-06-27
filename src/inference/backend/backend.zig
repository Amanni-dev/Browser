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
const build_options = @import("build_options");
const ThreadPool = @import("../thread_pool.zig").ThreadPool;
const quant_ops = @import("../ops/quant.zig");

pub const TensorData = struct {
    data: [*]const u8,
    dtype: DType,
};

pub const GemvOp = struct {
    w: TensorData,
    y: [*]f32,
    n: usize,
    mlx_scales: ?[*]const u8 = null,
    mlx_biases: ?[*]const u8 = null,
    mlx_bits: u32 = 0,
};

pub const DType = @import("../format/format.zig").DType;

pub const KvQuantType = @import("../ops/kv_quant.zig").KvQuantType;

pub const PagedKvView = @import("../kvcache/manager.zig").PagedKvView;

pub const DeltaNetParams = struct {
    conv_ch: u32,
    d_conv: u32,
    d_inner: u32,
    num_k_heads: u32,
    head_k_dim: u32,
    num_v_heads: u32,
    head_v_dim: u32,
    q_scale: f32,
    rms_eps: f32,
    kqv_order: bool = false,
};

pub const BackendInfo = struct {
    name: []const u8 = "CPU",

    device_name: []const u8 = "",

    lib_name: []const u8 = "",

    n_gpu_kernels: u32 = 0,

    kernel_type: []const u8 = "",

    total_mem: usize = 0,

    avail_mem: usize = 0,

    is_uma: bool = false,

    compute_cap: []const u8 = "",

    driver_version: []const u8 = "",

    os_version: []const u8 = "",

    n_threads: u32 = 0,

    system_mem: usize = 0,

    system_avail: usize = 0,

    l1_cache: usize = 0,
    l2_cache: usize = 0,
    l3_cache: usize = 0,

    arch: []const u8 = @tagName(builtin.cpu.arch),

    os: []const u8 = @tagName(builtin.os.tag),
};

pub const CacheSizes = struct { l1: usize = 0, l2: usize = 0, l3: usize = 0 };

pub const detectSystemMem = @import("cpu.zig").detectSystemMem;

pub const detectCacheSizes = @import("cpu.zig").detectCacheSizes;

pub const detectAvailMem = @import("cpu.zig").detectAvailMem;

pub const detectOsVersion = @import("cpu.zig").detectOsVersion;

pub const CpuSdpa = struct {
    const kernel = @import("kernels/cpu/sdpa.zig");
    pub const sdpaQuantHead = kernel.sdpaQuantHead;
    pub const sdpaQuantHeadWithStats = kernel.sdpaQuantHeadWithStats;
    pub const sdpaQuantHeads = kernel.sdpaQuantHeads;
};

pub const buf_cache_initial_capacity: usize = 512;

pub const quant_block_elems: usize = quant_ops.quant_block_elems;
pub const quant_super_block_elems: usize = 256;
pub const nvfp4_block_elems: usize = 16;

pub const f32_elem_bytes: usize = 4;
pub const f16_elem_bytes: usize = 2;
pub const q4_0_block_bytes: usize = quant_ops.q4_0_block_bytes;
pub const q4_1_block_bytes: usize = 20;
pub const q5_0_block_bytes: usize = 22;
pub const q8_0_block_bytes: usize = quant_ops.q8_0_block_bytes;
pub const q2_k_block_bytes: usize = 84;
pub const q3_k_block_bytes: usize = 110;
pub const q4_k_block_bytes: usize = 144;
pub const q5_k_block_bytes: usize = 176;
pub const q6_k_block_bytes: usize = 210;
pub const iq4_nl_block_bytes: usize = 18;
pub const iq4_xs_block_bytes: usize = 136;
pub const mxfp4_block_bytes: usize = 17;
pub const nvfp4_block_bytes: usize = 9;
pub const tq1_0_block_bytes: usize = 64;

pub fn weightBytes(dtype: DType, n: usize, k: usize) usize {
    const nb = (k + quant_block_elems - 1) / quant_block_elems;
    const nsb = (k + quant_super_block_elems - 1) / quant_super_block_elems;
    return switch (dtype) {
        .f32 => n * k * f32_elem_bytes,
        .f16, .bf16 => n * k * f16_elem_bytes,
        .fp8_e4m3, .fp8_e5m2 => n * k,
        .q8_0 => n * nb * q8_0_block_bytes,
        .q4_0 => n * nb * q4_0_block_bytes,
        .q4_1 => n * nb * q4_1_block_bytes,
        .q5_0 => n * nb * q5_0_block_bytes,
        .q4_k => n * nsb * q4_k_block_bytes,
        .q5_k => n * nsb * q5_k_block_bytes,
        .q6_k => n * nsb * q6_k_block_bytes,
        .mxfp4 => n * nb * mxfp4_block_bytes,
        .q2_k => n * nsb * q2_k_block_bytes,
        .q3_k => n * nsb * q3_k_block_bytes,
        .iq4_nl => n * nb * iq4_nl_block_bytes,
        .iq4_xs => n * nsb * iq4_xs_block_bytes,
        .tq1_0 => n * nsb * tq1_0_block_bytes,
        .nvfp4 => n * ((k + nvfp4_block_elems - 1) / nvfp4_block_elems) * nvfp4_block_bytes,
        .gptq => n * k / 2,
        .mlx_q, .unknown => n * k * 4,
    };
}

pub const NullBackend = struct {
    pub fn init(_: std.mem.Allocator, _: u32) error{BackendDisabled}!NullBackend {
        @compileError("this backend was disabled at build time");
    }

    pub fn allocKvSlice(_: *NullBackend, _: std.mem.Allocator, _: usize) error{OutOfMemory}![]u8 {
        unreachable;
    }

    pub fn freeKvSlice(_: *NullBackend, _: std.mem.Allocator, _: []u8) void {
        unreachable;
    }

    pub fn gemv(_: *NullBackend, _: [*]const f32, _: TensorData, _: [*]f32, _: usize, _: usize) void {
        unreachable;
    }

    pub fn rmsNorm(_: *NullBackend, _: [*]const f32, _: [*]const f32, _: [*]f32, _: usize, _: f32) void {
        unreachable;
    }

    pub fn silu(_: *NullBackend, _: [*]const f32, _: [*]f32, _: usize) void {
        unreachable;
    }

    pub fn gelu(_: *NullBackend, _: [*]const f32, _: [*]f32, _: usize) void {
        unreachable;
    }

    pub fn add(_: *NullBackend, _: [*]const f32, _: [*]const f32, _: [*]f32, _: usize) void {
        unreachable;
    }

    pub fn gemvT(_: *NullBackend, _: [*]const f32, _: [*]const u8, _: [*]f32, _: usize, _: usize) void {
        unreachable;
    }

    pub fn addScaled(_: *NullBackend, _: [*]const f32, _: [*]f32, _: f32, _: usize) void {
        unreachable;
    }

    pub fn addRmsNorm(_: *NullBackend, _: [*]f32, _: [*]const f32, _: [*]const f32, _: [*]f32, _: usize, _: f32) void {
        unreachable;
    }

    pub fn mul(_: *NullBackend, _: [*]const f32, _: [*]const f32, _: [*]f32, _: usize) void {
        unreachable;
    }

    pub fn softmax(_: *NullBackend, _: [*]f32, _: usize) void {
        unreachable;
    }

    pub fn rope(_: *NullBackend, _: [*]f32, _: usize, _: usize, _: usize, _: usize, _: f32) void {
        unreachable;
    }

    pub fn embLookup(_: *NullBackend, _: TensorData, _: u32, _: [*]f32, _: usize) void {
        unreachable;
    }

    pub fn l2Norm(_: *NullBackend, _: [*]f32, _: usize, _: f32) void {
        unreachable;
    }

    pub fn sigmoidMul(_: *NullBackend, _: [*]f32, _: [*]const f32, _: usize) void {
        unreachable;
    }

    pub fn siluMul(_: *NullBackend, _: [*]const f32, _: [*]const f32, _: [*]f32, _: usize) void {
        unreachable;
    }

    pub fn geluMul(_: *NullBackend, _: [*]const f32, _: [*]const f32, _: [*]f32, _: usize) void {
        unreachable;
    }

    pub fn rmsNormMulti(_: *NullBackend, _: [*]f32, _: [*]const f32, _: usize, _: usize, _: f32) void {
        unreachable;
    }

    pub fn deinterleave(_: *NullBackend, _: [*]const f32, _: [*]f32, _: [*]f32, _: usize, _: usize) void {
        unreachable;
    }

    pub fn splitQGate(_: *NullBackend, _: [*]const f32, _: [*]f32, _: [*]f32, _: usize, _: usize) void {
        unreachable;
    }

    pub fn sync(_: *NullBackend) void {
        unreachable;
    }

    pub fn sdpa(_: *NullBackend, _: [*]const f32, _: []u8, _: []u8, _: [*]const f32, _: [*]const f32, _: [*]f32, _: usize, _: usize, _: usize, _: usize, _: f32, _: KvQuantType, _: KvQuantType) void {
        unreachable;
    }

    pub fn sdpaWithStats(_: *NullBackend, _: [*]const f32, _: []u8, _: []u8, _: [*]const f32, _: [*]const f32, _: [*]f32, _: [*]f32, _: [*]f32, _: usize, _: usize, _: usize, _: usize, _: f32, _: KvQuantType, _: KvQuantType) void {
        unreachable;
    }

    pub fn sdpaTree(_: *NullBackend, _: [*]const f32, _: [*]const u8, _: [*]const u8, _: [*]const f32, _: [*]const f32, _: [*]f32, _: [*]const [8]u64, _: usize, _: usize, _: usize, _: usize, _: u32, _: f32, _: KvQuantType, _: KvQuantType) void {
        unreachable;
    }

    pub fn sdpaPaged(_: *NullBackend, _: [*]const f32, _: PagedKvView, _: [*]const f32, _: [*]const f32, _: [*]f32, _: usize, _: usize, _: usize, _: f32, _: KvQuantType, _: KvQuantType) void {
        unreachable;
    }

    pub fn gemvGptq(_: *NullBackend, _: [*]const f32, _: [*]const u32, _: [*]const u16, _: [*]const u32, _: [*]f32, _: usize, _: usize, _: u32) void {
        unreachable;
    }

    pub fn gemvNvfp4St(_: *NullBackend, _: [*]const f32, _: [*]const u8, _: [*]const u8, _: [*]f32, _: usize, _: usize) void {
        unreachable;
    }

    pub fn gemvMlxQ(_: *NullBackend, _: [*]const f32, _: [*]const u8, _: [*]const u8, _: [*]const u8, _: [*]f32, _: usize, _: usize, _: u32) void {
        unreachable;
    }

    pub fn gemvMxfp4St(_: *NullBackend, _: [*]const f32, _: [*]const u8, _: [*]const u8, _: [*]f32, _: usize, _: usize) void {
        unreachable;
    }

    pub fn gemvMulti(_: *NullBackend, _: [*]const f32, _: []const GemvOp, _: usize) void {
        unreachable;
    }

    pub fn gemm(_: *NullBackend, _: [*]const f32, _: TensorData, _: [*]f32, _: usize, _: usize, _: usize) void {
        unreachable;
    }

    pub fn rmsNormBatched(_: *NullBackend, _: [*]const f32, _: [*]const f32, _: [*]f32, _: usize, _: usize, _: f32) void {
        unreachable;
    }

    pub fn ropeBatched(_: *NullBackend, _: [*]f32, _: [*]const u32, _: usize, _: usize, _: usize, _: usize, _: f32) void {
        unreachable;
    }

    pub fn sdpaPrefill(_: *NullBackend, _: [*]const f32, _: [*]const f32, _: [*]const f32, _: []u8, _: []u8, _: [*]f32, _: usize, _: usize, _: usize, _: usize, _: usize, _: f32, _: KvQuantType, _: KvQuantType) void {
        unreachable;
    }

    pub fn deltaNet(_: *NullBackend, _: [*]const f32, _: [*]f32, _: [*]const f32, _: [*]const f32, _: [*]const f32, _: [*]f32, _: [*]f32, _: []f32, _: [*]const f32, _: [*]const f32, _: [*]const f32, _: [*]const f32, _: DeltaNetParams) void {
        unreachable;
    }

    pub fn beginBatch(_: *NullBackend) void {
        unreachable;
    }

    pub fn endBatch(_: *NullBackend) void {
        unreachable;
    }

    pub fn backendInfo(_: *const NullBackend) BackendInfo {
        unreachable;
    }
};

pub const CpuBackend = if (build_options.enable_cpu)
    @import("cpu.zig").CpuBackend
else
    NullBackend;

pub const MetalBackend = if (build_options.enable_metal and builtin.os.tag == .macos)
    @import("metal.zig").MetalBackend
else
    NullBackend;

pub const VulkanBackend = if (build_options.enable_vulkan)
    @import("vulkan.zig").VulkanBackend
else
    NullBackend;

pub const CudaBackend = if (build_options.enable_cuda)
    @import("cuda.zig").CudaBackend
else
    NullBackend;

pub const RocmBackend = if (build_options.enable_rocm)
    @import("rocm.zig").RocmBackend
else
    NullBackend;

pub const WebGpuBackend = if (build_options.enable_webgpu)
    @import("webgpu.zig").WebGpuBackend
else
    NullBackend;

pub const Backend = union(enum) {
    cpu: *CpuBackend,
    metal: *MetalBackend,
    vulkan: *VulkanBackend,
    cuda: *CudaBackend,
    rocm: *RocmBackend,
    webgpu: *WebGpuBackend,

    pub inline fn allocKvSlice(self: Backend, allocator: std.mem.Allocator, n: usize) error{OutOfMemory}![]u8 {
        switch (self) {
            inline else => |be| return be.allocKvSlice(allocator, n),
        }
    }

    pub inline fn freeKvSlice(self: Backend, allocator: std.mem.Allocator, slice: []u8) void {
        switch (self) {
            inline else => |be| be.freeKvSlice(allocator, slice),
        }
    }

    pub inline fn gemv(self: Backend, x: [*]const f32, w: TensorData, y: [*]f32, n: usize, k: usize) void {
        switch (self) {
            inline else => |be| be.gemv(x, w, y, n, k),
        }
    }

    pub inline fn gemm(self: Backend, x: [*]const f32, w: TensorData, y: [*]f32, n_tok: usize, n_out: usize, n_in: usize) void {
        switch (self) {
            inline else => |be| be.gemm(x, w, y, n_tok, n_out, n_in),
        }
    }

    pub inline fn rmsNormBatched(self: Backend, input: [*]const f32, weight: [*]const f32, output: [*]f32, n_tok: usize, dim: usize, eps: f32) void {
        switch (self) {
            inline else => |be| be.rmsNormBatched(input, weight, output, n_tok, dim, eps),
        }
    }

    pub inline fn ropeBatched(self: Backend, x: [*]f32, positions: [*]const u32, n_tok: usize, n_heads: usize, head_dim: usize, rope_dim: usize, theta: f32) void {
        switch (self) {
            inline else => |be| be.ropeBatched(x, positions, n_tok, n_heads, head_dim, rope_dim, theta),
        }
    }

    pub inline fn sdpaPrefill(self: Backend, q: [*]const f32, k: [*]const f32, v: [*]const f32, kv_keys: []u8, kv_values: []u8, output: [*]f32, nh: usize, nkv: usize, hd: usize, prev_len: usize, n_tok: usize, scale: f32, kv_type_k: KvQuantType, kv_type_v: KvQuantType) void {
        switch (self) {
            inline else => |be| be.sdpaPrefill(q, k, v, kv_keys, kv_values, output, nh, nkv, hd, prev_len, n_tok, scale, kv_type_k, kv_type_v),
        }
    }

    pub inline fn rmsNorm(self: Backend, input: [*]const f32, weight: [*]const f32, output: [*]f32, n: usize, eps: f32) void {
        switch (self) {
            inline else => |be| be.rmsNorm(input, weight, output, n, eps),
        }
    }

    pub inline fn silu(self: Backend, input: [*]const f32, output: [*]f32, n: usize) void {
        switch (self) {
            inline else => |be| be.silu(input, output, n),
        }
    }

    pub inline fn gelu(self: Backend, input: [*]const f32, output: [*]f32, n: usize) void {
        switch (self) {
            inline else => |be| be.gelu(input, output, n),
        }
    }

    pub inline fn add(self: Backend, a: [*]const f32, b: [*]const f32, output: [*]f32, n: usize) void {
        switch (self) {
            inline else => |be| be.add(a, b, output, n),
        }
    }

    pub inline fn gemvT(self: Backend, x: [*]const f32, w: [*]const u8, y: [*]f32, out_dim: usize, in_dim: usize) void {
        switch (self) {
            inline else => |be| be.gemvT(x, w, y, out_dim, in_dim),
        }
    }

    pub inline fn addScaled(self: Backend, src: [*]const f32, dst: [*]f32, scale: f32, n: usize) void {
        switch (self) {
            inline else => |be| be.addScaled(src, dst, scale, n),
        }
    }

    pub inline fn addRmsNorm(self: Backend, a: [*]f32, b: [*]const f32, weight: [*]const f32, output: [*]f32, n: usize, eps: f32) void {
        switch (self) {
            inline else => |be| be.addRmsNorm(a, b, weight, output, n, eps),
        }
    }

    pub inline fn mul(self: Backend, a: [*]const f32, b: [*]const f32, output: [*]f32, n: usize) void {
        switch (self) {
            inline else => |be| be.mul(a, b, output, n),
        }
    }

    pub inline fn softmax(self: Backend, data: [*]f32, n: usize) void {
        switch (self) {
            inline else => |be| be.softmax(data, n),
        }
    }

    pub inline fn rope(self: Backend, x: [*]f32, pos: usize, n_heads: usize, head_dim: usize, rope_dim: usize, theta: f32) void {
        switch (self) {
            inline else => |be| be.rope(x, pos, n_heads, head_dim, rope_dim, theta),
        }
    }

    pub inline fn embLookup(self: Backend, table: TensorData, token_id: u32, output: [*]f32, dim: usize) void {
        switch (self) {
            inline else => |be| be.embLookup(table, token_id, output, dim),
        }
    }

    pub inline fn l2Norm(self: Backend, x: [*]f32, n: usize, eps: f32) void {
        switch (self) {
            inline else => |be| be.l2Norm(x, n, eps),
        }
    }

    pub inline fn sigmoidMul(self: Backend, data: [*]f32, gate: [*]const f32, n: usize) void {
        switch (self) {
            inline else => |be| be.sigmoidMul(data, gate, n),
        }
    }

    pub inline fn deinterleave(self: Backend, input: [*]const f32, out_a: [*]f32, out_b: [*]f32, stride: usize, n_pairs: usize) void {
        switch (self) {
            inline else => |be| be.deinterleave(input, out_a, out_b, stride, n_pairs),
        }
    }

    pub inline fn splitQGate(self: Backend, qg: [*]const f32, q_out: [*]f32, g_out: [*]f32, hd: usize, nh: usize) void {
        switch (self) {
            inline else => |be| be.splitQGate(qg, q_out, g_out, hd, nh),
        }
    }

    pub inline fn siluMul(self: Backend, a: [*]const f32, b: [*]const f32, out: [*]f32, n: usize) void {
        switch (self) {
            inline else => |be| be.siluMul(a, b, out, n),
        }
    }

    pub inline fn geluMul(self: Backend, a: [*]const f32, b: [*]const f32, out: [*]f32, n: usize) void {
        switch (self) {
            inline else => |be| be.geluMul(a, b, out, n),
        }
    }

    pub inline fn rmsNormMulti(self: Backend, data: [*]f32, weight: [*]const f32, n_heads: usize, head_dim: usize, eps: f32) void {
        switch (self) {
            inline else => |be| be.rmsNormMulti(data, weight, n_heads, head_dim, eps),
        }
    }

    pub inline fn sync(self: Backend) void {
        switch (self) {
            inline else => |be| be.sync(),
        }
    }

    pub inline fn sdpa(self: Backend, q: [*]const f32, keys: []u8, values: []u8, k_new: [*]const f32, v_new: [*]const f32, output: [*]f32, nh: usize, nkv: usize, hd: usize, seq_len: usize, scale: f32, kv_type_k: KvQuantType, kv_type_v: KvQuantType) void {
        switch (self) {
            inline else => |be| be.sdpa(q, keys, values, k_new, v_new, output, nh, nkv, hd, seq_len, scale, kv_type_k, kv_type_v),
        }
    }

    pub inline fn sdpaPaged(self: Backend, q: [*]const f32, kv_view: PagedKvView, k_new: [*]const f32, v_new: [*]const f32, output: [*]f32, nh: usize, nkv: usize, hd: usize, scale: f32, kv_type_k: KvQuantType, kv_type_v: KvQuantType) void {
        switch (self) {
            inline else => |be| be.sdpaPaged(q, kv_view, k_new, v_new, output, nh, nkv, hd, scale, kv_type_k, kv_type_v),
        }
    }

    pub inline fn sdpaWithStats(self: Backend, q: [*]const f32, keys: []u8, values: []u8, k_new: [*]const f32, v_new: [*]const f32, output: [*]f32, head_max: [*]f32, head_sum: [*]f32, nh: usize, nkv: usize, hd: usize, seq_len: usize, scale: f32, kv_type_k: KvQuantType, kv_type_v: KvQuantType) void {
        switch (self) {
            inline else => |be| be.sdpaWithStats(q, keys, values, k_new, v_new, output, head_max, head_sum, nh, nkv, hd, seq_len, scale, kv_type_k, kv_type_v),
        }
    }

    pub inline fn sdpaTree(self: Backend, q_all: [*]const f32, prefix_keys: [*]const u8, prefix_values: [*]const u8, tree_keys: [*]const f32, tree_values: [*]const f32, output: [*]f32, ancestor_masks: [*]const [8]u64, nh: usize, nkv: usize, hd: usize, prefix_len: usize, n_nodes: u32, scale: f32, kv_type_k: KvQuantType, kv_type_v: KvQuantType) void {
        switch (self) {
            inline else => |be| be.sdpaTree(q_all, prefix_keys, prefix_values, tree_keys, tree_values, output, ancestor_masks, nh, nkv, hd, prefix_len, n_nodes, scale, kv_type_k, kv_type_v),
        }
    }

    pub inline fn gemvMulti(self: Backend, x: [*]const f32, ops: []const GemvOp, k: usize) void {
        switch (self) {
            inline else => |be| be.gemvMulti(x, ops, k),
        }
    }

    pub inline fn deltaNet(self: Backend, conv_in: [*]const f32, conv_out: [*]f32, z_buf: [*]const f32, alpha_buf: [*]const f32, beta_buf: [*]const f32, output: [*]f32, conv_state: [*]f32, ssm_state: []f32, ssm_a: [*]const f32, dt_bias: [*]const f32, conv_w: [*]const f32, ssm_norm_w: [*]const f32, p: DeltaNetParams) void {
        switch (self) {
            inline else => |be| be.deltaNet(conv_in, conv_out, z_buf, alpha_buf, beta_buf, output, conv_state, ssm_state, ssm_a, dt_bias, conv_w, ssm_norm_w, p),
        }
    }

    pub inline fn gemvNvfp4St(self: Backend, x: [*]const f32, weight: [*]const u8, scale: [*]const u8, y: [*]f32, n: usize, k: usize) void {
        switch (self) {
            inline else => |be| be.gemvNvfp4St(x, weight, scale, y, n, k),
        }
    }

    pub inline fn gemvMlxQ(self: Backend, x: [*]const f32, weight: [*]const u8, scales: [*]const u8, biases: [*]const u8, y: [*]f32, n: usize, k: usize, bits: u32) void {
        switch (self) {
            inline else => |be| be.gemvMlxQ(x, weight, scales, biases, y, n, k, bits),
        }
    }

    pub inline fn gemvMxfp4St(self: Backend, x: [*]const f32, weight: [*]const u8, scale: [*]const u8, y: [*]f32, n: usize, k: usize) void {
        switch (self) {
            inline else => |be| be.gemvMxfp4St(x, weight, scale, y, n, k),
        }
    }

    pub inline fn gemvGptq(self: Backend, x: [*]const f32, qweight: [*]const u32, scales: [*]const u16, qzeros: [*]const u32, y: [*]f32, n: usize, k: usize, group_size: u32) void {
        switch (self) {
            inline else => |be| be.gemvGptq(x, qweight, scales, qzeros, y, n, k, group_size),
        }
    }

    pub inline fn beginBatch(self: Backend) void {
        switch (self) {
            inline else => |be| be.beginBatch(),
        }
    }

    pub inline fn endBatch(self: Backend) void {
        switch (self) {
            inline else => |be| be.endBatch(),
        }
    }

    pub inline fn backendInfo(self: Backend) BackendInfo {
        switch (self) {
            inline else => |be| return be.backendInfo(),
        }
    }

    pub inline fn setThreadContext(self: Backend) void {
        switch (self) {
            inline else => |be| {
                if (comptime @hasDecl(@TypeOf(be.*), "setThreadContext")) {
                    be.setThreadContext();
                }
            },
        }
    }

    pub inline fn invalidateActivation(self: Backend, ptr: [*]f32) void {
        switch (self) {
            inline else => |be| {
                if (comptime @hasDecl(@TypeOf(be.*), "invalidateAct")) {
                    be.invalidateAct(ptr);
                }
            },
        }
    }

    pub inline fn getDevicePtr(self: Backend, ptr: anytype) u64 {
        return switch (self) {
            inline else => |be| {
                if (comptime @hasDecl(@TypeOf(be.*), "getDevicePtr"))
                    return be.getDevicePtr(ptr);
                return 0;
            },
        };
    }

    pub inline fn invalidateWeight(self: Backend, ptr: anytype) void {
        switch (self) {
            inline else => |be| {
                if (comptime @hasDecl(@TypeOf(be.*), "invalidateWeight")) {
                    be.invalidateWeight(ptr);
                }
            },
        }
    }

    pub inline fn allReduceAdd(self: Backend, dst: [*]f32, src: [*]const f32, n: usize) void {
        switch (self) {
            inline else => |be| {
                if (comptime @hasDecl(@TypeOf(be.*), "allReduceAdd")) {
                    be.allReduceAdd(dst, src, n);
                }
            },
        }
    }

    pub inline fn registerHostRegion(self: Backend, base: [*]const u8, size: usize) void {
        switch (self) {
            inline else => |be| {
                if (comptime @hasDecl(@TypeOf(be.*), "registerHostRegion")) {
                    be.registerHostRegion(base, size);
                }
            },
        }
    }
};

pub const BackendChoice = enum { auto, cpu, metal, vulkan, cuda, rocm, webgpu };

pub const BackendState = struct {
    cpu_be: CpuBackend = .{},
    metal_be: if (builtin.os.tag == .macos) MetalBackend else void = undefined,
    vulkan_be: VulkanBackend = undefined,
    cuda_be: CudaBackend = undefined,
    rocm_be: RocmBackend = undefined,
    webgpu_be: WebGpuBackend = undefined,
    pool: ?ThreadPool = null,
    be: Backend = undefined,
    name: []const u8 = "CPU",

    pub fn init(self: *BackendState, allocator: std.mem.Allocator, backend_choice: BackendChoice, io: std.Io, device_id: u32) void {
        const cpu_count = std.Thread.getCpuCount() catch 1;
        const n_workers = if (cpu_count > 1) cpu_count - 1 else 0;
        self.pool = ThreadPool.init(n_workers);
        self.pool.?.spawn(io);
        self.cpu_be.pool = &self.pool.?;
        self.be = blk: {
            switch (backend_choice) {
                .cpu => {
                    if (comptime build_options.enable_cpu) {
                        break :blk .{ .cpu = &self.cpu_be };
                    } else {
                        @panic("CPU backend disabled at build time");
                    }
                },
                .metal => {
                    if (comptime build_options.enable_metal and builtin.os.tag == .macos) {
                        self.metal_be = MetalBackend.init(allocator) catch |err| {
                            if (comptime build_options.enable_cpu) {
                                std.log.warn("Metal unavailable ({s}), falling back to CPU", .{@errorName(err)});
                                break :blk .{ .cpu = &self.cpu_be };
                            } else {
                                @panic("Metal unavailable and CPU backend disabled");
                            }
                        };
                        self.metal_be.pool = &self.pool.?;
                        self.name = "Metal";
                        break :blk .{ .metal = &self.metal_be };
                    } else {
                        if (comptime build_options.enable_cpu) {
                            std.log.warn("Metal not available on this platform", .{});
                            break :blk .{ .cpu = &self.cpu_be };
                        } else {
                            @panic("Metal not available and CPU backend disabled");
                        }
                    }
                },
                .vulkan => {
                    if (comptime build_options.enable_vulkan) {
                        self.vulkan_be = VulkanBackend.init(allocator, device_id) catch |err| {
                            if (comptime build_options.enable_cpu) {
                                std.log.warn("Vulkan unavailable ({s}), falling back to CPU", .{@errorName(err)});
                                break :blk .{ .cpu = &self.cpu_be };
                            } else {
                                @panic("Vulkan unavailable and CPU backend disabled");
                            }
                        };
                        self.name = "Vulkan";
                        break :blk .{ .vulkan = &self.vulkan_be };
                    } else {
                        @panic("Vulkan backend disabled at build time");
                    }
                },
                .cuda => {
                    if (comptime build_options.enable_cuda) {
                        self.cuda_be = CudaBackend.init(allocator, device_id) catch |err| {
                            if (comptime build_options.enable_cpu) {
                                std.log.warn("CUDA unavailable ({s}), falling back to CPU", .{@errorName(err)});
                                break :blk .{ .cpu = &self.cpu_be };
                            } else {
                                @panic("CUDA unavailable and CPU backend disabled");
                            }
                        };
                        self.name = "CUDA";
                        self.cuda_be.cpu.pool = &self.pool.?;
                        break :blk .{ .cuda = &self.cuda_be };
                    } else {
                        @panic("CUDA backend disabled at build time");
                    }
                },
                .rocm => {
                    if (comptime build_options.enable_rocm) {
                        self.rocm_be = RocmBackend.init(allocator, device_id) catch |err| {
                            if (comptime build_options.enable_cpu) {
                                std.log.warn("ROCm unavailable ({s}), falling back to CPU", .{@errorName(err)});
                                break :blk .{ .cpu = &self.cpu_be };
                            } else {
                                @panic("ROCm unavailable and CPU backend disabled");
                            }
                        };
                        self.name = "ROCm";
                        self.rocm_be.cpu.pool = &self.pool.?;
                        break :blk .{ .rocm = &self.rocm_be };
                    } else {
                        @panic("ROCm backend disabled at build time");
                    }
                },
                .webgpu => {
                    if (comptime build_options.enable_webgpu) {
                        self.webgpu_be = WebGpuBackend.init(allocator) catch |err| {
                            if (comptime build_options.enable_cpu) {
                                std.log.warn("WebGPU unavailable ({s}), falling back to CPU", .{@errorName(err)});
                                break :blk .{ .cpu = &self.cpu_be };
                            } else {
                                @panic("WebGPU unavailable and CPU backend disabled");
                            }
                        };
                        self.name = "WebGPU";
                        break :blk .{ .webgpu = &self.webgpu_be };
                    } else {
                        @panic("WebGPU backend disabled at build time");
                    }
                },
                .auto => {
                    if (comptime build_options.enable_metal and builtin.os.tag == .macos) {
                        self.metal_be = MetalBackend.init(allocator) catch {
                            if (comptime build_options.enable_cuda) {
                                self.cuda_be = CudaBackend.init(allocator, device_id) catch {
                                    if (comptime build_options.enable_vulkan) {
                                        self.vulkan_be = VulkanBackend.init(allocator, device_id) catch {
                                            if (comptime build_options.enable_cpu) break :blk .{ .cpu = &self.cpu_be } else @panic("All GPU backends failed and CPU disabled");
                                        };
                                        self.name = "Vulkan";
                                        break :blk .{ .vulkan = &self.vulkan_be };
                                    }
                                    if (comptime build_options.enable_cpu) break :blk .{ .cpu = &self.cpu_be } else @panic("CUDA failed, no other backends enabled");
                                };
                                self.name = "CUDA";
                                self.cuda_be.cpu.pool = &self.pool.?;
                                break :blk .{ .cuda = &self.cuda_be };
                            } else if (comptime build_options.enable_vulkan) {
                                self.vulkan_be = VulkanBackend.init(allocator, device_id) catch {
                                    if (comptime build_options.enable_cpu) break :blk .{ .cpu = &self.cpu_be } else @panic("Vulkan failed and CPU disabled");
                                };
                                self.name = "Vulkan";
                                break :blk .{ .vulkan = &self.vulkan_be };
                            } else if (comptime build_options.enable_cpu) {
                                break :blk .{ .cpu = &self.cpu_be };
                            } else {
                                @panic("No backends enabled");
                            }
                        };
                        self.metal_be.pool = &self.pool.?;
                        self.name = "Metal";
                        break :blk .{ .metal = &self.metal_be };
                    }
                    if (comptime build_options.enable_cuda) {
                        self.cuda_be = CudaBackend.init(allocator, device_id) catch {
                            if (comptime build_options.enable_rocm) {
                                self.rocm_be = RocmBackend.init(allocator, device_id) catch {
                                    if (comptime build_options.enable_vulkan) {
                                        self.vulkan_be = VulkanBackend.init(allocator, device_id) catch {
                                            if (comptime build_options.enable_cpu) break :blk .{ .cpu = &self.cpu_be } else @panic("All GPU backends failed and CPU disabled");
                                        };
                                        self.name = "Vulkan";
                                        break :blk .{ .vulkan = &self.vulkan_be };
                                    }
                                    if (comptime build_options.enable_cpu) break :blk .{ .cpu = &self.cpu_be } else @panic("All GPU backends failed and CPU disabled");
                                };
                                self.name = "ROCm";
                                self.rocm_be.cpu.pool = &self.pool.?;
                                break :blk .{ .rocm = &self.rocm_be };
                            }
                            if (comptime build_options.enable_vulkan) {
                                self.vulkan_be = VulkanBackend.init(allocator, device_id) catch {
                                    if (comptime build_options.enable_cpu) break :blk .{ .cpu = &self.cpu_be } else @panic("All GPU backends failed and CPU disabled");
                                };
                                self.name = "Vulkan";
                                break :blk .{ .vulkan = &self.vulkan_be };
                            }
                            if (comptime build_options.enable_cpu) break :blk .{ .cpu = &self.cpu_be } else @panic("CUDA failed, no other backends enabled");
                        };
                        self.name = "CUDA";
                        self.cuda_be.cpu.pool = &self.pool.?;
                        break :blk .{ .cuda = &self.cuda_be };
                    }
                    if (comptime build_options.enable_rocm) {
                        self.rocm_be = RocmBackend.init(allocator, device_id) catch {
                            if (comptime build_options.enable_vulkan) {
                                self.vulkan_be = VulkanBackend.init(allocator, device_id) catch {
                                    if (comptime build_options.enable_cpu) break :blk .{ .cpu = &self.cpu_be } else @panic("All GPU backends failed and CPU disabled");
                                };
                                self.name = "Vulkan";
                                break :blk .{ .vulkan = &self.vulkan_be };
                            }
                            if (comptime build_options.enable_cpu) break :blk .{ .cpu = &self.cpu_be } else @panic("ROCm failed, no other backends enabled");
                        };
                        self.name = "ROCm";
                        self.rocm_be.cpu.pool = &self.pool.?;
                        break :blk .{ .rocm = &self.rocm_be };
                    }
                    if (comptime build_options.enable_vulkan) {
                        self.vulkan_be = VulkanBackend.init(allocator, device_id) catch {
                            if (comptime build_options.enable_cpu) break :blk .{ .cpu = &self.cpu_be } else @panic("Vulkan failed and CPU disabled");
                        };
                        self.name = "Vulkan";
                        break :blk .{ .vulkan = &self.vulkan_be };
                    }
                    if (comptime build_options.enable_cpu) {
                        break :blk .{ .cpu = &self.cpu_be };
                    }
                    @panic("No backends enabled");
                },
            }
        };
    }
};
