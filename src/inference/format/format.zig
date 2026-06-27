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

pub const DType = enum {
    f32,
    f16,
    bf16,
    q2_k,
    q3_k,
    q4_0,
    q4_1,
    q4_k,
    q5_0,
    q5_k,
    q6_k,
    q8_0,
    iq4_xs,
    iq4_nl,
    fp8_e4m3,
    fp8_e5m2,
    nvfp4,
    mxfp4,
    tq1_0,
    mlx_q,
    gptq,
    unknown,
};

pub const arch_key_buf_size: usize = 256;
const layer_name_buf_size: usize = 128;

pub const TensorInfo = struct {
    name: []const u8,
    n_dims: u32,
    dims: [4]u64 = .{ 0, 0, 0, 0 },
    dtype: DType,
    data_ptr: [*]const u8,

    pub fn numElements(self: *const TensorInfo) usize {
        var n: usize = 1;
        for (0..self.n_dims) |i| n = std.math.mul(usize, n, std.math.cast(usize, self.dims[i]) orelse return 0) catch return 0;
        return n;
    }

    pub fn dataByteLen(self: *const TensorInfo) usize {
        const n = self.numElements();
        if (n == 0) return 0;
        return switch (self.dtype) {
            .f32 => std.math.mul(usize, n, 4) catch std.math.maxInt(usize),
            .f16, .bf16 => std.math.mul(usize, n, 2) catch std.math.maxInt(usize),
            .fp8_e4m3, .fp8_e5m2 => n,
            .q8_0 => std.math.mul(usize, n / 32, 34) catch std.math.maxInt(usize),
            .q4_0, .iq4_nl => std.math.mul(usize, n / 32, 18) catch std.math.maxInt(usize),
            .q4_1 => std.math.mul(usize, n / 32, 20) catch std.math.maxInt(usize),
            .q5_0 => std.math.mul(usize, n / 32, 22) catch std.math.maxInt(usize),
            .q4_k => std.math.mul(usize, n / 256, 144) catch std.math.maxInt(usize),
            .q5_k => std.math.mul(usize, n / 256, 176) catch std.math.maxInt(usize),
            .q6_k => std.math.mul(usize, n / 256, 210) catch std.math.maxInt(usize),
            .q2_k => std.math.mul(usize, n / 256, 84) catch std.math.maxInt(usize),
            .q3_k => std.math.mul(usize, n / 256, 110) catch std.math.maxInt(usize),
            .iq4_xs => std.math.mul(usize, n / 256, 136) catch std.math.maxInt(usize),
            .tq1_0 => std.math.mul(usize, n / 256, 64) catch std.math.maxInt(usize),
            .mxfp4 => std.math.mul(usize, n / 32, 17) catch std.math.maxInt(usize),
            .nvfp4 => std.math.mul(usize, n / 16, 9) catch std.math.maxInt(usize),
            .mlx_q, .gptq, .unknown => std.math.mul(usize, n, 4) catch std.math.maxInt(usize),
        };
    }
};

pub const Format = struct {
    ptr: *anyopaque,
    vtable: *const VTable,
    is_safetensors: bool = false,

    pub const VTable = struct {
        get_tensor: *const fn (self: *anyopaque, name: []const u8) ?TensorInfo,
        get_meta_str: *const fn (self: *anyopaque, key: []const u8) ?[]const u8,
        get_meta_u32: *const fn (self: *anyopaque, key: []const u8) ?u32,
        get_meta_f32: *const fn (self: *anyopaque, key: []const u8) ?f32,
        get_meta_u32_array: *const fn (self: *anyopaque, key: []const u8) ?[]const u32,
        get_vocab: *const fn (self: *anyopaque) ?[]const []const u8,
        get_merges: *const fn (self: *anyopaque) ?[]const []const u8,
    };

    pub fn getTensor(self: Format, name: []const u8) ?TensorInfo {
        return self.vtable.get_tensor(self.ptr, name);
    }
    pub fn getMetaStr(self: Format, key: []const u8) ?[]const u8 {
        return self.vtable.get_meta_str(self.ptr, key);
    }
    pub fn getMetaU32(self: Format, key: []const u8) ?u32 {
        return self.vtable.get_meta_u32(self.ptr, key);
    }
    pub fn getMetaF32(self: Format, key: []const u8) ?f32 {
        return self.vtable.get_meta_f32(self.ptr, key);
    }
    pub fn getMetaU32Array(self: Format, key: []const u8) ?[]const u32 {
        return self.vtable.get_meta_u32_array(self.ptr, key);
    }
    pub fn getMetaArrayFirstU32(self: Format, key: []const u8) ?u32 {
        const arr = self.vtable.get_meta_u32_array(self.ptr, key) orelse return null;
        return if (arr.len > 0) arr[0] else null;
    }
    pub fn getVocab(self: Format) ?[]const []const u8 {
        return self.vtable.get_vocab(self.ptr);
    }
    pub fn getMerges(self: Format) ?[]const []const u8 {
        return self.vtable.get_merges(self.ptr);
    }

    pub fn getArchU32(self: Format, arch: []const u8, suffix: []const u8) ?u32 {
        var buf: [arch_key_buf_size]u8 = undefined;
        const key = std.fmt.bufPrint(&buf, "{s}.{s}", .{ arch, suffix }) catch return null;
        return self.getMetaU32(key);
    }
    pub fn getArchArrayFirstU32(self: Format, arch: []const u8, suffix: []const u8) ?u32 {
        var buf: [arch_key_buf_size]u8 = undefined;
        const key = std.fmt.bufPrint(&buf, "{s}.{s}", .{ arch, suffix }) catch return null;
        return self.getMetaArrayFirstU32(key);
    }
    pub fn getArchF32(self: Format, arch: []const u8, suffix: []const u8) ?f32 {
        var buf: [arch_key_buf_size]u8 = undefined;
        const key = std.fmt.bufPrint(&buf, "{s}.{s}", .{ arch, suffix }) catch return null;
        return self.getMetaF32(key);
    }

    pub fn layerTensor(self: Format, li: u32, suffix: []const u8) ?TensorInfo {
        var buf: [layer_name_buf_size]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, "blk.{d}.{s}", .{ li, suffix }) catch return null;
        return self.getTensor(name);
    }

    const prefetch_suffixes = [_][]const u8{
        "attn_q.weight",      "attn_k.weight",        "attn_v.weight",
        "attn_qkv.weight",    "attn_output.weight",   "ffn_gate.weight",
        "ffn_up.weight",      "ffn_down.weight",      "ffn_gate_exps.weight",
        "ffn_up_exps.weight", "ffn_down_exps.weight", "ssm_in.weight",
        "ssm_out.weight",
    };

    pub fn prefetchLayer(self: Format, layer_idx: u32) void {
        for (prefetch_suffixes) |suffix| {
            if (self.layerTensor(layer_idx, suffix)) |info| {
                const byte_len = info.dataByteLen();
                if (byte_len > 0) prefetchRegion(info.data_ptr, byte_len);
            }
        }
    }

    pub fn getQuantName(self: Format) []const u8 {
        if (self.getTensor("backbone.layers.0.mixer.in_proj.scales") != null or
            self.getTensor("backbone.layers.0.mixer.in_proj.weight_scale") != null) return "NVFP4";

        const test_names = [_][]const u8{ "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.attn_q.weight", "blk.0.attn_qkv.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ssm_in.weight", "blk.1.ffn_up.weight", "output.weight" };
        for (test_names) |tname| {
            if (self.getTensor(tname)) |t| {
                return switch (t.dtype) {
                    .f32 => "F32",
                    .f16 => "F16",
                    .bf16 => "BF16",
                    .q2_k => "Q2_K",
                    .q3_k => "Q3_K",
                    .q4_0 => "Q4_0",
                    .q4_1 => "Q4_1",
                    .q4_k => "Q4_K",
                    .q5_0 => "Q5_0",
                    .q5_k => "Q5_K",
                    .q6_k => "Q6_K",
                    .q8_0 => "Q8_0",
                    .iq4_xs => "IQ4_XS",
                    .iq4_nl => "IQ4_NL",
                    .fp8_e4m3 => "FP8_E4M3",
                    .fp8_e5m2 => "FP8_E5M2",
                    .nvfp4 => "NVFP4",
                    .mxfp4 => "MXFP4",
                    .tq1_0 => "TQ1_0",
                    .mlx_q => "MLX-Q",
                    .gptq => "GPTQ",
                    .unknown => "unknown",
                };
            }
        }
        return "unknown";
    }
};

fn prefetchRegion(data: [*]const u8, len: usize) void {
    if (comptime @import("builtin").os.tag == .freestanding) return;
    if (len == 0) return;
    const page = std.heap.page_size_min;
    const addr = @intFromPtr(data);
    const start = addr & ~(@as(usize, page - 1));
    const addr_end = std.math.add(usize, addr, len) catch return;
    const end = std.mem.alignForward(usize, addr_end, page);
    const aligned_ptr: [*]u8 = @ptrFromInt(start);
    std.posix.madvise(@alignCast(aligned_ptr), end - start, std.posix.MADV.WILLNEED) catch |err| {
        std.log.debug("prefetchLayer: madvise failed: {s}", .{@errorName(err)});
    };
}

pub const GGUFFile = @import("gguf.zig").GGUFFile;

pub const SafeTensorsDir = @import("safetensors.zig").SafeTensorsDir;

test "TensorInfo numElements" {
    var dummy: u8 = 0;
    const t = TensorInfo{
        .name = "test",
        .n_dims = 2,
        .dims = .{ 3, 4, 0, 0 },
        .dtype = .f32,
        .data_ptr = @as([*]const u8, @ptrCast(&dummy)),
    };
    try std.testing.expectEqual(@as(usize, 12), t.numElements());
}

test "TensorInfo numElements scalar" {
    var dummy: u8 = 0;
    const t = TensorInfo{
        .name = "scalar",
        .n_dims = 0,
        .dims = .{ 0, 0, 0, 0 },
        .dtype = .f32,
        .data_ptr = @as([*]const u8, @ptrCast(&dummy)),
    };
    try std.testing.expectEqual(@as(usize, 1), t.numElements());
}

test "TensorInfo numElements 1D" {
    var dummy: u8 = 0;
    const t = TensorInfo{
        .name = "vec",
        .n_dims = 1,
        .dims = .{ 128, 0, 0, 0 },
        .dtype = .f32,
        .data_ptr = @as([*]const u8, @ptrCast(&dummy)),
    };
    try std.testing.expectEqual(@as(usize, 128), t.numElements());
}

test "TensorInfo numElements 4D" {
    var dummy: u8 = 0;
    const t = TensorInfo{
        .name = "weight",
        .n_dims = 4,
        .dims = .{ 2, 3, 4, 5 },
        .dtype = .f32,
        .data_ptr = @as([*]const u8, @ptrCast(&dummy)),
    };
    try std.testing.expectEqual(@as(usize, 120), t.numElements());
}

test "TensorInfo dataByteLen f32" {
    var dummy: u8 = 0;
    const t = TensorInfo{ .name = "w", .n_dims = 1, .dims = .{ 256, 0, 0, 0 }, .dtype = .f32, .data_ptr = @as([*]const u8, @ptrCast(&dummy)) };
    try std.testing.expectEqual(@as(usize, 256 * 4), t.dataByteLen());
}

test "TensorInfo dataByteLen f16" {
    var dummy: u8 = 0;
    const t = TensorInfo{ .name = "w", .n_dims = 1, .dims = .{ 256, 0, 0, 0 }, .dtype = .f16, .data_ptr = @as([*]const u8, @ptrCast(&dummy)) };
    try std.testing.expectEqual(@as(usize, 256 * 2), t.dataByteLen());
}

test "TensorInfo dataByteLen q4_0" {
    var dummy: u8 = 0;
    const t = TensorInfo{ .name = "w", .n_dims = 1, .dims = .{ 256, 0, 0, 0 }, .dtype = .q4_0, .data_ptr = @as([*]const u8, @ptrCast(&dummy)) };
    try std.testing.expectEqual(@as(usize, (256 / 32) * 18), t.dataByteLen());
}

test "TensorInfo dataByteLen q4_k" {
    var dummy: u8 = 0;
    const t = TensorInfo{ .name = "w", .n_dims = 1, .dims = .{ 256, 0, 0, 0 }, .dtype = .q4_k, .data_ptr = @as([*]const u8, @ptrCast(&dummy)) };
    try std.testing.expectEqual(@as(usize, 144), t.dataByteLen());
}

test "TensorInfo dataByteLen q8_0" {
    var dummy: u8 = 0;
    const t = TensorInfo{ .name = "w", .n_dims = 1, .dims = .{ 256, 0, 0, 0 }, .dtype = .q8_0, .data_ptr = @as([*]const u8, @ptrCast(&dummy)) };
    try std.testing.expectEqual(@as(usize, (256 / 32) * 34), t.dataByteLen());
}

test "TensorInfo dataByteLen zero elements" {
    var dummy: u8 = 0;
    const t = TensorInfo{ .name = "w", .n_dims = 1, .dims = .{ 0, 0, 0, 0 }, .dtype = .f32, .data_ptr = @as([*]const u8, @ptrCast(&dummy)) };
    try std.testing.expectEqual(@as(usize, 0), t.dataByteLen());
}

test "TensorInfo dataByteLen q6_k" {
    var dummy: u8 = 0;
    const t = TensorInfo{ .name = "w", .n_dims = 1, .dims = .{ 512, 0, 0, 0 }, .dtype = .q6_k, .data_ptr = @as([*]const u8, @ptrCast(&dummy)) };
    try std.testing.expectEqual(@as(usize, (512 / 256) * 210), t.dataByteLen());
}
