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
const posix = std.posix;
const Allocator = std.mem.Allocator;
const fmt = @import("format.zig");
const Format = fmt.Format;
const FormatTensorInfo = fmt.TensorInfo;
const DType = fmt.DType;

const gguf_magic: u32 = 0x46554747;
const gguf_version_3: u32 = 3;
const gguf_min_header_size: usize = 24;
const max_metadata_kv_count: usize = 100_000;
const max_tensor_count: usize = 100_000;
const max_array_len: usize = 1_000_000;
const max_alignment: u32 = 1 << 20;
const name_buf_size: usize = 256;

pub const GGMLType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q8_1 = 9,
    q2_k = 10,
    q3_k = 11,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    iq2_xxs = 16,
    iq2_xs = 17,
    iq3_xxs = 18,
    iq1_s = 19,
    iq4_nl = 20,
    iq3_s = 21,
    iq2_s = 22,
    iq4_xs = 23,
    i8 = 24,
    i16 = 25,
    i32 = 26,
    i64 = 27,
    f64 = 28,
    iq1_m = 29,
    bf16 = 30,
    tq1_0 = 36,
    mxfp4 = 39,
    _,

    pub fn blockSize(self: GGMLType) usize {
        return switch (self) {
            .f32 => 1,
            .f16 => 1,
            .q4_0 => 32,
            .q4_1 => 32,
            .q5_0 => 32,
            .q5_1 => 32,
            .q8_0 => 32,
            .q8_1 => 32,
            .q2_k => 256,
            .q3_k => 256,
            .q4_k => 256,
            .q5_k => 256,
            .q6_k => 256,
            .i8 => 1,
            .i16 => 1,
            .i32 => 1,
            .i64 => 1,
            .f64 => 1,
            .bf16 => 1,
            .iq2_xxs => 256,
            .iq2_xs => 256,
            .iq2_s => 256,
            .iq3_xxs => 256,
            .iq3_s => 256,
            .iq1_s => 256,
            .iq1_m => 256,
            .iq4_nl => 32,
            .iq4_xs => 256,
            .tq1_0 => 256,
            .mxfp4 => 32,
            else => 1,
        };
    }

    pub fn bytesPerBlock(self: GGMLType) usize {
        return switch (self) {
            .f32 => 4,
            .f16 => 2,
            .q4_0 => 18,
            .q4_1 => 20,
            .q5_0 => 22,
            .q5_1 => 24,
            .q8_0 => 34,
            .q8_1 => 36,
            .q2_k => 256 / 16 * 2 + 256 / 4 + 2 + 2,
            .q3_k => 256 / 8 + 256 / 4 + 2 + 12,
            .q4_k => 2 + 2 + 12 + 256 / 2,
            .q5_k => 2 + 2 + 12 + 256 / 8 + 256 / 2,
            .q6_k => 256 / 2 + 256 / 4 + 256 / 16 + 2,
            .i8 => 1,
            .i16 => 2,
            .i32 => 4,
            .i64 => 8,
            .f64 => 8,
            .bf16 => 2,
            .iq2_xxs => 66,
            .iq2_xs => 74,
            .iq2_s => 82,
            .iq3_xxs => 98,
            .iq3_s => 110,
            .iq1_s => 50,
            .iq1_m => 56,
            .iq4_nl => 18,
            .iq4_xs => 136,
            .tq1_0 => 64,
            .mxfp4 => 17,
            else => 1,
        };
    }

    pub fn tensorBytes(self: GGMLType, n_elements: usize) usize {
        const bs = self.blockSize();
        const n_blocks = (std.math.add(usize, n_elements, bs - 1) catch
            std.math.maxInt(usize)) / bs;
        return std.math.mul(usize, n_blocks, self.bytesPerBlock()) catch
            std.math.maxInt(usize);
    }
};

const MetaValueType = enum(u32) {
    uint8 = 0,
    int8 = 1,
    uint16 = 2,
    int16 = 3,
    uint32 = 4,
    int32 = 5,
    float32 = 6,
    bool_type = 7,
    string = 8,
    array = 9,
    uint64 = 10,
    int64 = 11,
    float64 = 12,
    _,
};

pub const MetaValue = union(enum) {
    uint8: u8,
    int8: i8,
    uint16: u16,
    int16: i16,
    uint32: u32,
    int32: i32,
    float32: f32,
    bool_val: bool,
    string: []const u8,
    uint64: u64,
    int64: i64,
    float64: f64,
    array_str: []const []const u8,
    array_u32: []const u32,

    pub fn asU32(self: MetaValue) ?u32 {
        return switch (self) {
            .uint32 => |v| v,
            .int32 => |v| if (v >= 0) @intCast(v) else null,
            .uint64 => |v| if (v <= std.math.maxInt(u32)) @intCast(v) else null,
            .uint8 => |v| v,
            .uint16 => |v| v,
            else => null,
        };
    }

    pub fn asF32(self: MetaValue) ?f32 {
        return switch (self) {
            .float32 => |v| v,
            .float64 => |v| @floatCast(v),
            else => null,
        };
    }

    pub fn asStr(self: MetaValue) ?[]const u8 {
        return switch (self) {
            .string => |v| v,
            else => null,
        };
    }

    pub fn asBool(self: MetaValue) ?bool {
        return switch (self) {
            .bool_val => |v| v,
            else => null,
        };
    }
};

pub const TensorInfo = struct {
    name: []const u8,
    n_dims: u32,
    dims: [4]u64 = .{ 0, 0, 0, 0 },
    ggml_type: GGMLType,
    offset: u64,

    pub fn numElements(self: *const TensorInfo) usize {
        var n: usize = 1;
        for (0..self.n_dims) |i| n = std.math.mul(usize, n, std.math.cast(usize, self.dims[i]) orelse return 0) catch return 0;
        return n;
    }

    pub fn dataBytes(self: *const TensorInfo) usize {
        return self.ggml_type.tensorBytes(self.numElements());
    }
};

pub const GGUFFile = struct {
    mapped_data: []align(std.heap.page_size_min) u8 = &.{},
    raw_data: []const u8 = &.{},
    is_buffer: bool = false,
    file_fd: i32 = -1,
    file_size: usize,
    version: u32 = 0,
    tensor_count: u64 = 0,
    metadata: std.StringHashMap(MetaValue),
    tensors: std.StringHashMap(TensorInfo),
    data_offset: usize = 0,
    alignment: usize = 32,
    allocator: Allocator,
    owned_strings: std.ArrayList([]const u8) = .empty,
    owned_arrays: std.ArrayList([*]const u8) = .empty,
    owned_array_lens: std.ArrayList(usize) = .empty,
    owned_u32_arrays: std.ArrayList([]u32) = .empty,

    pub fn open(allocator: Allocator, path: []const u8) !GGUFFile {
        const fd = try posix.openat(posix.AT.FDCWD, path, .{}, 0);
        errdefer {
            if (comptime @import("builtin").os.tag == .linux) {
                _ = posix.system.close(fd);
            } else {
                _ = std.c.close(fd);
            }
        }
        const file_size: usize = blk: {
            if (comptime @import("builtin").os.tag == .linux) {
                var buf: std.os.linux.Statx = undefined;
                const rc = std.os.linux.statx(fd, @ptrCast(""), std.os.linux.AT.EMPTY_PATH, std.os.linux.STATX{ .SIZE = true }, &buf);
                if (rc != 0) return error.FileNotFound;
                break :blk @intCast(buf.size);
            } else {
                var s: posix.Stat = undefined;
                if (std.c.fstat(fd, &s) != 0) return error.FileNotFound;
                break :blk @intCast(s.size);
            }
        };
        if (file_size < gguf_min_header_size) return error.FileTooSmall;

        const mapped = try posix.mmap(null, file_size, posix.PROT.READ, .{ .TYPE = .SHARED }, fd, 0);
        errdefer posix.munmap(mapped);
        posix.madvise(mapped.ptr, mapped.len, posix.MADV.SEQUENTIAL) catch {};

        var self = GGUFFile{
            .mapped_data = mapped,
            .file_fd = fd,
            .file_size = file_size,
            .metadata = std.StringHashMap(MetaValue).init(allocator),
            .tensors = std.StringHashMap(TensorInfo).init(allocator),
            .allocator = allocator,
        };
        try self.parseHeader();
        return self;
    }

    pub fn fromBuffer(allocator: Allocator, buf: []const u8) !GGUFFile {
        if (buf.len < gguf_min_header_size) return error.FileTooSmall;
        var self = GGUFFile{
            .raw_data = buf,
            .file_size = buf.len,
            .metadata = std.StringHashMap(MetaValue).init(allocator),
            .tensors = std.StringHashMap(TensorInfo).init(allocator),
            .allocator = allocator,
            .is_buffer = true,
        };
        try self.parseHeader();
        return self;
    }

    inline fn data(self: *const GGUFFile) []const u8 {
        return if (self.is_buffer) self.raw_data else self.mapped_data;
    }

    pub fn format(self: *GGUFFile) Format {
        return .{ .ptr = self, .vtable = &format_vtable };
    }

    const format_vtable = Format.VTable{
        .get_tensor = @ptrCast(&fmtGetTensor),
        .get_meta_str = @ptrCast(&fmtGetMetaStr),
        .get_meta_u32 = @ptrCast(&fmtGetMetaU32),
        .get_meta_f32 = @ptrCast(&fmtGetMetaF32),
        .get_meta_u32_array = @ptrCast(&fmtGetMetaU32Array),
        .get_vocab = @ptrCast(&fmtGetVocab),
        .get_merges = @ptrCast(&fmtGetMerges),
    };

    fn ggmlToDType(t: GGMLType) DType {
        return switch (t) {
            .f32 => .f32,
            .f16 => .f16,
            .bf16 => .bf16,
            .q2_k => .q2_k,
            .q3_k => .q3_k,
            .q4_0 => .q4_0,
            .q4_1 => .q4_1,
            .q4_k => .q4_k,
            .q5_0 => .q5_0,
            .q5_k => .q5_k,
            .q6_k => .q6_k,
            .q8_0 => .q8_0,
            .iq4_xs => .iq4_xs,
            .iq4_nl => .iq4_nl,
            .tq1_0 => .tq1_0,
            .mxfp4 => .mxfp4,
            else => .unknown,
        };
    }

    fn fmtGetTensor(self: *GGUFFile, name: []const u8) ?FormatTensorInfo {
        const info = self.tensors.getPtr(name) orelse {
            var buf: [name_buf_size]u8 = undefined;
            const gguf_name = hfNameToGguf(name, &buf) orelse return null;
            const info2 = self.tensors.getPtr(gguf_name) orelse return null;
            return .{ .name = info2.name, .n_dims = info2.n_dims, .dims = info2.dims, .dtype = ggmlToDType(info2.ggml_type), .data_ptr = self.tensorData(info2) };
        };
        return .{ .name = info.name, .n_dims = info.n_dims, .dims = info.dims, .dtype = ggmlToDType(info.ggml_type), .data_ptr = self.tensorData(info) };
    }
    fn fmtGetMetaStr(self: *GGUFFile, key: []const u8) ?[]const u8 {
        if (self.getMetaStr(key)) |v| return v;
        return self.getMetaHfKey(key);
    }
    fn fmtGetMetaU32(self: *GGUFFile, key: []const u8) ?u32 {
        if (self.getMetaU32(key)) |v| return v;
        var buf: [name_buf_size]u8 = undefined;
        const arch_prefix = self.getMetaStr("general.architecture") orelse return null;
        const gguf_suffix = hfKeyToGgufSuffix(key) orelse return null;
        const gguf_key = std.fmt.bufPrint(&buf, "{s}.{s}", .{ arch_prefix, gguf_suffix }) catch return null;
        return self.getMetaU32(gguf_key);
    }
    fn fmtGetMetaF32(self: *GGUFFile, key: []const u8) ?f32 {
        if (self.getMetaF32(key)) |v| return v;
        var buf: [name_buf_size]u8 = undefined;
        const arch_prefix = self.getMetaStr("general.architecture") orelse return null;
        const gguf_suffix = hfKeyToGgufSuffix(key) orelse return null;
        const gguf_key = std.fmt.bufPrint(&buf, "{s}.{s}", .{ arch_prefix, gguf_suffix }) catch return null;
        return self.getMetaF32(gguf_key);
    }

    fn getMetaHfKey(self: *GGUFFile, key: []const u8) ?[]const u8 {
        var buf: [name_buf_size]u8 = undefined;
        const arch_prefix = self.getMetaStr("general.architecture") orelse return null;
        const gguf_suffix = hfKeyToGgufSuffix(key) orelse return null;
        const gguf_key = std.fmt.bufPrint(&buf, "{s}.{s}", .{ arch_prefix, gguf_suffix }) catch return null;
        return self.getMetaStr(gguf_key);
    }
    fn fmtGetMetaU32Array(self: *GGUFFile, key: []const u8) ?[]const u32 {
        return self.getMetaU32Array(key);
    }
    fn fmtGetVocab(self: *GGUFFile) ?[]const []const u8 {
        return self.getTokenizerVocab();
    }
    fn fmtGetMerges(self: *GGUFFile) ?[]const []const u8 {
        return self.getTokenizerMerges();
    }

    pub fn totalParams(self: *const GGUFFile) u64 {
        var total: u64 = 0;
        var it = self.tensors.valueIterator();
        while (it.next()) |info| {
            total += @intCast(info.numElements());
        }
        return total;
    }

    pub fn deinit(self: *GGUFFile) void {
        self.metadata.deinit();
        self.tensors.deinit();
        for (self.owned_strings.items) |s| self.allocator.free(s);
        self.owned_strings.deinit(self.allocator);
        for (self.owned_arrays.items, self.owned_array_lens.items) |ptr, len| {
            const slice: []const []const u8 = @as([*]const []const u8, @ptrCast(@alignCast(ptr)))[0..len];
            self.allocator.free(slice);
        }
        self.owned_arrays.deinit(self.allocator);
        self.owned_array_lens.deinit(self.allocator);
        for (self.owned_u32_arrays.items) |s| self.allocator.free(s);
        self.owned_u32_arrays.deinit(self.allocator);
        if (comptime @import("builtin").os.tag != .freestanding) {
            if (!self.is_buffer) posix.munmap(self.mapped_data);
            if (self.file_fd >= 0) {
                if (comptime @import("builtin").os.tag == .linux) {
                    _ = posix.system.close(self.file_fd);
                } else {
                    _ = std.c.close(self.file_fd);
                }
            }
        }
    }

    fn own(self: *GGUFFile, s: []const u8) ![]const u8 {
        const d = try self.allocator.dupe(u8, s);
        errdefer self.allocator.free(d);
        try self.owned_strings.append(self.allocator, d);
        return d;
    }

    fn readU32(self: *const GGUFFile, off: usize) !u32 {
        if (self.file_size < 4 or off > self.file_size - 4) return error.OffsetOutOfBounds;
        return std.mem.readInt(u32, self.data()[off..][0..4], .little);
    }
    fn readU64(self: *const GGUFFile, off: usize) !u64 {
        if (self.file_size < 8 or off > self.file_size - 8) return error.OffsetOutOfBounds;
        return std.mem.readInt(u64, self.data()[off..][0..8], .little);
    }
    fn readI32(self: *const GGUFFile, off: usize) !i32 {
        if (self.file_size < 4 or off > self.file_size - 4) return error.OffsetOutOfBounds;
        return std.mem.readInt(i32, self.data()[off..][0..4], .little);
    }
    fn readF32(self: *const GGUFFile, off: usize) !f32 {
        return @bitCast(try self.readU32(off));
    }
    fn readString(self: *const GGUFFile, off: usize) !struct { str: []const u8, len: usize } {
        const slen: usize = std.math.cast(usize, try self.readU64(off)) orelse return error.OffsetOutOfBounds;
        if (slen > self.file_size - off - 8) return error.OffsetOutOfBounds;
        return .{ .str = self.data()[off + 8 ..][0..slen], .len = 8 + slen };
    }

    fn readMetaValue(self: *GGUFFile, off: usize) !struct { val: MetaValue, len: usize } {
        const vtype: MetaValueType = @enumFromInt(try self.readU32(off));
        var pos: usize = off + 4;
        switch (vtype) {
            .uint8 => {
                if (pos + 1 > self.file_size) return error.OffsetOutOfBounds;
                return .{ .val = .{ .uint8 = self.data()[pos] }, .len = 5 };
            },
            .int8 => {
                if (pos + 1 > self.file_size) return error.OffsetOutOfBounds;
                return .{ .val = .{ .int8 = @bitCast(self.data()[pos]) }, .len = 5 };
            },
            .uint16 => {
                if (pos + 2 > self.file_size) return error.OffsetOutOfBounds;
                return .{ .val = .{ .uint16 = std.mem.readInt(u16, self.data()[pos..][0..2], .little) }, .len = 6 };
            },
            .int16 => {
                if (pos + 2 > self.file_size) return error.OffsetOutOfBounds;
                return .{ .val = .{ .int16 = std.mem.readInt(i16, self.data()[pos..][0..2], .little) }, .len = 6 };
            },
            .uint32 => return .{ .val = .{ .uint32 = try self.readU32(pos) }, .len = 8 },
            .int32 => return .{ .val = .{ .int32 = try self.readI32(pos) }, .len = 8 },
            .float32 => return .{ .val = .{ .float32 = try self.readF32(pos) }, .len = 8 },
            .bool_type => {
                if (pos + 1 > self.file_size) return error.OffsetOutOfBounds;
                return .{ .val = .{ .bool_val = self.data()[pos] != 0 }, .len = 5 };
            },
            .string => {
                const s = try self.readString(pos);
                return .{ .val = .{ .string = s.str }, .len = 4 + s.len };
            },
            .uint64 => return .{ .val = .{ .uint64 = try self.readU64(pos) }, .len = 12 },
            .int64 => return .{ .val = .{ .int64 = @bitCast(try self.readU64(pos)) }, .len = 12 },
            .float64 => return .{ .val = .{ .float64 = @bitCast(try self.readU64(pos)) }, .len = 12 },
            .array => {
                const arr_type: MetaValueType = @enumFromInt(try self.readU32(pos));
                const arr_len_u64 = try self.readU64(pos + 4);
                if (arr_len_u64 > max_array_len) return error.ArrayTooLarge;
                const arr_len: usize = std.math.cast(usize, arr_len_u64) orelse return error.ArrayTooLarge;
                pos += 12;
                if (arr_type == .string) {
                    const strings = try self.allocator.alloc([]const u8, arr_len);
                    errdefer self.allocator.free(strings);
                    try self.owned_arrays.append(self.allocator, @ptrCast(strings.ptr));
                    try self.owned_array_lens.append(self.allocator, arr_len);
                    for (0..arr_len) |i| {
                        const s = try self.readString(pos);
                        strings[i] = s.str;
                        pos += s.len;
                    }
                    return .{ .val = .{ .array_str = strings }, .len = pos - off };
                }
                if (arr_type == .uint32 or arr_type == .int32) {
                    const ids = try self.allocator.alloc(u32, arr_len);
                    errdefer self.allocator.free(ids);
                    try self.owned_u32_arrays.append(self.allocator, ids);
                    for (0..arr_len) |i| {
                        ids[i] = try self.readU32(pos);
                        pos += 4;
                    }
                    return .{ .val = .{ .array_u32 = ids }, .len = pos - off };
                }
                if (arr_type == .bool_type) {
                    const ids = try self.allocator.alloc(u32, arr_len);
                    errdefer self.allocator.free(ids);
                    try self.owned_u32_arrays.append(self.allocator, ids);
                    for (0..arr_len) |i| {
                        if (pos >= self.file_size) return error.OffsetOutOfBounds;
                        ids[i] = self.data()[pos];
                        pos += 1;
                    }
                    return .{ .val = .{ .array_u32 = ids }, .len = pos - off };
                }
                for (0..arr_len) |_| {
                    const elem_size: usize = switch (arr_type) {
                        .uint8, .int8, .bool_type => 1,
                        .uint16, .int16 => 2,
                        .uint32, .int32, .float32 => 4,
                        .uint64, .int64, .float64 => 8,
                        else => return error.UnsupportedGGUFVersion,
                    };
                    if (self.file_size < elem_size or pos > self.file_size - elem_size) return error.OffsetOutOfBounds;
                    pos += elem_size;
                }
                return .{ .val = .{ .uint32 = 0 }, .len = pos - off };
            },
            _ => return .{ .val = .{ .uint32 = 0 }, .len = 4 },
        }
    }

    fn parseHeader(self: *GGUFFile) !void {
        var off: usize = 0;

        const magic = try self.readU32(off);
        off += 4;
        if (magic != gguf_magic) return error.InvalidMagic;

        self.version = try self.readU32(off);
        off += 4;
        if (self.version < 2 or self.version > gguf_version_3) return error.UnsupportedVersion;

        self.tensor_count = try self.readU64(off);
        off += 8;
        if (self.tensor_count > max_tensor_count) return error.TooManyTensors;
        const metadata_kv_count = try self.readU64(off);
        off += 8;
        if (metadata_kv_count > max_metadata_kv_count) return error.TooManyMetadataKeys;

        for (0..@intCast(metadata_kv_count)) |_| {
            const key_info = try self.readString(off);
            const key = try self.own(key_info.str);
            off += key_info.len;
            const val_result = try self.readMetaValue(off);
            off += val_result.len;
            try self.metadata.put(key, val_result.val);
        }

        if (self.metadata.get("general.alignment")) |v| {
            if (v.asU32()) |a| {
                if (a > 0 and a <= max_alignment) self.alignment = a;
            }
        }

        for (0..@intCast(self.tensor_count)) |_| {
            const name_info = try self.readString(off);
            const name = try self.own(name_info.str);
            off += name_info.len;

            const n_dims = try self.readU32(off);
            off += 4;
            if (n_dims > 4) return error.TooManyDimensions;

            var raw_dims: [4]u64 = .{ 0, 0, 0, 0 };
            for (0..n_dims) |d| {
                raw_dims[d] = try self.readU64(off);
                off += 8;
            }
            var dims: [4]u64 = .{ 0, 0, 0, 0 };
            for (0..n_dims) |d| dims[d] = raw_dims[n_dims - 1 - d];

            const ggml_type: GGMLType = @enumFromInt(try self.readU32(off));
            off += 4;

            const tensor_offset = try self.readU64(off);
            off += 8;

            try self.tensors.put(name, .{
                .name = name,
                .n_dims = n_dims,
                .dims = dims,
                .ggml_type = ggml_type,
                .offset = tensor_offset,
            });
        }

        const rem = off % self.alignment;
        if (rem != 0) {
            off = std.math.add(usize, off, self.alignment - rem) catch
                return error.OffsetOutOfBounds;
        }
        if (off > self.file_size) return error.OffsetOutOfBounds;
        self.data_offset = off;

        var tensor_it = self.tensors.valueIterator();
        while (tensor_it.next()) |info| {
            const info_offset = std.math.cast(usize, info.offset) orelse return error.OffsetOutOfBounds;
            const abs_offset = std.math.add(usize, self.data_offset, info_offset) catch
                return error.OffsetOutOfBounds;
            const data_bytes = info.dataBytes();
            if (data_bytes == std.math.maxInt(usize)) return error.OffsetOutOfBounds;
            const tensor_end = std.math.add(usize, abs_offset, data_bytes) catch
                return error.OffsetOutOfBounds;
            if (tensor_end > self.file_size) return error.OffsetOutOfBounds;
        }
    }

    pub fn tensorData(self: *const GGUFFile, info: *const TensorInfo) [*]const u8 {
        return self.data().ptr + self.data_offset + @as(usize, @intCast(info.offset));
    }

    pub fn getMetaStr(self: *const GGUFFile, key: []const u8) ?[]const u8 {
        if (self.metadata.get(key)) |v| return v.asStr();
        return null;
    }
    pub fn getMetaU32(self: *const GGUFFile, key: []const u8) ?u32 {
        if (self.metadata.get(key)) |v| return v.asU32();
        return null;
    }
    pub fn getMetaF32(self: *const GGUFFile, key: []const u8) ?f32 {
        if (self.metadata.get(key)) |v| return v.asF32();
        return null;
    }
    pub fn getMetaU32Array(self: *const GGUFFile, key: []const u8) ?[]const u32 {
        if (self.metadata.get(key)) |v| {
            return switch (v) {
                .array_u32 => |arr| arr,
                else => null,
            };
        }
        return null;
    }

    pub fn getTokenizerVocab(self: *const GGUFFile) ?[]const []const u8 {
        if (self.metadata.get("tokenizer.ggml.tokens")) |v| {
            switch (v) {
                .array_str => |arr| return arr,
                else => return null,
            }
        }
        return null;
    }

    pub fn getTokenizerMerges(self: *const GGUFFile) ?[]const []const u8 {
        if (self.metadata.get("tokenizer.ggml.merges")) |v| {
            switch (v) {
                .array_str => |arr| return arr,
                else => return null,
            }
        }
        return null;
    }

    pub fn dequantQ4_0(block: [*]const u8, output: [*]f32) void {
        const scale: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, block[0..2], .little))));
        for (0..16) |i| {
            const byte = block[2 + i];
            const lo: i8 = @as(i8, @intCast(byte & 0x0F)) - 8;
            const hi: i8 = @as(i8, @intCast(byte >> 4)) - 8;
            output[i * 2] = @as(f32, @floatFromInt(lo)) * scale;
            output[i * 2 + 1] = @as(f32, @floatFromInt(hi)) * scale;
        }
    }

    pub fn dequantQ8_0(block: [*]const u8, output: [*]f32) void {
        const scale: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, block[0..2], .little))));
        for (0..32) |i| {
            const val: i8 = @bitCast(block[2 + i]);
            output[i] = @as(f32, @floatFromInt(val)) * scale;
        }
    }
};

const hf_gguf_layer_map = [_]struct { []const u8, []const u8 }{
    .{ "self_attn.q_a_layernorm", "attn_q_a_norm" },
    .{ "self_attn.kv_a_layernorm", "attn_kv_a_norm" },
    .{ "self_attn.q_a_proj", "attn_q_a" },
    .{ "self_attn.q_b_proj", "attn_q_b" },
    .{ "self_attn.kv_a_proj_with_mqa", "attn_kv_a_mqa" },
    .{ "self_attn.embed_q", "attn_k_b" },
    .{ "self_attn.unembed_out", "attn_v_b" },
    .{ "self_attn.o_proj", "attn_output" },
    .{ "self_attn.q_norm", "attn_q_norm" },
    .{ "self_attn.k_norm", "attn_k_norm" },
    .{ "self_attn.q_proj", "attn_q" },
    .{ "self_attn.k_proj", "attn_k" },
    .{ "self_attn.v_proj", "attn_v" },
    .{ "input_layernorm", "attn_norm" },
    .{ "post_attention_layernorm", "ffn_norm" },
    .{ "pre_feedforward_layernorm", "ffn_norm" },
    .{ "post_feedforward_layernorm", "post_ffw_norm" },
    .{ "mlp.gate_proj", "ffn_gate" },
    .{ "mlp.up_proj", "ffn_up" },
    .{ "mlp.down_proj", "ffn_down" },
    .{ "mlp.gate.e_score_correction_bias", "exp_probs_b.bias" },
    .{ "mlp.gate", "ffn_gate_inp" },
    .{ "mlp.router", "ffn_gate_inp" },
    .{ "mlp.switch_mlp.gate_proj", "ffn_gate_exps" },
    .{ "mlp.switch_mlp.up_proj", "ffn_up_exps" },
    .{ "mlp.switch_mlp.down_proj", "ffn_down_exps" },
    .{ "mlp.experts.gate_proj", "ffn_gate_exps" },
    .{ "mlp.experts.up_proj", "ffn_up_exps" },
    .{ "mlp.experts.down_proj", "ffn_down_exps" },
    .{ "mlp.shared_experts.gate_proj", "ffn_gate_shexp" },
    .{ "mlp.shared_experts.up_proj", "ffn_up_shexp" },
    .{ "mlp.shared_experts.down_proj", "ffn_down_shexp" },
};

fn hfNameToGguf(name: []const u8, buf: *[name_buf_size]u8) ?[]const u8 {
    const stripped = for ([_][]const u8{ "language_model.model.", "model." }) |pfx| {
        if (std.mem.startsWith(u8, name, pfx)) break name[pfx.len..];
    } else name;

    if (std.mem.startsWith(u8, stripped, "embed_tokens.")) {
        return std.fmt.bufPrint(buf, "token_embd.{s}", .{stripped["embed_tokens.".len..]}) catch null;
    }
    if (std.mem.startsWith(u8, stripped, "norm.")) {
        return std.fmt.bufPrint(buf, "output_norm.{s}", .{stripped["norm.".len..]}) catch null;
    }
    if (std.mem.startsWith(u8, stripped, "lm_head.")) {
        return std.fmt.bufPrint(buf, "output.{s}", .{stripped["lm_head.".len..]}) catch null;
    }

    if (std.mem.startsWith(u8, stripped, "layers.")) {
        const rest = stripped["layers.".len..];
        const dot1 = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
        const layer_str = rest[0..dot1];
        const suffix = rest[dot1 + 1 ..];

        for (hf_gguf_layer_map) |mapping| {
            if (std.mem.startsWith(u8, suffix, mapping[0])) {
                const attr = suffix[mapping[0].len..];
                return std.fmt.bufPrint(buf, "blk.{s}.{s}{s}", .{ layer_str, mapping[1], attr }) catch null;
            }
        }
    }
    return null;
}

const hf_gguf_meta_map = [_]struct { []const u8, []const u8 }{
    .{ "num_hidden_layers", "block_count" },
    .{ "hidden_size", "embedding_length" },
    .{ "num_attention_heads", "attention.head_count" },
    .{ "num_key_value_heads", "attention.head_count_kv" },
    .{ "head_dim", "attention.key_length" },
    .{ "intermediate_size", "feed_forward_length" },
    .{ "max_position_embeddings", "context_length" },
    .{ "context_length", "context_length" },
    .{ "rope_theta", "rope.freq_base" },
    .{ "rms_norm_eps", "attention.layer_norm_rms_epsilon" },
    .{ "vocab_size", "vocab_size" },
    .{ "q_lora_rank", "attention.q_lora_rank" },
    .{ "kv_lora_rank", "attention.kv_lora_rank" },
    .{ "qk_rope_head_dim", "rope.dimension_count" },
    .{ "n_routed_experts", "expert_count" },
    .{ "num_experts_per_tok", "expert_used_count" },
    .{ "moe_intermediate_size", "expert_feed_forward_length" },
    .{ "first_k_dense_replace", "leading_dense_block_count" },
    .{ "routed_scaling_factor", "expert_weights_scale" },
};

fn hfKeyToGgufSuffix(key: []const u8) ?[]const u8 {
    for (hf_gguf_meta_map) |mapping| {
        if (std.mem.eql(u8, key, mapping[0])) return mapping[1];
    }
    return null;
}

test "hfNameToGguf top-level" {
    var buf: [name_buf_size]u8 = undefined;
    try std.testing.expectEqualStrings("token_embd.weight", hfNameToGguf("model.embed_tokens.weight", &buf).?);
    try std.testing.expectEqualStrings("output_norm.weight", hfNameToGguf("model.norm.weight", &buf).?);
    try std.testing.expectEqualStrings("output.weight", hfNameToGguf("model.lm_head.weight", &buf).?);
    try std.testing.expectEqualStrings("output.weight", hfNameToGguf("language_model.model.lm_head.weight", &buf).?);
}

test "hfNameToGguf layer tensors" {
    var buf: [name_buf_size]u8 = undefined;
    try std.testing.expectEqualStrings("blk.0.attn_norm.weight", hfNameToGguf("model.layers.0.input_layernorm.weight", &buf).?);
    try std.testing.expectEqualStrings("blk.5.attn_q_a.weight", hfNameToGguf("model.layers.5.self_attn.q_a_proj.weight", &buf).?);
    try std.testing.expectEqualStrings("blk.1.ffn_gate_inp.weight", hfNameToGguf("model.layers.1.mlp.gate.weight", &buf).?);
    try std.testing.expectEqualStrings("blk.1.exp_probs_b.bias", hfNameToGguf("model.layers.1.mlp.gate.e_score_correction_bias", &buf).?);
    try std.testing.expectEqualStrings("blk.2.ffn_gate_exps.weight", hfNameToGguf("model.layers.2.mlp.switch_mlp.gate_proj.weight", &buf).?);
    try std.testing.expectEqualStrings("blk.3.ffn_down_shexp.weight", hfNameToGguf("model.layers.3.mlp.shared_experts.down_proj.weight", &buf).?);
    try std.testing.expect(hfNameToGguf("model.layers.0.unknown_component.weight", &buf) == null);
}

test "hfKeyToGgufSuffix metadata keys" {
    try std.testing.expectEqualStrings("block_count", hfKeyToGgufSuffix("num_hidden_layers").?);
    try std.testing.expectEqualStrings("embedding_length", hfKeyToGgufSuffix("hidden_size").?);
    try std.testing.expectEqualStrings("rope.freq_base", hfKeyToGgufSuffix("rope_theta").?);
    try std.testing.expectEqualStrings("expert_count", hfKeyToGgufSuffix("n_routed_experts").?);
    try std.testing.expect(hfKeyToGgufSuffix("unknown_key") == null);
}

test "GGMLType blockSize" {
    try std.testing.expectEqual(@as(usize, 32), GGMLType.q4_0.blockSize());
    try std.testing.expectEqual(@as(usize, 32), GGMLType.q8_0.blockSize());
    try std.testing.expectEqual(@as(usize, 256), GGMLType.q6_k.blockSize());
    try std.testing.expectEqual(@as(usize, 256), GGMLType.q2_k.blockSize());
    try std.testing.expectEqual(@as(usize, 1), GGMLType.f32.blockSize());
    try std.testing.expectEqual(@as(usize, 1), GGMLType.f16.blockSize());
    try std.testing.expectEqual(@as(usize, 1), GGMLType.bf16.blockSize());
    try std.testing.expectEqual(@as(usize, 256), GGMLType.tq1_0.blockSize());
    try std.testing.expectEqual(@as(usize, 32), GGMLType.mxfp4.blockSize());
}

test "GGMLType bytesPerBlock" {
    try std.testing.expectEqual(@as(usize, 18), GGMLType.q4_0.bytesPerBlock());
    try std.testing.expectEqual(@as(usize, 34), GGMLType.q8_0.bytesPerBlock());
    try std.testing.expectEqual(@as(usize, 210), GGMLType.q6_k.bytesPerBlock());
    try std.testing.expectEqual(@as(usize, 4), GGMLType.f32.bytesPerBlock());
    try std.testing.expectEqual(@as(usize, 2), GGMLType.f16.bytesPerBlock());
    try std.testing.expectEqual(@as(usize, 17), GGMLType.mxfp4.bytesPerBlock());
    try std.testing.expectEqual(@as(usize, 64), GGMLType.tq1_0.bytesPerBlock());
}

test "GGMLType tensorBytes" {
    try std.testing.expectEqual(@as(usize, 18), GGMLType.q4_0.tensorBytes(32));
    try std.testing.expectEqual(@as(usize, 36), GGMLType.q4_0.tensorBytes(64));
    try std.testing.expectEqual(@as(usize, 210), GGMLType.q6_k.tensorBytes(256));
    try std.testing.expectEqual(@as(usize, 400), GGMLType.f32.tensorBytes(100));
}

test "ggmlToDType mapping" {
    try std.testing.expectEqual(DType.f32, GGUFFile.ggmlToDType(.f32));
    try std.testing.expectEqual(DType.f16, GGUFFile.ggmlToDType(.f16));
    try std.testing.expectEqual(DType.bf16, GGUFFile.ggmlToDType(.bf16));
    try std.testing.expectEqual(DType.q4_0, GGUFFile.ggmlToDType(.q4_0));
    try std.testing.expectEqual(DType.q8_0, GGUFFile.ggmlToDType(.q8_0));
    try std.testing.expectEqual(DType.q2_k, GGUFFile.ggmlToDType(.q2_k));
    try std.testing.expectEqual(DType.q3_k, GGUFFile.ggmlToDType(.q3_k));
    try std.testing.expectEqual(DType.q4_k, GGUFFile.ggmlToDType(.q4_k));
    try std.testing.expectEqual(DType.iq4_nl, GGUFFile.ggmlToDType(.iq4_nl));
    try std.testing.expectEqual(DType.iq4_xs, GGUFFile.ggmlToDType(.iq4_xs));
    try std.testing.expectEqual(DType.unknown, GGUFFile.ggmlToDType(.i8));
}

test "MetaValue conversions" {
    const u32_val = MetaValue{ .uint32 = 42 };
    try std.testing.expectEqual(@as(?u32, 42), u32_val.asU32());
    try std.testing.expectEqual(@as(?f32, null), u32_val.asF32());

    const f32_val = MetaValue{ .float32 = 3.14 };
    try std.testing.expectApproxEqAbs(@as(f32, 3.14), f32_val.asF32().?, 0.001);
    try std.testing.expectEqual(@as(?u32, null), f32_val.asU32());

    const str_val = MetaValue{ .string = "hello" };
    try std.testing.expectEqualStrings("hello", str_val.asStr().?);

    const bool_val = MetaValue{ .bool_val = true };
    try std.testing.expectEqual(@as(?bool, true), bool_val.asBool());
}

test "dequantQ4_0 correctness" {
    var block: [18]u8 = undefined;
    std.mem.writeInt(u16, block[0..2], 0x3800, .little);
    block[2] = 0xA3;
    block[3] = 0x0F;
    @memset(block[4..], 0x88);

    var output: [32]f32 = undefined;
    GGUFFile.dequantQ4_0(&block, &output);

    try std.testing.expectApproxEqAbs(@as(f32, -2.5), output[0], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), output[1], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 3.5), output[2], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, -4.0), output[3], 0.001);
    for (output[4..]) |v| {
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), v, 0.001);
    }
}

test "dequantQ4_0 nonzero" {
    var block: [18]u8 = undefined;
    std.mem.writeInt(u16, block[0..2], 0x4000, .little);
    @memset(block[2..], 0x0F);

    var output: [32]f32 = undefined;
    GGUFFile.dequantQ4_0(&block, &output);
    for (0..16) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, 14.0), output[i * 2], 0.001);
        try std.testing.expectApproxEqAbs(@as(f32, -16.0), output[i * 2 + 1], 0.001);
    }
}

test "dequantQ4_0 mixed nibbles" {
    var block: [18]u8 = undefined;
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little);
    block[2] = 0x19;
    block[3] = 0xF0;
    @memset(block[4..], 0x88);

    var output: [32]f32 = undefined;
    GGUFFile.dequantQ4_0(&block, &output);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), output[0], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, -7.0), output[1], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, -8.0), output[2], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 7.0), output[3], 0.001);
}

test "dequantQ8_0 correctness" {
    var block: [34]u8 = undefined;
    std.mem.writeInt(u16, block[0..2], 0x3800, .little);
    block[2] = @bitCast(@as(i8, 10));
    block[3] = @bitCast(@as(i8, -5));
    block[4] = @bitCast(@as(i8, 127));
    block[5] = @bitCast(@as(i8, -128));
    @memset(block[6..], 0);

    var output: [32]f32 = undefined;
    GGUFFile.dequantQ8_0(&block, &output);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), output[0], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, -2.5), output[1], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 63.5), output[2], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, -64.0), output[3], 0.001);
    for (output[4..]) |v| try std.testing.expectApproxEqAbs(@as(f32, 0.0), v, 0.001);
}
