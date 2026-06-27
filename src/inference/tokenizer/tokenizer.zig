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

pub const TokenizerError = error{OutOfMemory};

pub const Tokenizer = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        encode: *const fn (self: *anyopaque, text: []const u8) TokenizerError![]u32,
        decode: *const fn (self: *anyopaque, tokens: []const u32) TokenizerError![]u8,
        get_vocab_size: *const fn (self: *anyopaque) u32,
    };

    pub fn encode(self: Tokenizer, text: []const u8) TokenizerError![]u32 {
        return self.vtable.encode(self.ptr, text);
    }
    pub fn decode(self: Tokenizer, tokens: []const u32) TokenizerError![]u8 {
        return self.vtable.decode(self.ptr, tokens);
    }
    pub fn vocabSize(self: Tokenizer) u32 {
        return self.vtable.get_vocab_size(self.ptr);
    }
};

pub const TokenizerKind = enum { bpe, spm, spm_no_dummy };

pub const BpeTokenizer = @import("bpe.zig").BpeTokenizer;

test "Tokenizer encode error propagates through VTable" {
    const S = struct {
        fn encode(_: *anyopaque, _: []const u8) TokenizerError![]u32 {
            return error.OutOfMemory;
        }
        fn decode(_: *anyopaque, _: []const u32) TokenizerError![]u8 {
            return error.OutOfMemory;
        }
        fn getVocabSize(_: *anyopaque) u32 {
            return 0;
        }
    };
    const vtable = Tokenizer.VTable{ .encode = S.encode, .decode = S.decode, .get_vocab_size = S.getVocabSize };
    var dummy: u8 = 0;
    const tok = Tokenizer{ .ptr = @ptrCast(&dummy), .vtable = &vtable };
    try std.testing.expectError(error.OutOfMemory, tok.encode("test"));
    try std.testing.expectError(error.OutOfMemory, tok.decode(&.{0}));
}

test "Tokenizer VTable dispatch" {
    const S = struct {
        vocab_size: u32 = 42,

        fn encode(_: *anyopaque, _: []const u8) TokenizerError![]u32 {
            return error.OutOfMemory;
        }
        fn decode(_: *anyopaque, _: []const u32) TokenizerError![]u8 {
            return error.OutOfMemory;
        }
        fn getVocabSize(ptr: *anyopaque) u32 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            return self.vocab_size;
        }
    };
    const vtable = Tokenizer.VTable{
        .encode = S.encode,
        .decode = S.decode,
        .get_vocab_size = S.getVocabSize,
    };
    var impl = S{};
    const tok = Tokenizer{
        .ptr = @ptrCast(&impl),
        .vtable = &vtable,
    };
    try std.testing.expectEqual(@as(u32, 42), tok.vocabSize());
}
