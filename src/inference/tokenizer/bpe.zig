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
const Allocator = std.mem.Allocator;
const tok_iface = @import("tokenizer.zig");
const TokenizerIface = tok_iface.Tokenizer;
const TokenizerKind = @import("tokenizer.zig").TokenizerKind;

const merge_key_buf_size: usize = 512;
const max_spm_token_len: usize = 64;
const fallback_unknown_token_id: u32 = 3;
const spm_prefix = "\xe2\x96\x81";
const qwen_default_eos_id: u32 = 151645;
const qwen_default_bos_id: u32 = 151643;

const gpt2_printable_min: u8 = 33;
const gpt2_printable_max: u8 = 126;
const gpt2_latin1_min: u8 = 161;
const gpt2_latin1_mid: u8 = 172;
const gpt2_latin1_resume: u8 = 174;

pub const BpeTokenizer = struct {
    token_to_id: std.StringHashMap(u32),
    id_to_token: std.ArrayList([]const u8) = .empty,
    special_tokens: std.StringHashMap(u32),
    merge_map: std.StringHashMap(u32),
    byte_to_unicode: [256][]const u8 = [_][]const u8{&.{}} ** 256,
    unicode_to_byte: std.StringHashMap(u8),
    byte_mappings_init: bool = false,
    vocab_size: u32 = 0,
    eos_token_id: u32 = qwen_default_eos_id,
    bos_token_id: u32 = qwen_default_bos_id,
    tok_kind: TokenizerKind = .bpe,
    allocator: Allocator,
    owned_strings: std.ArrayList([]const u8) = .empty,

    pub fn tokenizer(self: *BpeTokenizer) TokenizerIface {
        return .{ .ptr = self, .vtable = &tok_vtable };
    }
    const tok_vtable = TokenizerIface.VTable{
        .encode = @ptrCast(&tokEncode),
        .decode = @ptrCast(&tokDecode),
        .get_vocab_size = @ptrCast(&tokGetVocabSize),
    };
    fn tokEncode(self: *BpeTokenizer, text: []const u8) tok_iface.TokenizerError![]u32 {
        return switch (self.tok_kind) {
            .bpe => self.encode(text),
            .spm => self.encodeSpm(text),
            .spm_no_dummy => self.encodeSpmNoDummy(text),
        };
    }
    fn tokDecode(self: *BpeTokenizer, tokens: []const u32) tok_iface.TokenizerError![]u8 {
        return switch (self.tok_kind) {
            .spm, .spm_no_dummy => self.decodeSpm(tokens),
            .bpe => self.decode(tokens),
        };
    }
    fn tokGetVocabSize(self: *BpeTokenizer) u32 {
        return self.vocab_size;
    }

    pub fn init(allocator: Allocator) BpeTokenizer {
        return .{
            .token_to_id = std.StringHashMap(u32).init(allocator),
            .special_tokens = std.StringHashMap(u32).init(allocator),
            .merge_map = std.StringHashMap(u32).init(allocator),
            .unicode_to_byte = std.StringHashMap(u8).init(allocator),
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *BpeTokenizer) void {
        if (self.byte_mappings_init) {
            for (&self.byte_to_unicode) |s| {
                if (s.len > 0) self.allocator.free(s);
            }
        }
        self.token_to_id.deinit();
        self.id_to_token.deinit(self.allocator);
        self.special_tokens.deinit();
        self.merge_map.deinit();
        self.unicode_to_byte.deinit();
        for (self.owned_strings.items) |s| self.allocator.free(s);
        self.owned_strings.deinit(self.allocator);
    }

    fn own(self: *BpeTokenizer, s: []const u8) ![]const u8 {
        const d = try self.allocator.dupe(u8, s);
        errdefer self.allocator.free(d);
        try self.owned_strings.append(self.allocator, d);
        return d;
    }

    fn initByteMappings(self: *BpeTokenizer) !void {
        if (self.byte_mappings_init) return;
        self.byte_mappings_init = true;
        errdefer {
            for (&self.byte_to_unicode) |*s| {
                if (s.len > 0) {
                    self.allocator.free(s.*);
                    s.* = &.{};
                }
            }
            self.byte_mappings_init = false;
        }
        var unicode_start: u21 = 256;
        for (0..256) |b| {
            const byte: u8 = @intCast(b);
            if ((byte >= gpt2_printable_min and byte <= gpt2_printable_max)) {
                self.byte_to_unicode[b] = try self.allocator.dupe(u8, &[_]u8{byte});
            } else if ((byte >= gpt2_latin1_min and byte <= gpt2_latin1_mid) or byte >= gpt2_latin1_resume) {
                var buf: [2]u8 = undefined;
                buf[0] = 0xC0 | (byte >> 6);
                buf[1] = 0x80 | (byte & 0x3F);
                self.byte_to_unicode[b] = try self.allocator.dupe(u8, &buf);
            } else {
                var buf: [3]u8 = undefined;
                const cp = unicode_start;
                unicode_start += 1;
                if (cp < 0x800) {
                    buf[0] = @intCast(0xC0 | (cp >> 6));
                    buf[1] = @intCast(0x80 | (cp & 0x3F));
                    self.byte_to_unicode[b] = try self.allocator.dupe(u8, buf[0..2]);
                } else {
                    buf[0] = @intCast(0xE0 | (cp >> 12));
                    buf[1] = @intCast(0x80 | ((cp >> 6) & 0x3F));
                    buf[2] = @intCast(0x80 | (cp & 0x3F));
                    self.byte_to_unicode[b] = try self.allocator.dupe(u8, buf[0..3]);
                }
            }
            self.unicode_to_byte.put(self.byte_to_unicode[b], byte) catch |err| {
                std.log.warn("unicode_to_byte put failed: {}", .{err});
            };
        }
    }

    fn bytesToUnicode(self: *const BpeTokenizer, text: []const u8) ![]u8 {
        var result = std.ArrayList(u8).empty;
        for (text) |byte| {
            try result.appendSlice(self.allocator, self.byte_to_unicode[byte]);
        }
        return result.toOwnedSlice(self.allocator);
    }

    fn unicodeToBytes(self: *const BpeTokenizer, text: []const u8) ![]u8 {
        var result = std.ArrayList(u8).empty;
        var i: usize = 0;
        while (i < text.len) {
            var char_len: usize = 1;
            if ((text[i] & 0x80) == 0) {
                char_len = 1;
            } else if ((text[i] & 0xE0) == 0xC0) {
                char_len = 2;
            } else if ((text[i] & 0xF0) == 0xE0) {
                char_len = 3;
            } else if ((text[i] & 0xF8) == 0xF0) {
                char_len = 4;
            }
            if (i + char_len > text.len) char_len = 1;
            const uc = text[i .. i + char_len];
            if (self.unicode_to_byte.get(uc)) |byte| {
                try result.append(self.allocator, byte);
            } else if (uc.len == 1 and uc[0] < 128) {
                try result.append(self.allocator, uc[0]);
            } else {
                try result.append(self.allocator, '?');
            }
            i += char_len;
        }
        return result.toOwnedSlice(self.allocator);
    }

    fn splitUtfChars(self: *const BpeTokenizer, text: []const u8) !std.ArrayList([]const u8) {
        var chars: std.ArrayList([]const u8) = .empty;
        var i: usize = 0;
        while (i < text.len) {
            const raw_cl: usize = std.unicode.utf8ByteSequenceLength(text[i]) catch 1;
            const cl: usize = if (i + raw_cl > text.len) 1 else raw_cl;
            try chars.append(self.allocator, text[i .. i + cl]);
            i += cl;
        }
        return chars;
    }

    fn findBestMerge(self: *const BpeTokenizer, tokens: []const []const u8) struct { pos: i32, priority: u32 } {
        var best_pos: i32 = -1;
        var best_pri: u32 = std.math.maxInt(u32);
        if (tokens.len < 2) return .{ .pos = -1, .priority = best_pri };
        var key_buf: [merge_key_buf_size]u8 = undefined;
        for (0..tokens.len - 1) |i| {
            const kl = tokens[i].len + 1 + tokens[i + 1].len;
            if (kl > key_buf.len) continue;
            @memcpy(key_buf[0..tokens[i].len], tokens[i]);
            key_buf[tokens[i].len] = 0;
            @memcpy(key_buf[tokens[i].len + 1 ..][0..tokens[i + 1].len], tokens[i + 1]);
            if (self.merge_map.get(key_buf[0..kl])) |pri| {
                if (pri < best_pri) {
                    best_pri = pri;
                    best_pos = @intCast(i);
                }
            }
        }
        return .{ .pos = best_pos, .priority = best_pri };
    }

    fn applyBpe(self: *const BpeTokenizer, chars: []const []const u8) !std.ArrayList([]const u8) {
        var current: std.ArrayList([]const u8) = .empty;
        var allocated: std.ArrayList([]const u8) = .empty;
        try current.appendSlice(self.allocator, chars);
        while (current.items.len > 1) {
            const m = self.findBestMerge(current.items);
            if (m.pos < 0) break;
            const pos: usize = @intCast(m.pos);
            const merged = try std.fmt.allocPrint(self.allocator, "{s}{s}", .{ current.items[pos], current.items[pos + 1] });
            try allocated.append(self.allocator, merged);
            current.items[pos] = merged;
            _ = current.orderedRemove(pos + 1);
        }
        for (allocated.items) |s| {
            var still_used = false;
            for (current.items) |t| {
                if (s.ptr == t.ptr) {
                    still_used = true;
                    break;
                }
            }
            if (!still_used) self.allocator.free(s);
        }
        allocated.deinit(self.allocator);
        return current;
    }

    pub fn encode(self: *const BpeTokenizer, text: []const u8) ![]u32 {
        if (text.len == 0) return try self.allocator.alloc(u32, 0);
        var result: std.ArrayList(u32) = .empty;

        var segments: std.ArrayList([]const u8) = .empty;
        defer segments.deinit(self.allocator);
        var is_special: std.ArrayList(bool) = .empty;
        defer is_special.deinit(self.allocator);

        var start: usize = 0;
        while (start < text.len) {
            var best_pos: usize = text.len;
            var best_len: usize = 0;
            var best_tok: ?[]const u8 = null;
            var it = self.special_tokens.iterator();
            while (it.next()) |entry| {
                const st = entry.key_ptr.*;
                if (std.mem.indexOf(u8, text[start..], st)) |p| {
                    if (start + p < best_pos) {
                        best_pos = start + p;
                        best_len = st.len;
                        best_tok = st;
                    }
                }
            }
            if (best_tok != null and best_pos < text.len) {
                if (best_pos > start) {
                    try segments.append(self.allocator, text[start..best_pos]);
                    try is_special.append(self.allocator, false);
                }
                try segments.append(self.allocator, text[start + (best_pos - start) ..][0..best_len]);
                try is_special.append(self.allocator, true);
                start = best_pos + best_len;
            } else {
                if (start < text.len) {
                    try segments.append(self.allocator, text[start..]);
                    try is_special.append(self.allocator, false);
                }
                break;
            }
        }

        for (segments.items, 0..) |seg, si| {
            if (is_special.items[si]) {
                if (self.special_tokens.get(seg)) |id| {
                    try result.append(self.allocator, id);
                }
            } else {
                const unicode_text = try self.bytesToUnicode(seg);
                defer self.allocator.free(unicode_text);
                var chars = try self.splitUtfChars(unicode_text);
                defer chars.deinit(self.allocator);
                var bpe_tokens = try self.applyBpe(chars.items);
                defer {
                    for (bpe_tokens.items) |s| {
                        if (@intFromPtr(s.ptr) < @intFromPtr(unicode_text.ptr) or
                            @intFromPtr(s.ptr) >= @intFromPtr(unicode_text.ptr) + unicode_text.len)
                        {
                            self.allocator.free(s);
                        }
                    }
                    bpe_tokens.deinit(self.allocator);
                }
                for (bpe_tokens.items) |tok| {
                    if (self.token_to_id.get(tok)) |id| {
                        try result.append(self.allocator, id);
                    } else {
                        try result.append(self.allocator, 0);
                    }
                }
            }
        }

        return result.toOwnedSlice(self.allocator);
    }

    pub fn decode(self: *const BpeTokenizer, tokens: []const u32) ![]u8 {
        var unicode_result = std.ArrayList(u8).empty;
        for (tokens) |id| {
            if (id >= self.id_to_token.items.len) continue;
            const tok = self.id_to_token.items[id];
            try unicode_result.appendSlice(self.allocator, tok);
        }
        const unicode_str = try unicode_result.toOwnedSlice(self.allocator);
        defer self.allocator.free(unicode_str);
        return self.unicodeToBytes(unicode_str);
    }

    pub fn loadFromGGUF(self: *BpeTokenizer, vocab: []const []const u8, merges: []const []const u8, eos_id: u32) !void {
        self.eos_token_id = eos_id;
        const vocab_len: u32 = std.math.cast(u32, vocab.len) orelse return error.VocabTooLarge;
        const merges_len: u32 = std.math.cast(u32, merges.len) orelse return error.VocabTooLarge;
        try self.token_to_id.ensureTotalCapacity(vocab_len);
        try self.id_to_token.ensureTotalCapacity(self.allocator, vocab.len);
        try self.merge_map.ensureTotalCapacity(merges_len);
        var special_count: usize = 0;
        for (vocab, 0..) |tok, i| {
            const id: u32 = std.math.cast(u32, i) orelse break;
            const owned_tok = try self.own(tok);
            try self.token_to_id.put(owned_tok, id);
            try self.id_to_token.append(self.allocator, owned_tok);
            if (tok.len > 0 and tok[0] == '<' and tok[tok.len - 1] == '>') {
                special_count += 1;
                if (std.mem.indexOf(u8, tok, "im_start") != null or std.mem.indexOf(u8, tok, "im_end") != null) {
                    std.log.info("[bpe] Found ChatML special token: '{s}' = {}", .{ tok, i });
                }
                try self.special_tokens.put(owned_tok, id);
            }
        }
        self.vocab_size = vocab_len;
        std.log.info("[bpe] Loaded {} special tokens from GGUF vocab. Token 10='{s}', Token 11='{s}'", .{ special_count, if (10 < self.id_to_token.items.len) self.id_to_token.items[10] else "", if (11 < self.id_to_token.items.len) self.id_to_token.items[11] else "" });
        var priority: u32 = 0;
        for (merges) |merge_line| {
            if (merge_line.len == 0 or merge_line[0] == '#') continue;
            const sp = std.mem.indexOf(u8, merge_line, " ") orelse continue;
            const first = merge_line[0..sp];
            const second = merge_line[sp + 1 ..];
            var key_buf: [merge_key_buf_size]u8 = undefined;
            const key_len = first.len + 1 + second.len;
            if (key_len > key_buf.len) continue;
            @memcpy(key_buf[0..first.len], first);
            key_buf[first.len] = 0;
            @memcpy(key_buf[first.len + 1 ..][0..second.len], second);
            const key = try self.own(key_buf[0..key_len]);
            if (!self.merge_map.contains(key)) {
                try self.merge_map.put(key, priority);
            }
            priority += 1;
        }
        try self.initByteMappings();
    }

    pub fn loadFromGGUFSpm(self: *BpeTokenizer, vocab: []const []const u8, eos_id: u32) !void {
        self.eos_token_id = eos_id;
        const vocab_len: u32 = std.math.cast(u32, vocab.len) orelse return error.VocabTooLarge;
        try self.token_to_id.ensureTotalCapacity(vocab_len);
        try self.id_to_token.ensureTotalCapacity(self.allocator, vocab.len);
        var special_count: usize = 0;
        for (vocab, 0..) |tok, i| {
            const id: u32 = std.math.cast(u32, i) orelse break;
            const owned_tok = try self.own(tok);
            try self.token_to_id.put(owned_tok, id);
            try self.id_to_token.append(self.allocator, owned_tok);
            if (tok.len > 0 and tok[0] == '<' and tok[tok.len - 1] == '>') {
                special_count += 1;
                try self.special_tokens.put(owned_tok, id);
            }
        }
        self.vocab_size = vocab_len;
        std.log.info("[bpe] Loaded {} special tokens from GGUF vocab (SPM mode)", .{special_count});
    }

    pub fn encodeSpm(self: *const BpeTokenizer, text: []const u8) ![]u32 {
        return self.encodeSpmInner(text, true);
    }

    pub fn encodeSpmNoDummy(self: *const BpeTokenizer, text: []const u8) ![]u32 {
        return self.encodeSpmInner(text, false);
    }

    fn encodeSpmInner(self: *const BpeTokenizer, text: []const u8, add_dummy_prefix: bool) ![]u32 {
        if (text.len == 0) return try self.allocator.alloc(u32, 0);
        var result: std.ArrayList(u32) = .empty;

        var word_start = add_dummy_prefix;

        var start: usize = 0;
        while (start < text.len) {
            var best_sp_len: usize = 0;
            var best_sp_id: u32 = 0;
            var sp_it = self.special_tokens.iterator();
            while (sp_it.next()) |entry| {
                const st = entry.key_ptr.*;
                if (st.len > best_sp_len and start + st.len <= text.len and
                    std.mem.eql(u8, text[start..][0..st.len], st))
                {
                    best_sp_len = st.len;
                    best_sp_id = entry.value_ptr.*;
                }
            }
            if (best_sp_len > 0) {
                try result.append(self.allocator, best_sp_id);
                start += best_sp_len;
                word_start = add_dummy_prefix;
                continue;
            }

            if (text[start] == ' ') {
                word_start = true;
                start += 1;
                continue;
            }

            var max_reach: usize = text.len - start;
            {
                var scan: usize = start + 1;
                while (scan < start + max_reach) : (scan += 1) {
                    if (text[scan] == '<') {
                        var sp2 = self.special_tokens.iterator();
                        while (sp2.next()) |entry| {
                            const st = entry.key_ptr.*;
                            if (scan + st.len <= text.len and
                                std.mem.eql(u8, text[scan..][0..st.len], st))
                            {
                                max_reach = scan - start;
                                break;
                            }
                        }
                        if (max_reach == scan - start) break;
                    }
                }
            }

            var best_len: usize = 0;
            var best_id: u32 = 0;

            if (word_start) {
                var buf: [spm_prefix.len + max_spm_token_len]u8 = undefined;
                const max_try = @min(max_reach, max_spm_token_len);
                var tl: usize = max_try;
                while (tl > 0) : (tl -= 1) {
                    if (spm_prefix.len + tl > buf.len) continue;
                    @memcpy(buf[0..spm_prefix.len], spm_prefix);
                    @memcpy(buf[spm_prefix.len..][0..tl], text[start..][0..tl]);
                    if (self.token_to_id.get(buf[0 .. spm_prefix.len + tl])) |id| {
                        best_len = tl;
                        best_id = id;
                        break;
                    }
                }
                if (best_len == 0) {
                    if (self.token_to_id.get(spm_prefix)) |sp_id| {
                        try result.append(self.allocator, sp_id);
                    }
                    word_start = false;
                    continue;
                }
            }

            if (best_len == 0) {
                const max_tok_len = @min(max_reach, max_spm_token_len);
                var try_len: usize = max_tok_len;
                while (try_len > 0) : (try_len -= 1) {
                    if (self.token_to_id.get(text[start..][0..try_len])) |id| {
                        best_len = try_len;
                        best_id = id;
                        break;
                    }
                }
            }

            if (best_len > 0) {
                try result.append(self.allocator, best_id);
                word_start = add_dummy_prefix and (text[start + best_len - 1] == '\n');
                start += best_len;
            } else {
                var hex_buf: [6]u8 = undefined;
                const hex = std.fmt.bufPrint(&hex_buf, "<0x{X:0>2}>", .{text[start]}) catch {
                    start += 1;
                    continue;
                };
                if (self.token_to_id.get(hex)) |id| {
                    try result.append(self.allocator, id);
                } else {
                    try result.append(self.allocator, fallback_unknown_token_id);
                }
                word_start = add_dummy_prefix and (text[start] == '\n');
                start += 1;
            }
        }

        return result.toOwnedSlice(self.allocator);
    }

    pub fn decodeSpm(self: *const BpeTokenizer, tokens: []const u32) ![]u8 {
        var result = std.ArrayList(u8).empty;
        for (tokens) |id| {
            if (id >= self.id_to_token.items.len) continue;
            const tok = self.id_to_token.items[id];
            var i: usize = 0;
            while (i < tok.len) {
                if (i + spm_prefix.len <= tok.len and std.mem.eql(u8, tok[i..][0..spm_prefix.len], spm_prefix)) {
                    try result.append(self.allocator, ' ');
                    i += spm_prefix.len;
                } else {
                    const remaining = tok[i..];
                    const next = std.mem.indexOf(u8, remaining, spm_prefix) orelse remaining.len;
                    try result.appendSlice(self.allocator, remaining[0..next]);
                    i += next;
                }
            }
        }
        return result.toOwnedSlice(self.allocator);
    }
};

test "BpeTokenizer SPM encode/decode roundtrip" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    const vocab = [_][]const u8{ "\xe2\x96\x81hello", "\xe2\x96\x81world", "h", "e", "l", "o", "w", "r", "d" };
    var vocab_slice: [vocab.len][]const u8 = undefined;
    for (&vocab, 0..) |v, i| vocab_slice[i] = v;
    try tok.loadFromGGUFSpm(&vocab_slice, 0);

    const ids = try tok.encodeSpm("hello world");
    defer allocator.free(ids);
    try std.testing.expectEqual(@as(usize, 2), ids.len);

    try std.testing.expectEqual(@as(u32, 0), ids[0]);
    try std.testing.expectEqual(@as(u32, 1), ids[1]);
}

test "BpeTokenizer SPM decode produces text" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    const vocab = [_][]const u8{ "\xe2\x96\x81hello", "\xe2\x96\x81world" };
    var vocab_slice: [vocab.len][]const u8 = undefined;
    for (&vocab, 0..) |v, i| vocab_slice[i] = v;
    try tok.loadFromGGUFSpm(&vocab_slice, 0);

    const decoded = try tok.decodeSpm(&.{0});
    defer allocator.free(decoded);
    try std.testing.expectEqualStrings(" hello", decoded);
}

test "BpeTokenizer SPM decode multiple tokens" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    const vocab = [_][]const u8{ "\xe2\x96\x81hello", "\xe2\x96\x81", "\xe2\x96\x81world" };
    var vocab_slice: [vocab.len][]const u8 = undefined;
    for (&vocab, 0..) |v, i| vocab_slice[i] = v;
    try tok.loadFromGGUFSpm(&vocab_slice, 0);

    const decoded = try tok.decodeSpm(&.{ 0, 2 });
    defer allocator.free(decoded);
    try std.testing.expectEqualStrings(" hello world", decoded);
}

test "BpeTokenizer empty encode" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    const vocab = [_][]const u8{"a"};
    var vocab_slice: [vocab.len][]const u8 = undefined;
    vocab_slice[0] = vocab[0];
    try tok.loadFromGGUFSpm(&vocab_slice, 0);

    const ids = try tok.encodeSpm("");
    defer allocator.free(ids);
    try std.testing.expectEqual(@as(usize, 0), ids.len);
}

test "BpeTokenizer vocabSize" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    const vocab = [_][]const u8{ "a", "b", "c", "d", "e" };
    var vocab_slice: [vocab.len][]const u8 = undefined;
    for (&vocab, 0..) |v, i| vocab_slice[i] = v;
    try tok.loadFromGGUFSpm(&vocab_slice, 4);

    try std.testing.expectEqual(@as(u32, 5), tok.vocab_size);
    try std.testing.expectEqual(@as(u32, 4), tok.eos_token_id);
}

test "BpeTokenizer decode out of range token" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    const vocab = [_][]const u8{"a"};
    var vocab_slice: [vocab.len][]const u8 = undefined;
    vocab_slice[0] = vocab[0];
    try tok.loadFromGGUFSpm(&vocab_slice, 0);

    const decoded = try tok.decodeSpm(&.{999});
    defer allocator.free(decoded);
    try std.testing.expectEqual(@as(usize, 0), decoded.len);
}

test "BpeTokenizer interface via VTable" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    const vocab = [_][]const u8{ "hi", "!" };
    var vocab_slice: [vocab.len][]const u8 = undefined;
    for (&vocab, 0..) |v, i| vocab_slice[i] = v;
    try tok.loadFromGGUFSpm(&vocab_slice, 0);

    var iface = tok.tokenizer();
    try std.testing.expectEqual(@as(u32, 2), iface.vocabSize());
}

test "BPE encode with merge rules" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    const vocab = [_][]const u8{ "a", "b", "c", "ab" };
    var vocab_slice: [vocab.len][]const u8 = undefined;
    for (&vocab, 0..) |v, i| vocab_slice[i] = v;

    const merges = [_][]const u8{"a b"};
    var merges_slice: [merges.len][]const u8 = undefined;
    for (&merges, 0..) |m, i| merges_slice[i] = m;

    try tok.loadFromGGUF(&vocab_slice, &merges_slice, 0);

    const ids = try tok.encode("ab");
    defer allocator.free(ids);
    try std.testing.expectEqual(@as(usize, 1), ids.len);
    try std.testing.expectEqual(@as(u32, 3), ids[0]);
}

test "BPE encode no merge match falls back to individual tokens" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    const vocab = [_][]const u8{ "a", "b", "c", "ab" };
    var vocab_slice: [vocab.len][]const u8 = undefined;
    for (&vocab, 0..) |v, i| vocab_slice[i] = v;
    const merges = [_][]const u8{"a b"};
    var merges_slice: [merges.len][]const u8 = undefined;
    for (&merges, 0..) |m, i| merges_slice[i] = m;

    try tok.loadFromGGUF(&vocab_slice, &merges_slice, 0);

    const ids = try tok.encode("c");
    defer allocator.free(ids);
    try std.testing.expectEqual(@as(usize, 1), ids.len);
    try std.testing.expectEqual(@as(u32, 2), ids[0]);
}

test "BPE decode reverses encode" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    const vocab = [_][]const u8{ "a", "b", "c", "ab" };
    var vocab_slice: [vocab.len][]const u8 = undefined;
    for (&vocab, 0..) |v, i| vocab_slice[i] = v;
    const merges = [_][]const u8{"a b"};
    var merges_slice: [merges.len][]const u8 = undefined;
    for (&merges, 0..) |m, i| merges_slice[i] = m;

    try tok.loadFromGGUF(&vocab_slice, &merges_slice, 0);

    const decoded = try tok.decode(&.{ 3, 2 });
    defer allocator.free(decoded);
    try std.testing.expectEqualStrings("abc", decoded);
}
