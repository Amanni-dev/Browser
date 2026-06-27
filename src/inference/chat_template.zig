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
const arch_mod = @import("arch.zig");
const ImageTokens = arch_mod.ImageTokens;

pub const Role = enum { user, assistant };

pub const Message = struct {
    role: Role,
    content: []const u8,
};

pub const ChatTemplate = struct {
    system_prefix: []const u8,
    system_suffix: []const u8,
    user_prefix: []const u8,
    user_suffix: []const u8,
    assistant_prefix: []const u8,
    assistant_suffix: []const u8,
    eog_tokens: []const []const u8,
    default_system: ?[]const u8 = null,
    system_role_override: ?struct { prefix: []const u8, suffix: []const u8 } = null,
    generation_prefix: []const u8 = "",

    pub fn format(self: ChatTemplate, allocator: std.mem.Allocator, system_msg: ?[]const u8, user_msg: []const u8) ![]u8 {
        return self.formatConversation(allocator, system_msg, &.{.{ .role = .user, .content = user_msg }});
    }

    pub fn formatConversation(self: ChatTemplate, allocator: std.mem.Allocator, system_msg: ?[]const u8, messages: []const Message) ![]u8 {
        var total_len: usize = self.assistant_prefix.len + self.generation_prefix.len;
        if (self.default_system) |ds| total_len = std.math.add(usize, total_len, self.system_prefix.len + ds.len + self.system_suffix.len) catch return error.OutOfMemory;
        if (system_msg) |sys| {
            if (self.system_role_override) |role| {
                total_len = std.math.add(usize, total_len, role.prefix.len + sys.len + role.suffix.len) catch return error.OutOfMemory;
            } else if (self.default_system == null) {
                total_len = std.math.add(usize, total_len, self.system_prefix.len + sys.len + self.system_suffix.len) catch return error.OutOfMemory;
            }
        }
        for (messages) |msg| {
            const p = if (msg.role == .user) self.user_prefix else self.assistant_prefix;
            const s = if (msg.role == .user) self.user_suffix else self.assistant_suffix;
            total_len = std.math.add(usize, total_len, p.len + msg.content.len + s.len) catch return error.OutOfMemory;
        }
        var result = std.ArrayList(u8).empty;
        try result.ensureTotalCapacity(allocator, total_len);
        if (self.default_system) |ds| {
            try result.appendSlice(allocator, self.system_prefix);
            try result.appendSlice(allocator, ds);
            try result.appendSlice(allocator, self.system_suffix);
        }
        if (system_msg) |sys| {
            if (self.system_role_override) |role| {
                try result.appendSlice(allocator, role.prefix);
                try result.appendSlice(allocator, sys);
                try result.appendSlice(allocator, role.suffix);
            } else if (self.default_system == null) {
                try result.appendSlice(allocator, self.system_prefix);
                try result.appendSlice(allocator, sys);
                try result.appendSlice(allocator, self.system_suffix);
            }
        }
        for (messages) |msg| {
            switch (msg.role) {
                .user => {
                    try result.appendSlice(allocator, self.user_prefix);
                    try result.appendSlice(allocator, msg.content);
                    try result.appendSlice(allocator, self.user_suffix);
                },
                .assistant => {
                    try result.appendSlice(allocator, self.assistant_prefix);
                    try result.appendSlice(allocator, msg.content);
                    try result.appendSlice(allocator, self.assistant_suffix);
                },
            }
        }
        try result.appendSlice(allocator, self.assistant_prefix);
        try result.appendSlice(allocator, self.generation_prefix);
        return result.toOwnedSlice(allocator);
    }

    pub fn formatContinuation(self: ChatTemplate, allocator: std.mem.Allocator, user_msg: []const u8) ![]u8 {
        var result = std.ArrayList(u8).empty;
        const total = std.math.add(usize, self.assistant_suffix.len + self.user_prefix.len, std.math.add(usize, user_msg.len, self.user_suffix.len + self.assistant_prefix.len + self.generation_prefix.len) catch return error.OutOfMemory) catch return error.OutOfMemory;
        try result.ensureTotalCapacity(allocator, total);
        try result.appendSlice(allocator, self.assistant_suffix);
        try result.appendSlice(allocator, self.user_prefix);
        try result.appendSlice(allocator, user_msg);
        try result.appendSlice(allocator, self.user_suffix);
        try result.appendSlice(allocator, self.assistant_prefix);
        try result.appendSlice(allocator, self.generation_prefix);
        return result.toOwnedSlice(allocator);
    }

    pub const chatml = ChatTemplate{
        .system_prefix = "<|im_start|>system\n",
        .system_suffix = "<|im_end|>\n",
        .user_prefix = "<|im_start|>user\n",
        .user_suffix = "",
        .assistant_prefix = "<|im_end|>\n<|im_start|>assistant\n",
        .assistant_suffix = "<|im_end|>\n",
        .eog_tokens = &.{ "<|im_end|>", "<|endoftext|>" },
    };

    pub const qwen35 = ChatTemplate{
        .system_prefix = "<|im_start|>system\n",
        .system_suffix = "<|im_end|>\n",
        .user_prefix = "<|im_start|>user\n",
        .user_suffix = "",
        .assistant_prefix = "<|im_end|>\n<|im_start|>assistant\n",
        .assistant_suffix = "<|im_end|>\n",
        .eog_tokens = &.{ "<|im_end|>", "<|endoftext|>" },
        .generation_prefix = "<think>\n\n</think>\n\n",
    };

    pub const gemma = ChatTemplate{
        .system_prefix = "<start_of_turn>user\n",
        .system_suffix = "\n\n",
        .user_prefix = "<start_of_turn>user\n",
        .user_suffix = "",
        .assistant_prefix = "<end_of_turn>\n<start_of_turn>model\n",
        .assistant_suffix = "<end_of_turn>\n",
        .eog_tokens = &.{ "<end_of_turn>", "<eos>" },
    };

    pub const gemma4 = ChatTemplate{
        .system_prefix = "<|turn>system\n",
        .system_suffix = "<turn|>\n",
        .user_prefix = "<|turn>user\n",
        .user_suffix = "<turn|>\n",
        .assistant_prefix = "<|turn>model\n",
        .assistant_suffix = "<turn|>\n",
        .eog_tokens = &.{ "<turn|>", "<eos>", "<channel|>", "<|endoftext|>", "<|end|>" },
        .generation_prefix = "<|channel>0\n<channel|>",
    };

    pub const glm4 = ChatTemplate{
        .system_prefix = "[gMASK]<sop>",
        .system_suffix = "",
        .user_prefix = "<|user|>",
        .user_suffix = "",
        .assistant_prefix = "<|assistant|>\n",
        .assistant_suffix = "",
        .eog_tokens = &.{ "<|endoftext|>", "<|user|>", "<|observation|>" },
        .default_system = "",
        .generation_prefix = "",
        .system_role_override = .{
            .prefix = "<|system|>\n",
            .suffix = "",
        },
    };

    pub const gpt_oss = ChatTemplate{
        .system_prefix = "<|start|>system<|message|>",
        .system_suffix = "<|end|>",
        .user_prefix = "<|start|>user<|message|>",
        .user_suffix = "",
        .assistant_prefix = "<|end|><|start|>assistant",
        .assistant_suffix = "<|end|>",
        .eog_tokens = &.{ "<|end|>", "<|endoftext|>" },
        .default_system = "You are a helpful assistant.\nReasoning: medium\n# Valid channels: analysis, commentary, final. Channel must be included for every message.",
        .system_role_override = .{
            .prefix = "<|start|>developer<|message|># Instructions\n",
            .suffix = "<|end|>",
        },
    };
};

pub fn injectImageTokens(
    allocator: std.mem.Allocator,
    text_tokens: []const u32,
    insert_pos: usize,
    image_tokens: ImageTokens,
    n_visual_tokens: u32,
) ![]u32 {
    const has_distinct_start = image_tokens.start != image_tokens.pad;
    const has_distinct_end = image_tokens.end != image_tokens.pad;
    const prefix_len: usize = if (has_distinct_start) 1 else 0;
    const suffix_len: usize = if (has_distinct_end) 1 else 0;
    const image_seq_len: usize = prefix_len + @as(usize, n_visual_tokens) + suffix_len;
    const total_len = std.math.add(usize, text_tokens.len, image_seq_len) catch return error.OutOfMemory;
    const result = try allocator.alloc(u32, total_len);
    errdefer allocator.free(result);

    const pos = @min(insert_pos, text_tokens.len);

    @memcpy(result[0..pos], text_tokens[0..pos]);

    var write_pos = pos;
    if (has_distinct_start) {
        result[write_pos] = image_tokens.start;
        write_pos += 1;
    }
    @memset(result[write_pos..][0..n_visual_tokens], image_tokens.pad);
    write_pos += n_visual_tokens;
    if (has_distinct_end) {
        result[write_pos] = image_tokens.end;
        write_pos += 1;
    }

    @memcpy(result[pos + image_seq_len ..], text_tokens[pos..]);

    return result;
}

pub fn findImageInsertPos(tokens: []const u32, prefix_seq: []const u32) usize {
    if (prefix_seq.len == 0) return 0;
    var last_match: usize = 0;
    if (tokens.len >= prefix_seq.len) {
        var i: usize = 0;
        while (i + prefix_seq.len <= tokens.len) : (i += 1) {
            if (std.mem.eql(u32, tokens[i..][0..prefix_seq.len], prefix_seq)) {
                last_match = i + prefix_seq.len;
            }
        }
    }
    return last_match;
}

test "injectImageTokens basic" {
    const alloc = std.testing.allocator;
    const text_tokens = [_]u32{ 10, 20, 30, 40, 50 };
    const img_tokens = ImageTokens{ .start = 219, .end = 230, .pad = 219 };

    const result = try injectImageTokens(alloc, &text_tokens, 2, img_tokens, 3);
    defer alloc.free(result);

    try std.testing.expectEqual(@as(usize, 9), result.len);
    try std.testing.expectEqual(@as(u32, 10), result[0]);
    try std.testing.expectEqual(@as(u32, 20), result[1]);
    try std.testing.expectEqual(@as(u32, 219), result[2]);
    try std.testing.expectEqual(@as(u32, 219), result[3]);
    try std.testing.expectEqual(@as(u32, 219), result[4]);
    try std.testing.expectEqual(@as(u32, 230), result[5]);
    try std.testing.expectEqual(@as(u32, 30), result[6]);
    try std.testing.expectEqual(@as(u32, 40), result[7]);
    try std.testing.expectEqual(@as(u32, 50), result[8]);
}

test "injectImageTokens at start" {
    const alloc = std.testing.allocator;
    const text_tokens = [_]u32{ 100, 200 };
    const img_tokens = ImageTokens{ .start = 5, .end = 6, .pad = 7 };

    const result = try injectImageTokens(alloc, &text_tokens, 0, img_tokens, 2);
    defer alloc.free(result);

    try std.testing.expectEqual(@as(usize, 6), result.len);
    try std.testing.expectEqual(@as(u32, 5), result[0]);
    try std.testing.expectEqual(@as(u32, 7), result[1]);
    try std.testing.expectEqual(@as(u32, 7), result[2]);
    try std.testing.expectEqual(@as(u32, 6), result[3]);
    try std.testing.expectEqual(@as(u32, 100), result[4]);
    try std.testing.expectEqual(@as(u32, 200), result[5]);
}

test "findImageInsertPos" {
    const tokens = [_]u32{ 2, 106, 10, 42, 43 };
    const prefix = [_]u32{ 106, 10 };
    try std.testing.expectEqual(@as(usize, 3), findImageInsertPos(&tokens, &prefix));
    const missing = [_]u32{ 999, 888 };
    try std.testing.expectEqual(@as(usize, 0), findImageInsertPos(&tokens, &missing));
    const single = [_]u32{42};
    try std.testing.expectEqual(@as(usize, 4), findImageInsertPos(&tokens, &single));
    const with_dup = [_]u32{ 105, 9731, 107, 98, 105, 2364, 107, 3689 };
    const prefix2 = [_]u32{ 2364, 107 };
    try std.testing.expectEqual(@as(usize, 7), findImageInsertPos(&with_dup, &prefix2));
}

test "chatml format basic" {
    const result = try ChatTemplate.chatml.format(std.testing.allocator, null, "Hi");
    defer std.testing.allocator.free(result);
    try std.testing.expectEqualStrings("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n", result);
}

test "chatml format with system" {
    const result = try ChatTemplate.chatml.format(std.testing.allocator, "Be helpful", "Hello");
    defer std.testing.allocator.free(result);
    try std.testing.expect(std.mem.startsWith(u8, result, "<|im_start|>system\nBe helpful<|im_end|>\n"));
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nBe helpful<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n",
        result,
    );
}

test "gemma format basic" {
    const result = try ChatTemplate.gemma.format(std.testing.allocator, null, "Hi");
    defer std.testing.allocator.free(result);
    try std.testing.expectEqualStrings("<start_of_turn>user\nHi<end_of_turn>\n<start_of_turn>model\n", result);
}

test "gpt_oss format has default system" {
    const result = try ChatTemplate.gpt_oss.format(std.testing.allocator, null, "Hi");
    defer std.testing.allocator.free(result);
    const sys_pos = std.mem.indexOf(u8, result, "You are a helpful assistant.") orelse return error.TestUnexpectedResult;
    const user_pos = std.mem.indexOf(u8, result, "<|start|>user<|message|>Hi") orelse return error.TestUnexpectedResult;
    try std.testing.expect(sys_pos < user_pos);
    try std.testing.expect(std.mem.endsWith(u8, result, "<|end|><|start|>assistant"));
}

test "chatml multi-turn conversation" {
    const messages = &[_]Message{
        .{ .role = .user, .content = "hello" },
        .{ .role = .assistant, .content = "Hi there!" },
        .{ .role = .user, .content = "my name is marcel" },
    };
    const result = try ChatTemplate.chatml.formatConversation(std.testing.allocator, null, messages);
    defer std.testing.allocator.free(result);
    const pos_u1 = std.mem.indexOf(u8, result, "<|im_start|>user\nhello") orelse return error.TestUnexpectedResult;
    const pos_a1 = std.mem.indexOf(u8, result, "<|im_start|>assistant\nHi there!<|im_end|>") orelse return error.TestUnexpectedResult;
    const pos_u2 = std.mem.indexOf(u8, result, "<|im_start|>user\nmy name is marcel") orelse return error.TestUnexpectedResult;
    try std.testing.expect(pos_u1 < pos_a1);
    try std.testing.expect(pos_a1 < pos_u2);
    try std.testing.expect(std.mem.endsWith(u8, result, "<|im_start|>assistant\n"));
}

test "gemma multi-turn conversation" {
    const messages = &[_]Message{
        .{ .role = .user, .content = "hello" },
        .{ .role = .assistant, .content = "Hi!" },
        .{ .role = .user, .content = "what is my name?" },
    };
    const result = try ChatTemplate.gemma.formatConversation(std.testing.allocator, null, messages);
    defer std.testing.allocator.free(result);
    const pos_u1 = std.mem.indexOf(u8, result, "<start_of_turn>user\nhello") orelse return error.TestUnexpectedResult;
    const pos_a1 = std.mem.indexOf(u8, result, "<start_of_turn>model\nHi!<end_of_turn>") orelse return error.TestUnexpectedResult;
    const pos_u2 = std.mem.indexOf(u8, result, "<start_of_turn>user\nwhat is my name?") orelse return error.TestUnexpectedResult;
    try std.testing.expect(pos_u1 < pos_a1);
    try std.testing.expect(pos_a1 < pos_u2);
    try std.testing.expect(std.mem.endsWith(u8, result, "<start_of_turn>model\n"));
}

test "chatml continuation for KV cache reuse" {
    const result = try ChatTemplate.chatml.formatContinuation(std.testing.allocator, "what is my name?");
    defer std.testing.allocator.free(result);
    try std.testing.expect(std.mem.startsWith(u8, result, "<|im_end|>\n"));
    try std.testing.expect(std.mem.indexOf(u8, result, "<|im_start|>user\nwhat is my name?") != null);
    try std.testing.expect(std.mem.endsWith(u8, result, "<|im_start|>assistant\n"));
}

test "gemma continuation for KV cache reuse" {
    const result = try ChatTemplate.gemma.formatContinuation(std.testing.allocator, "what is my name?");
    defer std.testing.allocator.free(result);
    try std.testing.expect(std.mem.startsWith(u8, result, "<end_of_turn>\n"));
    try std.testing.expect(std.mem.indexOf(u8, result, "<start_of_turn>user\nwhat is my name?") != null);
    try std.testing.expect(std.mem.endsWith(u8, result, "<start_of_turn>model\n"));
}

test "qwen35 format includes generation prefix" {
    const result = try ChatTemplate.qwen35.format(std.testing.allocator, null, "Hi");
    defer std.testing.allocator.free(result);
    try std.testing.expect(std.mem.endsWith(u8, result, "<|im_start|>assistant\n<think>\n\n</think>\n\n"));
}

test "qwen35 continuation includes generation prefix" {
    const result = try ChatTemplate.qwen35.formatContinuation(std.testing.allocator, "what?");
    defer std.testing.allocator.free(result);
    try std.testing.expect(std.mem.endsWith(u8, result, "<|im_start|>assistant\n<think>\n\n</think>\n\n"));
}

test "glm4 format includes sop prefix and generation prefix" {
    const result = try ChatTemplate.glm4.format(std.testing.allocator, null, "What is 2+2?");
    defer std.testing.allocator.free(result);
    try std.testing.expect(std.mem.startsWith(u8, result, "[gMASK]<sop>"));
    try std.testing.expect(std.mem.indexOf(u8, result, "<|user|>What is 2+2?") != null);
    try std.testing.expect(std.mem.endsWith(u8, result, "<|assistant|>\n"));
}

test "glm4 format with system message uses system_role_override" {
    const result = try ChatTemplate.glm4.format(std.testing.allocator, "You are helpful.", "Hi");
    defer std.testing.allocator.free(result);
    try std.testing.expect(std.mem.indexOf(u8, result, "<|system|>\nYou are helpful.") != null);
    try std.testing.expect(std.mem.startsWith(u8, result, "[gMASK]<sop>"));
}

test "gemma4 format includes generation prefix for channel 0" {
    const result = try ChatTemplate.gemma4.format(std.testing.allocator, null, "Hi");
    defer std.testing.allocator.free(result);
    try std.testing.expect(std.mem.endsWith(u8, result, "<|turn>model\n<|channel>0\n<channel|>"));
    try std.testing.expect(std.mem.indexOf(u8, result, "<|turn>user\nHi<turn|>") != null);
}

test "gemma4 continuation includes generation prefix" {
    const result = try ChatTemplate.gemma4.formatContinuation(std.testing.allocator, "next?");
    defer std.testing.allocator.free(result);
    try std.testing.expect(std.mem.endsWith(u8, result, "<|turn>model\n<|channel>0\n<channel|>"));
}

test "gpt_oss multi-turn conversation" {
    const messages = &[_]Message{
        .{ .role = .user, .content = "hello" },
        .{ .role = .assistant, .content = "Hi!" },
        .{ .role = .user, .content = "what is 2+2?" },
    };
    const result = try ChatTemplate.gpt_oss.formatConversation(std.testing.allocator, null, messages);
    defer std.testing.allocator.free(result);
    const pos_u1 = std.mem.indexOf(u8, result, "hello") orelse return error.TestUnexpectedResult;
    const pos_a1 = std.mem.indexOf(u8, result, "Hi!") orelse return error.TestUnexpectedResult;
    const pos_u2 = std.mem.indexOf(u8, result, "what is 2+2?") orelse return error.TestUnexpectedResult;
    try std.testing.expect(pos_u1 < pos_a1);
    try std.testing.expect(pos_a1 < pos_u2);
    try std.testing.expect(std.mem.endsWith(u8, result, "<|end|><|start|>assistant"));
}

test "glm4 multi-turn conversation" {
    const messages = &[_]Message{
        .{ .role = .user, .content = "hello" },
        .{ .role = .assistant, .content = "Hi!" },
        .{ .role = .user, .content = "what is 2+2?" },
    };
    const result = try ChatTemplate.glm4.formatConversation(std.testing.allocator, null, messages);
    defer std.testing.allocator.free(result);
    const pos_u1 = std.mem.indexOf(u8, result, "hello") orelse return error.TestUnexpectedResult;
    const pos_a1 = std.mem.indexOf(u8, result, "Hi!") orelse return error.TestUnexpectedResult;
    const pos_u2 = std.mem.indexOf(u8, result, "what is 2+2?") orelse return error.TestUnexpectedResult;
    try std.testing.expect(pos_u1 < pos_a1);
    try std.testing.expect(pos_a1 < pos_u2);
    try std.testing.expect(std.mem.endsWith(u8, result, "<|assistant|>\n"));
}

test "continuation matches full format suffix" {
    const alloc = std.testing.allocator;
    const response = "Hi there!";
    const user2 = "what is my name?";

    const full = try ChatTemplate.chatml.formatConversation(alloc, null, &.{
        .{ .role = .user, .content = "hello" },
        .{ .role = .assistant, .content = response },
        .{ .role = .user, .content = user2 },
    });
    defer alloc.free(full);

    const cont = try ChatTemplate.chatml.formatContinuation(alloc, user2);
    defer alloc.free(cont);

    try std.testing.expect(std.mem.endsWith(u8, full, cont));
}
