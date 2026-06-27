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

pub var yield_fn: ?*const fn () void = null;

pub const Message = struct {
    role: []const u8,
    content: []const u8,
};

pub const CompletionRequest = struct {
    model: []const u8,
    messages: []const Message,
    max_tokens: u32 = 4096,
    temperature: f32 = 0.1,
};

pub const CompletionResponse = struct {
    content: []const u8,
};

pub const ApiError = error{
    HttpError,
    BadStatus,
    JsonParseError,
    NoContent,
    OutOfMemory,
    CurlFailed,
};

fn postJson(
    allocator: Allocator,
    url: []const u8,
    api_key: ?[]const u8,
    body: []const u8,
) ApiError![]const u8 {
    var tmp_buf: [128]u8 = undefined;
    const tmp_path = std.fmt.bufPrint(&tmp_buf, "/tmp/lightpanda_llm_body_{d}", .{std.time.milliTimestamp()}) catch return error.OutOfMemory;

    {
        const file = std.fs.createFileAbsolute(tmp_path, .{ .truncate = true }) catch return error.CurlFailed;
        defer file.close();
        file.writeAll(body) catch return error.CurlFailed;
    }
    defer std.fs.deleteFileAbsolute(tmp_path) catch {};

    var resp_buf: [128]u8 = undefined;
    const resp_path = std.fmt.bufPrint(&resp_buf, "/tmp/lightpanda_llm_resp_{d}", .{std.time.milliTimestamp()}) catch return error.OutOfMemory;

    var argv_buf: [22][]const u8 = undefined;
    var argc: usize = 0;

    argv_buf[argc] = "curl";
    argc += 1;
    argv_buf[argc] = "-s";
    argc += 1;
    argv_buf[argc] = "--max-redirs";
    argc += 1;
    argv_buf[argc] = "0";
    argc += 1;
    argv_buf[argc] = "--connect-timeout";
    argc += 1;
    argv_buf[argc] = "10";
    argc += 1;
    argv_buf[argc] = "-X";
    argc += 1;
    argv_buf[argc] = "POST";
    argc += 1;
    argv_buf[argc] = "-H";
    argc += 1;
    argv_buf[argc] = "Content-Type: application/json";
    argc += 1;
    if (api_key) |key| {
        var auth_buf: [256]u8 = undefined;
        const auth = std.fmt.bufPrint(&auth_buf, "Authorization: Bearer {s}", .{key}) catch return error.OutOfMemory;
        argv_buf[argc] = "-H";
        argc += 1;
        argv_buf[argc] = auth;
        argc += 1;
    }
    var data_buf: [256]u8 = undefined;
    const data_arg = std.fmt.bufPrint(&data_buf, "@{s}", .{tmp_path}) catch return error.OutOfMemory;
    argv_buf[argc] = "--data-binary";
    argc += 1;
    argv_buf[argc] = data_arg;
    argc += 1;
    argv_buf[argc] = "-o";
    argc += 1;
    argv_buf[argc] = resp_path;
    argc += 1;
    argv_buf[argc] = "-w";
    argc += 1;
    argv_buf[argc] = "%{http_code}";
    argc += 1;
    argv_buf[argc] = url;
    argc += 1;

    var child = std.process.Child.init(argv_buf[0..argc], allocator);
    child.stdout_behavior = .Pipe;
    child.stderr_behavior = .Pipe;

    child.spawn() catch return error.CurlFailed;

    var poller = std.Io.poll(allocator, enum { stdout, stderr }, .{
        .stdout = child.stdout.?,
        .stderr = child.stderr.?,
    });
    defer poller.deinit();

    while (true) {
        if (yield_fn) |y| y();
        const has_more = poller.pollTimeout(50_000_000) catch return error.CurlFailed;
        if (!has_more) break;
    }

    const stdout_bytes = poller.toOwnedSlice(.stdout) catch return error.CurlFailed;
    defer allocator.free(stdout_bytes);
    const stderr_bytes = poller.toOwnedSlice(.stderr) catch return error.CurlFailed;
    defer allocator.free(stderr_bytes);

    const term = child.wait() catch return error.CurlFailed;
    switch (term) {
        .Exited => |code| if (code != 0) {
            if (stderr_bytes.len > 0) {
                std.log.err("LLM API curl stderr: {s}\n", .{stderr_bytes});
            }
            return error.CurlFailed;
        },
        else => return error.CurlFailed,
    }

    const status_str = std.mem.trim(u8, stdout_bytes, " \t\r\n");
    const status = std.fmt.parseInt(u16, status_str, 10) catch {
        std.log.err("LLM API: could not parse HTTP status: '{s}'\n", .{stdout_bytes});
        return error.CurlFailed;
    };

    const resp_file = std.fs.openFileAbsolute(resp_path, .{}) catch |err| {
        std.log.err("LLM API: failed to open response file: {s}\n", .{@errorName(err)});
        return error.CurlFailed;
    };
    defer {
        resp_file.close();
        std.fs.deleteFileAbsolute(resp_path) catch {};
    }

    const resp_body = resp_file.readToEndAlloc(allocator, 10 * 1024 * 1024) catch return error.CurlFailed;

    if (status < 200 or status >= 300) {
        std.log.err("LLM API HTTP {d}: {s}\n", .{ status, resp_body });
        allocator.free(resp_body);
        return error.BadStatus;
    }

    return resp_body;
}

pub const OpenAiClient = struct {
    allocator: Allocator,
    base_url: []const u8,
    api_key: []const u8,

    pub fn init(allocator: Allocator, api_key: []const u8, base_url: []const u8) OpenAiClient {
        return .{
            .allocator = allocator,
            .base_url = base_url,
            .api_key = api_key,
        };
    }

    pub fn complete(self: *OpenAiClient, req: CompletionRequest) ApiError!CompletionResponse {
        const Msg = struct {
            role: []const u8,
            content: []const u8,
        };
        const Body = struct {
            model: []const u8,
            messages: []const Msg,
            max_tokens: usize,
            temperature: f32,
            stream: bool,
        };

        var msgs = try self.allocator.alloc(Msg, req.messages.len);
        defer self.allocator.free(msgs);
        for (req.messages, 0..) |m, i| {
            msgs[i] = .{ .role = m.role, .content = m.content };
        }

        const body = Body{
            .model = req.model,
            .messages = msgs,
            .max_tokens = req.max_tokens,
            .temperature = req.temperature,
            .stream = false,
        };

        const body_json = try std.json.Stringify.valueAlloc(self.allocator, body, .{});
        defer self.allocator.free(body_json);

        const url = std.fmt.allocPrint(self.allocator, "{s}/chat/completions", .{self.base_url}) catch return error.OutOfMemory;
        defer self.allocator.free(url);

        const api_key_opt = if (self.api_key.len > 0) self.api_key else null;
        const raw = try postJson(self.allocator, url, api_key_opt, body_json);
        defer self.allocator.free(raw);

        return parseOpenAiResponse(self.allocator, raw);
    }
};

fn parseOpenAiResponse(allocator: Allocator, raw: []const u8) ApiError!CompletionResponse {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch |err| {
        std.log.err("LLM API JSON parse error ({s}). Body: {s}\n", .{ @errorName(err), raw });
        return error.JsonParseError;
    };
    defer parsed.deinit();

    const root = parsed.value;
    if (root != .object) {
        std.log.err("LLM API: root is not a JSON object\n", .{});
        return error.JsonParseError;
    }

    if (root.object.get("error")) |err_val| {
        const err_msg = if (err_val == .object and err_val.object.get("message") != null)
            (if (err_val.object.get("message").? == .string) err_val.object.get("message").?.string else "unknown")
        else
            "unknown API error";
        std.log.err("LLM API returned error: {s}\n", .{err_msg});
        return error.BadStatus;
    }

    const choices = root.object.get("choices") orelse {
        std.log.err("LLM API: missing choices field\n", .{});
        return error.NoContent;
    };
    if (choices.array.items.len == 0) {
        std.log.err("LLM API: empty choices array\n", .{});
        return error.NoContent;
    }
    const first = choices.array.items[0];
    const message = first.object.get("message") orelse {
        std.log.err("LLM API: missing message in first choice\n", .{});
        return error.NoContent;
    };
    const content = message.object.get("content") orelse {
        std.log.err("LLM API: missing content in message\n", .{});
        return error.NoContent;
    };
    if (content != .string) {
        std.log.err("LLM API: content is not a string\n", .{});
        return error.NoContent;
    }
    return .{ .content = try allocator.dupe(u8, content.string) };
}

pub const GeminiClient = struct {
    allocator: Allocator,
    api_key: []const u8,

    pub fn init(allocator: Allocator, api_key: []const u8) GeminiClient {
        return .{
            .allocator = allocator,
            .api_key = api_key,
        };
    }

    pub fn complete(self: *GeminiClient, req: CompletionRequest) ApiError!CompletionResponse {
        const model = if (std.mem.startsWith(u8, req.model, "models/")) req.model else try std.fmt.allocPrint(self.allocator, "models/{s}", .{req.model});
        defer if (!std.mem.startsWith(u8, req.model, "models/")) self.allocator.free(model);

        const url = try std.fmt.allocPrint(self.allocator, "https://generativelanguage.googleapis.com/v1beta/{s}:generateContent?key={s}", .{ model, self.api_key });
        defer self.allocator.free(url);

        const Part = struct { text: []const u8 };
        const Msg = struct {
            role: []const u8,
            parts: []const Part,
        };
        const Body = struct {
            contents: []const Msg,
            generationConfig: struct {
                maxOutputTokens: usize,
                temperature: f32,
            },
        };

        var msgs = try self.allocator.alloc(Msg, req.messages.len);
        defer self.allocator.free(msgs);
        for (req.messages, 0..) |m, i| {
            const parts = try self.allocator.alloc(Part, 1);
            defer self.allocator.free(parts);
            parts[0] = .{ .text = m.content };
            msgs[i] = .{ .role = m.role, .parts = parts };
        }

        const body = Body{
            .contents = msgs,
            .generationConfig = .{
                .maxOutputTokens = req.max_tokens,
                .temperature = req.temperature,
            },
        };

        const body_json = try std.json.Stringify.valueAlloc(self.allocator, body, .{});
        defer self.allocator.free(body_json);

        const raw = try postJson(self.allocator, url, null, body_json);
        defer self.allocator.free(raw);

        return parseGeminiResponse(self.allocator, raw);
    }
};

fn parseGeminiResponse(allocator: Allocator, raw: []const u8) ApiError!CompletionResponse {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch |err| {
        std.log.err("Gemini API JSON parse error ({s}). Body: {s}\n", .{ @errorName(err), raw });
        return error.JsonParseError;
    };
    defer parsed.deinit();

    const root = parsed.value;
    if (root != .object) {
        std.log.err("Gemini API: root is not a JSON object\n", .{});
        return error.JsonParseError;
    }

    if (root.object.get("error")) |err_val| {
        const err_msg = if (err_val == .object and err_val.object.get("message") != null)
            (if (err_val.object.get("message").? == .string) err_val.object.get("message").?.string else "unknown")
        else
            "unknown API error";
        std.log.err("Gemini API returned error: {s}\n", .{err_msg});
        return error.BadStatus;
    }

    const candidates = root.object.get("candidates") orelse {
        std.log.err("Gemini API: missing candidates field\n", .{});
        return error.NoContent;
    };
    if (candidates.array.items.len == 0) {
        std.log.err("Gemini API: empty candidates array\n", .{});
        return error.NoContent;
    }
    const first = candidates.array.items[0];
    const content = first.object.get("content") orelse {
        std.log.err("Gemini API: missing content in first candidate\n", .{});
        return error.NoContent;
    };
    const parts = content.object.get("parts") orelse {
        std.log.err("Gemini API: missing parts in content\n", .{});
        return error.NoContent;
    };
    if (parts.array.items.len == 0) {
        std.log.err("Gemini API: empty parts array\n", .{});
        return error.NoContent;
    }
    const text = parts.array.items[0].object.get("text") orelse {
        std.log.err("Gemini API: missing text in first part\n", .{});
        return error.NoContent;
    };
    if (text != .string) {
        std.log.err("Gemini API: text is not a string\n", .{});
        return error.NoContent;
    }
    return .{ .content = try allocator.dupe(u8, text.string) };
}
