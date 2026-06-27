const std = @import("std");
const types = @import("types.zig");
const api = @import("inference").api;

const Allocator = std.mem.Allocator;

/// Abstract LLM interface supporting both cloud APIs and local models.
pub const LLM = struct {
    allocator: Allocator,
    config: types.LLMConfig,

    // Cloud client (union of all supported providers)
    client: union(enum) {
        openai: api.OpenAiClient,
        gemini: api.GeminiClient,
        none,
    } = .none,

    pub fn init(allocator: Allocator, config: types.LLMConfig) !LLM {
        var self = LLM{
            .allocator = allocator,
            .config = config,
        };

        if (std.mem.eql(u8, config.provider, "cerebras") or
            std.mem.eql(u8, config.provider, "openai") or
            std.mem.eql(u8, config.provider, "groq") or
            std.mem.eql(u8, config.provider, "mistral") or
            std.mem.eql(u8, config.provider, "ollama"))
        {
            const base = config.base_url orelse if (std.mem.eql(u8, config.provider, "cerebras"))
                "https://api.cerebras.ai/v1"
            else if (std.mem.eql(u8, config.provider, "groq"))
                "https://api.groq.com/openai/v1"
            else if (std.mem.eql(u8, config.provider, "mistral"))
                "https://api.mistral.ai/v1"
            else if (std.mem.eql(u8, config.provider, "ollama"))
                "http://localhost:11434/v1"
            else
                "https://api.openai.com/v1";

            self.client = .{ .openai = api.OpenAiClient.init(allocator, config.api_key orelse "", base) };
        } else if (std.mem.eql(u8, config.provider, "gemini")) {
            self.client = .{ .gemini = api.GeminiClient.init(allocator, config.api_key orelse "") };
        } else if (std.mem.eql(u8, config.provider, "local")) {
            // TODO: implement local GGUF inference via inference engine
        }

        return self;
    }

    pub fn deinit(self: *LLM) void {
        // Cloud clients hold no owned resources beyond the slices in config,
        // which are freed separately via Config.deinitLLMConfig.
        _ = self;
    }

    /// Send a completion request and return the raw text response.
    pub fn complete(self: *LLM, system_prompt: []const u8, user_prompt: []const u8) ![]const u8 {
        const req = api.CompletionRequest{
            .model = self.config.model,
            .messages = &.{
                .{ .role = "system", .content = system_prompt },
                .{ .role = "user", .content = user_prompt },
            },
            .max_tokens = 4096,
            .temperature = 0.1,
        };

        switch (self.client) {
            .openai => |*c| {
                const res = try c.complete(req);
                defer self.allocator.free(res.content);
                return self.allocator.dupe(u8, res.content) catch return error.OutOfMemory;
            },
            .gemini => |*c| {
                const res = try c.complete(req);
                defer self.allocator.free(res.content);
                return self.allocator.dupe(u8, res.content) catch return error.OutOfMemory;
            },
            .none => return error.NoLLMConfigured,
        }
    }
};
