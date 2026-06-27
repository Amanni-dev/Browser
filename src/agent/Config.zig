const std = @import("std");
pub const types = @import("types.zig");

pub const ConfigError = error{
    MissingLLMConfig,
    InvalidLLMConfig,
};

/// Load LLM configuration from a JSON file.
/// Expected format:
///   { "provider": "cerebras", "api_key": "...", "model": "gpt-oss-120b" }
///   { "provider": "local", "model": "qwen3-0.6b", "local_model_path": "/path/to/model.gguf" }
pub fn loadLLMConfig(allocator: std.mem.Allocator, path: []const u8) !types.LLMConfig {
    const file = std.fs.cwd().openFile(path, .{}) catch |err| {
        std.log.err("LLM config file not found: {s} ({s})\n", .{ path, @errorName(err) });
        return ConfigError.MissingLLMConfig;
    };
    defer file.close();

    const content = try file.readToEndAlloc(allocator, 1024 * 1024);
    defer allocator.free(content);

    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, content, .{});
    defer parsed.deinit();

    const root = parsed.value;
    if (root != .object) return ConfigError.InvalidLLMConfig;

    var config = types.LLMConfig{
        .provider = try allocator.dupe(u8, if (root.object.get("provider")) |v| (if (v == .string) v.string else "cerebras") else "cerebras"),
        .model = try allocator.dupe(u8, if (root.object.get("model")) |v| (if (v == .string) v.string else "gpt-oss-120b") else "gpt-oss-120b"),
    };

    if (root.object.get("api_key")) |v| {
        if (v == .string) config.api_key = try allocator.dupe(u8, v.string);
    }
    if (root.object.get("base_url")) |v| {
        if (v == .string) config.base_url = try allocator.dupe(u8, v.string);
    }
    if (root.object.get("local_model_path")) |v| {
        if (v == .string) config.local_model_path = try allocator.dupe(u8, v.string);
    }

    return config;
}

/// Load agent configuration from a JSON file.
pub fn loadAgentConfig(allocator: std.mem.Allocator, path: []const u8) !types.AgentConfig {
    const file = std.fs.cwd().openFile(path, .{}) catch |err| {
        std.log.debug("{s}\n", .{@errorName(err)});
        return .{};
    };
    defer file.close();

    const content = try file.readToEndAlloc(allocator, 1024 * 1024);
    defer allocator.free(content);

    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, content, .{});
    defer parsed.deinit();

    const root = parsed.value;
    if (root != .object) return .{};

    var config: types.AgentConfig = .{};

    if (root.object.get("max_steps")) |v| {
        if (v == .integer) config.max_steps = @intCast(v.integer);
    }
    if (root.object.get("max_actions_per_step")) |v| {
        if (v == .integer) config.max_actions_per_step = @intCast(v.integer);
    }
    if (root.object.get("max_failures")) |v| {
        if (v == .integer) config.max_failures = @intCast(v.integer);
    }
    if (root.object.get("use_thinking")) |v| {
        if (v == .bool) config.use_thinking = v.bool;
    }

    return config;
}

pub fn deinitLLMConfig(config: *types.LLMConfig, allocator: std.mem.Allocator) void {
    allocator.free(config.provider);
    allocator.free(config.model);
    if (config.api_key) |k| allocator.free(k);
    if (config.base_url) |u| allocator.free(u);
    if (config.local_model_path) |p| allocator.free(p);
}
