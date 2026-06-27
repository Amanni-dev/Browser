const std = @import("std");
const am = @import("amanni");
const agent = am.agent;
const Config = am.AgentConfig;

fn agentThread(app: *am.App, task: []const u8) void {
    const allocator = app.allocator;

    var llm_config = Config.loadLLMConfig(allocator, "llm_config.json") catch |err| {
        std.debug.print("LLM config failed: {s}. Create llm_config.json with your API key.\n", .{@errorName(err)});
        return;
    };
    defer Config.deinitLLMConfig(&llm_config, allocator);

    const agent_config = Config.loadAgentConfig(allocator, "agent_config.json") catch Config.types.AgentConfig{};

    var a = agent.Agent.init(allocator, app, llm_config, agent_config) catch |err| {
        std.debug.print("Agent init failed: {s}\n", .{@errorName(err)});
        return;
    };
    defer a.deinit();

    var result = a.run(task) catch |err| {
        std.debug.print("Agent run failed: {s}\n", .{@errorName(err)});
        return;
    };
    defer result.deinit(allocator);

    std.debug.print("\n=== Final Result ===\n", .{});
    std.debug.print("Success: {s}\n", .{if (result.success) "yes" else "no"});
    std.debug.print("Steps: {d}\n", .{result.steps_taken});
    if (result.content) |c| std.debug.print("Answer: {s}\n", .{c});
}

pub fn run(app: *am.App, task: []const u8) !void {
    var worker_thread = try std.Thread.spawn(.{}, agentThread, .{ app, task });
    defer worker_thread.join();
    app.network.run();
}
