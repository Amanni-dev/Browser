const std = @import("std");

/// A single action the agent can take.
pub const Action = struct {
    name: []const u8,
    params: []const u8,

    pub fn deinit(self: *Action, allocator: std.mem.Allocator) void {
        allocator.free(self.name);
        allocator.free(self.params);
    }

    pub fn clone(self: Action, allocator: std.mem.Allocator) !Action {
        return .{
            .name = try allocator.dupe(u8, self.name),
            .params = try allocator.dupe(u8, self.params),
        };
    }
};

/// Result of executing an action.
pub const ActionResult = struct {
    success: bool,
    content: ?[]const u8 = null,
    error_message: ?[]const u8 = null,
    is_done: bool = false,

    pub fn deinit(self: *ActionResult, allocator: std.mem.Allocator) void {
        if (self.content) |c| allocator.free(c);
        if (self.error_message) |e| allocator.free(e);
    }

    pub fn clone(self: ActionResult, allocator: std.mem.Allocator) !ActionResult {
        return .{
            .success = self.success,
            .content = if (self.content) |c| try allocator.dupe(u8, c) else null,
            .error_message = if (self.error_message) |e| try allocator.dupe(u8, e) else null,
            .is_done = self.is_done,
        };
    }
};

/// One step in the agent's history.
pub const Step = struct {
    number: usize,
    actions: []Action,
    results: []ActionResult,
    thought: ?[]const u8 = null,

    pub fn deinit(self: *Step, allocator: std.mem.Allocator) void {
        for (self.actions) |*a| a.deinit(allocator);
        allocator.free(self.actions);
        for (self.results) |*r| r.deinit(allocator);
        allocator.free(self.results);
        if (self.thought) |t| allocator.free(t);
    }
};

/// Agent configuration.
pub const AgentConfig = struct {
    max_steps: usize = 3,
    max_actions_per_step: usize = 3,
    max_failures: usize = 3,
    llm_timeout_ms: usize = 90000,
    step_timeout_ms: usize = 120000,
    use_thinking: bool = true,
};

/// LLM provider configuration (cloud or local).
pub const LLMConfig = struct {
    provider: []const u8, // "openai", "anthropic", "gemini", "groq", "cerebras", "local"
    api_key: ?[]const u8 = null,
    model: []const u8,
    base_url: ?[]const u8 = null,
    local_model_path: ?[]const u8 = null,
};

/// Final result of an agent run.
pub const AgentResult = struct {
    success: bool,
    content: ?[]const u8 = null,
    steps_taken: usize = 0,

    pub fn deinit(self: *AgentResult, allocator: std.mem.Allocator) void {
        if (self.content) |c| allocator.free(c);
    }
};

/// Tool definition for the LLM.
pub const ToolDef = struct {
    name: []const u8,
    description: []const u8,
    schema: []const u8, // JSON schema string
};
