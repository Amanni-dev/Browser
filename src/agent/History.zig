const std = @import("std");
const types = @import("types.zig");

const Allocator = std.mem.Allocator;

/// Tracks the agent's execution history across steps.
pub const History = struct {
    allocator: Allocator,
    steps: std.ArrayList(types.Step),

    pub fn init(allocator: Allocator) History {
        return .{
            .allocator = allocator,
            .steps = std.ArrayList(types.Step).empty,
        };
    }

    pub fn deinit(self: *History) void {
        for (self.steps.items) |*step| {
            step.deinit(self.allocator);
        }
        self.steps.deinit(self.allocator);
    }

    pub fn addStep(
        self: *History,
        actions: []types.Action,
        results: []types.ActionResult,
        thought: ?[]const u8,
    ) !void {
        const step = types.Step{
            .number = self.steps.items.len + 1,
            .actions = actions,
            .results = results,
            .thought = if (thought) |t| try self.allocator.dupe(u8, t) else null,
        };
        try self.steps.append(self.allocator, step);
    }

    pub fn lastStep(self: *const History) ?*const types.Step {
        if (self.steps.items.len == 0) return null;
        return &self.steps.items[self.steps.items.len - 1];
    }

    pub fn isSuccessful(self: *const History) ?bool {
        const last = self.lastStep() orelse return null;
        for (last.results) |result| {
            if (result.is_done) return result.success;
        }
        return null;
    }

    pub fn finalResult(self: *const History) ?[]const u8 {
        const last = self.lastStep() orelse return null;
        for (last.results) |result| {
            if (result.is_done and result.content != null) return result.content;
        }
        return null;
    }

    pub fn errorCount(self: *const History) usize {
        var count: usize = 0;
        for (self.steps.items) |step| {
            for (step.results) |result| {
                if (!result.success) count += 1;
            }
        }
        return count;
    }
};
