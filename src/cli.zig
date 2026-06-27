const std = @import("std");

pub const Args = union(enum) {
    help,
    version,
    input: []const u8,
    agent: []const u8,
    interface,
};

pub const VERSION = "0.1.0"; // Will be replaced by build_config.version

const usage_text =
    \\Usage:
    \\  amanni <url-or-query>
    \\  amanni agent "<task>"
    \\  amanni interface
    \\  amanni --help
    \\  amanni --version
    \\
    \\Examples:
    \\  amanni https://example.com
    \\  amanni example.com
    \\  amanni "amanni headless browser"
    \\  amanni agent "Find the latest release on GitHub"
    \\  amanni interface
    \\
    \\Behavior:
    \\  URL-like input opens directly.
    \\  Other input is searched on DuckDuckGo.
    \\  agent mode runs an autonomous agent on the given task.
    \\  interface mode opens the native UI window.
    \\  Output is Markdown.
    \\
;

pub fn parse(allocator: std.mem.Allocator) !Args {
    var args = try std.process.argsWithAllocator(allocator);
    defer args.deinit();

    const exec_name = args.next() orelse "amanni";
    _ = exec_name;

    const first = args.next() orelse return .help;

    if (std.mem.eql(u8, first, "--help") or std.mem.eql(u8, first, "-h")) {
        return .help;
    }
    if (std.mem.eql(u8, first, "--version") or std.mem.eql(u8, first, "-v")) {
        return .version;
    }

    // Reject anything that looks like an unsupported flag
    if (std.mem.startsWith(u8, first, "-")) {
        std.debug.print("Error: unknown option {s}\n\n{s}", .{ first, usage_text });
        std.process.exit(1);
    }

    const old_commands = .{ "fetch", "serve", "mcp" };
    inline for (old_commands) |cmd| {
        if (std.mem.eql(u8, first, cmd)) {
            std.debug.print("Error: {s} is no longer a valid command\n\n{s}", .{ cmd, usage_text });
            std.process.exit(1);
        }
    }

    // Handle agent command
    if (std.mem.eql(u8, first, "agent")) {
        var task: std.ArrayList(u8) = .empty;
        defer task.deinit(allocator);
        while (args.next()) |arg| {
            if (task.items.len > 0) try task.append(allocator, ' ');
            try task.appendSlice(allocator, arg);
        }
        if (task.items.len == 0) {
            std.debug.print("Error: agent requires a task\n\n{s}", .{usage_text});
            std.process.exit(1);
        }
        return .{ .agent = try task.toOwnedSlice(allocator) };
    }

    // Handle interface command
    if (std.mem.eql(u8, first, "interface")) {
        return .interface;
    }

    // Join remaining args into a single input string
    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(allocator);
    try input.appendSlice(allocator, first);
    while (args.next()) |arg| {
        try input.append(allocator, ' ');
        try input.appendSlice(allocator, arg);
    }

    return .{ .input = try input.toOwnedSlice(allocator) };
}

pub fn printUsage() void {
    std.debug.print("{s}", .{usage_text});
}

pub fn printVersion(comptime version: []const u8) void {
    std.debug.print("{s}\n", .{version});
}
