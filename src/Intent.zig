const std = @import("std");

pub const Intent = union(enum) {
    url: []const u8,
    search: []const u8,
};

pub fn looksLikeUrl(input: []const u8) bool {
    if (std.mem.startsWith(u8, input, "http://")) return true;
    if (std.mem.startsWith(u8, input, "https://")) return true;
    if (std.mem.startsWith(u8, input, "www.")) return true;
    if (std.mem.startsWith(u8, input, "localhost")) return true;
    if (std.mem.startsWith(u8, input, "127.")) return true;
    if (std.mem.startsWith(u8, input, "0.0.0.0")) return true;
    if (std.mem.indexOfScalar(u8, input, ' ') != null) return false;
    if (std.mem.indexOfScalar(u8, input, '.') != null) return true;
    return false;
}

fn normalizeUrl(allocator: std.mem.Allocator, input: []const u8) ![]const u8 {
    if (std.mem.startsWith(u8, input, "http://")) {
        return try allocator.dupe(u8, input);
    }
    if (std.mem.startsWith(u8, input, "https://")) {
        return try allocator.dupe(u8, input);
    }
    if (std.mem.startsWith(u8, input, "localhost") or std.mem.startsWith(u8, input, "127.") or std.mem.startsWith(u8, input, "0.0.0.0")) {
        return try std.fmt.allocPrint(allocator, "http://{s}", .{input});
    }
    return try std.fmt.allocPrint(allocator, "https://{s}", .{input});
}

pub fn parse(allocator: std.mem.Allocator, input: []const u8) !Intent {
    const trimmed = std.mem.trim(u8, input, &std.ascii.whitespace);
    if (trimmed.len == 0) return error.EmptyInput;

    if (looksLikeUrl(trimmed)) {
        const url = try normalizeUrl(allocator, trimmed);
        return .{ .url = url };
    }

    return .{ .search = try allocator.dupe(u8, trimmed) };
}
