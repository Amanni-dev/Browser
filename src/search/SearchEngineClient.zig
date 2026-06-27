const std = @import("std");

/// Light client for the Mix Search Engine (search-engine backend).
/// Communicates via HTTP to localhost:8080 (configurable).
/// Uses raw TCP + HTTP/1.1 to avoid std.http.Client API churn across Zig versions.
pub const SearchEngineClient = struct {
    allocator: std.mem.Allocator,
    base_url: []const u8,
    api_key: ?[]const u8,

    pub fn init(allocator: std.mem.Allocator, base_url: []const u8, api_key: ?[]const u8) SearchEngineClient {
        return .{
            .allocator = allocator,
            .base_url = base_url,
            .api_key = api_key,
        };
    }

    pub fn deinit(self: *SearchEngineClient) void {
        _ = self;
    }

    /// Availability check: does the index have relevant content for this query?
    /// Returns null if the search-engine is unreachable.
    pub fn availability(self: *SearchEngineClient, q: []const u8) !?AvailabilityResult {
        const path = try std.fmt.allocPrint(self.allocator, "/v1/availability?q={s}", .{
            try percentEncode(self.allocator, q),
        });
        defer self.allocator.free(path);

        const body = try self.httpGet(path);
        defer if (body) |b| self.allocator.free(b);
        if (body == null) return null;

        // Parse JSON response: {"hasResults":true,"count":47,"freshness":0.95}
        var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, body.?, .{}) catch return null;
        defer parsed.deinit();

        const obj = parsed.value.object;
        const has_results = obj.get("hasResults") orelse return null;
        const count = obj.get("count") orelse return null;
        const freshness = obj.get("freshness") orelse return null;

        return AvailabilityResult{
            .has_results = has_results.bool,
            .count = @intCast(count.integer),
            .freshness = freshness.float,
        };
    }

    /// Full search query against the native index.
    /// Returns Markdown DOM results or null if unavailable.
    pub fn query(self: *SearchEngineClient, q: []const u8, top_k: u32) !?[]const u8 {
        const path = try std.fmt.allocPrint(self.allocator, "/v1/query?q={s}&topK={d}", .{
            try percentEncode(self.allocator, q),
            top_k,
        });
        defer self.allocator.free(path);

        return try self.httpGet(path);
    }

    /// Index a page in real-time as the user/agent visits it.
    /// Fire-and-forget: does not block on success/failure.
    pub fn indexRealtime(self: *SearchEngineClient, page: RealtimePage) !void {
        // Build JSON body manually (avoid std.json API differences across Zig versions)
        var json_buf = std.ArrayList(u8).empty;
        defer json_buf.deinit(self.allocator);
        const w = json_buf.writer(self.allocator);

        try w.writeAll("{");
        try std.fmt.format(w, "\"url\":\"{s}\",", .{page.url});
        try std.fmt.format(w, "\"title\":\"{s}\",", .{page.title});
        try std.fmt.format(w, "\"markdownDom\":\"", .{});
        // Escape markdown for JSON string
        for (page.markdown_dom) |c| {
            if (c == '\\' or c == '"') try w.writeByte('\\');
            if (c >= 0x20 and c <= 0x7E) {
                try w.writeByte(c);
            } else if (c == '\n') {
                try w.writeAll("\\n");
            } else if (c == '\r') {
                try w.writeAll("\\r");
            } else if (c == '\t') {
                try w.writeAll("\\t");
            }
        }
        try w.writeAll("\",");
        try std.fmt.format(w, "\"timestamp\":{d}", .{page.timestamp});
        if (page.dom_index.len > 0) {
            try w.writeAll(",\"domIndex\":[");
            for (page.dom_index, 0..) |entry, i| {
                if (i > 0) try w.writeByte(',');
                try w.writeAll("{");
                try std.fmt.format(w, "\"kind\":\"{s}\",\"label\":\"{s}\"", .{ entry.kind, entry.label });
                if (entry.href) |h| {
                    try std.fmt.format(w, ",\"href\":\"{s}\"", .{h});
                }
                try w.writeAll("}");
            }
            try w.writeAll("]");
        }
        try w.writeAll("}");

        const json_body = try json_buf.toOwnedSlice(self.allocator);
        defer self.allocator.free(json_body);

        _ = try self.httpPost("/v1/index/realtime", json_body);
    }

    // ----------------------------------------------------------------
    // Raw HTTP helpers
    // ----------------------------------------------------------------

    fn httpGet(self: *SearchEngineClient, path: []const u8) !?[]const u8 {
        const parsed = try parseUrl(self.allocator, self.base_url);
        defer parsed.deinit(self.allocator);

        const conn = std.net.tcpConnectToHost(self.allocator, parsed.host, parsed.port) catch return null;
        defer conn.close();

        var req_buf = std.ArrayList(u8).empty;
        defer req_buf.deinit(self.allocator);
        const w = req_buf.writer(self.allocator);
        try std.fmt.format(w, "GET {s}{s} HTTP/1.1\r\n", .{ parsed.path, path });
        try std.fmt.format(w, "Host: {s}\r\n", .{parsed.host});
        if (self.api_key) |key| {
            try std.fmt.format(w, "X-API-Key: {s}\r\n", .{key});
        }
        try w.writeAll("Connection: close\r\n");
        try w.writeAll("\r\n");

        const req_bytes = try req_buf.toOwnedSlice(self.allocator);
        defer self.allocator.free(req_bytes);

        _ = conn.write(req_bytes) catch return null;

        var resp_buf = std.ArrayList(u8).empty;
        defer resp_buf.deinit(self.allocator);
        var tmp: [4096]u8 = undefined;
        while (true) {
            const n = conn.read(&tmp) catch break;
            if (n == 0) break;
            try resp_buf.appendSlice(self.allocator, tmp[0..n]);
        }

        if (resp_buf.items.len == 0) return null;

        // Parse status line
        const resp_text = resp_buf.items;
        if (resp_text.len < 12) return null;
        const status_end = std.mem.indexOf(u8, resp_text, "\r\n") orelse return null;
        const status_line = resp_text[0..status_end];
        if (!std.mem.startsWith(u8, status_line, "HTTP/1.1 200")) {
            std.log.warn("[SE] HTTP status: {s}\n", .{status_line});
            return null;
        }

        // Find body after double CRLF
        const header_end = std.mem.indexOf(u8, resp_text, "\r\n\r\n") orelse return null;
        const body_start = header_end + 4;
        if (body_start >= resp_text.len) return null;

        return try self.allocator.dupe(u8, resp_text[body_start..]);
    }

    fn httpPost(self: *SearchEngineClient, path: []const u8, body: []const u8) !?[]const u8 {
        const parsed = try parseUrl(self.allocator, self.base_url);
        defer parsed.deinit(self.allocator);

        const conn = std.net.tcpConnectToHost(self.allocator, parsed.host, parsed.port) catch return null;
        defer conn.close();

        var req_buf = std.ArrayList(u8).empty;
        defer req_buf.deinit(self.allocator);
        const w = req_buf.writer(self.allocator);
        try std.fmt.format(w, "POST {s}{s} HTTP/1.1\r\n", .{ parsed.path, path });
        try std.fmt.format(w, "Host: {s}\r\n", .{parsed.host});
        if (self.api_key) |key| {
            try std.fmt.format(w, "X-API-Key: {s}\r\n", .{key});
        }
        try w.writeAll("Content-Type: application/json\r\n");
        try std.fmt.format(w, "Content-Length: {d}\r\n", .{body.len});
        try w.writeAll("Connection: close\r\n");
        try w.writeAll("\r\n");
        try w.writeAll(body);

        const req_bytes = try req_buf.toOwnedSlice(self.allocator);
        defer self.allocator.free(req_bytes);

        _ = conn.write(req_bytes) catch return null;

        var resp_buf = std.ArrayList(u8).empty;
        defer resp_buf.deinit(self.allocator);
        var tmp: [4096]u8 = undefined;
        while (true) {
            const n = conn.read(&tmp) catch break;
            if (n == 0) break;
            try resp_buf.appendSlice(self.allocator, tmp[0..n]);
        }

        if (resp_buf.items.len == 0) return null;
        const resp_text = resp_buf.items;
        const status_end = std.mem.indexOf(u8, resp_text, "\r\n") orelse return null;
        const status_line = resp_text[0..status_end];
        if (!std.mem.startsWith(u8, status_line, "HTTP/1.1 200")) {
            std.log.warn("[SE] POST status: {s}\n", .{status_line});
            return null;
        }

        const header_end = std.mem.indexOf(u8, resp_text, "\r\n\r\n") orelse return null;
        const body_start = header_end + 4;
        if (body_start >= resp_text.len) return null;
        return try self.allocator.dupe(u8, resp_text[body_start..]);
    }

    const ParsedUrl = struct {
        host: []const u8,
        port: u16,
        path: []const u8,

        fn deinit(self: ParsedUrl, allocator: std.mem.Allocator) void {
            allocator.free(self.host);
        }
    };

    fn parseUrl(allocator: std.mem.Allocator, url: []const u8) !ParsedUrl {
        // Expect http://host:port/path or http://host/path
        const scheme_end = std.mem.indexOf(u8, url, "://") orelse return error.InvalidUrl;
        const after_scheme = url[scheme_end + 3 ..];

        var host_start: usize = 0;
        var port: u16 = 80;
        var path_start: usize = after_scheme.len;

        if (std.mem.indexOfScalar(u8, after_scheme, ':')) |colon_idx| {
            host_start = 0;
            const host = after_scheme[0..colon_idx];
            const after_host = after_scheme[colon_idx + 1 ..];
            if (std.mem.indexOfScalar(u8, after_host, '/')) |slash_idx| {
                port = try std.fmt.parseInt(u16, after_host[0..slash_idx], 10);
                path_start = colon_idx + 1 + slash_idx;
            } else {
                port = try std.fmt.parseInt(u16, after_host, 10);
                path_start = after_scheme.len;
            }
            return ParsedUrl{
                .host = try allocator.dupe(u8, host),
                .port = port,
                .path = try allocator.dupe(u8, after_scheme[path_start..]),
            };
        }

        if (std.mem.indexOfScalar(u8, after_scheme, '/')) |slash_idx| {
            return ParsedUrl{
                .host = try allocator.dupe(u8, after_scheme[0..slash_idx]),
                .port = 80,
                .path = try allocator.dupe(u8, after_scheme[slash_idx..]),
            };
        }

        return ParsedUrl{
            .host = try allocator.dupe(u8, after_scheme),
            .port = 80,
            .path = try allocator.dupe(u8, "/"),
        };
    }

    pub const AvailabilityResult = struct {
        has_results: bool,
        count: u32,
        freshness: f64,
    };

    pub const RealtimePage = struct {
        url: []const u8,
        title: []const u8,
        markdown_dom: []const u8,
        timestamp: i64,
        dom_index: []const DomIndexEntry,
    };

    pub const DomIndexEntry = struct {
        kind: []const u8,
        label: []const u8,
        href: ?[]const u8 = null,
    };
};

fn percentEncode(allocator: std.mem.Allocator, raw: []const u8) ![]const u8 {
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(allocator);
    for (raw) |c| {
        if (std.ascii.isAlphanumeric(c) or c == '-' or c == '_' or c == '.' or c == '~') {
            try buf.append(allocator, c);
        } else {
            try std.fmt.format(buf.writer(allocator), "%{X:0>2}", .{c});
        }
    }
    return try buf.toOwnedSlice(allocator);
}
