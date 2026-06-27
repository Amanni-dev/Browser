// Copyright (C) 2023-2026  Lightpanda (Selecy SAS)
//
// Francis Bouvier <francis@lightpanda.io>
// Pierre Tachoire <pierre@lightpanda.io>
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
const am = @import("amanni");
const log = am.log;
const builtin = @import("builtin");

const Storage = @import("storage/Storage.zig");
const WebBotAuthConfig = @import("network/WebBotAuth.zig").Config;

const Allocator = std.mem.Allocator;

pub const CDP_MAX_HTTP_REQUEST_SIZE = 4096;

// max message size
// +14 for max websocket payload overhead
// +140 for the max control packet that might be interleaved in a message
pub const CDP_MAX_MESSAGE_SIZE = 512 * 1024 + 14 + 140;

// TCP keepalive parameters applied to accepted CDP connections.
// Detection window ≈ IDLE + CNT * INTVL = 4 + 3*2 = 10s.
pub const CDP_KEEPALIVE_IDLE_S: c_int = 4;
pub const CDP_KEEPALIVE_INTVL_S: c_int = 2;
pub const CDP_KEEPALIVE_CNT: c_int = 3;

const Config = @This();

pub const Opts = struct {
    obey_robots: bool = false,
    proxy_bearer_token: ?[:0]const u8 = null,
    http_proxy: ?[:0]const u8 = null,
    http_max_concurrent: ?u8 = null,
    http_max_host_open: ?u8 = null,
    http_timeout: ?u31 = null,
    http_connect_timeout: ?u31 = null,
    http_max_response_size: ?usize = null,
    ws_max_concurrent: ?u8 = null,
    insecure_disable_tls_host_verification: bool = false,
    log_level: ?log.Level = null,
    log_format: ?log.Format = null,
    log_filter_scopes: std.ArrayList(log.Scope) = .{},
    user_agent_suffix: ?[]const u8 = null,
    http_cache_dir: ?[]const u8 = null,
    web_bot_auth_key_file: ?[]const u8 = null,
    web_bot_auth_keyid: ?[]const u8 = null,
    web_bot_auth_domain: ?[]const u8 = null,
    user_agent: ?[]const u8 = null,
    block_private_networks: bool = false,
    block_cidrs: ?[]const u8 = null,
    cookie: ?[]const u8 = null,
    cookie_jar: ?[]const u8 = null,
    storage_engine: ?Storage.EngineType = null,
    storage_sqlite_path: ?[:0]const u8 = null,
    disable_subframes: bool = false,
    disable_workers: bool = false,
    enable_external_stylesheets: bool = false,
};

opts: Opts,
exec_name: []const u8,
http_headers: HttpHeaders,

pub fn init(allocator: Allocator, exec_name: []const u8, opts: Opts) !Config {
    var config = Config{
        .opts = opts,
        .exec_name = exec_name,
        .http_headers = undefined,
    };
    config.http_headers = try HttpHeaders.init(allocator, &config);
    return config;
}

pub fn deinit(self: *const Config, allocator: Allocator) void {
    self.http_headers.deinit(allocator);
}

pub fn tlsVerifyHost(self: *const Config) bool {
    return !self.opts.insecure_disable_tls_host_verification;
}

pub fn obeyRobots(self: *const Config) bool {
    return self.opts.obey_robots;
}

pub fn disableSubframes(self: *const Config) bool {
    return self.opts.disable_subframes;
}

pub fn disableWorkers(self: *const Config) bool {
    return self.opts.disable_workers;
}

pub fn enableExternalStylesheets(self: *const Config) bool {
    return self.opts.enable_external_stylesheets;
}

pub fn httpProxy(self: *const Config) ?[:0]const u8 {
    return self.opts.http_proxy;
}

pub fn proxyBearerToken(self: *const Config) ?[:0]const u8 {
    return self.opts.proxy_bearer_token;
}

pub fn httpMaxConcurrent(self: *const Config) u8 {
    return self.opts.http_max_concurrent orelse 10;
}

pub fn httpMaxHostOpen(self: *const Config) u8 {
    return self.opts.http_max_host_open orelse 4;
}

pub fn httpConnectTimeout(self: *const Config) u31 {
    return self.opts.http_connect_timeout orelse 0;
}

pub fn httpTimeout(self: *const Config) u31 {
    return self.opts.http_timeout orelse 5000;
}

pub fn httpMaxRedirects(_: *const Config) u8 {
    return 10;
}

pub fn httpMaxResponseSize(self: *const Config) ?usize {
    return self.opts.http_max_response_size;
}

pub fn wsMaxConcurrent(self: *const Config) u8 {
    return self.opts.ws_max_concurrent orelse 8;
}

pub fn logLevel(self: *const Config) ?log.Level {
    return self.opts.log_level;
}

pub fn logFormat(self: *const Config) ?log.Format {
    return self.opts.log_format;
}

pub fn logFilterScopes(self: *const Config) std.ArrayList(log.Scope) {
    return self.opts.log_filter_scopes;
}

pub fn userAgentSuffix(self: *const Config) ?[]const u8 {
    return self.opts.user_agent_suffix;
}

pub fn userAgent(self: *const Config) ?[]const u8 {
    return self.opts.user_agent;
}

pub fn httpCacheDir(self: *const Config) ?[]const u8 {
    return self.opts.http_cache_dir;
}

pub fn cookieFile(self: *const Config) ?[]const u8 {
    return self.opts.cookie;
}

pub fn cookieJarFile(self: *const Config) ?[]const u8 {
    return self.opts.cookie_jar;
}

pub fn webBotAuth(self: *const Config) ?WebBotAuthConfig {
    return WebBotAuthConfig{
        .key_file = self.opts.web_bot_auth_key_file orelse return null,
        .keyid = self.opts.web_bot_auth_keyid orelse return null,
        .domain = self.opts.web_bot_auth_domain orelse return null,
    };
}

pub fn blockPrivateNetworks(self: *const Config) bool {
    return self.opts.block_private_networks;
}

pub fn blockCidrs(self: *const Config) ?[]const u8 {
    return self.opts.block_cidrs;
}

pub fn maxConnections(_: *const Config) u16 {
    return 0;
}

pub fn maxPendingConnections(_: *const Config) u31 {
    return 0;
}

pub fn storageEngine(self: *const Config) ?Storage.EngineType {
    return self.opts.storage_engine;
}

pub fn storageSqlitePath(self: *const Config) ?[:0]const u8 {
    return self.opts.storage_sqlite_path;
}
pub const DumpFormat = enum {
    html,
    markdown,
    wpt,
    semantic_tree,
    semantic_tree_text,
};

pub const WaitUntil = enum {
    load,
    domcontentloaded,
    networkalmostidle,
    networkidle,
    done,
};

/// Pre-formatted HTTP headers for reuse across Http and Client.
/// Must be initialized with an allocator that outlives all HTTP connections.
pub const HttpHeaders = struct {
    const user_agent_base: [:0]const u8 = "Amanni/1.0";

    const Brand = struct {
        brand: [:0]const u8,
        version: [:0]const u8,
    };

    /// Source of truth for client-hints brand data. Both the Sec-Ch-Ua
    /// HTTP header and navigator.userAgentData.brands derive from this
    /// list, so the two sides cannot drift.
    pub const brands = [_]Brand{
        .{ .brand = "Amanni", .version = "1" },
    };

    pub const sec_ch_ua: [:0]const u8 = blk: {
        var out: [:0]const u8 = "Sec-Ch-Ua:";
        for (brands, 0..) |b, i| {
            const sep = if (i == 0) " " else ", ";
            out = out ++ sep ++ "\"" ++ b.brand ++ "\";v=\"" ++ b.version ++ "\"";
        }
        break :blk out;
    };

    // Some bot-protection frontends (e.g. Akamai on canada.ca) RST the HTTP/2
    // stream when a client sends Accept-Encoding without Accept-Language,
    // treating it as a bot signal. Ship a neutral default so we look like a
    // normal client.
    pub const accept_language: [:0]const u8 = "Accept-Language: en-US,en;q=0.9";

    // Document-navigation Accept value Chrome sends.
    pub const navigation_accept: [:0]const u8 = "Accept: text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8";

    user_agent: [:0]const u8, // User agent value (e.g. "Lightpanda/1.0")
    user_agent_header: [:0]const u8,

    proxy_bearer_header: ?[:0]const u8,

    pub fn init(allocator: Allocator, config: *const Config) !HttpHeaders {
        const user_agent: [:0]const u8 = if (config.userAgent()) |ua|
            try allocator.dupeZ(u8, ua)
        else if (config.userAgentSuffix()) |suffix|
            try std.fmt.allocPrintSentinel(allocator, "{s} {s}", .{ user_agent_base, suffix }, 0)
        else
            user_agent_base;
        errdefer if (config.userAgent() != null or config.userAgentSuffix() != null) allocator.free(user_agent);

        const user_agent_header = try std.fmt.allocPrintSentinel(allocator, "User-Agent: {s}", .{user_agent}, 0);
        errdefer allocator.free(user_agent_header);

        const proxy_bearer_header: ?[:0]const u8 = if (config.proxyBearerToken()) |token|
            try std.fmt.allocPrintSentinel(allocator, "Proxy-Authorization: Bearer {s}", .{token}, 0)
        else
            null;

        return .{
            .user_agent = user_agent,
            .user_agent_header = user_agent_header,
            .proxy_bearer_header = proxy_bearer_header,
        };
    }

    pub fn deinit(self: *const HttpHeaders, allocator: Allocator) void {
        if (self.proxy_bearer_header) |hdr| {
            allocator.free(hdr);
        }
        allocator.free(self.user_agent_header);
        if (self.user_agent.ptr != user_agent_base.ptr) {
            allocator.free(self.user_agent);
        }
    }
};

pub fn validateUserAgent(ua: []const u8) !void {
    for (ua) |c| {
        if (!std.ascii.isPrint(c)) {
            return error.NonPrintable;
        }
    }

    if (std.ascii.indexOfIgnoreCase(ua, "mozilla") != null) {
        return error.Reserved;
    }
}
