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
const am = @import("amanni");
const Allocator = std.mem.Allocator;

pub const Snippet = struct {
    source_url: []const u8,
    title: []const u8,
    content: []const u8,
    relevance: f32,

    pub fn deinit(self: *Snippet, allocator: Allocator) void {
        allocator.free(self.source_url);
        allocator.free(self.title);
        allocator.free(self.content);
    }
};

pub const Artifact = struct {
    source_url: []const u8,
    source_title: []const u8,
    index: usize,
    kind: []const u8,
    label: []const u8,
    href: ?[]const u8,
    captured_at_step: usize,

    pub fn deinit(self: *Artifact, allocator: Allocator) void {
        allocator.free(self.source_url);
        allocator.free(self.source_title);
        allocator.free(self.kind);
        allocator.free(self.label);
        if (self.href) |h| allocator.free(h);
    }
};

pub const DesignFingerprint = struct {
    accent: []const u8,
    bg: []const u8,
    fg: []const u8,
    typeface: []const u8,
    density: []const u8,

    pub fn init(allocator: Allocator, accent: []const u8, typeface: []const u8) !DesignFingerprint {
        return .{
            .accent = try allocator.dupe(u8, accent),
            .bg = try allocator.dupe(u8, "#fff"),
            .fg = try allocator.dupe(u8, "#111"),
            .typeface = try allocator.dupe(u8, typeface),
            .density = try allocator.dupe(u8, "spacious"),
        };
    }

    pub fn deinit(self: *DesignFingerprint, allocator: Allocator) void {
        allocator.free(self.accent);
        allocator.free(self.bg);
        allocator.free(self.fg);
        allocator.free(self.typeface);
        allocator.free(self.density);
    }

    pub fn toJson(self: DesignFingerprint, allocator: Allocator) ![]const u8 {
        return std.fmt.allocPrint(allocator, "{{\"accent\":\"{s}\",\"bg\":\"{s}\",\"fg\":\"{s}\",\"typeface\":\"{s}\",\"density\":\"{s}\"}}", .{ self.accent, self.bg, self.fg, self.typeface, self.density });
    }
};

pub const DesignTokens = struct {
    primary_colors: std.ArrayList([]const u8),
    fonts: std.ArrayList([]const u8),
    vibes: std.ArrayList([]const u8),
    allocator: Allocator,

    pub fn init(allocator: Allocator) DesignTokens {
        return .{
            .primary_colors = std.ArrayList([]const u8).empty,
            .fonts = std.ArrayList([]const u8).empty,
            .vibes = std.ArrayList([]const u8).empty,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *DesignTokens) void {
        for (self.primary_colors.items) |c| self.allocator.free(c);
        self.primary_colors.deinit(self.allocator);
        for (self.fonts.items) |f| self.allocator.free(f);
        self.fonts.deinit(self.allocator);
        for (self.vibes.items) |v| self.allocator.free(v);
        self.vibes.deinit(self.allocator);
    }

    pub fn clear(self: *DesignTokens) void {
        for (self.primary_colors.items) |c| self.allocator.free(c);
        self.primary_colors.clearRetainingCapacity();
        for (self.fonts.items) |f| self.allocator.free(f);
        self.fonts.clearRetainingCapacity();
        for (self.vibes.items) |v| self.allocator.free(v);
        self.vibes.clearRetainingCapacity();
    }

    pub fn addColor(self: *DesignTokens, color: []const u8) !void {
        const c = try self.allocator.dupe(u8, color);
        try self.primary_colors.append(self.allocator, c);
    }

    pub fn addFont(self: *DesignTokens, font: []const u8) !void {
        const f = try self.allocator.dupe(u8, font);
        try self.fonts.append(self.allocator, f);
    }

    pub fn addVibe(self: *DesignTokens, vibe: []const u8) !void {
        const v = try self.allocator.dupe(u8, vibe);
        try self.vibes.append(self.allocator, v);
    }
};

pub const PageDigest = struct {
    url: []const u8,
    title: []const u8,
    summary: []const u8,
    source_domain: []const u8,

    pub fn deinit(self: *PageDigest, allocator: Allocator) void {
        allocator.free(self.url);
        allocator.free(self.title);
        allocator.free(self.summary);
        allocator.free(self.source_domain);
    }
};

pub const Gap = struct {
    label: []const u8,
    found: bool,

    pub fn deinit(self: *Gap, allocator: Allocator) void {
        allocator.free(self.label);
    }
};

pub const PendingQuestion = struct {
    question: []const u8,
    answer: ?[]const u8,

    pub fn deinit(self: *PendingQuestion, allocator: Allocator) void {
        allocator.free(self.question);
        if (self.answer) |a| allocator.free(a);
    }
};

pub const Seed = struct {
    text: []const u8,

    pub fn deinit(self: *Seed, allocator: Allocator) void {
        allocator.free(self.text);
    }
};

pub const SessionMemory = struct {
    intent: []const u8,
    current_url: []const u8,
    current_title: []const u8,
    snippets: std.ArrayList(Snippet),
    artifacts: std.ArrayList(Artifact),
    design_tokens: DesignTokens,
    digests: std.ArrayList(PageDigest),
    gaps: std.ArrayList(Gap),
    pending_questions: std.ArrayList(PendingQuestion),
    seeds: std.ArrayList(Seed),
    fingerprint: ?DesignFingerprint,
    allocator: Allocator,

    pub fn init(allocator: Allocator, intent: []const u8) !SessionMemory {
        return .{
            .intent = try allocator.dupe(u8, intent),
            .current_url = try allocator.dupe(u8, ""),
            .current_title = try allocator.dupe(u8, ""),
            .snippets = std.ArrayList(Snippet).empty,
            .artifacts = std.ArrayList(Artifact).empty,
            .design_tokens = DesignTokens.init(allocator),
            .digests = std.ArrayList(PageDigest).empty,
            .gaps = std.ArrayList(Gap).empty,
            .pending_questions = std.ArrayList(PendingQuestion).empty,
            .seeds = std.ArrayList(Seed).empty,
            .fingerprint = null,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *SessionMemory) void {
        self.allocator.free(self.intent);
        self.allocator.free(self.current_url);
        self.allocator.free(self.current_title);
        for (self.snippets.items) |*s| s.deinit(self.allocator);
        self.snippets.deinit(self.allocator);
        for (self.artifacts.items) |*a| a.deinit(self.allocator);
        self.artifacts.deinit(self.allocator);
        self.design_tokens.deinit();
        for (self.digests.items) |*d| d.deinit(self.allocator);
        self.digests.deinit(self.allocator);
        for (self.gaps.items) |*g| g.deinit(self.allocator);
        self.gaps.deinit(self.allocator);
        for (self.pending_questions.items) |*q| q.deinit(self.allocator);
        self.pending_questions.deinit(self.allocator);
        for (self.seeds.items) |*s| s.deinit(self.allocator);
        self.seeds.deinit(self.allocator);
        if (self.fingerprint) |*f| f.deinit(self.allocator);
    }

    pub fn clear(self: *SessionMemory) !void {
        for (self.snippets.items) |*s| s.deinit(self.allocator);
        self.snippets.clearRetainingCapacity();
        for (self.artifacts.items) |*a| a.deinit(self.allocator);
        self.artifacts.clearRetainingCapacity();
        self.design_tokens.clear();
        for (self.digests.items) |*d| d.deinit(self.allocator);
        self.digests.clearRetainingCapacity();
        for (self.gaps.items) |*g| g.deinit(self.allocator);
        self.gaps.clearRetainingCapacity();
        for (self.pending_questions.items) |*q| q.deinit(self.allocator);
        self.pending_questions.clearRetainingCapacity();
        for (self.seeds.items) |*s| s.deinit(self.allocator);
        self.seeds.clearRetainingCapacity();
        if (self.fingerprint) |*f| {
            f.deinit(self.allocator);
            self.fingerprint = null;
        }
        self.allocator.free(self.current_url);
        self.current_url = try self.allocator.dupe(u8, "");
        self.allocator.free(self.current_title);
        self.current_title = try self.allocator.dupe(u8, "");
    }

    pub fn setLocation(self: *SessionMemory, url: []const u8, title: []const u8) !void {
        self.allocator.free(self.current_url);
        self.current_url = try self.allocator.dupe(u8, url);
        self.allocator.free(self.current_title);
        self.current_title = try self.allocator.dupe(u8, title);
    }

    pub fn addSnippet(self: *SessionMemory, source_url: []const u8, title: []const u8, content: []const u8, relevance: f32) !void {
        const max_snippets = 20;
        if (self.snippets.items.len >= max_snippets) {
            var old = self.snippets.orderedRemove(0);
            old.deinit(self.allocator);
        }
        try self.snippets.append(self.allocator, .{
            .source_url = try self.allocator.dupe(u8, source_url),
            .title = try self.allocator.dupe(u8, title),
            .content = try self.allocator.dupe(u8, content),
            .relevance = relevance,
        });
    }

    pub fn addArtifact(self: *SessionMemory, source_url: []const u8, source_title: []const u8, index: usize, kind: []const u8, label: []const u8, href: ?[]const u8, step: usize) !void {
        const max_artifacts = 30;
        if (self.artifacts.items.len >= max_artifacts) {
            var old = self.artifacts.orderedRemove(0);
            old.deinit(self.allocator);
        }
        try self.artifacts.append(self.allocator, .{
            .source_url = try self.allocator.dupe(u8, source_url),
            .source_title = try self.allocator.dupe(u8, source_title),
            .index = index,
            .kind = try self.allocator.dupe(u8, kind),
            .label = try self.allocator.dupe(u8, label),
            .href = if (href) |h| try self.allocator.dupe(u8, h) else null,
            .captured_at_step = step,
        });
    }

    pub fn addDigest(self: *SessionMemory, url: []const u8, title: []const u8, summary: []const u8, domain: []const u8) !void {
        const max_digests = 10;
        if (self.digests.items.len >= max_digests) {
            var old = self.digests.orderedRemove(0);
            old.deinit(self.allocator);
        }
        try self.digests.append(self.allocator, .{
            .url = try self.allocator.dupe(u8, url),
            .title = try self.allocator.dupe(u8, title),
            .summary = try self.allocator.dupe(u8, summary),
            .source_domain = try self.allocator.dupe(u8, domain),
        });
    }

    pub fn toJson(self: SessionMemory, allocator: Allocator) ![]const u8 {
        var buf = std.ArrayList(u8).empty;
        errdefer buf.deinit(allocator);
        const w = buf.writer(allocator);

        try w.writeAll("{\"intent\":\"");
        try writeJsonString(w, self.intent);

        try w.writeAll("\",\"snippets\":[");
        for (self.snippets.items, 0..) |s, i| {
            if (i > 0) try w.writeByte(',');
            try w.writeAll("{\"source_url\":\"");
            try writeJsonString(w, s.source_url);
            try w.writeAll("\",\"title\":\"");
            try writeJsonString(w, s.title);
            try w.writeAll("\",\"content\":\"");
            try writeJsonString(w, s.content);
            try w.print("\",\"relevance\":{d:.2}}}", .{s.relevance});
        }

        try w.writeAll("],\"artifacts\":[");
        for (self.artifacts.items, 0..) |a, i| {
            if (i > 0) try w.writeByte(',');
            try w.writeAll("{\"index\":");
            try w.print("{d}", .{a.index});
            try w.writeAll(",\"kind\":\"");
            try writeJsonString(w, a.kind);
            try w.writeAll("\",\"label\":\"");
            try writeJsonString(w, a.label);
            if (a.href) |h| {
                try w.writeAll("\",\"href\":\"");
                try writeJsonString(w, h);
                try w.writeAll("\"");
            } else {
                try w.writeAll("\"");
            }
            try w.writeAll("}");
        }

        try w.writeAll("],\"digests\":[");
        for (self.digests.items, 0..) |d, i| {
            if (i > 0) try w.writeByte(',');
            try w.writeAll("{\"url\":\"");
            try writeJsonString(w, d.url);
            try w.writeAll("\",\"title\":\"");
            try writeJsonString(w, d.title);
            try w.writeAll("\",\"summary\":\"");
            try writeJsonString(w, d.summary);
            try w.writeAll("\",\"source_domain\":\"");
            try writeJsonString(w, d.source_domain);
            try w.writeAll("\"}");
        }

        try w.writeAll("],\"gaps\":[");
        for (self.gaps.items, 0..) |g, i| {
            if (i > 0) try w.writeByte(',');
            try w.writeAll("{\"label\":\"");
            try writeJsonString(w, g.label);
            try w.writeAll("\",\"found\":");
            try w.writeAll(if (g.found) "true" else "false");
            try w.writeAll("}");
        }

        try w.writeAll("],\"pending_questions\":[");
        for (self.pending_questions.items, 0..) |q, i| {
            if (i > 0) try w.writeByte(',');
            try w.writeAll("{\"question\":\"");
            try writeJsonString(w, q.question);
            try w.writeAll("\",\"answered\":");
            try w.writeAll(if (q.answer != null) "true" else "false");
            try w.writeAll("}");
        }

        try w.writeAll("],\"seeds\":[");
        for (self.seeds.items, 0..) |s, i| {
            if (i > 0) try w.writeByte(',');
            try w.writeAll("\"");
            try writeJsonString(w, s.text);
            try w.writeAll("\"");
        }

        try w.writeAll("],\"fingerprint\":");
        if (self.fingerprint) |f| {
            const fp_json = try f.toJson(allocator);
            defer allocator.free(fp_json);
            try w.writeAll(fp_json);
        } else {
            try w.writeAll("null");
        }

        try w.writeAll(",\"design\":{\"colors\":[");
        for (self.design_tokens.primary_colors.items, 0..) |c, i| {
            if (i > 0) try w.writeByte(',');
            try w.writeByte('"');
            try writeJsonString(w, c);
            try w.writeByte('"');
        }
        try w.writeAll("],\"fonts\":[");
        for (self.design_tokens.fonts.items, 0..) |f, i| {
            if (i > 0) try w.writeByte(',');
            try w.writeByte('"');
            try writeJsonString(w, f);
            try w.writeByte('"');
        }
        try w.writeAll("],\"vibes\":[");
        for (self.design_tokens.vibes.items, 0..) |v, i| {
            if (i > 0) try w.writeByte(',');
            try w.writeByte('"');
            try writeJsonString(w, v);
            try w.writeByte('"');
        }
        try w.writeAll("]}}");

        return buf.toOwnedSlice(allocator);
    }
};

fn writeJsonString(writer: anytype, s: []const u8) !void {
    for (s) |c| {
        switch (c) {
            '\\' => try writer.writeAll("\\\\"),
            '"' => try writer.writeAll("\\\""),
            '\n' => try writer.writeAll("\\n"),
            '\r' => try writer.writeAll("\\r"),
            '\t' => try writer.writeAll("\\t"),
            else => try writer.writeByte(c),
        }
    }
}
