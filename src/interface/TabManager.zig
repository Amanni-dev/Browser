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
const Allocator = std.mem.Allocator;

pub const Tab = struct {
    id: u32,
    title: []const u8,
    html: []const u8,
    content: []const u8,
    is_loading: bool,
    has_notification: bool,
};

pub const TabManager = struct {
    allocator: Allocator,
    tabs: std.ArrayList(Tab),
    active_id: u32,
    next_id: u32,

    pub fn init(allocator: Allocator) TabManager {
        return .{
            .allocator = allocator,
            .tabs = std.ArrayList(Tab).empty,
            .active_id = 0,
            .next_id = 1,
        };
    }

    pub fn deinit(self: *TabManager) void {
        for (self.tabs.items) |*tab| {
            self.allocator.free(tab.title);
            self.allocator.free(tab.html);
            self.allocator.free(tab.content);
        }
        self.tabs.deinit(self.allocator);
    }

    pub fn create(self: *TabManager, title: []const u8, html: []const u8) !u32 {
        const id = self.next_id;
        self.next_id += 1;
        try self.tabs.append(self.allocator, .{
            .id = id,
            .title = try self.allocator.dupe(u8, title),
            .html = try self.allocator.dupe(u8, html),
            .content = try self.allocator.dupe(u8, ""),
            .is_loading = false,
            .has_notification = false,
        });
        self.active_id = id;
        return id;
    }

    pub fn createLoading(self: *TabManager, title: []const u8) !u32 {
        const id = self.next_id;
        self.next_id += 1;
        try self.tabs.append(self.allocator, .{
            .id = id,
            .title = try self.allocator.dupe(u8, title),
            .html = try self.allocator.dupe(u8, ""),
            .content = try self.allocator.dupe(u8, ""),
            .is_loading = true,
            .has_notification = false,
        });
        return id;
    }

    pub fn updateHtml(self: *TabManager, id: u32, html: []const u8, content: []const u8, title: ?[]const u8) !void {
        for (self.tabs.items) |*tab| {
            if (tab.id == id) {
                self.allocator.free(tab.html);
                tab.html = try self.allocator.dupe(u8, html);
                self.allocator.free(tab.content);
                tab.content = try self.allocator.dupe(u8, content);
                tab.is_loading = false;
                if (title) |t| {
                    self.allocator.free(tab.title);
                    tab.title = try self.allocator.dupe(u8, t);
                }
                return;
            }
        }
    }

    pub fn setActive(self: *TabManager, id: u32) ?[]const u8 {
        for (self.tabs.items) |*tab| {
            if (tab.id == id) {
                self.active_id = id;
                tab.has_notification = false;
                return tab.html;
            }
        }
        return null;
    }

    pub fn getActiveHtml(self: *const TabManager) ?[]const u8 {
        for (self.tabs.items) |tab| {
            if (tab.id == self.active_id) return tab.html;
        }
        return null;
    }

    pub fn getTabContent(self: *const TabManager, id: u32) ?[]const u8 {
        for (self.tabs.items) |tab| {
            if (tab.id == id) return tab.content;
        }
        return null;
    }

    pub fn setNotification(self: *TabManager, id: u32) void {
        for (self.tabs.items) |*tab| {
            if (tab.id == id) {
                tab.has_notification = true;
                return;
            }
        }
    }

    pub fn close(self: *TabManager, id: u32) void {
        var idx: ?usize = null;
        for (self.tabs.items, 0..) |tab, i| {
            if (tab.id == id) {
                idx = i;
                break;
            }
        }
        if (idx) |i| {
            const tab = self.tabs.items[i];
            self.allocator.free(tab.title);
            self.allocator.free(tab.html);
            self.allocator.free(tab.content);
            _ = self.tabs.orderedRemove(i);
            if (self.active_id == id) {
                if (self.tabs.items.len > 0) {
                    self.active_id = self.tabs.items[self.tabs.items.len - 1].id;
                } else {
                    self.active_id = 0;
                }
            }
        }
    }

    pub fn renderTabBar(self: *const TabManager, allocator: Allocator) ![]const u8 {
        var buf = std.ArrayList(u8).empty;
        const w = buf.writer(allocator);
        try w.writeAll("<div class=\"tab-bar\">");
        for (self.tabs.items) |tab| {
            const active_class = if (tab.id == self.active_id) " tab-active" else "";
            const notif_dot = if (tab.has_notification) "<span class=\"tab-dot\">&#9679;</span>" else "";
            const loading_dot = if (tab.is_loading) "<span class=\"tab-loader\"></span>" else "";
            try w.print("<span class=\"tab{s}\" data-tab-id=\"{d}\">{s}{s}{s}</span>", .{ active_class, tab.id, tab.title, notif_dot, loading_dot });
        }
        try w.writeAll("</div>");
        return try buf.toOwnedSlice(allocator);
    }

    pub fn notificationCount(self: *const TabManager) u32 {
        var count: u32 = 0;
        for (self.tabs.items) |tab| {
            if (tab.has_notification and tab.id != self.active_id) count += 1;
        }
        return count;
    }

    pub fn getNotificationTabs(self: *const TabManager, allocator: Allocator) ![]u32 {
        var result = std.ArrayList(u32).empty;
        for (self.tabs.items) |tab| {
            if (tab.has_notification and tab.id != self.active_id) {
                try result.append(allocator, tab.id);
            }
        }
        return try result.toOwnedSlice(allocator);
    }
};
