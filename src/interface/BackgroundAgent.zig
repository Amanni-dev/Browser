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

pub const BackgroundAgent = struct {
    mutex: std.Thread.Mutex,
    results: std.ArrayList(Result),
    allocator: std.mem.Allocator,

    pub const Result = struct {
        tab_id: u32,
        title: []const u8,
        html: []const u8,
    };

    pub fn init(allocator: std.mem.Allocator) BackgroundAgent {
        return .{
            .mutex = .{},
            .results = std.ArrayList(Result).empty,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *BackgroundAgent) void {
        self.mutex.lock();
        defer self.mutex.unlock();
        for (self.results.items) |*r| {
            self.allocator.free(r.title);
            self.allocator.free(r.html);
        }
        self.results.deinit(self.allocator);
    }

    pub fn push(self: *BackgroundAgent, tab_id: u32, title: []const u8, html: []const u8) !void {
        self.mutex.lock();
        defer self.mutex.unlock();
        try self.results.append(self.allocator, .{
            .tab_id = tab_id,
            .title = try self.allocator.dupe(u8, title),
            .html = try self.allocator.dupe(u8, html),
        });
    }

    pub fn drain(self: *BackgroundAgent, out_allocator: std.mem.Allocator) ![]Result {
        self.mutex.lock();
        defer self.mutex.unlock();

        if (self.results.items.len == 0) return &[_]Result{};

        const copy = try out_allocator.alloc(Result, self.results.items.len);
        for (self.results.items, 0..) |src, i| {
            copy[i] = .{
                .tab_id = src.tab_id,
                .title = try out_allocator.dupe(u8, src.title),
                .html = try out_allocator.dupe(u8, src.html),
            };
        }

        for (self.results.items) |*r| {
            self.allocator.free(r.title);
            self.allocator.free(r.html);
        }
        self.results.clearRetainingCapacity();
        return copy;
    }

    pub fn hasPending(self: *BackgroundAgent) bool {
        self.mutex.lock();
        defer self.mutex.unlock();
        return self.results.items.len > 0;
    }
};
