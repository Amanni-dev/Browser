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

pub const InterfaceElement = struct {
    index: usize,
    kind: []const u8,
    label: []const u8,
    action: []const u8,
    payload: ?[]const u8 = null,
};

pub const SemanticIndex = struct {
    elements: std.ArrayList(InterfaceElement),
    allocator: Allocator,

    pub fn init(allocator: Allocator) SemanticIndex {
        return .{
            .elements = std.ArrayList(InterfaceElement).empty,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *SemanticIndex) void {
        for (self.elements.items) |el| {
            self.allocator.free(el.kind);
            self.allocator.free(el.label);
            self.allocator.free(el.action);
            if (el.payload) |p| self.allocator.free(p);
        }
        self.elements.deinit(self.allocator);
    }

    pub fn clear(self: *SemanticIndex) void {
        for (self.elements.items) |el| {
            self.allocator.free(el.kind);
            self.allocator.free(el.label);
            self.allocator.free(el.action);
            if (el.payload) |p| self.allocator.free(p);
        }
        self.elements.clearRetainingCapacity();
    }

    pub fn append(self: *SemanticIndex, kind: []const u8, label: []const u8, action: []const u8, payload: ?[]const u8) !void {
        const idx = self.elements.items.len;
        const k = try self.allocator.dupe(u8, kind);
        const l = try self.allocator.dupe(u8, label);
        const a = try self.allocator.dupe(u8, action);
        const p = if (payload) |pl| try self.allocator.dupe(u8, pl) else null;
        try self.elements.append(self.allocator, .{
            .index = idx,
            .kind = k,
            .label = l,
            .action = a,
            .payload = p,
        });
    }

    pub fn get(self: *const SemanticIndex, index: usize) ?InterfaceElement {
        if (index >= self.elements.items.len) return null;
        return self.elements.items[index];
    }
};
