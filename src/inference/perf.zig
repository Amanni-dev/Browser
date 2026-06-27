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

pub const PerfCounters = struct {
    pub fn init() PerfCounters {
        return .{};
    }
    pub fn deinit(_: *PerfCounters) void {}
    pub fn record(_: *PerfCounters, _: []const u8, _: u64) void {}
    pub fn start(_: *PerfCounters, _: []const u8) void {}
    pub fn end(_: *PerfCounters, _: []const u8) void {}
};

pub fn noop() void {}
