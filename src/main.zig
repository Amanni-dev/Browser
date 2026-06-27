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
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;

const cli = @import("cli.zig");
const Runtime = @import("Runtime.zig");
const AgentRunner = @import("AgentRunner.zig");

pub const panic = am.crash_handler.panic;

pub fn main() !void {
    var gpa_instance: std.heap.DebugAllocator(.{ .stack_trace_frames = 10 }) = .init;
    const gpa = if (builtin.mode == .Debug) gpa_instance.allocator() else std.heap.c_allocator;

    defer if (builtin.mode == .Debug) {
        if (gpa_instance.detectLeaks()) std.posix.exit(1);
    };

    var main_arena_instance = std.heap.ArenaAllocator.init(gpa);
    const main_arena = main_arena_instance.allocator();
    defer main_arena_instance.deinit();

    run(gpa, main_arena) catch |err| {
        std.debug.print("Error: {s}\n", .{@errorName(err)});
        std.posix.exit(1);
    };
}

fn run(allocator: Allocator, main_arena: Allocator) !void {
    const args = try cli.parse(main_arena);
    switch (args) {
        .help => {
            cli.printUsage();
            return std.process.cleanExit();
        },
        .version => {
            cli.printVersion(am.build_config.version);
            return std.process.cleanExit();
        },
        .input => |input| {
            const intent = try am.Intent.parse(main_arena, input);

            var config = try am.Config.init(main_arena, "amanni", .{});
            defer config.deinit(main_arena);

            var app = try am.App.init(allocator, &config);
            defer app.deinit();

            var stdout = std.fs.File.stdout();
            var writer = stdout.writer(&.{});
            try Runtime.runInteractive(app, intent, &writer.interface);
            try writer.interface.flush();
        },
        .agent => |task| {
            var config = try am.Config.init(main_arena, "amanni", .{});
            defer config.deinit(main_arena);

            var app = try am.App.init(allocator, &config);
            defer app.deinit();

            try AgentRunner.run(app, task);
        },
        .interface => {
            var config = try am.Config.init(main_arena, "amanni", .{});
            defer config.deinit(main_arena);

            var app = try am.App.init(allocator, &config);
            defer app.deinit();

            try am.interface.run(app);
        },
    }
}
