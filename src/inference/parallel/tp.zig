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
const model_mod = @import("../models/model.zig");
const Model = model_mod.Model;
const ModelStorage = model_mod.ModelStorage;
const format_mod = @import("../format/format.zig");
const backend_mod = @import("../backend/backend.zig");
const Arch = @import("../arch.zig").Arch;

pub const TpGroup = struct {
    ranks: []ModelStorage,
    degree: u32,
    allocator: Allocator,

    pub fn init(
        allocator: Allocator,
        arch: Arch,
        fmt: format_mod.Format,
        be: backend_mod.Backend,
        ctx_size: u32,
        degree: u32,
    ) !TpGroup {
        const ranks = try allocator.alloc(ModelStorage, degree);
        errdefer allocator.free(ranks);

        for (0..degree) |r| {
            ranks[r] = try ModelStorage.initFromArch(
                arch,
                allocator,
                fmt,
                be,
                ctx_size,
                .f32,
                .f32,
                0,
                0,
                null,
                @intCast(r),
                degree,
            );
        }

        return .{ .ranks = ranks, .degree = degree, .allocator = allocator };
    }

    pub fn deinit(self: *TpGroup) void {
        for (self.ranks) |*r| r.deinit();
        self.allocator.free(self.ranks);
    }

    pub fn forward(self: *TpGroup, token_id: u32) !u32 {
        const model = self.ranks[0].model();
        return model.forward(token_id);
    }
};
