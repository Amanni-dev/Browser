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

pub const id = *anyopaque;
pub const Class = *anyopaque;
pub const SEL = *anyopaque;
pub const NSUInteger = u64;

pub const MTLSize = extern struct {
    width: NSUInteger,
    height: NSUInteger,
    depth: NSUInteger,
};

extern "c" fn objc_getClass(name: [*:0]const u8) ?Class;
extern "c" fn sel_registerName(name: [*:0]const u8) SEL;
extern "c" fn objc_msgSend() void;

pub extern "c" fn MTLCreateSystemDefaultDevice() ?id;

pub fn sel(name: [*:0]const u8) SEL {
    return sel_registerName(name);
}

pub fn getClass(name: [*:0]const u8) ?Class {
    return objc_getClass(name);
}

fn MsgSendFn(comptime R: type, comptime T: type, comptime Args: type) type {
    const fields = @typeInfo(Args).@"struct".fields;

    return switch (fields.len) {
        0 => *const fn (T, SEL) callconv(.c) R,
        1 => *const fn (T, SEL, fields[0].type) callconv(.c) R,
        2 => *const fn (T, SEL, fields[0].type, fields[1].type) callconv(.c) R,
        3 => *const fn (T, SEL, fields[0].type, fields[1].type, fields[2].type) callconv(.c) R,
        4 => *const fn (T, SEL, fields[0].type, fields[1].type, fields[2].type, fields[3].type) callconv(.c) R,
        5 => *const fn (T, SEL, fields[0].type, fields[1].type, fields[2].type, fields[3].type, fields[4].type) callconv(.c) R,
        6 => *const fn (T, SEL, fields[0].type, fields[1].type, fields[2].type, fields[3].type, fields[4].type, fields[5].type) callconv(.c) R,
        7 => *const fn (T, SEL, fields[0].type, fields[1].type, fields[2].type, fields[3].type, fields[4].type, fields[5].type, fields[6].type) callconv(.c) R,
        8 => *const fn (T, SEL, fields[0].type, fields[1].type, fields[2].type, fields[3].type, fields[4].type, fields[5].type, fields[6].type, fields[7].type) callconv(.c) R,
        else => @compileError("msgSend: too many arguments (max 8)"),
    };
}

pub fn msgSend(comptime R: type, target: anytype, s: SEL, args: anytype) R {
    const T = @TypeOf(target);
    const Fn = MsgSendFn(R, T, @TypeOf(args));
    const func: Fn = @ptrCast(&objc_msgSend);
    return @call(.auto, func, .{ target, s } ++ args);
}
