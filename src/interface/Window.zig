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

extern "c" fn interface_window_create() ?*anyopaque;
extern "c" fn interface_window_set_html(handle: ?*anyopaque, html: [*c]const u8) void;
extern "c" fn interface_window_set_html_async(handle: ?*anyopaque, html: [*c]const u8) void;
extern "c" fn interface_window_eval_js(handle: ?*anyopaque, js: [*c]const u8) void;
extern "c" fn interface_window_flush(handle: ?*anyopaque) void;
extern "c" fn interface_window_bind(handle: ?*anyopaque, cb: ?*const fn ([*c]const u8) callconv(.c) void) void;
extern "c" fn interface_window_run(handle: ?*anyopaque) void;
extern "c" fn interface_window_destroy(handle: ?*anyopaque) void;

pub const MessageHandler = *const fn (msg: []const u8) void;

var g_handler: ?MessageHandler = null;

fn cCallback(msg: [*c]const u8) callconv(.c) void {
    if (g_handler) |h| {
        const slice = if (msg) |m| std.mem.span(m) else "";
        h(slice);
    }
}

pub const Window = struct {
    handle: ?*anyopaque,

    pub fn create() Window {
        return .{ .handle = interface_window_create() };
    }

    pub fn setHtml(self: Window, html: []const u8) void {
        const c_html = std.heap.c_allocator.alloc(u8, html.len + 1) catch return;
        @memcpy(c_html[0..html.len], html);
        c_html[html.len] = 0;
        interface_window_set_html(self.handle, c_html.ptr);
    }

    pub fn setHtmlAsync(self: Window, html: []const u8) void {
        const c_html = std.heap.c_allocator.alloc(u8, html.len + 1) catch return;
        @memcpy(c_html[0..html.len], html);
        c_html[html.len] = 0;
        interface_window_set_html_async(self.handle, c_html.ptr);
    }

    pub fn evalJs(self: Window, js: []const u8) void {
        const c_js = std.heap.c_allocator.alloc(u8, js.len + 1) catch return;
        @memcpy(c_js[0..js.len], js);
        c_js[js.len] = 0;
        interface_window_eval_js(self.handle, c_js.ptr);
    }

    pub fn flush(self: Window) void {
        interface_window_flush(self.handle);
    }

    pub fn setHandler(self: Window, handler: MessageHandler) void {
        g_handler = handler;
        interface_window_bind(self.handle, cCallback);
    }

    pub fn run(self: Window) void {
        interface_window_run(self.handle);
    }

    pub fn destroy(self: Window) void {
        interface_window_destroy(self.handle);
    }
};
