// Copyright (C) 2023-2025  Lightpanda (Selecy SAS)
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

const App = @import("../App.zig");
const CDP = @import("../cdp/CDP.zig");
const Notification = @import("../Notification.zig");

const js = @import("js/js.zig");
const Page = @import("Page.zig");
const Session = @import("Session.zig");
const HttpClient = @import("HttpClient.zig");

const ArenaPool = App.ArenaPool;
const Allocator = std.mem.Allocator;

// Browser is an instance of the browser.
// You can create multiple browser instances.
// A browser can now hold multiple sessions (tabs).
const Browser = @This();

env: js.Env,
app: *App,
sessions: std.ArrayList(*Session),
active_session: usize = 0,
allocator: Allocator,
arena_pool: *ArenaPool,
http_client: HttpClient,

// used by sessions to allocate pages.
page_pool: std.heap.MemoryPool(Page),

// Pool for FinalizerCallback.Identity structs — the records V8 weak-callback
// parameters point at. Scoped to the Browser (i.e. the V8 Isolate's lifetime)
// rather than the Session: V8 can run a weak finalizer arbitrarily late, any
// time up until the Isolate is torn down, so these must outlive every Session.
// Freed in deinit *after* env.deinit() tears down the Isolate — the point past
// which no finalizer can fire.
fc_identity_pool: std.heap.MemoryPool(js.FinalizerCallback.Identity),

// Monotonic frame-ID generator scoped to this Browser (one per CDP
// connection). Lives here, not on Session, because CDP target IDs
// (encoded as `FID-{d:0>10}`) must be unique for the lifetime of the
// connection -- a Session-scoped counter would re-issue the same
// `FID-0000000001` for every fresh BrowserContext on the connection,
// which Playwright rejects with `Duplicate target FID-...` (issue
// #2472).
frame_id_gen: u32 = 0,

const InitOpts = struct {
    env: js.Env.InitOpts = .{},
};

// Allocate the next frame ID. Wrapping `+%` keeps this safe past 2^32
// allocations on a single connection (which would take days of
// continuous navigation; in practice we wrap the connection long
// before that). Callers must format with `FID-{d:0>10}` to match the
// existing CDP target-ID encoding (`src/cdp/id.zig`).
pub fn nextFrameId(self: *Browser) u32 {
    const id = self.frame_id_gen +% 1;
    self.frame_id_gen = id;
    return id;
}

pub fn init(self: *Browser, app: *App, opts: InitOpts, cdp: ?*CDP) !void {
    const allocator = app.allocator;

    var env = try js.Env.init(app, opts.env);
    errdefer env.deinit();

    self.* = .{
        .app = app,
        .env = env,
        .sessions = std.ArrayList(*Session).empty,
        .active_session = 0,
        .allocator = allocator,
        .arena_pool = &app.arena_pool,
        .http_client = undefined,
        .page_pool = std.heap.MemoryPool(Page).init(allocator),
        .fc_identity_pool = .init(allocator),
    };
    try self.http_client.init(allocator, &app.network, cdp);
}

pub fn deinit(self: *Browser) void {
    for (self.sessions.items) |session| {
        session.deinit();
        self.allocator.destroy(session);
    }
    self.sessions.deinit(self.allocator);
    self.env.deinit();
    // After env.deinit() the Isolate is gone, so no further weak finalizer can
    // fire — only now is it safe to free the pool backing their parameters.
    self.fc_identity_pool.deinit();
    self.page_pool.deinit();
    self.http_client.deinit();
}

pub fn newSession(self: *Browser, notification: *Notification) !*Session {
    const session = try self.allocator.create(Session);
    errdefer self.allocator.destroy(session);
    try Session.init(session, self, notification);
    try self.sessions.append(self.allocator, session);
    self.active_session = self.sessions.items.len - 1;
    return session;
}

pub fn closeSession(self: *Browser, index: usize) void {
    if (index >= self.sessions.items.len) return;
    const session = self.sessions.orderedRemove(index);
    session.deinit();
    self.allocator.destroy(session);
    if (self.active_session >= self.sessions.items.len and self.sessions.items.len > 0) {
        self.active_session = self.sessions.items.len - 1;
    }
}

pub fn closeAllSessions(self: *Browser) void {
    for (self.sessions.items) |session| {
        session.deinit();
        self.allocator.destroy(session);
    }
    self.sessions.clearRetainingCapacity();
    self.active_session = 0;
}

pub fn currentSession(self: *Browser) ?*Session {
    if (self.sessions.items.len == 0) return null;
    return self.sessions.items[self.active_session];
}

pub fn switchSession(self: *Browser, index: usize) bool {
    if (index >= self.sessions.items.len) return false;
    self.active_session = index;
    return true;
}

pub fn sessionCount(self: *const Browser) usize {
    return self.sessions.items.len;
}

pub fn runMicrotasks(self: *Browser) void {
    self.env.runMicrotasks();
}

pub fn runMacrotasks(self: *Browser) !void {
    const env = &self.env;

    try self.env.runMacrotasks();
    env.pumpMessageLoop();

    // either of the above could have queued more microtasks
    env.runMicrotasks();
}

pub fn hasBackgroundTasks(self: *Browser) bool {
    return self.env.hasBackgroundTasks();
}

pub fn waitForBackgroundTasks(self: *Browser) void {
    self.env.waitForBackgroundTasks();
}

pub fn msToNextMacrotask(self: *Browser) ?u64 {
    return self.env.msToNextMacrotask();
}

pub fn msTo(self: *Browser) bool {
    return self.env.hasBackgroundTasks();
}

pub fn runIdleTasks(self: *const Browser) void {
    self.env.runIdleTasks();
}
