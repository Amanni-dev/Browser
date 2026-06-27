const std = @import("std");
const am = @import("amanni");

const Intent = am.Intent.Intent;
const Search = am.Search;
const Markdown = am.Markdown;

// ─── Interactive session state ───

const DomIndexEntry = am.interactive.DomIndexEntry;
const SessionState = am.interactive.SessionState;

fn navigateAndRender(
    ctx: *am.BrowserContext,
    url: [:0]const u8,
    intent: Intent,
    writer: *std.Io.Writer,
) bool {
    ctx.navigate(url) catch |err| {
        std.debug.print("Error: failed to open {s} ({s})\n", .{ url, @errorName(err) });
        return false;
    };

    if (intent == .search) {
        _ = ctx.runner.waitForSelector("h2", 3000) catch null;
    }

    ctx.renderMarkdownToWriter(writer) catch |err| {
        std.debug.print("Error: markdown render failed ({s})\n", .{@errorName(err)});
        return false;
    };
    return true;
}

fn executeClick(
    ctx: *am.BrowserContext,
    index: usize,
    writer: *std.Io.Writer,
) bool {
    ctx.click(index) catch |err| {
        std.debug.print("Error: click failed ({s})\n", .{@errorName(err)});
        return false;
    };
    ctx.renderMarkdownToWriter(writer) catch |err| {
        std.debug.print("Error: markdown render failed ({s})\n", .{@errorName(err)});
        return false;
    };
    return true;
}

fn executeFill(
    ctx: *am.BrowserContext,
    index: usize,
    text: []const u8,
) bool {
    ctx.fill(index, text) catch |err| {
        std.debug.print("Error: fill failed ({s})\n", .{@errorName(err)});
        return false;
    };
    std.debug.print("Filled [{d}] with \"{s}\"\n", .{ index, text });
    return true;
}

fn executeBack(
    ctx: *am.BrowserContext,
    writer: *std.Io.Writer,
) bool {
    ctx.back() catch |err| {
        const msg = switch (err) {
            error.NoHistory => "no previous page in history",
            else => @errorName(err),
        };
        std.debug.print("Error: cannot go back ({s})\n", .{msg});
        return false;
    };
    ctx.renderMarkdownToWriter(writer) catch |err| {
        std.debug.print("Error: markdown render failed ({s})\n", .{@errorName(err)});
        return false;
    };
    return true;
}

fn executeForward(
    ctx: *am.BrowserContext,
    writer: *std.Io.Writer,
) bool {
    ctx.forward() catch |err| {
        const msg = switch (err) {
            error.NoHistory => "no next page in history",
            else => @errorName(err),
        };
        std.debug.print("Error: cannot go forward ({s})\n", .{msg});
        return false;
    };
    ctx.renderMarkdownToWriter(writer) catch |err| {
        std.debug.print("Error: markdown render failed ({s})\n", .{@errorName(err)});
        return false;
    };
    return true;
}

const Tab = struct {
    ctx: am.BrowserContext,
};

fn createTab(app: *am.App, browser: *am.Browser, notification: *am.Notification) ?Tab {
    const ctx = am.BrowserContext.initWithBrowser(app.allocator, app, browser, notification) catch |err| {
        std.debug.print("Error: tab init failed ({s})\n", .{@errorName(err)});
        return null;
    };
    return .{ .ctx = ctx };
}

fn closeTab(browser: *am.Browser, tab: *Tab) void {
    tab.ctx.deinit();
    // Find session index in browser.sessions
    for (browser.sessions.items, 0..) |s, i| {
        if (s == tab.ctx.session) {
            browser.closeSession(i);
            break;
        }
    }
}

fn runtimeInteractiveThread(
    app: *am.App,
    initial_intent: Intent,
    writer: *std.Io.Writer,
) void {
    defer app.network.stop();

    var browser: am.Browser = undefined;
    browser.init(app, .{}, null) catch |err| {
        std.debug.print("Error: browser init failed ({s})\n", .{@errorName(err)});
        return;
    };
    defer browser.deinit();

    browser.http_client.setUserAgentOverride(
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    ) catch |err| {
        std.debug.print("Warning: failed to set user agent ({s})\n", .{@errorName(err)});
    };

    const notification = am.Notification.init(app.allocator) catch |err| {
        std.debug.print("Error: notification init failed ({s})\n", .{@errorName(err)});
        return;
    };
    defer notification.deinit();

    var tabs = std.ArrayList(Tab).empty;
    defer {
        for (tabs.items) |*tab| tab.ctx.deinit();
        tabs.deinit(app.allocator);
    }

    const first_tab = createTab(app, &browser, notification) orelse return;
    tabs.append(app.allocator, first_tab) catch return;
    var current_tab: usize = 0;

    const initial_url: [:0]const u8 = switch (initial_intent) {
        .url => |u| app.allocator.dupeZ(u8, u) catch |err| {
            std.debug.print("Error: URL allocation failed ({s})\n", .{@errorName(err)});
            return;
        },
        .search => |q| blk: {
            const raw = Search.buildDuckDuckGoUrl(app.allocator, q) catch |err| {
                std.debug.print("Error: failed to search DuckDuckGo for {s} ({s})\n", .{ q, @errorName(err) });
                return;
            };
            defer app.allocator.free(raw);
            break :blk app.allocator.dupeZ(u8, raw) catch |err| {
                std.debug.print("Error: URL allocation failed ({s})\n", .{@errorName(err)});
                return;
            };
        },
    };
    defer app.allocator.free(initial_url);

    {
        const t = &tabs.items[current_tab];
        _ = navigateAndRender(&t.ctx, initial_url, initial_intent, writer);
    }

    // Interactive loop
    var stdin_file = std.fs.File.stdin();
    var buf: [4096]u8 = undefined;

    while (true) {
        writer.writeAll("\n> ") catch {};
        writer.flush() catch {};

        var pos: usize = 0;
        var eof = false;
        while (pos < buf.len) {
            const n = stdin_file.read(buf[pos .. pos + 1]) catch |err| {
                std.debug.print("Error reading stdin: {s}\n", .{@errorName(err)});
                eof = true;
                break;
            };
            if (n == 0) {
                eof = true;
                break;
            }
            if (buf[pos] == '\n') break;
            pos += 1;
        }
        if (eof and pos == 0) break;
        const line = std.mem.trim(u8, buf[0..pos], " \t\r\n");
        if (line.len == 0) continue;
        if (std.mem.eql(u8, line, "quit") or std.mem.eql(u8, line, "exit")) break;
        if (std.mem.eql(u8, line, "help")) {
            writer.writeAll(
                \\Commands:
                \\  <number>       — click element at index
                \\  <number> : <text> — fill input at index with text
                \\  <url>          — navigate to URL directly (e.g. https://example.com)
                \\  <query>        — search DuckDuckGo
                \\  /url <url>     — navigate to URL (explicit prefix)
                \\  back / <       — go back in history
                \\  forward / >    — go forward in history
                \\  tabs           — list all tabs
                \\  new_tab        — open a new tab
                \\  switch_tab <n> — switch to tab n
                \\  close_tab <n>  — close tab n
                \\  help           — show this help
                \\  quit / exit    — close session
                \\
            ) catch {};
            continue;
        }

        const t = &tabs.items[current_tab];

        if (std.mem.eql(u8, line, "back") or std.mem.eql(u8, line, "<")) {
            _ = executeBack(&t.ctx, writer);
            continue;
        }
        if (std.mem.eql(u8, line, "forward") or std.mem.eql(u8, line, ">")) {
            _ = executeForward(&t.ctx, writer);
            continue;
        }

        if (std.mem.eql(u8, line, "tabs")) {
            writer.writeAll("Tabs:\n") catch {};
            for (tabs.items, 0..) |tab, i| {
                const frame = tab.ctx.session.currentFrame();
                const title = if (frame) |f| (f.getTitle() catch "Untitled") orelse "Untitled" else "(no page)";
                const url = if (frame) |f| f.url else "about:blank";
                if (i == current_tab) {
                    writer.print("  [{d}] * {s} — {s}\n", .{ i, title, url }) catch {};
                } else {
                    writer.print("  [{d}]   {s} — {s}\n", .{ i, title, url }) catch {};
                }
            }
            continue;
        }

        if (std.mem.eql(u8, line, "new_tab")) {
            const new_tab = createTab(app, &browser, notification) orelse {
                std.debug.print("Error: failed to create new tab\n", .{});
                continue;
            };
            tabs.append(app.allocator, new_tab) catch |err| {
                std.debug.print("Error: failed to append tab ({s})\n", .{@errorName(err)});
                continue;
            };
            current_tab = tabs.items.len - 1;
            std.debug.print("New tab [{d}] opened.\n", .{current_tab});
            continue;
        }

        if (std.mem.startsWith(u8, line, "switch_tab ")) {
            const idx_str = std.mem.trim(u8, line[11..], " \t");
            const idx = std.fmt.parseInt(usize, idx_str, 10) catch {
                std.debug.print("Error: invalid tab index \"{s}\"\n", .{idx_str});
                continue;
            };
            if (idx >= tabs.items.len) {
                std.debug.print("Error: tab index {d} out of range (max {d})\n", .{ idx, tabs.items.len - 1 });
                continue;
            }
            current_tab = idx;
            std.debug.print("Switched to tab [{d}].\n", .{current_tab});
            continue;
        }

        if (std.mem.startsWith(u8, line, "close_tab ")) {
            const idx_str = std.mem.trim(u8, line[10..], " \t");
            const idx = std.fmt.parseInt(usize, idx_str, 10) catch {
                std.debug.print("Error: invalid tab index \"{s}\"\n", .{idx_str});
                continue;
            };
            if (idx >= tabs.items.len) {
                std.debug.print("Error: tab index {d} out of range\n", .{idx});
                continue;
            }
            if (tabs.items.len == 1) {
                std.debug.print("Error: cannot close the last tab\n", .{});
                continue;
            }
            closeTab(&browser, &tabs.items[idx]);
            _ = tabs.orderedRemove(idx);
            if (current_tab >= tabs.items.len) current_tab = tabs.items.len - 1;
            if (idx == current_tab and tabs.items.len > 0) {
                // Re-render current tab after closing the active one
                const rt = &tabs.items[current_tab];
                if (rt.ctx.session.currentFrame()) |f| {
                    rt.ctx.state.reset();
                    Markdown.renderPage(.{ .url = f.url }, f, writer, &rt.ctx.state) catch {};
                }
            }
            std.debug.print("Closed tab [{d}]. Active: [{d}]\n", .{ idx, current_tab });
            continue;
        }

        // Explicit URL navigation prefix
        if (std.mem.startsWith(u8, line, "/url ")) {
            const url_str = std.mem.trim(u8, line[5..], " \t");
            if (url_str.len == 0) {
                std.debug.print("Error: /url requires a URL\n", .{});
                continue;
            }
            const url = app.allocator.dupeZ(u8, url_str) catch |err| {
                std.debug.print("Error: URL allocation failed ({s})\n", .{@errorName(err)});
                continue;
            };
            defer app.allocator.free(url);
            _ = navigateAndRender(&t.ctx, url, .{ .url = url }, writer);
            continue;
        }

        // Try parse "index : text"
        if (std.mem.indexOfScalar(u8, line, ':')) |colon| {
            const idx_str = std.mem.trim(u8, line[0..colon], " \t");
            // Only treat as fill command if the part before the colon
            // is a valid integer. Otherwise it's likely a URL (e.g. https://).
            if (std.fmt.parseInt(usize, idx_str, 10)) |idx| {
                const text = std.mem.trim(u8, line[colon + 1 ..], " \t");
                _ = executeFill(&t.ctx, idx, text);
                continue;
            } else |_| {}
        }

        // Try parse number (click)
        if (std.fmt.parseInt(usize, line, 10)) |idx| {
            _ = executeClick(&t.ctx, idx, writer);
            continue;
        } else |_| {}

        // URL or search
        if (am.Intent.looksLikeUrl(line)) {
            const url = app.allocator.dupeZ(u8, line) catch |err| {
                std.debug.print("Error: URL allocation failed ({s})\n", .{@errorName(err)});
                continue;
            };
            defer app.allocator.free(url);
            _ = navigateAndRender(&t.ctx, url, .{ .url = url }, writer);
        } else {
            const q = app.allocator.dupe(u8, line) catch |err| {
                std.debug.print("Error: allocation failed ({s})\n", .{@errorName(err)});
                continue;
            };
            defer app.allocator.free(q);
            const raw = Search.buildDuckDuckGoUrl(app.allocator, q) catch |err| {
                std.debug.print("Error: search failed ({s})\n", .{@errorName(err)});
                continue;
            };
            defer app.allocator.free(raw);
            const url = app.allocator.dupeZ(u8, raw) catch |err| {
                std.debug.print("Error: URL allocation failed ({s})\n", .{@errorName(err)});
                continue;
            };
            defer app.allocator.free(url);
            _ = navigateAndRender(&t.ctx, url, .{ .search = q }, writer);
        }
    }
}

pub fn runInteractive(app: *am.App, intent: Intent, writer: *std.Io.Writer) !void {
    var worker_thread = try std.Thread.spawn(.{}, runtimeInteractiveThread, .{ app, intent, writer });
    defer worker_thread.join();
    app.network.run();
}
