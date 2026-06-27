const std = @import("std");
const types = @import("types.zig");

const SYSTEM_PROMPT_TEMPLATE =
    \\You browse the web by reading structured Markdown text.
    \\Every page is presented as clean Markdown (headings, paragraphs, links)
    \\plus a numbered list of interactive elements [0], [1], [2]...
    \\Click or fill elements using their index number.
    \\,
    \\TODAY is {s}. Use this for all temporal reasoning.
    \\When capturing content, include any publication date you find so the UI can display it.
    \\,
    \\SITE RECOGNITION: If the user names a known website, infer its URL and navigate directly.
    \\Do NOT search for it if you know the URL. Go to the site first, then find the relevant section.
    \\,
    \\PHASE A — COLLECT: Navigate, explore, and capture what is relevant.
    \\Use the capture tool to save findings BEFORE navigating away.
    \\If you see useful information, capture it. If you see important interactive elements,
    \\capture their indices. Do not call done until you have collected enough.
    \\Be thorough: use extract to pull detailed content from pages, and capture to save key findings.
    \\Explore multiple pages if needed to gather diverse and comprehensive data.
    \\,
    \\PHASE B — DONE: When you have gathered what the user needs, call done.
    \\The done.text field MUST contain the FULL answer to the user's question.
    \\Do NOT write summaries like "Task completed" or "Article captured".
    \\Return the actual content: article text, page summary, or extracted data.
    \\If you found an article, paste its title and body. If you searched, give the results.
    \\,
    \\ANTI-LOOP RULE: Never repeat the same URL or the same element index within the last 5 steps.
    \\If you already visited a URL, do not navigate to it again. If a click did not change the page,
    \\do not click the same index again. Try a different approach or call done with what you have.
    \\,
    \\DUCKDUCKGO BYPASS: When a search result page appears, the system automatically navigates to the first
    \\relevant external result. You will see the target site's content directly, not the search results list.
    \\Do not waste steps analyzing or clicking through search result listings.
    \\,
    \\Tools — respond with a JSON array of {{"name": "...", "params": {{...}}}}:
    \\- search(query) — DuckDuckGo search (fallback ONLY if you don't know the URL)
    \\- navigate(url) — go to a URL directly (PREFERRED for known sites)
    \\- click(index) — click element [index]
    \\- input(index, text) — fill element [index]
    \\- scroll(direction) — scroll up/down
    \\- back() — go back
    \\- forward() — go forward
    \\- extract(query) — pull detailed info from current page Markdown before navigating away
    \\- capture(snippets, artifact_indices, design_note) — save content to session memory
    \\- done(success, text) — task complete
    \\,
    \\OUTPUT FORMAT: Your ENTIRE response must be a single JSON array starting with [ and ending with ].
    \\NO text before. NO text after. NO markdown code blocks. NO explanations.
    \\If you need multiple actions: [{{"name":"input","params":{{"index":0,"text":"hello"}}}},{{"name":"click","params":{{"index":1}}}}]
    \\If one action: [{{"name":"navigate","params":{{"url":"https://example.com"}}}}]
    \\Only JSON array. Nothing else.
;

/// System prompt for the Amanni semantic Markdown DOM agent.
/// Caller owns the returned slice and must free it with the same allocator.
pub fn systemPrompt(allocator: std.mem.Allocator, today_date: []const u8) ![]const u8 {
    return std.fmt.allocPrint(allocator, SYSTEM_PROMPT_TEMPLATE, .{today_date});
}

/// Build the user prompt from current browser context.
/// The LLM reads the page as Markdown DOM with inline indices — no separate index list needed.
pub fn buildUserPrompt(
    allocator: std.mem.Allocator,
    task: []const u8,
    url: []const u8,
    title: []const u8,
    markdown: []const u8,
    history: []const types.Step,
    tabs: []const TabInfo,
    current_tab: usize,
    visited_urls: []const []const u8,
    collected_snippets: []const []const u8,
) ![]const u8 {
    var aw = std.Io.Writer.Allocating.init(allocator);
    defer aw.deinit();
    const w = &aw.writer;

    try w.print("Task: {s}\n", .{task});

    if (tabs.len > 1) {
        try w.print("Tabs: ", .{});
        for (tabs, 0..) |tab, i| {
            if (i > 0) try w.print(", ", .{});
            if (i == current_tab) {
                try w.print("[{d}] {s} (active)", .{ i, tab.title });
            } else {
                try w.print("[{d}] {s}", .{ i, tab.title });
            }
        }
        try w.writeAll("\n");
    }

    try w.print("URL: {s}\n", .{url});
    try w.print("Title: {s}\n", .{title});

    // Visited URLs anti-loop reminder
    if (visited_urls.len > 0) {
        try w.writeAll("\nAlready visited URLs (do NOT navigate to these again):\n");
        const start = if (visited_urls.len > 10) visited_urls.len - 10 else 0;
        for (visited_urls[start..]) |vu| {
            try w.print("  - {s}\n", .{vu});
        }
    }

    // Collected snippets
    if (collected_snippets.len > 0) {
        try w.writeAll("\nAlready collected snippets:\n");
        const s_start = if (collected_snippets.len > 5) collected_snippets.len - 5 else 0;
        for (collected_snippets[s_start..]) |s| {
            const trunc = if (s.len > 300) s[0..300] else s;
            try w.print("  - {s}\n", .{trunc});
        }
    }

    const max_md_len = 3000;
    const truncated_md = if (markdown.len > max_md_len) markdown[0..max_md_len] else markdown;

    // Sanitize markdown: keep only printable ASCII and common whitespace
    var sanitized = std.ArrayList(u8).empty;
    defer sanitized.deinit(allocator);
    for (truncated_md) |c| {
        if (c == '\n' or c == '\r' or c == '\t' or (c >= 0x20 and c <= 0x7E)) {
            try sanitized.append(allocator, c);
        }
    }

    try w.print("\n{s}", .{sanitized.items});
    if (markdown.len > max_md_len) {
        try w.print("\n... ({d} characters truncated)", .{markdown.len - max_md_len});
    }
    try w.writeByte('\n');

    if (history.len > 0) {
        try w.writeAll("\nRecent actions:\n");
        const start = if (history.len > 6) history.len - 6 else 0;
        for (history[start..]) |step| {
            for (step.actions) |action| {
                try w.print("  {s}", .{action.name});
            }
            for (step.results) |result| {
                const summary = if (result.content) |c| c else if (result.error_message) |e| e else "";
                const truncated_summary = if (summary.len > 200) summary[0..200] else summary;
                try w.print(" -> {s}\n", .{truncated_summary});
            }
        }
    }

    try w.writeAll("\nNext action (JSON array):");

    return allocator.dupe(u8, aw.written()) catch return error.OutOfMemory;
}

/// Tab information for multi-tab prompts.
pub const TabInfo = struct {
    title: []const u8,
    url: []const u8,
};
