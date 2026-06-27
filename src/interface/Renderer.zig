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

pub fn buildRenderPrompt(
    allocator: Allocator,
    intent: []const u8,
    nav_context: []const u8,
    memory_json: []const u8,
    manifest_json: []const u8,
    fingerprint_json: []const u8,
    today_date: []const u8,
) ![]const u8 {
    return std.fmt.allocPrint(allocator,
        \\You are an interface synthesizer. You build a single, navigable HTML page.
        \\The user does NOT see the original query text — they see only the interface.
        \\The interface must feel like a real website, not a summary card or a chatbot response.
        \\Do NOT generate search-engine chrome, navigation bars, or logos of visited sites.
        \\
        \\TODAY is {s}. Show any publication dates present in the content. Never fabricate dates.
        \\
        \\INPUTS:
        \\INTENT: {s}
        \\NAVIGATION: {s}
        \\NARRATIVE: {s}
        \\INTERACTIONS: {s}
        \\DESIGN_FINGERPRINT: {s}
        \\
        \\RULES:
        \\1. The INTENT is what the user wants. Build the interface around it. Everything on the page should serve this intent.
        \\2. NAVIGATION shows where the user currently is in their journey. Use it to provide context and orientation, but the page must still serve the INTENT, not the last navigation step.
        \\3. INVENT one unified visual concept. Imagine a destination page that naturally weaves together the discovered content.
        \\4. NEVER show the raw query text to the user. NEVER label sections as "Search Results" or "Query".
        \\5. GROUP interactions by role: primary actions (bold, central), secondary links (subtle), input fields (if any).
        \\6. ONLY elements with kind "link", "button", "input", "select", "textarea" receive data-index. Images and videos (kind "image", "video") are DISPLAY-ONLY: render them as <img src="{{href}}"> or <video src="{{href}}"> WITHOUT data-index. Do NOT make images clickable.
        \\7. Use inline CSS in a <style> block. Use the DESIGN_FINGERPRINT as a starting palette but evolve it creatively. No AI slop gradients, no generic card shadows, no purple-blue gradients.
        \\8. The interface must support ongoing navigation: clicks load new synthesized pages, inputs submit to the agent.
        \\9. Include small inline scripts for interactivity (hover states, active states) if it helps the experience.
        \\10. Output raw HTML only. No markdown fences. No text after the closing </html> tag.
        \\11. If content comes from multiple sources, weave them into a single coherent layout (e.g. a reading river, a product grid, a dashboard) rather than a list of sources.
        \\12. Preserve the EXACT labels from the manifest so clicks map correctly to the backend.
        \\13. INCLUDE images and media from the manifest when they add value. Images are display-only (no data-index, no click handler). Videos can have controls but no data-index.
        \\
        \\Now generate the HTML:
    , .{ today_date, intent, nav_context, memory_json, manifest_json, fingerprint_json });
}
