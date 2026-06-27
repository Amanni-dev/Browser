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

const history_capacity: usize = 2048;
const min_ngram: usize = 3;
const max_ngram: usize = 10;

pub const NgramState = struct {
    history: [history_capacity]u32 = undefined,
    len: usize = 0,

    pub fn push(self: *NgramState, token: u32) void {
        if (self.len < history_capacity) {
            self.history[self.len] = token;
            self.len += 1;
        } else {
            const keep = history_capacity / 2;
            std.mem.copyForwards(u32, self.history[0..keep], self.history[history_capacity - keep ..]);
            self.len = keep;
            self.history[self.len] = token;
            self.len += 1;
        }
    }

    pub fn propose(self: *const NgramState, max_draft: usize, out: []u32) usize {
        if (self.len < min_ngram + 1 or max_draft == 0) return 0;

        const hist = self.history[0..self.len];
        var best_match_pos: usize = 0;
        var best_match_len: usize = 0;

        const max_n = @min(max_ngram, self.len - 1);
        var n: usize = max_n;
        while (n >= min_ngram) : (n -= 1) {
            const pattern = hist[self.len - n ..];

            if (self.len < n + 1) continue;
            const search_end = self.len - n;

            var pos: usize = 0;
            while (pos + n <= search_end) : (pos += 1) {
                if (std.mem.eql(u32, hist[pos .. pos + n], pattern[0..n])) {
                    best_match_pos = pos + n;
                    best_match_len = n;
                    break;
                }
            }
            if (best_match_len > 0) break;
        }

        if (best_match_len == 0) return 0;

        const avail = self.len - best_match_pos;
        const n_propose = @min(@min(avail, max_draft), out.len);
        @memcpy(out[0..n_propose], hist[best_match_pos..][0..n_propose]);
        return n_propose;
    }
};

test "ngram basic proposal" {
    var state = NgramState{};

    const tokens = [_]u32{ 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3 };
    for (tokens) |t| state.push(t);

    var draft: [8]u32 = undefined;
    const n = state.propose(5, &draft);

    try std.testing.expectEqual(@as(usize, 5), n);
    try std.testing.expectEqual(@as(u32, 4), draft[0]);
    try std.testing.expectEqual(@as(u32, 5), draft[1]);
    try std.testing.expectEqual(@as(u32, 1), draft[2]);
    try std.testing.expectEqual(@as(u32, 2), draft[3]);
    try std.testing.expectEqual(@as(u32, 3), draft[4]);
}

test "ngram no match" {
    var state = NgramState{};
    const tokens = [_]u32{ 1, 2, 3, 4, 5 };
    for (tokens) |t| state.push(t);

    var draft: [8]u32 = undefined;
    const n = state.propose(5, &draft);
    try std.testing.expectEqual(@as(usize, 0), n);
}

test "ngram short history" {
    var state = NgramState{};
    state.push(1);
    state.push(2);

    var draft: [8]u32 = undefined;
    const n = state.propose(5, &draft);
    try std.testing.expectEqual(@as(usize, 0), n);
}
