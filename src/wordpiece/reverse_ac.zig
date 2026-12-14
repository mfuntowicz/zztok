const std = @import("std");
const utf8 = @import("utf8.zig");

const none = std.math.maxInt(u32);
const max_scalar_count = 100;
const max_word_bytes = max_scalar_count * 4;

pub const Layout = enum {
    compact,
    dense_root,
};

pub const ScratchKind = enum {
    byte,
    scalar,
};

pub const Mode = enum {
    rollback,
    validity,
};

pub const Stats = struct {
    words: u64 = 0,
    reverse_bytes: u64 = 0,
    pick_writes: u64 = 0,
    valid_writes: u64 = 0,
    provisional_ids: u64 = 0,
    unknown_words: u64 = 0,
    scalar_positions: u64 = 0,
};

/// Zero byte length is the absence discriminant. Empty continuation surfaces
/// are never inserted: the greedy loop cannot consume an empty token. IDs stay
/// u32 end-to-end; u16 applies only to the pinned <=400-byte/<=100-scalar spans.
pub const Match = extern struct {
    id: u32 = 0,
    byte_length: u16 = 0,
    scalar_length: u16 = 0,
};

const State = extern struct {
    failure: u32,
    first_edge: u32,
    edge_count: u32,
    best_initial: Match,
    best_continuation: Match,
};

const Edge = extern struct {
    symbol: u8,
    _padding: [3]u8,
    target: u32,
};

comptime {
    std.debug.assert(@sizeOf(Match) == 8);
    std.debug.assert(@sizeOf(Edge) == 8);
    std.debug.assert(@sizeOf(State) == 28);
    std.debug.assert(max_word_bytes == 400);
}

pub const BuildError = error{
    OutOfMemory,
    InvalidVocab,
};

const Node = struct {
    first_child: u32 = none,
    next_sibling: u32 = none,
    parent: u32 = none,
    byte: u8 = 0,
    failure: u32 = 0,
    best_initial: Match = .{},
    best_continuation: Match = .{},
};

pub const Automaton = struct {
    states: []State,
    edges: []Edge,
    root_dense: []u32,
    layout: Layout,

    pub fn deinit(self: *Automaton, allocator: std.mem.Allocator) void {
        allocator.free(self.root_dense);
        allocator.free(self.edges);
        allocator.free(self.states);
        self.* = undefined;
    }

    pub fn storageBytes(self: *const Automaton) usize {
        return self.states.len * @sizeOf(State) + self.edges.len * @sizeOf(Edge) +
            self.root_dense.len * @sizeOf(u32);
    }

    pub fn buildVocab(
        allocator: std.mem.Allocator,
        vocab_strings: []const u8,
        vocab_offsets: []const u32,
        layout: Layout,
    ) BuildError!Automaton {
        if (vocab_offsets.len < 2) return error.InvalidVocab;
        var nodes: std.ArrayList(Node) = .empty;
        defer nodes.deinit(allocator);
        try nodes.append(allocator, .{});
        for (0..vocab_offsets.len - 1) |id| {
            const start = vocab_offsets[id];
            const end = vocab_offsets[id + 1];
            if (start >= end or end > vocab_strings.len) return error.InvalidVocab;
            const spelling = vocab_strings[start..end];
            try insertTerminal(&nodes, allocator, spelling, @intCast(id), true);
            if (std.mem.startsWith(u8, spelling, "##") and spelling.len > 2) {
                try insertTerminal(&nodes, allocator, spelling[2..], @intCast(id), false);
            }
        }
        return finishBuild(allocator, &nodes, layout);
    }

    /// Independent dictionary constructor used by the Appendix A oracle. The
    /// continuation strings are already stripped surfaces, not marked spellings.
    pub fn buildDictionaries(
        allocator: std.mem.Allocator,
        initial: []const []const u8,
        continuation: []const []const u8,
        layout: Layout,
    ) BuildError!Automaton {
        var nodes: std.ArrayList(Node) = .empty;
        defer nodes.deinit(allocator);
        try nodes.append(allocator, .{});
        for (initial, 0..) |spelling, id| {
            try insertTerminal(&nodes, allocator, spelling, @intCast(id), true);
        }
        for (continuation, 0..) |spelling, id| {
            try insertTerminal(&nodes, allocator, spelling, @intCast(id), false);
        }
        return finishBuild(allocator, &nodes, layout);
    }

    /// Encodes a finalized UTF-8 word within the pinned 100-scalar policy. The
    /// fixed stack scratch is selected per call; no model mutation or allocation
    /// occurs beyond growth of the caller's ID output.
    pub fn encode(
        self: *const Automaton,
        allocator: std.mem.Allocator,
        word: []const u8,
        unk_id: u32,
        out: *std.ArrayList(u32),
        mode: Mode,
        scratch_kind: ScratchKind,
    ) !u32 {
        return self.encodeWithStats(
            allocator,
            word,
            unk_id,
            out,
            mode,
            scratch_kind,
            null,
        );
    }

    pub fn encodeWithStats(
        self: *const Automaton,
        allocator: std.mem.Allocator,
        word: []const u8,
        unk_id: u32,
        out: *std.ArrayList(u32),
        mode: Mode,
        scratch_kind: ScratchKind,
        stats: ?*Stats,
    ) !u32 {
        if (word.len == 0) return 0;
        if (stats) |counters| {
            counters.words += 1;
            counters.reverse_bytes += word.len;
        }
        const result = try self.encodeCounted(
            allocator,
            word,
            unk_id,
            out,
            mode,
            scratch_kind,
            stats,
        );
        if (stats) |counters| {
            if (result == 1 and out.items.len > 0 and out.items[out.items.len - 1] == unk_id) {
                counters.unknown_words += 1;
            }
        }
        return result;
    }

    fn encodeCounted(
        self: *const Automaton,
        allocator: std.mem.Allocator,
        word: []const u8,
        unk_id: u32,
        out: *std.ArrayList(u32),
        mode: Mode,
        scratch_kind: ScratchKind,
        stats: ?*Stats,
    ) !u32 {
        if (word.len > max_word_bytes) return emitUnknown(allocator, out.items.len, unk_id, out);
        switch (scratch_kind) {
            .byte => {
                if (word.len > max_scalar_count) {
                    const scalar_count = try exactScalarCount(word);
                    if (scalar_count > max_scalar_count) {
                        return emitUnknown(allocator, out.items.len, unk_id, out);
                    }
                }
                return self.encodeByteScratch(allocator, word, unk_id, out, mode, stats);
            },
            .scalar => {
                const scalar_count = try exactScalarCount(word);
                if (scalar_count > max_scalar_count) {
                    return emitUnknown(allocator, out.items.len, unk_id, out);
                }
                return self.encodeScalarScratch(
                    allocator,
                    word,
                    unk_id,
                    out,
                    mode,
                    scalar_count,
                    stats,
                );
            },
        }
    }

    fn encodeByteScratch(
        self: *const Automaton,
        allocator: std.mem.Allocator,
        word: []const u8,
        unk_id: u32,
        out: *std.ArrayList(u32),
        mode: Mode,
        stats: ?*Stats,
    ) !u32 {
        var picks: [max_word_bytes]Match = undefined;
        var valid: [max_word_bytes + 1]bool = undefined;
        const first_new_id = out.items.len;
        var state: u32 = 0;
        var cursor = word.len;
        if (mode == .validity) valid[word.len] = true;
        while (cursor > 0) {
            cursor -= 1;
            state = self.acStep(state, word[cursor]);
            if ((word[cursor] & 0xc0) == 0x80) continue;
            const best = if (cursor == 0)
                self.states[state].best_initial
            else
                self.states[state].best_continuation;
            picks[cursor] = best;
            if (stats) |counters| {
                counters.pick_writes += 1;
                if (mode == .validity) counters.valid_writes += 1;
            }
            if (mode == .validity) {
                valid[cursor] = best.byte_length != 0 and
                    valid[cursor + best.byte_length];
            }
        }
        if (mode == .validity and !valid[0]) {
            return emitUnknown(allocator, first_new_id, unk_id, out);
        }
        return emitPicks(allocator, word, unk_id, out, picks[0..word.len], null, stats);
    }

    fn encodeScalarScratch(
        self: *const Automaton,
        allocator: std.mem.Allocator,
        word: []const u8,
        unk_id: u32,
        out: *std.ArrayList(u32),
        mode: Mode,
        scalar_count: usize,
        stats: ?*Stats,
    ) !u32 {
        std.debug.assert(scalar_count > 0);
        std.debug.assert(scalar_count <= max_scalar_count);
        var picks: [max_scalar_count]Match = undefined;
        var valid: [max_scalar_count + 1]bool = undefined;
        var state: u32 = 0;
        var cursor = word.len;
        var scalar_cursor = scalar_count;
        if (mode == .validity) valid[scalar_count] = true;
        while (cursor > 0) {
            cursor -= 1;
            state = self.acStep(state, word[cursor]);
            if ((word[cursor] & 0xc0) == 0x80) continue;
            scalar_cursor -= 1;
            const best = if (scalar_cursor == 0)
                self.states[state].best_initial
            else
                self.states[state].best_continuation;
            picks[scalar_cursor] = best;
            if (stats) |counters| {
                counters.pick_writes += 1;
                counters.scalar_positions += 1;
                if (mode == .validity) counters.valid_writes += 1;
            }
            if (mode == .validity) {
                valid[scalar_cursor] = best.byte_length != 0 and
                    valid[scalar_cursor + best.scalar_length];
            }
        }
        if (mode == .validity and !valid[0]) {
            return emitUnknown(allocator, out.items.len, unk_id, out);
        }
        return emitPicks(
            allocator,
            word,
            unk_id,
            out,
            picks[0..scalar_count],
            scalar_count,
            stats,
        );
    }

    fn emitPicks(
        allocator: std.mem.Allocator,
        word: []const u8,
        unk_id: u32,
        out: *std.ArrayList(u32),
        picks: []const Match,
        scalar_count: ?usize,
        stats: ?*Stats,
    ) !u32 {
        const first_new_id = out.items.len;
        var byte_cursor: usize = 0;
        var scalar_cursor: usize = 0;
        var piece_count: u32 = 0;
        while (byte_cursor < word.len) {
            const pick = if (scalar_count) |_|
                picks[scalar_cursor]
            else
                picks[byte_cursor];
            if (pick.byte_length == 0 or pick.byte_length > word.len - byte_cursor) {
                return emitUnknown(allocator, first_new_id, unk_id, out);
            }
            if (scalar_count) |count| {
                if (pick.scalar_length == 0 or scalar_cursor + pick.scalar_length > count) {
                    return emitUnknown(allocator, first_new_id, unk_id, out);
                }
            }
            try out.append(allocator, pick.id);
            if (stats) |counters| counters.provisional_ids += 1;
            byte_cursor += pick.byte_length;
            scalar_cursor += pick.scalar_length;
            piece_count += 1;
        }
        if (scalar_count) |count| std.debug.assert(scalar_cursor == count);
        return piece_count;
    }

    fn acStep(self: *const Automaton, initial_state: u32, byte: u8) u32 {
        var state = initial_state;
        var failure_steps: usize = 0;
        while (true) {
            if (state == 0 and self.layout == .dense_root) {
                return self.root_dense[byte];
            }
            if (findEdge(self.states, self.edges, state, byte)) |target| return target;
            if (state == 0) return 0;
            state = self.states[state].failure;
            failure_steps += 1;
            if (failure_steps > self.states.len) @panic("cycle in reverse AC failure links");
        }
    }
};

fn exactScalarCount(word: []const u8) !usize {
    var cursor: usize = 0;
    var count: usize = 0;
    while (cursor < word.len) {
        const decoded = try utf8.decodeAt(word, cursor);
        cursor += decoded.len;
        count += 1;
    }
    return count;
}

fn emitUnknown(
    allocator: std.mem.Allocator,
    first_new_id: usize,
    unk_id: u32,
    out: *std.ArrayList(u32),
) !u32 {
    out.items.len = first_new_id;
    try out.append(allocator, unk_id);
    return 1;
}

fn insertTerminal(
    nodes: *std.ArrayList(Node),
    allocator: std.mem.Allocator,
    spelling: []const u8,
    id: u32,
    initial: bool,
) BuildError!void {
    if (spelling.len == 0) return error.InvalidVocab;
    if (spelling.len > std.math.maxInt(u16)) return error.InvalidVocab;
    utf8.validate(spelling) catch return error.InvalidVocab;
    var scalar_length: usize = 0;
    for (spelling) |byte| {
        if ((byte & 0xc0) != 0x80) scalar_length += 1;
    }
    if (scalar_length == 0 or scalar_length > std.math.maxInt(u16)) {
        return error.InvalidVocab;
    }
    var node_index: u32 = 0;
    var cursor = spelling.len;
    while (cursor > 0) {
        cursor -= 1;
        node_index = try findOrAddChild(nodes, allocator, node_index, spelling[cursor]);
    }
    const terminal = Match{
        .id = id,
        .byte_length = @intCast(spelling.len),
        .scalar_length = @intCast(scalar_length),
    };
    if (initial) {
        if (nodes.items[node_index].best_initial.byte_length != 0) return error.InvalidVocab;
        nodes.items[node_index].best_initial = terminal;
    } else {
        if (nodes.items[node_index].best_continuation.byte_length != 0) return error.InvalidVocab;
        nodes.items[node_index].best_continuation = terminal;
    }
}

fn findOrAddChild(
    nodes: *std.ArrayList(Node),
    allocator: std.mem.Allocator,
    parent: u32,
    byte: u8,
) BuildError!u32 {
    var child = nodes.items[parent].first_child;
    while (child != none) {
        if (nodes.items[child].byte == byte) return child;
        child = nodes.items[child].next_sibling;
    }
    if (nodes.items.len >= none) return error.InvalidVocab;
    const new_child: u32 = @intCast(nodes.items.len);
    try nodes.append(allocator, .{
        .next_sibling = nodes.items[parent].first_child,
        .parent = parent,
        .byte = byte,
    });
    nodes.items[parent].first_child = new_child;
    return new_child;
}

fn findBuilderEdge(nodes: []const Node, state: u32, byte: u8) ?u32 {
    var child = nodes[state].first_child;
    while (child != none) {
        if (nodes[child].byte == byte) return child;
        child = nodes[child].next_sibling;
    }
    return null;
}

fn finishBuild(
    allocator: std.mem.Allocator,
    nodes: *std.ArrayList(Node),
    layout: Layout,
) BuildError!Automaton {
    var queue: std.ArrayList(u32) = .empty;
    defer queue.deinit(allocator);
    try queue.append(allocator, 0);
    var queue_head: usize = 0;
    while (queue_head < queue.items.len) {
        const parent = queue.items[queue_head];
        queue_head += 1;
        var child = nodes.items[parent].first_child;
        while (child != none) {
            const byte = nodes.items[child].byte;
            var failure: u32 = 0;
            if (parent != 0) {
                var candidate = nodes.items[parent].failure;
                var failure_steps: usize = 0;
                while (true) {
                    if (findBuilderEdge(nodes.items, candidate, byte)) |target| {
                        if (target != child) failure = target;
                        break;
                    }
                    if (candidate == 0) break;
                    candidate = nodes.items[candidate].failure;
                    failure_steps += 1;
                    if (failure_steps > nodes.items.len) return error.InvalidVocab;
                }
            }
            nodes.items[child].failure = failure;
            inline for (.{ true, false }) |initial| {
                const own = if (initial)
                    nodes.items[child].best_initial
                else
                    nodes.items[child].best_continuation;
                const inherited = if (initial)
                    nodes.items[failure].best_initial
                else
                    nodes.items[failure].best_continuation;
                // The local terminal wins ties. Dictionaries reject duplicate
                // same-class spellings, so an equal-length distinct ID cannot
                // represent a second oracle tie rule.
                if (inherited.byte_length > own.byte_length) {
                    if (initial) {
                        nodes.items[child].best_initial = inherited;
                    } else {
                        nodes.items[child].best_continuation = inherited;
                    }
                }
            }
            try queue.append(allocator, child);
            child = nodes.items[child].next_sibling;
        }
    }

    const states = try allocator.alloc(State, nodes.items.len);
    errdefer allocator.free(states);
    var edges: std.ArrayList(Edge) = .empty;
    errdefer edges.deinit(allocator);
    for (nodes.items, 0..) |node, state_index| {
        var edge_count: usize = 0;
        var child = node.first_child;
        while (child != none) {
            edge_count += 1;
            child = nodes.items[child].next_sibling;
        }
        const first_edge = edges.items.len;
        try edges.ensureUnusedCapacity(allocator, edge_count);
        for (0..256) |symbol| {
            if (findBuilderEdge(nodes.items, @intCast(state_index), @intCast(symbol))) |target| {
                edges.appendAssumeCapacity(.{
                    .symbol = @intCast(symbol),
                    ._padding = .{ 0, 0, 0 },
                    .target = target,
                });
            }
        }
        states[state_index] = .{
            .failure = node.failure,
            .first_edge = @intCast(first_edge),
            .edge_count = @intCast(edge_count),
            .best_initial = node.best_initial,
            .best_continuation = node.best_continuation,
        };
    }

    const root_dense = try allocator.alloc(u32, if (layout == .dense_root) 256 else 0);
    errdefer allocator.free(root_dense);
    @memset(root_dense, 0);
    if (layout == .dense_root) {
        var child = nodes.items[0].first_child;
        while (child != none) {
            root_dense[nodes.items[child].byte] = child;
            child = nodes.items[child].next_sibling;
        }
    }
    return .{
        .states = states,
        .edges = try edges.toOwnedSlice(allocator),
        .root_dense = root_dense,
        .layout = layout,
    };
}

fn findEdge(states: []const State, edges: []const Edge, state: u32, byte: u8) ?u32 {
    const descriptor = states[state];
    var low: usize = descriptor.first_edge;
    var high: usize = descriptor.first_edge + descriptor.edge_count;
    while (low < high) {
        const middle = low + (high - low) / 2;
        if (edges[middle].symbol < byte) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    if (low < descriptor.first_edge + descriptor.edge_count and
        edges[low].symbol == byte)
    {
        return edges[low].target;
    }
    return null;
}

fn greedyReference(
    allocator: std.mem.Allocator,
    initial: []const []const u8,
    continuation: []const []const u8,
    word: []const u8,
    unk_id: u32,
    out: *std.ArrayList(u32),
) !void {
    const first_new_id = out.items.len;
    var start: usize = 0;
    while (start < word.len) {
        var end = word.len;
        var matched: ?struct { id: u32, len: usize } = null;
        while (end > start) {
            const candidate = word[start..end];
            const dictionary = if (start == 0) initial else continuation;
            for (dictionary, 0..) |spelling, id| {
                if (std.mem.eql(u8, candidate, spelling)) {
                    matched = .{ .id = @intCast(id), .len = end - start };
                    break;
                }
            }
            if (matched != null) break;
            end -= 1;
        }
        if (matched) |pick| {
            try out.append(allocator, pick.id);
            start += pick.len;
        } else {
            out.items.len = first_new_id;
            try out.append(allocator, unk_id);
            return;
        }
    }
}

fn expectDictionaryWord(
    allocator: std.mem.Allocator,
    automaton: *const Automaton,
    initial: []const []const u8,
    continuation: []const []const u8,
    word: []const u8,
    unk_id: u32,
) !void {
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(allocator);
    try greedyReference(allocator, initial, continuation, word, unk_id, &expected);
    for (std.meta.tags(Mode)) |mode| {
        for (std.meta.tags(ScratchKind)) |scratch_kind| {
            var actual: std.ArrayList(u32) = .empty;
            defer actual.deinit(allocator);
            try actual.append(allocator, 42);
            try actual.append(allocator, 43);
            const first = actual.items.len;
            _ = try automaton.encode(allocator, word, unk_id, &actual, mode, scratch_kind);
            const expected_slice = expected.items;
            if (!std.mem.eql(u32, actual.items[first..], expected_slice)) {
                std.debug.print("E2 mismatch word={s} mode={s} scratch={s}\n", .{
                    word, @tagName(mode), @tagName(scratch_kind),
                });
                return error.DifferentialMismatch;
            }
        }
    }
}

test "reverse AC scalar limits validity rollback and wide IDs are safe" {
    const allocator = std.testing.allocator;
    const initial = [_][]const u8{"🤖"};
    const continuation = [_][]const u8{"🤖"};
    for (std.meta.tags(Layout)) |layout| {
        var automaton = try Automaton.buildDictionaries(
            allocator,
            &initial,
            &continuation,
            layout,
        );
        defer automaton.deinit(allocator);
        var word: std.ArrayList(u8) = .empty;
        defer word.deinit(allocator);
        for (0..101) |_| try word.appendSlice(allocator, "🤖");
        for (std.meta.tags(Mode)) |mode| {
            for (std.meta.tags(ScratchKind)) |scratch_kind| {
                for ([_]usize{ 99, 100, 101 }) |scalar_count| {
                    var actual: std.ArrayList(u32) = .empty;
                    defer actual.deinit(allocator);
                    try actual.append(allocator, 42);
                    try actual.append(allocator, 43);
                    _ = try automaton.encodeWithStats(
                        allocator,
                        word.items[0 .. scalar_count * 4],
                        none,
                        &actual,
                        mode,
                        scratch_kind,
                        null,
                    );
                    if (scalar_count == 101) {
                        try std.testing.expectEqualSlices(u32, &.{ 42, 43, none }, actual.items);
                    } else {
                        try std.testing.expectEqual(@as(usize, scalar_count + 2), actual.items.len);
                        try std.testing.expectEqualSlices(u32, &.{ 42, 43 }, actual.items[0..2]);
                        for (actual.items[2..]) |id| try std.testing.expectEqual(@as(u32, 0), id);
                    }
                }
            }
        }
    }

    var nodes: std.ArrayList(Node) = .empty;
    defer nodes.deinit(allocator);
    try nodes.append(allocator, .{});
    try insertTerminal(&nodes, allocator, "a", 70_000, true);
    try insertTerminal(&nodes, allocator, "a", 70_001, false);
    var wide = try finishBuild(allocator, &nodes, .dense_root);
    defer wide.deinit(allocator);
    for (std.meta.tags(Mode)) |mode| {
        for (std.meta.tags(ScratchKind)) |scratch_kind| {
            var actual: std.ArrayList(u32) = .empty;
            defer actual.deinit(allocator);
            _ = try wide.encode(allocator, "aa", none, &actual, mode, scratch_kind);
            try std.testing.expectEqualSlices(u32, &.{ 70_000, 70_001 }, actual.items);
        }
    }

    const empty = [_][]const u8{""};
    try std.testing.expectError(
        error.InvalidVocab,
        Automaton.buildDictionaries(allocator, &initial, &empty, .compact),
    );
}

test "E2d longer single-word boundary failure permits shorter unrestricted candidate" {
    // This is the precedence hazard that ordinary [CLS]/[SEP] examples do not
    // exercise. The longer candidate is legal only at token boundaries; the
    // shorter candidate is unrestricted and must remain available after the
    // longer single-word candidate is rejected by the following ASCII letter.
    const Candidate = struct {
        id: u32,
        content: []const u8,
        single_word: bool,
    };
    const candidates = [_]Candidate{
        .{ .id = 101, .content = "[CLS]", .single_word = true },
        .{ .id = 102, .content = "[C", .single_word = false },
    };
    const input = "[CLS]x";
    var selected: ?u32 = null;
    for (candidates) |candidate| {
        if (candidate.content.len > input.len) continue;
        if (!std.mem.eql(u8, candidate.content, input[0..candidate.content.len])) continue;
        if (candidate.single_word and input.len > candidate.content.len) {
            const next = input[candidate.content.len];
            if (std.ascii.isAlphanumeric(next) or next == '_') continue;
        }
        selected = candidate.id;
        break;
    }
    try std.testing.expectEqual(@as(?u32, 102), selected);
    try std.testing.expectEqualStrings("LS]x", input[candidates[1].content.len..]);
}

test "reverse AC longest pick never rescues an invalid suffix" {
    const allocator = std.testing.allocator;
    const initial = [_][]const u8{ "a", "ab" };
    const continuation = [_][]const u8{"bc"};
    for (std.meta.tags(Layout)) |layout| {
        var automaton = try Automaton.buildDictionaries(allocator, &initial, &continuation, layout);
        defer automaton.deinit(allocator);
        try expectDictionaryWord(allocator, &automaton, &initial, &continuation, "abc", none);
        var out: std.ArrayList(u32) = .empty;
        defer out.deinit(allocator);
        _ = try automaton.encode(allocator, "abc", none, &out, .rollback, .byte);
        try std.testing.expectEqualSlices(u32, &.{none}, out.items);
    }
}

test "reverse AC non-ASCII marker collisions and long terminals match greedy" {
    const allocator = std.testing.allocator;
    const initial = [_][]const u8{ "#", "###", "##", "é", "abcdefgh", "a" };
    const continuation = [_][]const u8{ "#", "é", "🤖", "bc", "abcdefgh" };
    for (std.meta.tags(Layout)) |layout| {
        var automaton = try Automaton.buildDictionaries(allocator, &initial, &continuation, layout);
        defer automaton.deinit(allocator);
        const words = [_][]const u8{
            "##",        "###",
            "éé",
            "é🤖",
            "aébc",
            "abcdefghé",
            "abcdefgh🤖",
            "abcdefghx",
            "éxé",
            "####",
            "a🤖🤖",
        };
        for (words) |word| {
            try expectDictionaryWord(allocator, &automaton, &initial, &continuation, word, none);
        }
    }
}

test "BERT reverse AC layouts scratch and validity match scalar LinMaxMatch" {
    const allocator = std.testing.allocator;
    const model_module = @import("model.zig");
    const source = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "vendor/tokbench/data/models/bert-base-uncased/tokenizer.json",
        allocator,
        .limited(2 * 1024 * 1024),
    );
    defer allocator.free(source);
    var model = try model_module.compileFromJson(allocator, source);
    defer model.deinit();
    const english = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "fixtures/english.txt",
        allocator,
        .limited(8 * 1024 * 1024),
    );
    defer allocator.free(english);
    const normalizer = @import("normalizer.zig");
    const pretokenizer = @import("pretokenizer.zig");
    var normalized: std.ArrayList(u8) = .empty;
    defer normalized.deinit(allocator);
    var splits: std.ArrayList(pretokenizer.Range) = .empty;
    defer splits.deinit(allocator);
    try normalizer.normalize(allocator, english, &normalized);
    try pretokenizer.split(allocator, normalized.items, &splits);
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(allocator);
    for (splits.items) |range| {
        _ = try model.automaton.encode(
            allocator,
            normalized.items[range.start..range.end],
            model.unk_id,
            &expected,
        );
    }
    for (std.meta.tags(Layout)) |layout| {
        var automaton = try Automaton.buildVocab(
            allocator,
            model.vocab_strings,
            model.vocab_offsets,
            layout,
        );
        defer automaton.deinit(allocator);
        for (std.meta.tags(Mode)) |mode| {
            for (std.meta.tags(ScratchKind)) |scratch_kind| {
                var actual: std.ArrayList(u32) = .empty;
                defer actual.deinit(allocator);
                for (splits.items) |range| {
                    _ = try automaton.encode(
                        allocator,
                        normalized.items[range.start..range.end],
                        model.unk_id,
                        &actual,
                        mode,
                        scratch_kind,
                    );
                }
                try std.testing.expectEqualSlices(u32, expected.items, actual.items);
            }
        }
    }
}

test "Appendix A reverse WordPiece exhaustive dictionary differential" {
    // All 4,096 dictionary pairs and all 1,022 nonempty binary words of lengths
    // 1...9, compared against the independent scalar greedy oracle in both E2a
    // and E2b and with byte and scalar scratch.
    const allocator = std.testing.allocator;
    const pool = [_][]const u8{ "a", "b", "aa", "ab", "ba", "bb" };
    var checked: usize = 0;
    var unknown: usize = 0;
    for (0..4096) |mask| {
        var initial: [6][]const u8 = undefined;
        var continuation: [6][]const u8 = undefined;
        var initial_len: usize = 0;
        var continuation_len: usize = 0;
        for (pool, 0..) |spelling, index| {
            if ((mask & (@as(usize, 1) << @intCast(index))) != 0) {
                initial[initial_len] = spelling;
                initial_len += 1;
            }
            if ((mask & (@as(usize, 1) << @intCast(index + 6))) != 0) {
                continuation[continuation_len] = spelling;
                continuation_len += 1;
            }
        }
        const initial_slice = initial[0..initial_len];
        const continuation_slice = continuation[0..continuation_len];
        var automaton = try Automaton.buildDictionaries(
            allocator,
            initial_slice,
            continuation_slice,
            .compact,
        );
        defer automaton.deinit(allocator);
        var expected: std.ArrayList(u32) = .empty;
        defer expected.deinit(allocator);
        var actual: std.ArrayList(u32) = .empty;
        defer actual.deinit(allocator);
        for (1..10) |word_len| {
            const word_count = @as(usize, 1) << @intCast(word_len);
            for (0..word_count) |word_code| {
                var word: [9]u8 = undefined;
                for (0..word_len) |index| {
                    word[index] = if ((word_code & (@as(usize, 1) << @intCast(index))) == 0)
                        'a'
                    else
                        'b';
                }
                const bytes = word[0..word_len];
                expected.clearRetainingCapacity();
                try greedyReference(allocator, initial_slice, continuation_slice, bytes, none, &expected);
                if (expected.items.len == 1 and expected.items[0] == none) unknown += 1;
                for (std.meta.tags(Mode)) |mode| {
                    for (std.meta.tags(ScratchKind)) |scratch_kind| {
                        actual.clearRetainingCapacity();
                        _ = try automaton.encode(allocator, bytes, none, &actual, mode, scratch_kind);
                        if (!std.mem.eql(u32, expected.items, actual.items)) {
                            std.debug.print("Appendix A mismatch mask={d} word={s}\n", .{ mask, bytes });
                            return error.DifferentialMismatch;
                        }
                    }
                }
                checked += 1;
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 4_186_112), checked);
    try std.testing.expectEqual(@as(usize, 2_788_608), unknown);
}
