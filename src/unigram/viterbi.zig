const std = @import("std");
const builtin = @import("builtin");

const none = std.math.maxInt(u32);

pub const Entry = struct {
    bytes: []const u8,
    score: f64,
};

const ChildLayout = enum(u8) {
    empty,
    small,
    sorted,
    dense,
};

const FinalNode = struct {
    terminal_id: u32,
    child_offset: u32,
    child_count: u16,
    layout: ChildLayout,
};

const TrieNode = struct {
    terminal_id: u32 = none,
    first_edge: u32 = none,
};

const TrieEdge = struct {
    byte: u8,
    target: u32,
    next: u32,
};

const PathNode = struct {
    score: f64,
    predecessor: u32,
    token_id: u32,
    unknown: bool,
};

const Arc = struct {
    start: u32,
    end: u32,
    token_id: u32,
    unknown: bool,
};

/// Test-only measurements are passed explicitly, keeping release encodes free
/// of counters and ensuring concurrent encoders never share mutable state.
pub const EncodeStats = struct {
    calls: u64 = 0,
    scalar_starts: u64 = 0,
    trie_transitions: u64 = 0,
    root_transition_searches: u64 = 0,
    negative_root_searches: u64 = 0,
    candidate_relaxations: u64 = 0,
    successful_relaxations: u64 = 0,
    path_nodes_initialized: u64 = 0,
    stack_scratch_calls: u64 = 0,
    dynamic_scratch_calls: u64 = 0,
    whole_terminal_hits: u64 = 0,
    certified_terminal_hits: u64 = 0,
    /// Certified returns are counted here; bypass is the production name.
    certified_bypasses: u64 = 0,
    certified_tail_cpu_ns: u64 = 0,
};

pub const StatsParameter = if (builtin.is_test) ?*EncodeStats else void;

pub const EncodeOptions = struct {
    use_certified: bool,
    stats: StatsParameter,
};

/// Capacity survives pretokens within one encoder invocation. Small paths stay
/// on the stack; large paths and diagnostic arc lists reuse these allocations.
pub const Scratch = struct {
    path: std.ArrayList(PathNode) = .empty,
    arcs: std.ArrayList(Arc) = .empty,

    pub const empty: Scratch = .{};

    pub fn deinit(self: *Scratch, allocator: std.mem.Allocator) void {
        self.arcs.deinit(allocator);
        self.path.deinit(allocator);
        self.* = undefined;
    }
};

const TestTailTiming = if (builtin.is_test) struct {
    active: bool = false,
    started_ns: i96 = 0,
} else struct {};

fn noStats() StatsParameter {
    return if (builtin.is_test) null else {};
}

fn testNow() i96 {
    std.debug.assert(builtin.is_test);
    return std.Io.Timestamp.now(std.testing.io, .cpu_thread).nanoseconds;
}

fn testElapsed(started_ns: i96) u64 {
    std.debug.assert(builtin.is_test);
    const elapsed_ns = testNow() - started_ns;
    std.debug.assert(elapsed_ns >= 0);
    return @intCast(elapsed_ns);
}

const alphabet_size = 256;
const small_child_count_max = 4;
const sorted_child_count_max = 32;

fn findEdge(nodes: []const TrieNode, edges: []const TrieEdge, node: u32, byte: u8) ?TrieEdge {
    var edge_index = nodes[node].first_edge;
    while (edge_index != none) {
        const edge = edges[edge_index];
        if (edge.byte == byte) return edge;
        edge_index = edge.next;
    }
    return null;
}

fn childLayout(node_index: u32, child_count: u16) ChildLayout {
    if (child_count == 0) return .empty;
    if (child_count <= small_child_count_max) return .small;

    // The root already has a direct table, so its diagnostic fallback shares
    // the sorted representation instead of allocating a second dense table.
    if (node_index == 0) return .sorted;
    if (child_count <= sorted_child_count_max) return .sorted;
    return .dense;
}

fn countChildren(node: TrieNode, edges: []const TrieEdge) !u16 {
    var child_count: u16 = 0;
    var edge_index = node.first_edge;
    var remaining_edges = edges.len;
    while (edge_index != none) {
        if (remaining_edges == 0) return error.InvalidVocab;
        if (@as(usize, edge_index) >= edges.len) return error.InvalidVocab;
        if (child_count == alphabet_size) return error.InvalidVocab;
        child_count += 1;
        remaining_edges -= 1;
        edge_index = edges[edge_index].next;
    }
    return child_count;
}

fn sortChildren(keys: []u8, targets: []u32) void {
    std.debug.assert(keys.len == targets.len);
    std.debug.assert(keys.len <= alphabet_size);

    // Stable insertion sort keeps the original order of any duplicate keys;
    // the lower-bound lookup below therefore retains findEdge's first match.
    var index: usize = 1;
    while (index < keys.len) : (index += 1) {
        const key = keys[index];
        const target = targets[index];
        var position = index;
        while (position > 0) {
            if (keys[position - 1] <= key) break;
            keys[position] = keys[position - 1];
            targets[position] = targets[position - 1];
            position -= 1;
        }
        keys[position] = key;
        targets[position] = target;
    }
}

fn findLinearChild(keys: []const u8, targets: []const u32, byte: u8) ?u32 {
    std.debug.assert(keys.len == targets.len);
    for (keys, 0..) |key, index| {
        if (key == byte) return targets[index];
    }
    return null;
}

fn findSortedChild(keys: []const u8, targets: []const u32, byte: u8) ?u32 {
    std.debug.assert(keys.len == targets.len);
    var left: usize = 0;
    var right = keys.len;
    while (left < right) {
        const middle = left + @divFloor(right - left, 2);
        if (keys[middle] < byte) {
            left = middle + 1;
        } else {
            right = middle;
        }
    }
    if (left == keys.len) return null;
    if (keys[left] != byte) return null;
    return targets[left];
}

const FinalizedTrie = struct {
    nodes: []const FinalNode,
    child_keys: []const u8,
    child_targets: []const u32,
    dense_targets: []const u32,
    root_edges: [alphabet_size]u32,

    fn init(
        allocator: std.mem.Allocator,
        linked_nodes: []const TrieNode,
        linked_edges: []const TrieEdge,
    ) !FinalizedTrie {
        if (linked_nodes.len == 0) return error.InvalidVocab;
        if (linked_nodes.len > @as(usize, none)) return error.InvalidVocab;
        if (linked_edges.len > @as(usize, none)) return error.InvalidVocab;

        const final_nodes = try allocator.alloc(FinalNode, linked_nodes.len);
        errdefer allocator.free(final_nodes);
        var indexed_edge_count: usize = 0;
        var dense_node_count: usize = 0;
        var total_child_count: usize = 0;
        for (linked_nodes, 0..) |linked_node, node_index| {
            const child_count = try countChildren(linked_node, linked_edges);
            const layout = childLayout(@intCast(node_index), child_count);
            var child_offset: u32 = none;
            switch (layout) {
                .empty => {},
                .small, .sorted => {
                    if (indexed_edge_count > @as(usize, none)) {
                        return error.InvalidVocab;
                    }
                    child_offset = @intCast(indexed_edge_count);
                    indexed_edge_count += @as(usize, child_count);
                },
                .dense => {
                    const dense_offset = std.math.mul(
                        usize,
                        dense_node_count,
                        alphabet_size,
                    ) catch return error.InvalidVocab;
                    if (dense_offset > @as(usize, none)) return error.InvalidVocab;
                    child_offset = @intCast(dense_offset);
                    dense_node_count += 1;
                },
            }
            total_child_count += @as(usize, child_count);
            final_nodes[node_index] = .{
                .terminal_id = linked_node.terminal_id,
                .child_offset = child_offset,
                .child_count = child_count,
                .layout = layout,
            };
        }
        if (total_child_count != linked_edges.len) return error.InvalidVocab;
        if (indexed_edge_count > @as(usize, none)) return error.InvalidVocab;
        const dense_slot_count = std.math.mul(
            usize,
            dense_node_count,
            alphabet_size,
        ) catch return error.InvalidVocab;
        if (dense_slot_count > @as(usize, none)) return error.InvalidVocab;

        const child_keys = try allocator.alloc(u8, indexed_edge_count);
        errdefer allocator.free(child_keys);
        const child_targets = try allocator.alloc(u32, indexed_edge_count);
        errdefer allocator.free(child_targets);
        const dense_targets = try allocator.alloc(u32, dense_slot_count);
        errdefer allocator.free(dense_targets);
        @memset(dense_targets, none);
        var root_edges: [alphabet_size]u32 = @splat(none);

        for (final_nodes, 0..) |final_node, node_index| {
            const child_count: usize = final_node.child_count;
            const child_offset: usize = final_node.child_offset;
            var edge_index = linked_nodes[node_index].first_edge;
            var child_position: usize = 0;
            while (child_position < child_count) : (child_position += 1) {
                if (edge_index == none) return error.InvalidVocab;
                if (@as(usize, edge_index) >= linked_edges.len) {
                    return error.InvalidVocab;
                }
                const edge = linked_edges[edge_index];
                if (@as(usize, edge.target) >= linked_nodes.len) {
                    return error.InvalidVocab;
                }
                if (node_index == 0) {
                    if (root_edges[edge.byte] == none) {
                        root_edges[edge.byte] = edge.target;
                    }
                }
                switch (final_node.layout) {
                    .empty => return error.InvalidVocab,
                    .small, .sorted => {
                        const destination = child_offset + child_position;
                        child_keys[destination] = edge.byte;
                        child_targets[destination] = edge.target;
                    },
                    .dense => {
                        const destination = child_offset + @as(usize, edge.byte);
                        if (dense_targets[destination] == none) {
                            dense_targets[destination] = edge.target;
                        }
                    },
                }
                edge_index = edge.next;
            }
            if (edge_index != none) return error.InvalidVocab;
            if (final_node.layout == .sorted) {
                sortChildren(
                    child_keys[child_offset..][0..child_count],
                    child_targets[child_offset..][0..child_count],
                );
            }
        }

        return .{
            .nodes = final_nodes,
            .child_keys = child_keys,
            .child_targets = child_targets,
            .dense_targets = dense_targets,
            .root_edges = root_edges,
        };
    }

    fn deinit(self: *FinalizedTrie, allocator: std.mem.Allocator) void {
        allocator.free(self.dense_targets);
        allocator.free(self.child_targets);
        allocator.free(self.child_keys);
        allocator.free(self.nodes);
        self.* = undefined;
    }

    fn findChild(
        self: *const FinalizedTrie,
        node: u32,
        byte: u8,
        use_root_index: bool,
    ) ?u32 {
        std.debug.assert(@as(usize, node) < self.nodes.len);
        if (use_root_index) {
            if (node == 0) {
                const target = self.root_edges[byte];
                if (target == none) return null;
                return target;
            }
        }

        const final_node = self.nodes[node];
        const child_offset: usize = final_node.child_offset;
        const child_count: usize = final_node.child_count;
        return switch (final_node.layout) {
            .empty => null,
            .small => findLinearChild(
                self.child_keys[child_offset..][0..child_count],
                self.child_targets[child_offset..][0..child_count],
                byte,
            ),
            .sorted => findSortedChild(
                self.child_keys[child_offset..][0..child_count],
                self.child_targets[child_offset..][0..child_count],
                byte,
            ),
            .dense => blk: {
                const target = self.dense_targets[child_offset + @as(usize, byte)];
                if (target == none) break :blk null;
                break :blk target;
            },
        };
    }
};

fn relax(
    node: *PathNode,
    score: f64,
    start: usize,
    token_id: u32,
    unknown: bool,
    stats: StatsParameter,
) void {
    if (comptime builtin.is_test) {
        if (stats) |measurements| measurements.candidate_relaxations += 1;
    }
    // Strict comparison is the tie-breaking rule: the path discovered first
    // remains installed when another path has exactly the same f64 score.
    if (score > node.score) {
        node.* = .{
            .score = score,
            .predecessor = @intCast(start),
            .token_id = token_id,
            .unknown = unknown,
        };
        if (comptime builtin.is_test) {
            if (stats) |measurements| measurements.successful_relaxations += 1;
        }
    }
}

pub const Vocabulary = struct {
    strings: []const u8,
    offsets: []const u32,
    scores: []const f64,
    certified_words: []const u64,
    certified_count: u32,
    trie: FinalizedTrie,
    /// Diagnostic force-off switches; production defaults to both fast paths.
    use_small_word_scratch: bool,
    use_root_index: bool,
    use_reverse_emit: bool,
    unk_id: u32,
    min_score: f64,
    max_piece_bytes: u32,
    allocator: std.mem.Allocator,

    pub fn init(
        allocator: std.mem.Allocator,
        entries: []const Entry,
        unk_id: u32,
    ) !Vocabulary {
        if (entries.len == 0) return error.InvalidVocab;
        if (entries.len > std.math.maxInt(u32)) return error.InvalidVocab;
        if (unk_id >= entries.len) return error.InvalidVocab;

        var total_bytes: usize = 0;
        for (entries) |entry| {
            if (entry.bytes.len == 0) return error.InvalidVocab;
            if (!std.unicode.utf8ValidateSlice(entry.bytes)) return error.InvalidVocab;
            if (!std.math.isFinite(entry.score)) return error.InvalidVocab;
            if (entry.bytes.len > std.math.maxInt(usize) - total_bytes) {
                return error.InvalidVocab;
            }
            total_bytes += entry.bytes.len;
        }
        if (total_bytes > std.math.maxInt(u32)) return error.InvalidVocab;

        const strings = try allocator.alloc(u8, total_bytes);
        errdefer allocator.free(strings);
        const offsets = try allocator.alloc(u32, entries.len + 1);
        errdefer allocator.free(offsets);
        const scores = try allocator.alloc(f64, entries.len);
        errdefer allocator.free(scores);

        var min_score = std.math.inf(f64);
        var max_piece_bytes: u32 = 0;
        var packed_offset: u32 = 0;
        for (entries, 0..) |entry, entry_index| {
            offsets[entry_index] = packed_offset;
            @memcpy(strings[packed_offset..][0..entry.bytes.len], entry.bytes);
            packed_offset += @intCast(entry.bytes.len);
            scores[entry_index] = entry.score;
            min_score = @min(min_score, entry.score);
            max_piece_bytes = @max(max_piece_bytes, @as(u32, @intCast(entry.bytes.len)));
        }
        std.debug.assert(packed_offset == total_bytes);
        offsets[entries.len] = packed_offset;

        var nodes: std.ArrayList(TrieNode) = .empty;
        defer nodes.deinit(allocator);
        var edges: std.ArrayList(TrieEdge) = .empty;
        defer edges.deinit(allocator);
        try nodes.append(allocator, .{});
        for (entries, 0..) |entry, entry_index| {
            var node_index: u32 = 0;
            for (entry.bytes) |byte| {
                const next_node = if (findEdge(nodes.items, edges.items, node_index, byte)) |edge|
                    edge.target
                else blk: {
                    if (nodes.items.len >= none) return error.InvalidVocab;
                    if (edges.items.len >= none) return error.InvalidVocab;
                    const new_node: u32 = @intCast(nodes.items.len);
                    try nodes.append(allocator, .{});
                    const new_edge: u32 = @intCast(edges.items.len);
                    try edges.append(allocator, .{
                        .byte = byte,
                        .target = new_node,
                        .next = nodes.items[node_index].first_edge,
                    });
                    nodes.items[node_index].first_edge = new_edge;
                    break :blk new_node;
                };
                node_index = next_node;
            }
            if (nodes.items[node_index].terminal_id != none) return error.DuplicateEntry;
            nodes.items[node_index].terminal_id = @intCast(entry_index);
        }

        const owned_nodes = try nodes.toOwnedSlice(allocator);
        defer allocator.free(owned_nodes);
        const linked_edges = try edges.toOwnedSlice(allocator);
        defer allocator.free(linked_edges);
        var finalized_trie = try FinalizedTrie.init(allocator, owned_nodes, linked_edges);
        errdefer finalized_trie.deinit(allocator);

        const certified_word_count = (entries.len + 63) / 64;
        const certified_words = try allocator.alloc(u64, certified_word_count);
        errdefer allocator.free(certified_words);
        @memset(certified_words, 0);
        var vocabulary: Vocabulary = .{
            .strings = strings,
            .offsets = offsets,
            .scores = scores,
            .certified_words = certified_words,
            .certified_count = 0,
            .trie = finalized_trie,
            .use_small_word_scratch = true,
            .use_root_index = true,
            .use_reverse_emit = true,
            .unk_id = unk_id,
            .min_score = min_score,
            .max_piece_bytes = max_piece_bytes,
            .allocator = allocator,
        };

        // Certification always runs the reference DP with the bypass disabled.
        // A bit therefore proves exact equality, including strict f64 tie rules,
        // rather than merely proving that the complete piece is in the trie.
        var scratch: Scratch = .empty;
        defer scratch.deinit(allocator);
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(allocator);
        for (entries, 0..) |entry, entry_index| {
            if (entry_index == @as(usize, unk_id)) continue;
            ids.clearRetainingCapacity();
            try vocabulary.encodeWithScratch(
                allocator,
                allocator,
                &scratch,
                entry.bytes,
                &ids,
                .{ .use_certified = false, .stats = noStats() },
            );
            if (ids.items.len == 1 and ids.items[0] == @as(u32, @intCast(entry_index))) {
                const word_index = entry_index / 64;
                const bit_index: u6 = @intCast(entry_index % 64);
                certified_words[word_index] |= @as(u64, 1) << bit_index;
                vocabulary.certified_count += 1;
            }
        }
        return vocabulary;
    }

    pub fn deinit(self: *Vocabulary) void {
        self.trie.deinit(self.allocator);
        self.allocator.free(self.certified_words);
        self.allocator.free(self.scores);
        self.allocator.free(self.offsets);
        self.allocator.free(self.strings);
        self.* = undefined;
    }

    pub fn len(self: *const Vocabulary) u32 {
        return @intCast(self.scores.len);
    }

    pub fn certifiedCount(self: *const Vocabulary) u32 {
        return self.certified_count;
    }

    fn isCertified(self: *const Vocabulary, id: u32) bool {
        std.debug.assert(id < self.len());
        if (id == self.unk_id) return false;
        const word_index = @as(usize, id) / 64;
        const bit_index: u6 = @intCast(id % 64);
        return (self.certified_words[word_index] & (@as(u64, 1) << bit_index)) != 0;
    }

    pub fn string(self: *const Vocabulary, id: u32) []const u8 {
        std.debug.assert(id < self.len());
        const start = self.offsets[id];
        const end = self.offsets[@as(usize, id) + 1];
        std.debug.assert(start <= end);
        std.debug.assert(end <= self.strings.len);
        return self.strings[start..end];
    }

    fn findChild(
        self: *const Vocabulary,
        node: u32,
        byte: u8,
        stats: StatsParameter,
    ) ?u32 {
        if (comptime builtin.is_test) {
            if (stats) |measurements| {
                measurements.trie_transitions += 1;
                if (node == 0) measurements.root_transition_searches += 1;
            }
        }
        const target = self.trie.findChild(node, byte, self.use_root_index);
        if (comptime builtin.is_test) {
            if (node == 0) {
                if (target == null) {
                    if (stats) |measurements| measurements.negative_root_searches += 1;
                }
            }
        }
        return target;
    }

    const Enumeration = struct {
        has_scalar_candidate: bool,
        whole_terminal_id: u32,
    };

    fn enumerate(
        self: *const Vocabulary,
        bytes: []const u8,
        start: usize,
        scalar_len: usize,
        path: []PathNode,
        stats: StatsParameter,
    ) !Enumeration {
        var node_index: u32 = 0;
        var end = start;
        var has_scalar_candidate = false;
        var whole_terminal_id: u32 = none;
        while (end < bytes.len) {
            if (end - start >= self.max_piece_bytes) break;
            node_index = self.findChild(node_index, bytes[end], stats) orelse break;
            end += 1;
            const token_id = self.trie.nodes[node_index].terminal_id;
            if (token_id != none) {
                const token_len = end - start;
                if (token_len == scalar_len) has_scalar_candidate = true;
                if (end == bytes.len) whole_terminal_id = token_id;
                const score = path[start].score + self.scores[token_id];
                relax(&path[end], score, start, token_id, false, stats);
            }
        }
        return .{
            .has_scalar_candidate = has_scalar_candidate,
            .whole_terminal_id = whole_terminal_id,
        };
    }

    /// Runs deterministic f64 Viterbi over one already-pretokenized string.
    /// Unknown arcs cover exactly one scalar and are fused only at emission.
    pub fn encode(
        self: *const Vocabulary,
        allocator: std.mem.Allocator,
        bytes: []const u8,
        out: *std.ArrayList(u32),
    ) !void {
        var scratch: Scratch = .empty;
        defer scratch.deinit(allocator);
        return self.encodeWithScratch(
            allocator,
            allocator,
            &scratch,
            bytes,
            out,
            .{ .use_certified = true, .stats = noStats() },
        );
    }

    pub fn encodeWithScratch(
        self: *const Vocabulary,
        scratch_allocator: std.mem.Allocator,
        out_allocator: std.mem.Allocator,
        scratch: *Scratch,
        bytes: []const u8,
        out: *std.ArrayList(u32),
        options: EncodeOptions,
    ) !void {
        if (bytes.len == 0) return;
        if (bytes.len > std.math.maxInt(u32)) return error.InputTooLong;
        if (!std.unicode.utf8ValidateSlice(bytes)) return error.InvalidUtf8;

        const stack_bytes_max = 64;
        var stack_path: [stack_bytes_max + 1]PathNode = undefined;
        const use_stack = self.use_small_word_scratch and bytes.len <= stack_bytes_max;
        const path: []PathNode = if (use_stack)
            stack_path[0 .. bytes.len + 1]
        else blk: {
            scratch.path.clearRetainingCapacity();
            try scratch.path.resize(scratch_allocator, bytes.len + 1);
            break :blk scratch.path.items;
        };
        for (path) |*node| {
            node.* = .{
                .score = -std.math.inf(f64),
                .predecessor = none,
                .token_id = none,
                .unknown = false,
            };
        }
        path[0].score = 0;

        var tail_timing: TestTailTiming = .{};
        _ = &tail_timing;
        if (comptime builtin.is_test) {
            if (options.stats) |stats| {
                stats.calls += 1;
                stats.path_nodes_initialized += @intCast(path.len);
                if (use_stack) {
                    stats.stack_scratch_calls += 1;
                } else {
                    stats.dynamic_scratch_calls += 1;
                }
            }
        }
        var start: usize = 0;
        while (start < bytes.len) {
            const scalar_len = std.unicode.utf8ByteSequenceLength(bytes[start]) catch {
                return error.InvalidUtf8;
            };
            if (scalar_len > bytes.len - start) return error.InvalidUtf8;
            if (comptime builtin.is_test) {
                if (options.stats) |stats| stats.scalar_starts += 1;
            }
            if (path[start].score != -std.math.inf(f64)) {
                const enumeration = try self.enumerate(
                    bytes,
                    start,
                    scalar_len,
                    path,
                    options.stats,
                );
                var certified = false;
                if (start == 0) {
                    if (enumeration.whole_terminal_id != none) {
                        certified = self.isCertified(enumeration.whole_terminal_id);
                    }
                    if (comptime builtin.is_test) {
                        if (options.stats) |stats| {
                            if (enumeration.whole_terminal_id != none) {
                                stats.whole_terminal_hits += 1;
                            }
                            if (certified) stats.certified_terminal_hits += 1;
                        }
                    }
                    if (options.use_certified and certified) {
                        if (comptime builtin.is_test) {
                            if (options.stats) |stats| stats.certified_bypasses += 1;
                        }
                        // Certification used this exact reference implementation,
                        // so one known id is the complete emitted result.
                        try out.append(out_allocator, enumeration.whole_terminal_id);
                        return;
                    }
                }
                if (!enumeration.has_scalar_candidate) {
                    const end = start + scalar_len;
                    const arc_score = self.min_score - 10.0;
                    const unknown_score = path[start].score + arc_score;
                    relax(&path[end], unknown_score, start, self.unk_id, true, options.stats);
                }
                if (comptime builtin.is_test) {
                    if (start == 0 and certified) {
                        tail_timing.active = true;
                        tail_timing.started_ns = testNow();
                    }
                }
            }
            start += scalar_len;
        }

        if (path[bytes.len].predecessor == none) return error.NoViterbiPath;
        if (self.use_reverse_emit) {
            try self.emitReverse(out_allocator, path, bytes.len, out);
        } else {
            try self.emitArcs(
                scratch_allocator,
                out_allocator,
                scratch,
                path,
                bytes,
                use_stack,
                out,
            );
        }
        if (comptime builtin.is_test) {
            if (tail_timing.active) {
                if (options.stats) |stats| {
                    stats.certified_tail_cpu_ns += testElapsed(tail_timing.started_ns);
                }
            }
        }
    }

    /// Backtrack directly into the output and reverse one small id span. This
    /// avoids a second temporary allocation; adjacent unknown arcs still fuse.
    fn emitReverse(
        self: *const Vocabulary,
        out_allocator: std.mem.Allocator,
        path: []const PathNode,
        byte_len: usize,
        out: *std.ArrayList(u32),
    ) !void {
        const output_start = out.items.len;
        var end = byte_len;
        var previous_unknown = false;
        while (end > 0) {
            const node = path[end];
            if (node.predecessor == none) {
                out.items.len = output_start;
                return error.NoViterbiPath;
            }
            if (node.predecessor >= end) {
                out.items.len = output_start;
                return error.NoViterbiPath;
            }
            if (node.unknown) {
                if (!previous_unknown) try out.append(out_allocator, self.unk_id);
            } else {
                std.debug.assert(node.token_id < self.len());
                try out.append(out_allocator, node.token_id);
            }
            previous_unknown = node.unknown;
            end = node.predecessor;
        }

        var left = output_start;
        var right = out.items.len;
        while (left < right) {
            right -= 1;
            if (left >= right) break;
            std.mem.swap(u32, &out.items[left], &out.items[right]);
            left += 1;
        }
    }

    fn emitArcs(
        self: *const Vocabulary,
        scratch_allocator: std.mem.Allocator,
        out_allocator: std.mem.Allocator,
        scratch: *Scratch,
        path: []const PathNode,
        bytes: []const u8,
        use_stack: bool,
        out: *std.ArrayList(u32),
    ) !void {
        const stack_bytes_max = 64;
        var stack_arcs: [stack_bytes_max]Arc = undefined;
        const arcs: []Arc = if (use_stack)
            stack_arcs[0..bytes.len]
        else blk: {
            scratch.arcs.clearRetainingCapacity();
            try scratch.arcs.resize(scratch_allocator, bytes.len);
            break :blk scratch.arcs.items;
        };
        var arc_count: usize = 0;
        var end = bytes.len;
        while (end > 0) {
            const node = path[end];
            if (node.predecessor == none) return error.NoViterbiPath;
            if (node.predecessor >= end) return error.NoViterbiPath;
            std.debug.assert(arc_count < arcs.len);
            arcs[arc_count] = .{
                .start = node.predecessor,
                .end = @intCast(end),
                .token_id = node.token_id,
                .unknown = node.unknown,
            };
            arc_count += 1;
            end = node.predecessor;
        }
        std.debug.assert(end == 0);

        var remaining = arc_count;
        while (remaining > 0) {
            const arc = arcs[remaining - 1];
            std.debug.assert(arc.start < arc.end);
            if (arc.unknown) {
                try out.append(out_allocator, self.unk_id);
                remaining -= 1;
                while (remaining > 0) {
                    if (!arcs[remaining - 1].unknown) break;
                    remaining -= 1;
                }
            } else {
                std.debug.assert(arc.token_id < self.len());
                try out.append(out_allocator, arc.token_id);
                remaining -= 1;
            }
        }
    }
};

fn expectRootIndexMatches(
    vocabulary: *Vocabulary,
    scratch: *Scratch,
    bytes: []const u8,
) !void {
    var indexed_ids: std.ArrayList(u32) = .empty;
    defer indexed_ids.deinit(std.testing.allocator);
    var generic_ids: std.ArrayList(u32) = .empty;
    defer generic_ids.deinit(std.testing.allocator);
    defer vocabulary.use_root_index = true;

    vocabulary.use_root_index = true;
    try vocabulary.encodeWithScratch(
        std.testing.allocator,
        std.testing.allocator,
        scratch,
        bytes,
        &indexed_ids,
        .{ .use_certified = false, .stats = noStats() },
    );
    vocabulary.use_root_index = false;
    try vocabulary.encodeWithScratch(
        std.testing.allocator,
        std.testing.allocator,
        scratch,
        bytes,
        &generic_ids,
        .{ .use_certified = false, .stats = noStats() },
    );
    try std.testing.expectEqualSlices(u32, indexed_ids.items, generic_ids.items);
}

test "direct root transitions preserve DP results on entries and substrings" {
    // Equal-score whole/split paths, a multi-scalar dead end, unknown scalars,
    // and metaspace prefixes cover the transition-specific DP invariants.
    const entries = [_]Entry{
        .{ .bytes = "<unk>", .score = 0 },
        .{ .bytes = "a", .score = -1 },
        .{ .bytes = "ab", .score = -2 },
        .{ .bytes = "b", .score = -1 },
        .{ .bytes = "▁", .score = -0.5 },
        .{ .bytes = "▁a", .score = -1.5 },
        .{ .bytes = "▁ab", .score = -2.5 },
        .{ .bytes = "🤖x", .score = -1 },
        .{ .bytes = "xy", .score = -1 },
        .{ .bytes = "x", .score = -1 },
        .{ .bytes = "c", .score = -1 },
        .{ .bytes = "bc", .score = -2 },
    };
    var vocabulary = try Vocabulary.init(std.testing.allocator, &entries, 0);
    defer vocabulary.deinit();
    var scratch: Scratch = .empty;
    defer scratch.deinit(std.testing.allocator);

    for (entries) |entry| try expectRootIndexMatches(&vocabulary, &scratch, entry.bytes);
    const fixed_probes = [_][]const u8{
        "ab",
        "bc",
        "▁ab",
        "🤖x",
        "🤖xy",
        "😀🚀",
        "▁a🤖x",
        "😀▁ab🚀bc",
    };
    for (fixed_probes) |probe| try expectRootIndexMatches(&vocabulary, &scratch, probe);

    var prng = std.Random.DefaultPrng.init(0x745f_2026_12_13);
    const random = prng.random();
    var probe_index: usize = 0;
    while (probe_index < 256) : (probe_index += 1) {
        const entry = entries[random.uintLessThan(usize, entries.len)];
        const first = random.uintLessThan(usize, entry.bytes.len);
        const length = 1 + random.uintLessThan(usize, entry.bytes.len - first);
        const probe = entry.bytes[first..][0..length];
        if (!std.unicode.utf8ValidateSlice(probe)) continue;
        try expectRootIndexMatches(&vocabulary, &scratch, probe);
    }
}

test "DP instrumentation counts transitions, relaxation ties, and scratch" {
    // The direct ab and a+b paths tie, so only three of four candidates win.
    // A missing emoji root still contributes an unknown-scalar relaxation.
    const entries = [_]Entry{
        .{ .bytes = "<unk>", .score = 0 },
        .{ .bytes = "a", .score = -1 },
        .{ .bytes = "ab", .score = -2 },
        .{ .bytes = "b", .score = -1 },
        .{ .bytes = "▁", .score = -0.5 },
        .{ .bytes = "▁a", .score = -1.5 },
    };
    var vocabulary = try Vocabulary.init(std.testing.allocator, &entries, 0);
    defer vocabulary.deinit();
    var scratch: Scratch = .empty;
    defer scratch.deinit(std.testing.allocator);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(std.testing.allocator);
    var stats: EncodeStats = .{};

    try vocabulary.encodeWithScratch(
        std.testing.allocator,
        std.testing.allocator,
        &scratch,
        "ab🤖",
        &ids,
        .{ .use_certified = false, .stats = &stats },
    );
    try std.testing.expectEqualSlices(u32, &.{ 2, 0 }, ids.items);
    try std.testing.expectEqual(@as(u64, 1), stats.calls);
    try std.testing.expectEqual(@as(u64, 3), stats.scalar_starts);
    try std.testing.expectEqual(@as(u64, 6), stats.trie_transitions);
    try std.testing.expectEqual(@as(u64, 3), stats.root_transition_searches);
    try std.testing.expectEqual(@as(u64, 1), stats.negative_root_searches);
    try std.testing.expectEqual(@as(u64, 4), stats.candidate_relaxations);
    try std.testing.expectEqual(@as(u64, 3), stats.successful_relaxations);
    try std.testing.expectEqual(@as(u64, 7), stats.path_nodes_initialized);
    try std.testing.expectEqual(@as(u64, 1), stats.stack_scratch_calls);
    try std.testing.expectEqual(@as(u64, 0), stats.dynamic_scratch_calls);
    try std.testing.expectEqual(@as(u64, 0), stats.certified_bypasses);

    stats = .{};
    ids.clearRetainingCapacity();
    const long_bytes: [65]u8 = @splat('a');
    try vocabulary.encodeWithScratch(
        std.testing.allocator,
        std.testing.allocator,
        &scratch,
        &long_bytes,
        &ids,
        .{ .use_certified = false, .stats = &stats },
    );
    try std.testing.expectEqual(@as(usize, long_bytes.len), ids.items.len);
    for (ids.items) |id| try std.testing.expectEqual(@as(u32, 1), id);
    try std.testing.expectEqual(@as(u64, 65), stats.scalar_starts);
    try std.testing.expectEqual(@as(u64, 129), stats.trie_transitions);
    try std.testing.expectEqual(@as(u64, 65), stats.root_transition_searches);
    try std.testing.expectEqual(@as(u64, 0), stats.negative_root_searches);
    try std.testing.expectEqual(@as(u64, 65), stats.candidate_relaxations);
    try std.testing.expectEqual(@as(u64, 65), stats.successful_relaxations);
    try std.testing.expectEqual(@as(u64, 66), stats.path_nodes_initialized);
    try std.testing.expectEqual(@as(u64, 0), stats.stack_scratch_calls);
    try std.testing.expectEqual(@as(u64, 1), stats.dynamic_scratch_calls);

    stats = .{};
    ids.clearRetainingCapacity();
    try vocabulary.encodeWithScratch(
        std.testing.allocator,
        std.testing.allocator,
        &scratch,
        "ab",
        &ids,
        .{ .use_certified = true, .stats = &stats },
    );
    try std.testing.expectEqualSlices(u32, &.{2}, ids.items);
    try std.testing.expectEqual(@as(u64, 1), stats.scalar_starts);
    try std.testing.expectEqual(@as(u64, 2), stats.trie_transitions);
    try std.testing.expectEqual(@as(u64, 2), stats.candidate_relaxations);
    try std.testing.expectEqual(@as(u64, 2), stats.successful_relaxations);
    try std.testing.expectEqual(@as(u64, 1), stats.whole_terminal_hits);
    try std.testing.expectEqual(@as(u64, 1), stats.certified_terminal_hits);
    try std.testing.expectEqual(@as(u64, 1), stats.certified_bypasses);
}

test "adaptive finalized children exhaustively match linked trie lookups" {
    // Every layout, including the direct root and its fallback, is compared
    // with the original chain walk for every possible byte hit and miss.
    const fanouts = [_]u16{ 256, 0, 1, 4, 5, 32, 33, 256 };
    const edge_count = 256 + 0 + 1 + 4 + 5 + 32 + 33 + 256;
    var linked_nodes: [fanouts.len]TrieNode = @splat(.{});
    var linked_edges: [edge_count]TrieEdge = undefined;
    var linked_edge_count: usize = 0;
    for (fanouts, 0..) |fanout, node_index| {
        var first_edge: u32 = none;
        var child_index: usize = 0;
        while (child_index < @as(usize, fanout)) : (child_index += 1) {
            linked_edges[linked_edge_count] = .{
                .byte = @intCast(child_index),
                .target = @intCast((node_index + child_index) % fanouts.len),
                .next = first_edge,
            };
            first_edge = @intCast(linked_edge_count);
            linked_edge_count += 1;
        }
        linked_nodes[node_index] = .{
            .terminal_id = @intCast(node_index),
            .first_edge = first_edge,
        };
    }
    std.debug.assert(linked_edge_count == linked_edges.len);

    var finalized = try FinalizedTrie.init(
        std.testing.allocator,
        &linked_nodes,
        &linked_edges,
    );
    defer finalized.deinit(std.testing.allocator);
    for (linked_nodes, 0..) |linked_node, node_index| {
        try std.testing.expectEqual(
            linked_node.terminal_id,
            finalized.nodes[node_index].terminal_id,
        );
        var byte_value: u16 = 0;
        while (byte_value < alphabet_size) : (byte_value += 1) {
            const byte: u8 = @intCast(byte_value);
            const expected: ?u32 = if (findEdge(
                &linked_nodes,
                &linked_edges,
                @intCast(node_index),
                byte,
            )) |edge| edge.target else null;
            const actual_indexed = finalized.findChild(
                @intCast(node_index),
                byte,
                true,
            );
            try std.testing.expectEqual(expected, actual_indexed);
            const actual_fallback = finalized.findChild(
                @intCast(node_index),
                byte,
                false,
            );
            try std.testing.expectEqual(expected, actual_fallback);
        }
    }
}

test "Viterbi chooses the maximum-score segmentation with f64 arithmetic" {
    // The split ▁token + ization outranks both the whole word and paths that
    // require unknown characters, mirroring the pinned tokenization example.
    const entries = [_]Entry{
        .{ .bytes = "<unk>", .score = 0 },
        .{ .bytes = "▁", .score = -0.5 },
        .{ .bytes = "▁token", .score = -1 },
        .{ .bytes = "ization", .score = -1 },
        .{ .bytes = "▁tokenization", .score = -10 },
        .{ .bytes = "a", .score = -0.1 },
        .{ .bytes = "b", .score = -0.1 },
        .{ .bytes = "c", .score = -0.1 },
    };
    var vocabulary = try Vocabulary.init(std.testing.allocator, &entries, 0);
    defer vocabulary.deinit();
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(std.testing.allocator);
    try vocabulary.encode(std.testing.allocator, "▁tokenization", &ids);
    try std.testing.expectEqualSlices(u32, &.{ 2, 3 }, ids.items);
    try std.testing.expect(vocabulary.isCertified(2));
    try std.testing.expect(!vocabulary.isCertified(4));
}

test "strict score improvement preserves the first equal-score path" {
    // Direct ab reaches the same endpoint before the a+b path. Equal scores
    // must not replace it during the later start-position relaxation.
    const entries = [_]Entry{
        .{ .bytes = "<unk>", .score = 0 },
        .{ .bytes = "a", .score = -1 },
        .{ .bytes = "ab", .score = -2 },
        .{ .bytes = "b", .score = -1 },
    };
    var vocabulary = try Vocabulary.init(std.testing.allocator, &entries, 0);
    defer vocabulary.deinit();
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(std.testing.allocator);
    try vocabulary.encode(std.testing.allocator, "ab", &ids);
    try std.testing.expectEqualSlices(u32, &.{2}, ids.items);
}

test "adjacent unknown scalars fuse but separated spans stay distinct" {
    // The trie has no one-scalar emoji entries. Three adjacent unknown arcs
    // therefore emit one unk id, while known ASCII letters split later spans.
    const entries = [_]Entry{
        .{ .bytes = "<unk>", .score = 0 },
        .{ .bytes = "▁", .score = -0.5 },
        .{ .bytes = "a", .score = -1 },
        .{ .bytes = "b", .score = -1 },
        .{ .bytes = "c", .score = -1 },
        .{ .bytes = "long", .score = -10 },
    };
    var vocabulary = try Vocabulary.init(std.testing.allocator, &entries, 0);
    defer vocabulary.deinit();
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(std.testing.allocator);
    try vocabulary.encode(std.testing.allocator, "▁🤖😀🚀", &ids);
    try std.testing.expectEqualSlices(u32, &.{ 1, 0 }, ids.items);

    ids.clearRetainingCapacity();
    try vocabulary.encode(std.testing.allocator, "▁a🤖b😀c", &ids);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 0, 3, 0, 4 }, ids.items);
}
