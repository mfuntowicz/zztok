const std = @import("std");
const builtin = @import("builtin");
const ac = @import("ac.zig");
const dominance = @import("dominance.zig");

const none = std.math.maxInt(u32);

comptime {
    std.debug.assert(none == ac.none);
}

pub const Entry = struct {
    bytes: []const u8,
    score: f64,
};

pub const Kernel = ac.Kernel;
pub const CompilationStats = ac.CompilationStats;
pub const Trace = ac.Trace;
pub const DominanceAudit = dominance.Audit;
pub const DominanceMode = dominance.Mode;
pub const DominanceLayout = dominance.MatcherLayout;
pub const DominanceSemantics = dominance.SearchSemantics;
pub const expectTracesEqual = ac.expectTracesEqual;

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
    ac_calls: u64 = 0,
    ac_input_bytes: u64 = 0,
    ac_candidate_edges: u64 = 0,
    ac_known_edges: u64 = 0,
    ac_unknown_edges: u64 = 0,
    ac_output_entries: u64 = 0,
    ac_max_output_list_length: u32 = 0,
    ac_certified_bypasses: u64 = 0,
    ac_current_fallbacks: u64 = 0,
    e7_static_suppressed: u64 = 0,
    e7_guard_checks: u64 = 0,
    e7_guard_suppressed: u64 = 0,
    e7_domain_fallbacks: u64 = 0,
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
    positions: ac.PositionMap = .empty,
    ac_full: ac.FullStorage = .empty,
    ac_ring: ac.RingStorage = .empty,

    pub const empty: Scratch = .{};

    pub fn deinit(self: *Scratch, allocator: std.mem.Allocator) void {
        self.ac_ring.deinit(allocator);
        self.ac_full.deinit(allocator);
        self.positions.deinit(allocator);
        self.arcs.deinit(allocator);
        self.path.deinit(allocator);
        self.* = undefined;
    }

    pub fn currentBytes(self: *const Scratch) usize {
        return self.path.capacity * @sizeOf(PathNode) +
            self.arcs.capacity * @sizeOf(Arc);
    }

    pub fn acFullBytes(self: *const Scratch) usize {
        return self.positions.bytes() + self.ac_full.bytes();
    }

    pub fn acRingBytes(self: *const Scratch) usize {
        return self.positions.bytes() + self.ac_ring.bytes();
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

const TrieChild = struct {
    byte: u8,
    target: u32,
};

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

    pub fn childAt(
        self: *const FinalizedTrie,
        node: u32,
        child_position: usize,
    ) TrieChild {
        std.debug.assert(@as(usize, node) < self.nodes.len);
        const final_node = self.nodes[node];
        std.debug.assert(child_position < final_node.child_count);
        const child_offset: usize = final_node.child_offset;
        return switch (final_node.layout) {
            .empty => unreachable,
            .small, .sorted => .{
                .byte = self.child_keys[child_offset + child_position],
                .target = self.child_targets[child_offset + child_position],
            },
            .dense => blk: {
                var seen: usize = 0;
                var byte_value: u16 = 0;
                while (byte_value < alphabet_size) : (byte_value += 1) {
                    const byte: u8 = @intCast(byte_value);
                    const target = self.dense_targets[child_offset + byte];
                    if (target == none) continue;
                    if (seen == child_position) {
                        break :blk .{ .byte = byte, .target = target };
                    }
                    seen += 1;
                }
                unreachable;
            },
        };
    }

    pub fn findChild(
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

fn addScoreStrict(path_score: f64, weight: f64) f64 {
    @setFloatMode(.strict);
    return path_score + weight;
}

fn unknownScoreStrict(min_score: f64) f64 {
    @setFloatMode(.strict);
    return min_score - 10.0;
}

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
    // Presence is independent of the score: finite imported weights can
    // underflow a long path to negative infinity, which is still a valid path.
    // Strict improvement then retains the first equal-score insertion.
    if (node.predecessor == none or score > node.score) {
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

fn digestU64(hasher: *std.crypto.hash.sha2.Sha256, value: u64) void {
    var bytes: [8]u8 = undefined;
    for (0..8) |index| bytes[index] = @truncate(value >> @intCast(index * 8));
    hasher.update(&bytes);
}

fn digestItem(
    hasher: *std.crypto.hash.sha2.Sha256,
    id: u32,
    bytes: []const u8,
    score: f64,
) void {
    digestU64(hasher, id);
    digestU64(hasher, bytes.len);
    hasher.update(bytes);
    digestU64(hasher, @bitCast(score));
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
    ac_matcher: ?ac.Matcher,
    ac_compact_matcher: ?ac.Matcher,
    kernel: ac.Kernel,
    dominance_audit: ?*dominance.Audit,
    dominance_mode: dominance.Mode,
    dominance_layout: dominance.MatcherLayout,
    dominance_guard: bool,
    audit_disabled_id: u32,
    model_digest: [32]u8,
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
            .ac_matcher = null,
            .ac_compact_matcher = null,
            .kernel = .current,
            .dominance_audit = null,
            .dominance_mode = .off,
            .dominance_layout = .masked,
            .dominance_guard = false,
            .audit_disabled_id = none,
            .model_digest = undefined,
            .allocator = allocator,
        };
        {
            var hasher = std.crypto.hash.sha2.Sha256.init(.{});
            digestU64(&hasher, unk_id);
            digestU64(&hasher, entries.len);
            for (entries, 0..) |entry, id| digestItem(&hasher, @intCast(id), entry.bytes, entry.score);
            hasher.final(&vocabulary.model_digest);
        }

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
        if (self.dominance_audit) |audit| {
            const audit_allocator = audit.allocator;
            audit.deinit();
            audit_allocator.destroy(audit);
        }
        if (self.ac_compact_matcher) |*matcher| matcher.deinit();
        if (self.ac_matcher) |*matcher| matcher.deinit();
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

    pub fn setKernel(self: *Vocabulary, kernel: ac.Kernel) !void {
        if (kernel == .current) {
            self.kernel = .current;
            return;
        }
        if (self.ac_matcher == null) {
            self.ac_matcher = try ac.Matcher.init(
                self.allocator,
                &self.trie,
                self.offsets,
                self.scores,
            );
        }
        if (self.ac_matcher) |*matcher| {
            if (self.dominance_mode == .certified) {
                if (self.dominance_audit) |audit| matcher.applyMask(audit.static_words);
            } else {
                matcher.applyMask(null);
            }
        }
        self.kernel = kernel;
    }

    pub fn acCompilationStats(self: *const Vocabulary) ?ac.CompilationStats {
        const matcher = self.ac_matcher orelse return null;
        return matcher.stats;
    }

    pub fn acCompactCompilationStats(self: *const Vocabulary) ?ac.CompilationStats {
        const matcher = self.ac_compact_matcher orelse return null;
        return matcher.stats;
    }

    pub fn currentDigest(self: *const Vocabulary) [32]u8 {
        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        digestU64(&hasher, self.unk_id);
        digestU64(&hasher, self.scores.len);
        for (0..self.scores.len) |id| {
            digestItem(&hasher, @intCast(id), self.string(@intCast(id)), self.scores[id]);
        }
        var digest: [32]u8 = undefined;
        hasher.final(&digest);
        return digest;
    }

    pub fn installDominanceAudit(self: *Vocabulary, audit: *dominance.Audit) !void {
        const digest = self.currentDigest();
        if (!std.mem.eql(u8, &digest, &self.model_digest)) return error.ModelDigestMismatch;
        if (!std.mem.eql(u8, &digest, &audit.model_digest)) return error.ModelDigestMismatch;
        if (self.dominance_audit) |old| {
            const audit_allocator = old.allocator;
            old.deinit();
            audit_allocator.destroy(old);
        }
        if (self.ac_compact_matcher) |*matcher| matcher.deinit();
        self.ac_compact_matcher = null;
        if (self.ac_matcher) |*matcher| matcher.applyMask(null);
        self.dominance_audit = audit;
        self.dominance_mode = .off;
        self.dominance_guard = false;
    }

    pub fn setDominance(
        self: *Vocabulary,
        mode: dominance.Mode,
        layout: dominance.MatcherLayout,
        guard: bool,
        semantics: dominance.SearchSemantics,
    ) !void {
        if (semantics != .deterministic) {
            self.dominance_mode = .off;
            self.dominance_guard = false;
            if (self.ac_matcher) |*matcher| matcher.applyMask(null);
            return error.UnsupportedDominanceSemantics;
        }
        if (mode == .off and guard) return error.InvalidDominanceConfiguration;
        const audit = self.dominance_audit orelse {
            if (mode == .off) {
                self.dominance_mode = .off;
                self.dominance_layout = layout;
                self.dominance_guard = false;
                if (self.ac_matcher) |*matcher| matcher.applyMask(null);
                return;
            }
            return error.MissingDominanceAudit;
        };
        const digest = self.currentDigest();
        if (!std.mem.eql(u8, &digest, &self.model_digest) or
            !std.mem.eql(u8, &digest, &audit.model_digest))
        {
            self.dominance_mode = .off;
            self.dominance_guard = false;
            if (self.ac_matcher) |*matcher| matcher.applyMask(null);
            return error.ModelDigestMismatch;
        }
        if (mode == .certified and layout == .compact and self.ac_compact_matcher == null) {
            self.ac_compact_matcher = try ac.Matcher.initCompact(
                self.allocator,
                self.strings,
                self.offsets,
                self.scores,
                audit.static_words,
            );
        }
        self.dominance_mode = mode;
        self.dominance_layout = layout;
        self.dominance_guard = guard;
        if (self.ac_matcher) |*matcher| {
            matcher.applyMask(if (mode == .certified) audit.static_words else null);
        }
    }

    fn pruningAllowed(self: *const Vocabulary, byte_len: usize) bool {
        if (self.dominance_mode != .certified) return false;
        const audit = self.dominance_audit orelse return false;
        return byte_len <= audit.domain.input_bytes_max;
    }

    fn activeMatcher(self: *const Vocabulary, prune: bool) ?*const ac.Matcher {
        if (prune and self.dominance_layout == .compact) {
            if (self.ac_compact_matcher) |*matcher| return matcher;
        }
        if (self.ac_matcher) |*matcher| return matcher;
        return null;
    }

    fn shouldSuppress(
        self: *const Vocabulary,
        id: u32,
        incoming_score: f64,
        prune: bool,
        stats: anytype,
    ) bool {
        const audit = self.dominance_audit orelse return false;
        if (prune and audit.isStaticallySuppressed(id)) {
            if (comptime @TypeOf(stats) != void) {
                if (stats) |measurements| measurements.e7_static_suppressed += 1;
            }
            return true;
        }
        if (!self.dominance_guard) return false;
        const candidate = audit.candidate(id) orelse return false;
        if (!candidate.suppression_eligible) return false;
        if (comptime @TypeOf(stats) != void) {
            if (stats) |measurements| measurements.e7_guard_checks += 1;
        }
        @setFloatMode(.strict);
        const direct = incoming_score + self.scores[id];
        var witness = incoming_score;
        for (audit.witness(candidate)) |span| witness = witness + self.scores[span.id];
        if (witness > direct) {
            if (comptime @TypeOf(stats) != void) {
                if (stats) |measurements| measurements.e7_guard_suppressed += 1;
            }
            return true;
        }
        return false;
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
        prune: bool,
        comptime e7_hooks: bool,
        trace: anytype,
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
                if (e7_hooks) {
                    if (token_id == self.audit_disabled_id) continue;
                    if (self.shouldSuppress(token_id, path[start].score, prune, stats)) continue;
                }
                if (end == bytes.len) whole_terminal_id = token_id;
                if (comptime @TypeOf(trace) != void) {
                    try trace.appendEdge(
                        self.allocator,
                        start,
                        end,
                        token_id,
                        self.scores[token_id],
                        .known,
                    );
                }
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
        if (self.kernel != .current) {
            if (bytes.len == 0) return;
            if (bytes.len > std.math.maxInt(u32)) return error.InputTooLong;
            if (!std.unicode.utf8ValidateSlice(bytes)) return error.InvalidUtf8;
            return self.encodeAcWithScratch(
                scratch_allocator,
                out_allocator,
                scratch,
                bytes,
                out,
                self.kernel,
                options.use_certified,
                options.stats,
            );
        }
        return self.encodeCurrentIsolated(
            scratch_allocator,
            out_allocator,
            scratch,
            bytes,
            out,
            options,
        );
    }

    /// Direct current-kernel entry used to isolate the optional-dispatch branch
    /// in measurements. Production callers retain encodeWithScratch.
    pub fn encodeCurrentIsolated(
        self: *const Vocabulary,
        scratch_allocator: std.mem.Allocator,
        out_allocator: std.mem.Allocator,
        scratch: *Scratch,
        bytes: []const u8,
        out: *std.ArrayList(u32),
        options: EncodeOptions,
    ) !void {
        return self.encodeCurrentImpl(
            scratch_allocator,
            out_allocator,
            scratch,
            bytes,
            out,
            options,
            true,
        );
    }

    /// Compile-time control with the E7 hooks removed and every E6 algorithmic
    /// detail otherwise identical. This is benchmark-only, not a second policy.
    pub fn encodePreE7ForBenchmark(
        self: *const Vocabulary,
        scratch_allocator: std.mem.Allocator,
        out_allocator: std.mem.Allocator,
        scratch: *Scratch,
        bytes: []const u8,
        out: *std.ArrayList(u32),
        options: EncodeOptions,
    ) !void {
        return self.encodeCurrentImpl(
            scratch_allocator,
            out_allocator,
            scratch,
            bytes,
            out,
            options,
            false,
        );
    }

    fn encodeCurrentImpl(
        self: *const Vocabulary,
        scratch_allocator: std.mem.Allocator,
        out_allocator: std.mem.Allocator,
        scratch: *Scratch,
        bytes: []const u8,
        out: *std.ArrayList(u32),
        options: EncodeOptions,
        comptime e7_hooks: bool,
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
        const prune = if (e7_hooks) self.pruningAllowed(bytes.len) else false;
        if (comptime builtin.is_test) {
            if (e7_hooks and self.dominance_mode == .certified and !prune) {
                if (options.stats) |measurements| measurements.e7_domain_fallbacks += 1;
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
            if (start == 0 or path[start].predecessor != none) {
                const enumeration = try self.enumerate(
                    bytes,
                    start,
                    scalar_len,
                    path,
                    options.stats,
                    prune,
                    e7_hooks,
                    {},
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

    fn findWholeTerminal(self: *const Vocabulary, bytes: []const u8) u32 {
        if (bytes.len > self.max_piece_bytes) return none;
        var state: u32 = 0;
        for (bytes) |byte| {
            state = self.trie.findChild(state, byte, self.use_root_index) orelse return none;
        }
        return self.trie.nodes[state].terminal_id;
    }

    fn buildPositionMap(
        self: *const Vocabulary,
        scratch_allocator: std.mem.Allocator,
        scratch: *Scratch,
        bytes: []const u8,
    ) !void {
        try scratch.positions.previous.resize(scratch_allocator, bytes.len + 1);
        try scratch.positions.units.resize(scratch_allocator, bytes.len + 1);
        @memset(scratch.positions.previous.items, none);
        @memset(scratch.positions.units.items, .{});
        scratch.positions.previous.items[0] = 0;

        var start: usize = 0;
        while (start < bytes.len) {
            const scalar_len = std.unicode.utf8ByteSequenceLength(bytes[start]) catch {
                return error.InvalidUtf8;
            };
            if (scalar_len > bytes.len - start) return error.InvalidUtf8;
            const end = start + scalar_len;
            scratch.positions.previous.items[end] = @intCast(start);

            var state: u32 = 0;
            var matched = true;
            for (bytes[start..end]) |byte| {
                state = self.trie.findChild(state, byte, self.use_root_index) orelse {
                    matched = false;
                    break;
                };
            }
            if (matched) {
                const id = self.trie.nodes[state].terminal_id;
                if (id != none) {
                    scratch.positions.units.items[start] = .{
                        .token_id = id,
                        .present = true,
                    };
                }
            }
            start = end;
        }
    }

    fn encodeAcWithScratch(
        self: *const Vocabulary,
        scratch_allocator: std.mem.Allocator,
        out_allocator: std.mem.Allocator,
        scratch: *Scratch,
        bytes: []const u8,
        out: *std.ArrayList(u32),
        kernel: ac.Kernel,
        use_certified: bool,
        stats: anytype,
    ) !void {
        std.debug.assert(kernel != .current);
        if (bytes.len >= none) return error.InputTooLong;
        const prune = self.pruningAllowed(bytes.len);
        if (comptime @TypeOf(stats) != void) {
            if (self.dominance_mode == .certified and !prune) {
                if (stats) |measurements| measurements.e7_domain_fallbacks += 1;
            }
        }
        if (use_certified) {
            const whole_id = self.findWholeTerminal(bytes);
            const statically_suppressed = if (prune and whole_id != none)
                (self.dominance_audit orelse return error.MissingDominanceAudit)
                    .isStaticallySuppressed(whole_id)
            else
                false;
            if (whole_id != none and !statically_suppressed and self.isCertified(whole_id)) {
                if (comptime @TypeOf(stats) != void) {
                    if (stats) |measurements| measurements.ac_certified_bypasses += 1;
                }
                try out.append(out_allocator, whole_id);
                return;
            }
        }

        if (comptime @TypeOf(stats) != void) {
            if (stats) |measurements| {
                measurements.ac_calls += 1;
                measurements.ac_input_bytes += @intCast(bytes.len);
            }
        }
        try self.buildPositionMap(scratch_allocator, scratch, bytes);
        switch (kernel) {
            .current => unreachable,
            .ac_outputs => {
                try scratch.ac_full.reset(scratch_allocator, bytes.len);
                try self.encodeAcStorage(
                    scratch_allocator,
                    out_allocator,
                    scratch,
                    bytes,
                    out,
                    &scratch.ac_full,
                    stats,
                    {},
                );
            },
            .ac_outputs_ring => {
                const edge_span_max = @max(@as(usize, self.max_piece_bytes), 4);
                try scratch.ac_ring.reset(scratch_allocator, bytes.len, edge_span_max);
                try self.encodeAcStorage(
                    scratch_allocator,
                    out_allocator,
                    scratch,
                    bytes,
                    out,
                    &scratch.ac_ring,
                    stats,
                    {},
                );
            },
        }
    }

    fn encodeAcStorage(
        self: *const Vocabulary,
        scratch_allocator: std.mem.Allocator,
        out_allocator: std.mem.Allocator,
        scratch: *Scratch,
        bytes: []const u8,
        out: *std.ArrayList(u32),
        storage: anytype,
        stats: anytype,
        trace: anytype,
    ) !void {
        _ = scratch_allocator;
        const prune = self.pruningAllowed(bytes.len);
        const matcher: *const ac.Matcher = if (self.activeMatcher(prune)) |value|
            value
        else
            return error.AcMatcherNotCompiled;
        const unknown_weight = unknownScoreStrict(self.min_score);
        if (comptime @TypeOf(trace) != void) {
            try trace.nodes.append(self.allocator, .{
                .reachable = true,
                .score_bits = @bitCast(@as(f64, 0)),
                .predecessor = none,
                .token_id = none,
                .unknown = false,
            });
        }

        var state: u32 = 0;
        var end: usize = 1;
        while (end <= bytes.len) : (end += 1) {
            storage.begin(end);
            state = matcher.step(&self.trie, state, bytes[end - 1]);
            if (!scratch.positions.isLegal(end)) {
                if (comptime @TypeOf(trace) != void) {
                    try trace.nodes.append(self.allocator, .{
                        .reachable = false,
                        .score_bits = 0,
                        .predecessor = none,
                        .token_id = none,
                        .unknown = false,
                    });
                }
                continue;
            }

            const unit_start = scratch.positions.previous.items[end];
            std.debug.assert(unit_start != none);
            if (comptime @TypeOf(stats) != void) {
                if (stats) |measurements| {
                    measurements.ac_max_output_list_length = @max(
                        measurements.ac_max_output_list_length,
                        matcher.output_count[state],
                    );
                }
            }

            var output_state = matcher.firstOutput(state);
            var remaining_outputs = matcher.output_count[state];
            while (output_state != none) {
                std.debug.assert(remaining_outputs > 0);
                remaining_outputs -= 1;
                if (comptime @TypeOf(stats) != void) {
                    if (stats) |measurements| measurements.ac_output_entries += 1;
                }
                const terminal = matcher.terminals[output_state];
                std.debug.assert(terminal.present);
                std.debug.assert(terminal.byte_len <= end);
                const start = end - terminal.byte_len;
                if (scratch.positions.isLegal(start) and terminal.id != self.audit_disabled_id) {
                    if (storage.score(start)) |path_score| {
                        const weight: f64 = @bitCast(terminal.score_bits);
                        if (self.shouldSuppress(terminal.id, path_score, prune, stats)) {
                            output_state = matcher.nextOutput(output_state);
                            continue;
                        }
                        if (comptime @TypeOf(trace) != void) {
                            try trace.appendEdge(
                                self.allocator,
                                start,
                                end,
                                terminal.id,
                                weight,
                                .known,
                            );
                        }
                        if (comptime @TypeOf(stats) != void) {
                            if (stats) |measurements| {
                                measurements.ac_candidate_edges += 1;
                                measurements.ac_known_edges += 1;
                            }
                        }
                        const candidate = addScoreStrict(path_score, weight);
                        storage.relax(end, start, terminal.id, candidate, false);
                    }
                }
                output_state = matcher.nextOutput(output_state);
            }
            std.debug.assert(remaining_outputs == 0);

            const unit = scratch.positions.units.items[unit_start];
            if (!unit.present) {
                if (storage.score(unit_start)) |path_score| {
                    if (comptime @TypeOf(trace) != void) {
                        try trace.appendEdge(
                            self.allocator,
                            unit_start,
                            end,
                            self.unk_id,
                            unknown_weight,
                            .unknown,
                        );
                    }
                    if (comptime @TypeOf(stats) != void) {
                        if (stats) |measurements| {
                            measurements.ac_candidate_edges += 1;
                            measurements.ac_unknown_edges += 1;
                        }
                    }
                    const candidate = addScoreStrict(path_score, unknown_weight);
                    storage.relax(end, unit_start, self.unk_id, candidate, true);
                }
            }
            if (comptime @TypeOf(trace) != void) {
                const back_edge = storage.edge(end);
                const maybe_score = storage.score(end);
                try trace.nodes.append(self.allocator, .{
                    .reachable = maybe_score != null,
                    .score_bits = if (maybe_score) |score| @bitCast(score) else 0,
                    .predecessor = back_edge.predecessor,
                    .token_id = back_edge.token_id,
                    .unknown = back_edge.unknown,
                });
            }
        }

        if (storage.score(bytes.len) == null) return error.NoViterbiPath;
        try self.emitAcReverse(out_allocator, storage, bytes.len, out);
    }

    fn emitAcReverse(
        self: *const Vocabulary,
        out_allocator: std.mem.Allocator,
        storage: anytype,
        byte_len: usize,
        out: *std.ArrayList(u32),
    ) !void {
        const output_start = out.items.len;
        var end = byte_len;
        var previous_unknown = false;
        var remaining = byte_len + 1;
        while (end > 0) {
            if (remaining == 0) {
                out.items.len = output_start;
                return error.NoViterbiPath;
            }
            remaining -= 1;
            const back_edge = storage.edge(end);
            if (back_edge.predecessor == none or back_edge.predecessor >= end) {
                out.items.len = output_start;
                return error.NoViterbiPath;
            }
            if (back_edge.unknown) {
                if (!previous_unknown) try out.append(out_allocator, self.unk_id);
            } else {
                std.debug.assert(back_edge.token_id < self.len());
                try out.append(out_allocator, back_edge.token_id);
            }
            previous_unknown = back_edge.unknown;
            end = back_edge.predecessor;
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

    /// Runs the same score-sensitive kernel with permanent diagnostics enabled;
    /// production calls instantiate the identical generic code with void stats.
    pub fn encodeAcDiagnostic(
        self: *const Vocabulary,
        scratch_allocator: std.mem.Allocator,
        out_allocator: std.mem.Allocator,
        scratch: *Scratch,
        bytes: []const u8,
        out: *std.ArrayList(u32),
        kernel: ac.Kernel,
        use_certified: bool,
        stats: *EncodeStats,
    ) !void {
        if (kernel == .current) return error.InvalidKernel;
        return self.encodeAcWithScratch(
            scratch_allocator,
            out_allocator,
            scratch,
            bytes,
            out,
            kernel,
            use_certified,
            @as(?*EncodeStats, stats),
        );
    }

    pub fn traceWithoutPiece(
        self: *Vocabulary,
        scratch_allocator: std.mem.Allocator,
        scratch: *Scratch,
        bytes: []const u8,
        id: u32,
        trace: *ac.Trace,
    ) !void {
        std.debug.assert(id < self.len());
        const saved = self.audit_disabled_id;
        self.audit_disabled_id = id;
        defer self.audit_disabled_id = saved;
        return self.traceCurrentLattice(scratch_allocator, scratch, bytes, trace);
    }

    pub fn traceCurrentLattice(
        self: *const Vocabulary,
        scratch_allocator: std.mem.Allocator,
        scratch: *Scratch,
        bytes: []const u8,
        trace: *ac.Trace,
    ) !void {
        if (bytes.len == 0) return;
        if (bytes.len >= none) return error.InputTooLong;
        if (!std.unicode.utf8ValidateSlice(bytes)) return error.InvalidUtf8;
        try scratch.path.resize(scratch_allocator, bytes.len + 1);
        const path = scratch.path.items;
        for (path) |*node| {
            node.* = .{
                .score = -std.math.inf(f64),
                .predecessor = none,
                .token_id = none,
                .unknown = false,
            };
        }
        path[0].score = 0;
        const unknown_weight = unknownScoreStrict(self.min_score);
        const prune = self.pruningAllowed(bytes.len);

        var start: usize = 0;
        while (start < bytes.len) {
            const scalar_len = std.unicode.utf8ByteSequenceLength(bytes[start]) catch {
                return error.InvalidUtf8;
            };
            if (start == 0 or path[start].predecessor != none) {
                const enumeration = try self.enumerate(
                    bytes,
                    start,
                    scalar_len,
                    path,
                    noStats(),
                    prune,
                    true,
                    trace,
                );
                if (!enumeration.has_scalar_candidate) {
                    const end = start + scalar_len;
                    try trace.appendEdge(
                        self.allocator,
                        start,
                        end,
                        self.unk_id,
                        unknown_weight,
                        .unknown,
                    );
                    const candidate = addScoreStrict(path[start].score, unknown_weight);
                    relax(&path[end], candidate, start, self.unk_id, true, noStats());
                }
            }
            start += scalar_len;
        }
        try trace.nodes.resize(self.allocator, bytes.len + 1);
        for (path, 0..) |node, end| {
            const reachable = end == 0 or node.predecessor != none;
            trace.nodes.items[end] = .{
                .reachable = reachable,
                .score_bits = if (reachable) @bitCast(node.score) else 0,
                .predecessor = node.predecessor,
                .token_id = node.token_id,
                .unknown = node.unknown,
            };
        }
    }

    pub fn traceAcLattice(
        self: *const Vocabulary,
        scratch_allocator: std.mem.Allocator,
        out_allocator: std.mem.Allocator,
        scratch: *Scratch,
        bytes: []const u8,
        out: *std.ArrayList(u32),
        kernel: ac.Kernel,
        trace: *ac.Trace,
    ) !void {
        if (bytes.len == 0) return;
        if (bytes.len >= none) return error.InputTooLong;
        if (!std.unicode.utf8ValidateSlice(bytes)) return error.InvalidUtf8;
        if (kernel == .current) return error.InvalidKernel;
        try self.buildPositionMap(scratch_allocator, scratch, bytes);
        switch (kernel) {
            .current => unreachable,
            .ac_outputs => {
                try scratch.ac_full.reset(scratch_allocator, bytes.len);
                try self.encodeAcStorage(
                    scratch_allocator,
                    out_allocator,
                    scratch,
                    bytes,
                    out,
                    &scratch.ac_full,
                    noStats(),
                    trace,
                );
            },
            .ac_outputs_ring => {
                const edge_span_max = @max(@as(usize, self.max_piece_bytes), 4);
                try scratch.ac_ring.reset(scratch_allocator, bytes.len, edge_span_max);
                try self.encodeAcStorage(
                    scratch_allocator,
                    out_allocator,
                    scratch,
                    bytes,
                    out,
                    &scratch.ac_ring,
                    noStats(),
                    trace,
                );
            },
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

fn expectAcParity(
    entries: []const Entry,
    input: []const u8,
    expected_ids: []const u32,
) !void {
    var vocabulary = try Vocabulary.init(std.testing.allocator, entries, 0);
    defer vocabulary.deinit();
    try vocabulary.setKernel(.ac_outputs);
    var scratch: Scratch = .empty;
    defer scratch.deinit(std.testing.allocator);
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(std.testing.allocator);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    try vocabulary.encodeWithScratch(
        std.testing.allocator,
        std.testing.allocator,
        &scratch,
        input,
        &expected,
        .{ .use_certified = false, .stats = noStats() },
    );
    try std.testing.expectEqualSlices(u32, expected_ids, expected.items);

    var current_trace: ac.Trace = .empty;
    defer current_trace.deinit(std.testing.allocator);
    try vocabulary.traceCurrentLattice(
        std.testing.allocator,
        &scratch,
        input,
        &current_trace,
    );
    for ([_]ac.Kernel{ .ac_outputs, .ac_outputs_ring }) |kernel| {
        actual.clearRetainingCapacity();
        var stats: EncodeStats = .{};
        try vocabulary.encodeAcDiagnostic(
            std.testing.allocator,
            std.testing.allocator,
            &scratch,
            input,
            &actual,
            kernel,
            false,
            &stats,
        );
        try std.testing.expectEqualSlices(u32, expected.items, actual.items);
        try std.testing.expect(stats.ac_candidate_edges > 0);
        try std.testing.expectEqual(@as(u64, 0), stats.ac_current_fallbacks);

        var actual_trace: ac.Trace = .empty;
        defer actual_trace.deinit(std.testing.allocator);
        var trace_ids: std.ArrayList(u32) = .empty;
        defer trace_ids.deinit(std.testing.allocator);
        try vocabulary.traceAcLattice(
            std.testing.allocator,
            std.testing.allocator,
            &scratch,
            input,
            &trace_ids,
            kernel,
            &actual_trace,
        );
        try ac.expectTracesEqual(std.testing.allocator, &current_trace, &actual_trace);
        try std.testing.expectEqualSlices(u32, expected.items, trace_ids.items);
    }
}

test "AC full and ring lattices match the current edge multiset and winners" {
    const entries = [_]Entry{
        .{ .bytes = "<unk>", .score = 0 },
        .{ .bytes = "a", .score = -1 },
        .{ .bytes = "ab", .score = -2 },
        .{ .bytes = "b", .score = -1 },
    };
    try expectAcParity(&entries, "ab🤖", &.{ 2, 0 });
}

test "E6 toy table preserves strict oracle winners" {
    // The five required rows exercise a strict win, an equal-score direct win,
    // equal permutations, an unknown competing with a long piece, and fusion.
    const nonwinning_whole = [_]Entry{
        .{ .bytes = "<unk>", .score = 0 },
        .{ .bytes = "a", .score = -1 },
        .{ .bytes = "b", .score = -1 },
        .{ .bytes = "ab", .score = -3 },
    };
    try expectAcParity(&nonwinning_whole, "ab", &.{ 1, 2 });

    const tied_whole = [_]Entry{
        .{ .bytes = "<unk>", .score = 0 },
        .{ .bytes = "a", .score = -1 },
        .{ .bytes = "b", .score = -1 },
        .{ .bytes = "ab", .score = -2 },
    };
    try expectAcParity(&tied_whole, "ab", &.{3});

    const repeated = [_]Entry{
        .{ .bytes = "<unk>", .score = 0 },
        .{ .bytes = "a", .score = -1 },
        .{ .bytes = "aa", .score = -1.5 },
        .{ .bytes = "aaa", .score = -4 },
    };
    // At endpoint three, start one inserts a+aa before start two inserts aa+a.
    // The ascending-start loop therefore retains a+aa on the exact-score tie.
    try expectAcParity(&repeated, "aaa", &.{ 1, 2 });

    const long_without_unit = [_]Entry{
        .{ .bytes = "<unk>", .score = 0 },
        .{ .bytes = "ab", .score = -0.5 },
    };
    try expectAcParity(&long_without_unit, "ab", &.{1});

    const unknown_then_known = [_]Entry{
        .{ .bytes = "<unk>", .score = 0 },
        .{ .bytes = "a", .score = -1 },
        .{ .bytes = "b", .score = -1 },
    };
    try expectAcParity(&unknown_then_known, "🤖😀b", &.{ 0, 2 });
}

test "E6 long piece and one-unit unknown are distinct lattice edges" {
    const entries = [_]Entry{
        .{ .bytes = "<unk>", .score = 0 },
        .{ .bytes = "ab", .score = -0.5 },
    };
    var vocabulary = try Vocabulary.init(std.testing.allocator, &entries, 0);
    defer vocabulary.deinit();
    try vocabulary.setKernel(.ac_outputs);
    var scratch: Scratch = .empty;
    defer scratch.deinit(std.testing.allocator);
    var trace: ac.Trace = .empty;
    defer trace.deinit(std.testing.allocator);
    try vocabulary.traceCurrentLattice(std.testing.allocator, &scratch, "ab", &trace);
    try std.testing.expectEqual(@as(usize, 3), trace.edges.items.len);
    try std.testing.expectEqual(ac.EdgeKind.known, trace.edges.items[0].kind);
    try std.testing.expectEqual(ac.EdgeKind.unknown, trace.edges.items[1].kind);
    try std.testing.expectEqual(@as(u32, 0), trace.edges.items[1].begin);
    try std.testing.expectEqual(@as(u32, 1), trace.edges.items[1].end);
    try std.testing.expectEqual(ac.EdgeKind.unknown, trace.edges.items[2].kind);
    try std.testing.expectEqual(@as(u32, 1), trace.edges.items[2].begin);
    try std.testing.expectEqual(@as(u32, 2), trace.edges.items[2].end);
}

test "E6 one-ulp near ties use exact f64 bits without an epsilon" {
    const negative_two_bits: u64 = @bitCast(@as(f64, -2.0));
    const just_below: f64 = @bitCast(negative_two_bits + 1);
    const just_above: f64 = @bitCast(negative_two_bits - 1);
    try std.testing.expect(just_below < -2.0);
    try std.testing.expect(just_above > -2.0);

    const split_wins = [_]Entry{
        .{ .bytes = "<unk>", .score = 0 },
        .{ .bytes = "a", .score = -1 },
        .{ .bytes = "b", .score = -1 },
        .{ .bytes = "ab", .score = just_below },
    };
    try expectAcParity(&split_wins, "ab", &.{ 1, 2 });
    const whole_wins = [_]Entry{
        .{ .bytes = "<unk>", .score = 0 },
        .{ .bytes = "a", .score = -1 },
        .{ .bytes = "b", .score = -1 },
        .{ .bytes = "ab", .score = just_above },
    };
    try expectAcParity(&whole_wins, "ab", &.{3});
}

test "E6 reachable negative infinity is not confused with absence" {
    const entries = [_]Entry{
        .{ .bytes = "<unk>", .score = 0 },
        .{ .bytes = "a", .score = -std.math.floatMax(f64) },
    };
    try expectAcParity(&entries, "aa", &.{ 1, 1 });
}

test "E6 adjacent combining marks and metaspace retain scalar boundaries" {
    const entries = [_]Entry{
        .{ .bytes = "<unk>", .score = 0 },
        .{ .bytes = "a", .score = -1 },
        .{ .bytes = "\u{0301}", .score = -0.5 },
        .{ .bytes = "a\u{0301}", .score = -3 },
        .{ .bytes = "▁", .score = -0.25 },
        .{ .bytes = "▁a", .score = -4 },
    };
    try expectAcParity(&entries, "a\u{0301}\u{0301}", &.{ 1, 2, 2 });
    try expectAcParity(&entries, "▁a\u{0301}", &.{ 4, 1, 2 });
}

test "E6 repeated prefixes are candidate-bound and ring tags stay exact" {
    var piece_bytes: [64][64]u8 = undefined;
    var entries: [65]Entry = undefined;
    entries[0] = .{ .bytes = "<unk>", .score = 0 };
    for (1..65) |len| {
        @memset(piece_bytes[len - 1][0..len], 'a');
        entries[len] = .{
            .bytes = piece_bytes[len - 1][0..len],
            .score = -1,
        };
    }
    const input: [256]u8 = @splat('a');
    var vocabulary = try Vocabulary.init(std.testing.allocator, &entries, 0);
    defer vocabulary.deinit();
    try vocabulary.setKernel(.ac_outputs);
    const compilation = vocabulary.acCompilationStats().?;
    try std.testing.expectEqual(@as(u32, 64), compilation.max_output_list_length);

    var scratch: Scratch = .empty;
    defer scratch.deinit(std.testing.allocator);
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(std.testing.allocator);
    try vocabulary.encodeWithScratch(
        std.testing.allocator,
        std.testing.allocator,
        &scratch,
        &input,
        &expected,
        .{ .use_certified = false, .stats = noStats() },
    );
    try std.testing.expectEqualSlices(u32, &.{ 64, 64, 64, 64 }, expected.items);
    var current_trace: ac.Trace = .empty;
    defer current_trace.deinit(std.testing.allocator);
    try vocabulary.traceCurrentLattice(
        std.testing.allocator,
        &scratch,
        &input,
        &current_trace,
    );
    const expected_edges: u64 = 64 * 65 / 2 + 192 * 64;
    try std.testing.expectEqual(expected_edges, current_trace.edges.items.len);

    for ([_]ac.Kernel{ .ac_outputs, .ac_outputs_ring }) |kernel| {
        var actual: std.ArrayList(u32) = .empty;
        defer actual.deinit(std.testing.allocator);
        var stats: EncodeStats = .{};
        try vocabulary.encodeAcDiagnostic(
            std.testing.allocator,
            std.testing.allocator,
            &scratch,
            &input,
            &actual,
            kernel,
            false,
            &stats,
        );
        try std.testing.expectEqualSlices(u32, expected.items, actual.items);
        try std.testing.expectEqual(@as(u64, input.len), stats.ac_input_bytes);
        try std.testing.expectEqual(expected_edges, stats.ac_candidate_edges);
        try std.testing.expectEqual(expected_edges, stats.ac_known_edges);
        try std.testing.expectEqual(@as(u64, 0), stats.ac_unknown_edges);
        try std.testing.expectEqual(@as(u32, 64), stats.ac_max_output_list_length);
        try std.testing.expectEqual(expected_edges, stats.ac_output_entries);

        var actual_trace: ac.Trace = .empty;
        defer actual_trace.deinit(std.testing.allocator);
        var trace_ids: std.ArrayList(u32) = .empty;
        defer trace_ids.deinit(std.testing.allocator);
        try vocabulary.traceAcLattice(
            std.testing.allocator,
            std.testing.allocator,
            &scratch,
            &input,
            &trace_ids,
            kernel,
            &actual_trace,
        );
        try ac.expectTracesEqual(std.testing.allocator, &current_trace, &actual_trace);
    }
    try std.testing.expect(scratch.acRingBytes() < scratch.acFullBytes());
}

test "E6 ring tags invalidate across successive pretokens" {
    var piece_bytes: [16][16]u8 = undefined;
    var entries: [17]Entry = undefined;
    entries[0] = .{ .bytes = "<unk>", .score = 0 };
    for (1..17) |len| {
        @memset(piece_bytes[len - 1][0..len], 'a');
        entries[len] = .{ .bytes = piece_bytes[len - 1][0..len], .score = -1 };
    }
    var vocabulary = try Vocabulary.init(std.testing.allocator, &entries, 0);
    defer vocabulary.deinit();
    try vocabulary.setKernel(.ac_outputs);
    try vocabulary.setKernel(.current);
    var scratch: Scratch = .empty;
    defer scratch.deinit(std.testing.allocator);
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(std.testing.allocator);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    const long: [80]u8 = @splat('a');
    const exact: [17]u8 = @splat('a');
    const medium: [48]u8 = @splat('a');
    const short: [3]u8 = @splat('a');
    const final: [65]u8 = @splat('a');
    const probes = [_][]const u8{ &long, &exact, &medium, &short, &final, &long };
    for (probes) |probe| {
        expected.clearRetainingCapacity();
        actual.clearRetainingCapacity();
        try vocabulary.encodeCurrentIsolated(
            std.testing.allocator,
            std.testing.allocator,
            &scratch,
            probe,
            &expected,
            .{ .use_certified = false, .stats = noStats() },
        );
        var stats: EncodeStats = .{};
        try vocabulary.encodeAcDiagnostic(
            std.testing.allocator,
            std.testing.allocator,
            &scratch,
            probe,
            &actual,
            .ac_outputs_ring,
            false,
            &stats,
        );
        try std.testing.expectEqualSlices(u32, expected.items, actual.items);
        try std.testing.expect(scratch.ac_ring.validateTags(probe.len));
        try std.testing.expect(stats.ac_candidate_edges > 0);
        try std.testing.expectEqual(@as(u64, 0), stats.ac_certified_bypasses);
    }
}

test "E6 exhaustive suffix-rich inputs preserve every public ID" {
    const entries = [_]Entry{
        .{ .bytes = "<unk>", .score = 0 },
        .{ .bytes = "a", .score = -1 },
        .{ .bytes = "b", .score = -1 },
        .{ .bytes = "aa", .score = -2 },
        .{ .bytes = "ab", .score = -2 },
        .{ .bytes = "ba", .score = -1.5 },
        .{ .bytes = "bb", .score = -0.5 },
        .{ .bytes = "aaa", .score = -4 },
        .{ .bytes = "aba", .score = -2.5 },
        .{ .bytes = "bab", .score = -3 },
    };
    var vocabulary = try Vocabulary.init(std.testing.allocator, &entries, 0);
    defer vocabulary.deinit();
    try vocabulary.setKernel(.ac_outputs);
    try vocabulary.setKernel(.current);
    var scratch: Scratch = .empty;
    defer scratch.deinit(std.testing.allocator);
    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(std.testing.allocator);
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(std.testing.allocator);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    const units = [_][]const u8{ "a", "b", "🤖" };
    var checked: u32 = 0;
    for (1..6) |unit_count| {
        var combination_count: usize = 1;
        for (0..unit_count) |_| combination_count *= units.len;
        for (0..combination_count) |combination| {
            input.clearRetainingCapacity();
            expected.clearRetainingCapacity();
            var digits = combination;
            for (0..unit_count) |_| {
                try input.appendSlice(std.testing.allocator, units[digits % units.len]);
                digits /= units.len;
            }
            try vocabulary.encodeWithScratch(
                std.testing.allocator,
                std.testing.allocator,
                &scratch,
                input.items,
                &expected,
                .{ .use_certified = false, .stats = noStats() },
            );
            for ([_]ac.Kernel{ .ac_outputs, .ac_outputs_ring }) |kernel| {
                actual.clearRetainingCapacity();
                var stats: EncodeStats = .{};
                try vocabulary.encodeAcDiagnostic(
                    std.testing.allocator,
                    std.testing.allocator,
                    &scratch,
                    input.items,
                    &actual,
                    kernel,
                    false,
                    &stats,
                );
                try std.testing.expectEqualSlices(u32, expected.items, actual.items);
                try std.testing.expectEqual(@as(u64, 0), stats.ac_current_fallbacks);
            }
            checked += 1;
        }
    }
    try std.testing.expectEqual(@as(u32, 363), checked);
}

test "E6 malformed vocabulary and AC links fail closed" {
    const duplicate = [_]Entry{
        .{ .bytes = "<unk>", .score = 0 },
        .{ .bytes = "a", .score = -1 },
        .{ .bytes = "a", .score = -2 },
    };
    try std.testing.expectError(
        error.DuplicateEntry,
        Vocabulary.init(std.testing.allocator, &duplicate, 0),
    );
    const empty = [_]Entry{
        .{ .bytes = "<unk>", .score = 0 },
        .{ .bytes = "", .score = -1 },
    };
    try std.testing.expectError(
        error.InvalidVocab,
        Vocabulary.init(std.testing.allocator, &empty, 0),
    );
    const invalid_utf8 = [_]Entry{
        .{ .bytes = "<unk>", .score = 0 },
        .{ .bytes = "\xff", .score = -1 },
    };
    try std.testing.expectError(
        error.InvalidVocab,
        Vocabulary.init(std.testing.allocator, &invalid_utf8, 0),
    );
    const nonfinite = [_]Entry{
        .{ .bytes = "<unk>", .score = 0 },
        .{ .bytes = "a", .score = std.math.nan(f64) },
    };
    try std.testing.expectError(
        error.InvalidVocab,
        Vocabulary.init(std.testing.allocator, &nonfinite, 0),
    );
    const valid = [_]Entry{
        .{ .bytes = "<unk>", .score = 0 },
        .{ .bytes = "a", .score = -1 },
    };
    try std.testing.expectError(
        error.InvalidVocab,
        Vocabulary.init(std.testing.allocator, &valid, 2),
    );

    var vocabulary = try Vocabulary.init(std.testing.allocator, &valid, 0);
    defer vocabulary.deinit();
    try vocabulary.setKernel(.ac_outputs);
    const matcher = &vocabulary.ac_matcher.?;
    matcher.failure[1] = 1;
    try std.testing.expectError(error.InvalidFailureLink, matcher.validate());
    matcher.failure[1] = 0;
    matcher.output_link[1] = 1;
    try std.testing.expectError(error.InvalidOutputLink, matcher.validate());
    matcher.output_link[1] = none;
    matcher.output_count[1] += 1;
    try std.testing.expectError(error.InvalidOutputCount, matcher.validate());
    matcher.output_count[1] -= 1;
    try matcher.validate();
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
