const std = @import("std");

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

const Automaton = struct {
    failure: []const u32,
    terminal_link: []const u32,

    fn init(
        allocator: std.mem.Allocator,
        linked_nodes: []const TrieNode,
        linked_edges: []const TrieEdge,
        trie: *const FinalizedTrie,
    ) !Automaton {
        std.debug.assert(linked_nodes.len > 0);
        std.debug.assert(linked_nodes.len == trie.nodes.len);

        const failure = try allocator.alloc(u32, linked_nodes.len);
        errdefer allocator.free(failure);
        const terminal_link = try allocator.alloc(u32, linked_nodes.len);
        errdefer allocator.free(terminal_link);
        const queue = try allocator.alloc(u32, linked_nodes.len);
        errdefer allocator.free(queue);
        @memset(failure, 0);
        @memset(terminal_link, none);

        // Breadth-first construction guarantees that every suffix state already
        // has its terminal link when a longer state refers to it.
        var head: usize = 0;
        var tail: usize = 1;
        queue[0] = 0;
        while (head < tail) {
            const node_index = queue[head];
            head += 1;
            var edge_index = linked_nodes[node_index].first_edge;
            var remaining_edges = linked_edges.len;
            while (edge_index != none) {
                if (remaining_edges == 0) return error.InvalidVocab;
                if (@as(usize, edge_index) >= linked_edges.len) {
                    return error.InvalidVocab;
                }
                if (tail == queue.len) return error.InvalidVocab;
                const edge = linked_edges[edge_index];
                if (@as(usize, edge.target) >= linked_nodes.len) {
                    return error.InvalidVocab;
                }
                queue[tail] = edge.target;
                tail += 1;

                if (node_index == 0) {
                    failure[edge.target] = 0;
                } else {
                    var failure_state = failure[node_index];
                    var resolved = false;
                    var remaining_nodes = linked_nodes.len;
                    while (remaining_nodes > 0) : (remaining_nodes -= 1) {
                        if (trie.findChild(failure_state, edge.byte, true)) |target| {
                            failure[edge.target] = target;
                            resolved = true;
                            break;
                        }
                        if (failure_state == 0) {
                            failure[edge.target] = 0;
                            resolved = true;
                            break;
                        }
                        failure_state = failure[failure_state];
                    }
                    if (!resolved) return error.InvalidVocab;
                }

                const suffix = failure[edge.target];
                terminal_link[edge.target] = if (trie.nodes[suffix].terminal_id != none)
                    suffix
                else
                    terminal_link[suffix];
                remaining_edges -= 1;
                edge_index = edge.next;
            }
        }
        if (tail != linked_nodes.len) return error.InvalidVocab;

        allocator.free(queue);
        return .{
            .failure = failure,
            .terminal_link = terminal_link,
        };
    }

    fn deinit(self: *Automaton, allocator: std.mem.Allocator) void {
        allocator.free(self.terminal_link);
        allocator.free(self.failure);
        self.* = undefined;
    }
};

fn relax(node: *PathNode, score: f64, start: usize, token_id: u32, unknown: bool) void {
    // Strict comparison is the tie-breaking rule: the path discovered first
    // remains installed when another path has exactly the same f64 score.
    if (score > node.score) {
        node.* = .{
            .score = score,
            .predecessor = @intCast(start),
            .token_id = token_id,
            .unknown = unknown,
        };
    }
}

pub const Vocabulary = struct {
    strings: []const u8,
    offsets: []const u32,
    scores: []const f64,
    trie: FinalizedTrie,
    automaton: Automaton,
    /// Diagnostic force-off switches; production defaults to every fast path.
    use_small_word_scratch: bool,
    use_root_index: bool,
    use_reverse_emit: bool,
    use_automaton: bool,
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
        const automaton = try Automaton.init(
            allocator,
            owned_nodes,
            linked_edges,
            &finalized_trie,
        );
        return .{
            .strings = strings,
            .offsets = offsets,
            .scores = scores,
            .trie = finalized_trie,
            .automaton = automaton,
            .use_small_word_scratch = true,
            .use_root_index = true,
            .use_reverse_emit = true,
            .use_automaton = true,
            .unk_id = unk_id,
            .min_score = min_score,
            .max_piece_bytes = max_piece_bytes,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Vocabulary) void {
        self.automaton.deinit(self.allocator);
        self.trie.deinit(self.allocator);
        self.allocator.free(self.scores);
        self.allocator.free(self.offsets);
        self.allocator.free(self.strings);
        self.* = undefined;
    }

    pub fn len(self: *const Vocabulary) u32 {
        return @intCast(self.scores.len);
    }

    pub fn string(self: *const Vocabulary, id: u32) []const u8 {
        std.debug.assert(id < self.len());
        const start = self.offsets[id];
        const end = self.offsets[@as(usize, id) + 1];
        std.debug.assert(start <= end);
        std.debug.assert(end <= self.strings.len);
        return self.strings[start..end];
    }

    fn findChild(self: *const Vocabulary, node: u32, byte: u8) ?u32 {
        return self.trie.findChild(node, byte, self.use_root_index);
    }

    fn advanceAutomaton(self: *const Vocabulary, state: u32, byte: u8) !u32 {
        std.debug.assert(@as(usize, state) < self.automaton.failure.len);
        var current = state;
        var remaining_nodes = self.automaton.failure.len;
        while (remaining_nodes > 0) : (remaining_nodes -= 1) {
            if (self.findChild(current, byte)) |next| return next;
            if (current == 0) return 0;
            current = self.automaton.failure[current];
        }
        return error.InvalidVocab;
    }

    fn enumerate(
        self: *const Vocabulary,
        bytes: []const u8,
        start: usize,
        scalar_len: usize,
        path: []PathNode,
    ) !bool {
        var node_index: u32 = 0;
        var end = start;
        var has_scalar_candidate = false;
        while (end < bytes.len) {
            if (end - start >= self.max_piece_bytes) break;
            node_index = self.findChild(node_index, bytes[end]) orelse break;
            end += 1;
            const token_id = self.trie.nodes[node_index].terminal_id;
            if (token_id != none) {
                const token_len = end - start;
                if (token_len == scalar_len) has_scalar_candidate = true;
                const score = path[start].score + self.scores[token_id];
                relax(&path[end], score, start, token_id, false);
            }
        }
        return has_scalar_candidate;
    }

    /// Runs deterministic f64 Viterbi over one already-pretokenized string.
    /// Unknown arcs cover exactly one scalar and are fused only at emission.
    pub fn encode(
        self: *const Vocabulary,
        allocator: std.mem.Allocator,
        bytes: []const u8,
        out: *std.ArrayList(u32),
    ) !void {
        if (bytes.len == 0) return;
        if (bytes.len > std.math.maxInt(u32)) return error.InputTooLong;
        if (!std.unicode.utf8ValidateSlice(bytes)) return error.InvalidUtf8;

        const stack_bytes_max = 64;
        var stack_path: [stack_bytes_max + 1]PathNode = undefined;
        const use_stack = self.use_small_word_scratch and bytes.len <= stack_bytes_max;
        const path = if (use_stack)
            stack_path[0 .. bytes.len + 1]
        else
            try allocator.alloc(PathNode, bytes.len + 1);
        defer if (!use_stack) allocator.free(path);
        for (path) |*node| {
            node.* = .{
                .score = -std.math.inf(f64),
                .predecessor = none,
                .token_id = none,
                .unknown = false,
            };
        }
        path[0].score = 0;

        if (self.use_automaton) {
            try self.relaxAutomaton(allocator, bytes, path);
        } else {
            try self.relaxTrie(bytes, path);
        }

        if (path[bytes.len].predecessor == none) return error.NoViterbiPath;
        if (self.use_reverse_emit) {
            return self.emitReverse(allocator, path, bytes.len, out);
        }
        return self.emitArcs(allocator, path, bytes, use_stack, out);
    }

    fn relaxTrie(self: *const Vocabulary, bytes: []const u8, path: []PathNode) !void {
        var start: usize = 0;
        while (start < bytes.len) {
            const scalar_len = std.unicode.utf8ByteSequenceLength(bytes[start]) catch {
                return error.InvalidUtf8;
            };
            if (scalar_len > bytes.len - start) return error.InvalidUtf8;
            if (path[start].score != -std.math.inf(f64)) {
                const has_scalar = try self.enumerate(bytes, start, scalar_len, path);
                if (!has_scalar) {
                    const end = start + scalar_len;
                    const arc_score = self.min_score - 10.0;
                    const unknown_score = path[start].score + arc_score;
                    relax(&path[end], unknown_score, start, self.unk_id, true);
                }
            }
            start += scalar_len;
        }
    }

    fn relaxAutomaton(
        self: *const Vocabulary,
        allocator: std.mem.Allocator,
        bytes: []const u8,
        path: []PathNode,
    ) !void {
        const piece_bytes = @min(@as(usize, self.max_piece_bytes), bytes.len);
        var stack_buckets: [64]CandidateBucket = undefined;
        var stack_candidates: [128]Candidate = undefined;
        var scanner = try CandidateScanner.init(
            allocator,
            piece_bytes,
            &stack_buckets,
            &stack_candidates,
        );
        defer scanner.deinit();

        var start: usize = 0;
        while (start < bytes.len) {
            const scalar_len = std.unicode.utf8ByteSequenceLength(bytes[start]) catch {
                return error.InvalidUtf8;
            };
            if (scalar_len > bytes.len - start) return error.InvalidUtf8;
            // This lookahead completes every terminal beginning at start. Each
            // bucket still receives its terminals in increasing end order.
            const scan_target = if (piece_bytes < bytes.len - start)
                start + piece_bytes
            else
                bytes.len;
            try scanner.scan(self, bytes, scan_target, start);

            if (path[start].score != -std.math.inf(f64)) {
                var has_scalar_candidate = false;
                var candidate_index = scanner.first(start);
                var remaining_candidates = scanner.candidate_count;
                while (candidate_index != no_candidate) {
                    if (remaining_candidates == 0) return error.InvalidVocab;
                    remaining_candidates -= 1;
                    const candidate = scanner.candidates[candidate_index];
                    const token_len = self.string(candidate.token_id).len;
                    const end = start + token_len;
                    std.debug.assert(end <= scan_target);
                    if (token_len == scalar_len) has_scalar_candidate = true;
                    const score = path[start].score + self.scores[candidate.token_id];
                    relax(&path[end], score, start, candidate.token_id, false);
                    candidate_index = candidate.next;
                }
                if (!has_scalar_candidate) {
                    const end = start + scalar_len;
                    const arc_score = self.min_score - 10.0;
                    const unknown_score = path[start].score + arc_score;
                    relax(&path[end], unknown_score, start, self.unk_id, true);
                }
            }

            scanner.clear(start);
            const next_start = start + scalar_len;
            var skipped = start + 1;
            while (skipped < next_start) : (skipped += 1) {
                scanner.clear(skipped);
            }
            start = next_start;
        }
    }

    /// Backtrack directly into the output and reverse one small id span. This
    /// avoids a second temporary allocation; adjacent unknown arcs still fuse.
    fn emitReverse(
        self: *const Vocabulary,
        allocator: std.mem.Allocator,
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
                if (!previous_unknown) try out.append(allocator, self.unk_id);
            } else {
                std.debug.assert(node.token_id < self.len());
                try out.append(allocator, node.token_id);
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
        allocator: std.mem.Allocator,
        path: []const PathNode,
        bytes: []const u8,
        use_stack: bool,
        out: *std.ArrayList(u32),
    ) !void {
        const stack_bytes_max = 64;
        var stack_arcs: [stack_bytes_max]Arc = undefined;
        const arcs = if (use_stack)
            stack_arcs[0..bytes.len]
        else
            try allocator.alloc(Arc, bytes.len);
        defer if (!use_stack) allocator.free(arcs);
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
                try out.append(allocator, self.unk_id);
                remaining -= 1;
                while (remaining > 0) {
                    if (!arcs[remaining - 1].unknown) break;
                    remaining -= 1;
                }
            } else {
                std.debug.assert(arc.token_id < self.len());
                try out.append(allocator, arc.token_id);
                remaining -= 1;
            }
        }
    }
};

const no_candidate = std.math.maxInt(usize);

const Candidate = struct {
    token_id: u32,
    next: usize,
};

const CandidateBucket = struct {
    owner: usize = no_candidate,
    head: usize = no_candidate,
    tail: usize = no_candidate,
};

// Only live matches occupy candidate nodes; consumed buckets recycle theirs.
// The ring covers one max-piece lookahead, so distinct live starts never alias.
const CandidateScanner = struct {
    buckets: []CandidateBucket,
    candidates: []Candidate,
    candidate_count: usize,
    free_head: usize,
    owns_buckets: bool,
    owns_candidates: bool,
    state: u32,
    scan_end: usize,
    allocator: std.mem.Allocator,

    fn init(
        allocator: std.mem.Allocator,
        window_size: usize,
        stack_buckets: []CandidateBucket,
        stack_candidates: []Candidate,
    ) !CandidateScanner {
        std.debug.assert(window_size > 0);
        std.debug.assert(stack_candidates.len > 0);
        const owns_buckets = window_size > stack_buckets.len;
        const buckets = if (owns_buckets)
            try allocator.alloc(CandidateBucket, window_size)
        else
            stack_buckets[0..window_size];
        for (buckets) |*bucket| bucket.* = .{};
        return .{
            .buckets = buckets,
            .candidates = stack_candidates,
            .candidate_count = 0,
            .free_head = no_candidate,
            .owns_buckets = owns_buckets,
            .owns_candidates = false,
            .state = 0,
            .scan_end = 0,
            .allocator = allocator,
        };
    }

    fn deinit(self: *CandidateScanner) void {
        if (self.owns_candidates) self.allocator.free(self.candidates);
        if (self.owns_buckets) self.allocator.free(self.buckets);
        self.* = undefined;
    }

    fn acquire(self: *CandidateScanner) !usize {
        if (self.free_head != no_candidate) {
            const index = self.free_head;
            self.free_head = self.candidates[index].next;
            return index;
        }
        if (self.candidate_count == self.candidates.len) {
            const new_capacity = std.math.mul(
                usize,
                self.candidates.len,
                2,
            ) catch return error.OutOfMemory;
            std.debug.assert(new_capacity > self.candidates.len);
            if (self.owns_candidates) {
                self.candidates = try self.allocator.realloc(
                    self.candidates,
                    new_capacity,
                );
            } else {
                const owned = try self.allocator.alloc(Candidate, new_capacity);
                @memcpy(
                    owned[0..self.candidate_count],
                    self.candidates[0..self.candidate_count],
                );
                self.candidates = owned;
                self.owns_candidates = true;
            }
        }
        const index = self.candidate_count;
        self.candidate_count += 1;
        return index;
    }

    fn append(self: *CandidateScanner, start: usize, token_id: u32) !void {
        const bucket = &self.buckets[start % self.buckets.len];
        if (bucket.owner != start) {
            std.debug.assert(bucket.owner == no_candidate);
            bucket.* = .{ .owner = start };
        }
        const index = try self.acquire();
        self.candidates[index] = .{
            .token_id = token_id,
            .next = no_candidate,
        };
        if (bucket.tail == no_candidate) {
            std.debug.assert(bucket.head == no_candidate);
            bucket.head = index;
        } else {
            self.candidates[bucket.tail].next = index;
        }
        bucket.tail = index;
    }

    fn first(self: *const CandidateScanner, start: usize) usize {
        const bucket = self.buckets[start % self.buckets.len];
        if (bucket.owner != start) return no_candidate;
        return bucket.head;
    }

    fn clear(self: *CandidateScanner, start: usize) void {
        const bucket = &self.buckets[start % self.buckets.len];
        if (bucket.owner != start) return;
        if (bucket.head != no_candidate) {
            std.debug.assert(bucket.tail != no_candidate);
            self.candidates[bucket.tail].next = self.free_head;
            self.free_head = bucket.head;
        }
        bucket.* = .{};
    }

    fn scan(
        self: *CandidateScanner,
        vocabulary: *const Vocabulary,
        bytes: []const u8,
        target: usize,
        current_start: usize,
    ) !void {
        std.debug.assert(target >= self.scan_end);
        std.debug.assert(target <= bytes.len);
        std.debug.assert(current_start <= target);
        while (self.scan_end < target) {
            const byte = bytes[self.scan_end];
            self.scan_end += 1;
            self.state = try vocabulary.advanceAutomaton(self.state, byte);

            var output = self.state;
            var remaining_outputs = vocabulary.trie.nodes.len;
            while (output != none) {
                if (remaining_outputs == 0) return error.InvalidVocab;
                remaining_outputs -= 1;
                const token_id = vocabulary.trie.nodes[output].terminal_id;
                if (token_id != none) {
                    const token_start = vocabulary.offsets[token_id];
                    const token_end = vocabulary.offsets[@as(usize, token_id) + 1];
                    const token_len = token_end - token_start;
                    std.debug.assert(token_len > 0);
                    std.debug.assert(token_len <= vocabulary.max_piece_bytes);
                    std.debug.assert(token_len <= self.scan_end);
                    const match_start = self.scan_end - token_len;
                    if (match_start >= current_start) {
                        std.debug.assert(match_start - current_start < self.buckets.len);
                        try self.append(match_start, token_id);
                    }
                }
                output = vocabulary.automaton.terminal_link[output];
            }
        }
    }
};

fn resetTestPath(path: []PathNode) void {
    for (path) |*node| {
        node.* = .{
            .score = -std.math.inf(f64),
            .predecessor = none,
            .token_id = none,
            .unknown = false,
        };
    }
    path[0].score = 0;
}

fn expectEqualPaths(expected: []const PathNode, actual: []const PathNode) !void {
    try std.testing.expectEqual(expected.len, actual.len);
    for (expected, actual) |expected_node, actual_node| {
        try std.testing.expectEqual(expected_node.score, actual_node.score);
        try std.testing.expectEqual(expected_node.predecessor, actual_node.predecessor);
        try std.testing.expectEqual(expected_node.token_id, actual_node.token_id);
        try std.testing.expectEqual(expected_node.unknown, actual_node.unknown);
    }
}

fn expectAutomatonCandidates(
    vocabulary: *const Vocabulary,
    bytes: []const u8,
) !void {
    std.debug.assert(bytes.len > 0);
    const piece_bytes = @min(@as(usize, vocabulary.max_piece_bytes), bytes.len);
    var stack_buckets: [8]CandidateBucket = undefined;
    var stack_candidates: [128]Candidate = undefined;
    var scanner = try CandidateScanner.init(
        std.testing.allocator,
        piece_bytes,
        &stack_buckets,
        &stack_candidates,
    );
    defer scanner.deinit();

    var start: usize = 0;
    while (start < bytes.len) {
        const scalar_len = try std.unicode.utf8ByteSequenceLength(bytes[start]);
        const scan_target = if (piece_bytes < bytes.len - start)
            start + piece_bytes
        else
            bytes.len;
        try scanner.scan(vocabulary, bytes, scan_target, start);

        // The reference order is increasing token end at this one start. The
        // scanner must reproduce every terminal, including dominated choices.
        var expected_ids: [8]u32 = undefined;
        var expected_count: usize = 0;
        var expected_has_scalar = false;
        var node_index: u32 = 0;
        var end = start;
        while (end < bytes.len) {
            if (end - start >= vocabulary.max_piece_bytes) break;
            node_index = vocabulary.findChild(node_index, bytes[end]) orelse break;
            end += 1;
            const token_id = vocabulary.trie.nodes[node_index].terminal_id;
            if (token_id != none) {
                std.debug.assert(expected_count < expected_ids.len);
                expected_ids[expected_count] = token_id;
                expected_count += 1;
                if (end - start == scalar_len) expected_has_scalar = true;
            }
        }

        var actual_count: usize = 0;
        var actual_has_scalar = false;
        var candidate_index = scanner.first(start);
        var remaining_candidates = scanner.candidate_count;
        while (candidate_index != no_candidate) {
            std.debug.assert(remaining_candidates > 0);
            remaining_candidates -= 1;
            const candidate = scanner.candidates[candidate_index];
            std.debug.assert(actual_count < expected_count);
            try std.testing.expectEqual(expected_ids[actual_count], candidate.token_id);
            if (vocabulary.string(candidate.token_id).len == scalar_len) {
                actual_has_scalar = true;
            }
            actual_count += 1;
            candidate_index = candidate.next;
        }
        try std.testing.expectEqual(expected_count, actual_count);
        try std.testing.expectEqual(expected_has_scalar, actual_has_scalar);

        scanner.clear(start);
        const next_start = start + scalar_len;
        var skipped = start + 1;
        while (skipped < next_start) : (skipped += 1) {
            scanner.clear(skipped);
        }
        start = next_start;
    }
}

test "automaton candidates and paths exhaustively match prefix enumeration" {
    // Overlapping ASCII pieces exercise failure links and equal-score paths;
    // multibyte pieces and absent scalars exercise boundary and unknown rules.
    const entries = [_]Entry{
        .{ .bytes = "<unk>", .score = 0 },
        .{ .bytes = "a", .score = -1 },
        .{ .bytes = "b", .score = -1 },
        .{ .bytes = "aa", .score = -2 },
        .{ .bytes = "ab", .score = -2 },
        .{ .bytes = "ba", .score = -2 },
        .{ .bytes = "bb", .score = -2 },
        .{ .bytes = "aaa", .score = -3 },
        .{ .bytes = "aab", .score = -3 },
        .{ .bytes = "aba", .score = -3 },
        .{ .bytes = "bab", .score = -3 },
        .{ .bytes = "bbbb", .score = -4 },
        .{ .bytes = "é", .score = -1 },
        .{ .bytes = "aé", .score = -2 },
        .{ .bytes = "éa", .score = -2 },
        .{ .bytes = "🤖a", .score = -2 },
        .{ .bytes = "a🤖", .score = -2 },
    };
    var vocabulary = try Vocabulary.init(std.testing.allocator, &entries, 0);
    defer vocabulary.deinit();
    const scalars = [_][]const u8{ "a", "b", "c", "é", "🤖" };

    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(std.testing.allocator);
    var expected_ids: std.ArrayList(u32) = .empty;
    defer expected_ids.deinit(std.testing.allocator);
    var actual_ids: std.ArrayList(u32) = .empty;
    defer actual_ids.deinit(std.testing.allocator);

    var scalar_count: usize = 1;
    while (scalar_count <= 4) : (scalar_count += 1) {
        var combination_count: usize = 1;
        for (0..scalar_count) |_| combination_count *= scalars.len;
        for (0..combination_count) |combination| {
            input.clearRetainingCapacity();
            var digits = combination;
            for (0..scalar_count) |_| {
                try input.appendSlice(std.testing.allocator, scalars[digits % scalars.len]);
                digits /= scalars.len;
            }

            try expectAutomatonCandidates(&vocabulary, input.items);
            var expected_storage: [17]PathNode = undefined;
            var actual_storage: [17]PathNode = undefined;
            const expected_path = expected_storage[0 .. input.items.len + 1];
            const actual_path = actual_storage[0 .. input.items.len + 1];
            resetTestPath(expected_path);
            resetTestPath(actual_path);
            try vocabulary.relaxTrie(input.items, expected_path);
            try vocabulary.relaxAutomaton(std.testing.allocator, input.items, actual_path);
            try expectEqualPaths(expected_path, actual_path);

            expected_ids.clearRetainingCapacity();
            actual_ids.clearRetainingCapacity();
            try vocabulary.emitReverse(
                std.testing.allocator,
                expected_path,
                input.items.len,
                &expected_ids,
            );
            try vocabulary.emitReverse(
                std.testing.allocator,
                actual_path,
                input.items.len,
                &actual_ids,
            );
            try std.testing.expectEqualSlices(u32, expected_ids.items, actual_ids.items);
        }
    }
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
