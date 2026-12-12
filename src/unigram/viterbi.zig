const std = @import("std");

const none = std.math.maxInt(u32);

pub const Entry = struct {
    bytes: []const u8,
    score: f64,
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

fn findEdge(nodes: []const TrieNode, edges: []const TrieEdge, node: u32, byte: u8) ?TrieEdge {
    var edge_index = nodes[node].first_edge;
    while (edge_index != none) {
        const edge = edges[edge_index];
        if (edge.byte == byte) return edge;
        edge_index = edge.next;
    }
    return null;
}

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
    nodes: []const TrieNode,
    edges: []const TrieEdge,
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
        errdefer allocator.free(owned_nodes);
        const owned_edges = try edges.toOwnedSlice(allocator);
        return .{
            .strings = strings,
            .offsets = offsets,
            .scores = scores,
            .nodes = owned_nodes,
            .edges = owned_edges,
            .unk_id = unk_id,
            .min_score = min_score,
            .max_piece_bytes = max_piece_bytes,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Vocabulary) void {
        self.allocator.free(self.edges);
        self.allocator.free(self.nodes);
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
            const edge = findEdge(self.nodes, self.edges, node_index, bytes[end]) orelse break;
            node_index = edge.target;
            end += 1;
            const token_id = self.nodes[node_index].terminal_id;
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

        const path = try allocator.alloc(PathNode, bytes.len + 1);
        defer allocator.free(path);
        for (path) |*node| {
            node.* = .{
                .score = -std.math.inf(f64),
                .predecessor = none,
                .token_id = none,
                .unknown = false,
            };
        }
        path[0].score = 0;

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

        if (path[bytes.len].predecessor == none) return error.NoViterbiPath;
        const arcs = try allocator.alloc(Arc, bytes.len);
        defer allocator.free(arcs);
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
