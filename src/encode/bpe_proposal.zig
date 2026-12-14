const std = @import("std");
const bpe = @import("bpe.zig");
const model_module = @import("../model/model.zig");
const pair_index_module = @import("../model/index.zig");

pub const no_id = std.math.maxInt(u32);
pub const pair_cache_capacity_default: usize = 16 * 1024;
pub const work_bytes_multiplier: usize = 4;
pub const work_bytes_bias: usize = 64;

pub const Kernel = enum {
    ranked,
    propose,
};

pub const PairCheck = enum {
    reencode,
    cached,
};

pub const RejectionReason = enum {
    no_terminal,
    incompatible_pair,
    work_limit,
};

pub const Stats = struct {
    attempted_pieces: u64 = 0,
    attempted_bytes: u64 = 0,
    accepted_pieces: u64 = 0,
    accepted_bytes: u64 = 0,
    fallback_pieces: u64 = 0,
    fallback_bytes: u64 = 0,
    proposed_ids: u64 = 0,
    boundary_checks: u64 = 0,
    trie_steps: u64 = 0,
    v0_checks: u64 = 0,
    v0_valid: u64 = 0,
    v0_invalid: u64 = 0,
    v1_accepted: u64 = 0,
    v2_hits: u64 = 0,
    v2_misses: u64 = 0,
    v2_valid_hits: u64 = 0,
    v2_invalid_hits: u64 = 0,
    no_terminal_rejections: u64 = 0,
    incompatible_pair_rejections: u64 = 0,
    work_limit_rejections: u64 = 0,
    rejection_byte_total: u64 = 0,
    final_byte_rejections: u64 = 0,

    pub fn reset(self: *Stats) void {
        self.* = .{};
    }
};

const Node = extern struct {
    edge_start: u32,
    edge_count: u32,
    terminal: u32,
};

const Edge = extern struct {
    child: u32,
    byte: u8,
    padding: [3]u8 = @splat(0),
};

const BuildNode = struct {
    first_edge: u32 = no_id,
    terminal: u32 = no_id,
    edge_count: u32 = 0,
};

const BuildEdge = struct {
    child: u32,
    byte: u8,
    next: u32,
};

const Candidate = struct {
    id: u32,
    len: u32,
};

const PairEntry = struct {
    key: u64 = 0,
    occupied: bool = false,
    compatible: bool = false,
};

comptime {
    std.debug.assert(@sizeOf(Node) == 12);
    std.debug.assert(@sizeOf(Edge) == 8);
    std.debug.assert(@sizeOf(PairEntry) == 16);
}

/// Immutable model-stage proposal tables. Only canonical ordinary tokens are
/// inserted, and external ids remain independent of merge ranks and trie nodes.
pub const Proposal = struct {
    allocator: std.mem.Allocator,
    nodes: []Node,
    edges: []Edge,
    root: [256]u32,
    canonical_count: u32,

    /// Returns null for model semantics outside the E4 proof. Concatenation,
    /// byte-atom identity, and exact rank lookup are checked against the loaded
    /// model rather than inferred from its name or grammar.
    pub fn build(
        allocator: std.mem.Allocator,
        model: anytype,
    ) !?Proposal {
        if (!eligible(model)) return null;

        var build_nodes: std.ArrayList(BuildNode) = .empty;
        defer build_nodes.deinit(allocator);
        var build_edges: std.ArrayList(BuildEdge) = .empty;
        defer build_edges.deinit(allocator);
        try build_nodes.append(allocator, .{});

        var oracle_scratch: bpe.Scratch = .{ .algorithm = .scan };
        defer oracle_scratch.deinit(allocator);
        var oracle_ids: std.ArrayList(u32) = .empty;
        defer oracle_ids.deinit(allocator);

        var canonical_count: u32 = 0;
        for (0..model.vocab_len) |id_usize| {
            const id: u32 = @intCast(id_usize);
            const surface = model.vocabString(id);
            if (!try isCanonical(model, &oracle_scratch, &oracle_ids, allocator, id, surface)) {
                continue;
            }
            canonical_count += 1;
            try insertCanonical(allocator, &build_nodes, &build_edges, surface, id);
        }

        const nodes = try allocator.alloc(Node, build_nodes.items.len);
        errdefer allocator.free(nodes);
        const edges = try allocator.alloc(Edge, build_edges.items.len);
        errdefer allocator.free(edges);
        const cursors = try allocator.alloc(u32, build_nodes.items.len);
        defer allocator.free(cursors);
        @memset(cursors, 0);

        var edge_start: u32 = 0;
        for (build_nodes.items, nodes) |source, *destination| {
            destination.* = .{
                .edge_start = edge_start,
                .edge_count = source.edge_count,
                .terminal = source.terminal,
            };
            edge_start += source.edge_count;
        }
        std.debug.assert(edge_start == build_edges.items.len);

        var root: [256]u32 = @splat(no_id);
        for (build_nodes.items, 0..) |source, node_index| {
            var edge_index = source.first_edge;
            var visited: u32 = 0;
            while (edge_index != no_id) : (visited += 1) {
                std.debug.assert(visited < source.edge_count);
                const edge = build_edges.items[edge_index];
                const destination_index = nodes[node_index].edge_start + cursors[node_index];
                edges[destination_index] = .{
                    .child = edge.child,
                    .byte = edge.byte,
                };
                cursors[node_index] += 1;
                if (node_index == 0) root[edge.byte] = edge.child;
                edge_index = edge.next;
            }
            std.debug.assert(visited == source.edge_count);
        }

        return .{
            .allocator = allocator,
            .nodes = nodes,
            .edges = edges,
            .root = root,
            .canonical_count = canonical_count,
        };
    }

    pub fn deinit(self: *Proposal) void {
        self.allocator.free(self.nodes);
        self.allocator.free(self.edges);
        self.* = undefined;
    }

    pub fn sharedByteCount(self: *const Proposal) usize {
        return self.nodes.len * @sizeOf(Node) +
            self.edges.len * @sizeOf(Edge) +
            @sizeOf(@TypeOf(self.root));
    }

    pub const EdgeView = struct {
        byte: u8,
        child: u32,
    };

    /// Read-only trie access lets E5 build AC overlays without changing the E4
    /// hot tables or duplicating canonical-surface certification.
    pub fn edgeAt(self: *const Proposal, node_index: u32, edge_index: u32) EdgeView {
        std.debug.assert(node_index < self.nodes.len);
        const node = self.nodes[node_index];
        std.debug.assert(edge_index < node.edge_count);
        const edge = self.edges[node.edge_start + edge_index];
        return .{ .byte = edge.byte, .child = edge.child };
    }

    pub fn terminalAt(self: *const Proposal, node_index: u32) u32 {
        std.debug.assert(node_index < self.nodes.len);
        return self.nodes[node_index].terminal;
    }

    pub fn transition(self: *const Proposal, node_index: u32, byte: u8) u32 {
        std.debug.assert(node_index < self.nodes.len);
        if (node_index == 0) return self.root[byte];
        return self.findEdge(node_index, byte);
    }

    /// Proposes and validates one finalized piece. A false return means that
    /// no candidate id was published; the caller must run ranked BPE exactly
    /// once on the original bytes. No repair or second speculation is done.
    pub fn tryEncode(
        self: *const Proposal,
        allocator: std.mem.Allocator,
        model: anytype,
        scratch: *Scratch,
        bytes: []const u8,
        out: *std.ArrayList(u32),
        pair_check: PairCheck,
        comptime output_reserved: bool,
    ) !bool {
        std.debug.assert(bytes.len > 0);
        std.debug.assert(self.nodes.len > 0);
        if (bytes.len > std.math.maxInt(u32)) return error.Unsupported;
        scratch.prepare(model, pair_check);
        scratch.candidate_ids.clearRetainingCapacity();
        try scratch.candidate_ids.ensureTotalCapacity(allocator, bytes.len);
        if (scratch.statistics) |stats| {
            stats.attempted_pieces += 1;
            stats.attempted_bytes += bytes.len;
        }

        const traversal_allowance = std.math.mul(
            usize,
            bytes.len,
            work_bytes_multiplier,
        ) catch return error.Unsupported;
        const default_work_limit = std.math.add(
            usize,
            traversal_allowance,
            work_bytes_bias,
        ) catch return error.Unsupported;
        const work_limit = scratch.work_limit_override orelse default_work_limit;
        var work_used: usize = 0;
        var cursor: usize = 0;
        var previous_id: u32 = no_id;
        while (cursor < bytes.len) {
            const candidate = self.longestTerminal(scratch, bytes, cursor, &work_used);
            if (work_used > work_limit) {
                const rejection_end = if (candidate) |token| cursor + token.len else cursor;
                return reject(scratch, bytes, .work_limit, cursor, rejection_end);
            }
            if (candidate == null) {
                return reject(scratch, bytes, .no_terminal, cursor, cursor);
            }
            const token = candidate.?;
            if (previous_id != no_id) {
                work_used += 1;
                if (work_used > work_limit) {
                    return reject(scratch, bytes, .work_limit, cursor, cursor + token.len);
                }
                if (scratch.statistics) |stats| stats.boundary_checks += 1;
                const compatible = try validatePair(
                    allocator,
                    model,
                    scratch,
                    previous_id,
                    token.id,
                    pair_check,
                );
                if (!compatible) {
                    return reject(
                        scratch,
                        bytes,
                        .incompatible_pair,
                        cursor,
                        cursor + token.len,
                    );
                }
            }
            scratch.candidate_ids.appendAssumeCapacity(token.id);
            cursor += token.len;
            previous_id = token.id;
        }
        std.debug.assert(cursor == bytes.len);

        if (output_reserved) {
            std.debug.assert(out.capacity - out.items.len >= scratch.candidate_ids.items.len);
            out.appendSliceAssumeCapacity(scratch.candidate_ids.items);
        } else {
            try out.appendSlice(allocator, scratch.candidate_ids.items);
        }
        if (scratch.statistics) |stats| {
            stats.accepted_pieces += 1;
            stats.accepted_bytes += bytes.len;
            stats.proposed_ids += scratch.candidate_ids.items.len;
        }
        return true;
    }

    /// Complete one finalized piece. The fallback calls the production ranked
    /// kernel directly, never the worker dispatch, so it cannot speculate again.
    pub fn encode(
        self: *const Proposal,
        allocator: std.mem.Allocator,
        model: anytype,
        scratch: *Scratch,
        ranked_scratch: *bpe.Scratch,
        bytes: []const u8,
        out: *std.ArrayList(u32),
        pair_check: PairCheck,
        comptime output_reserved: bool,
    ) !bool {
        const accepted = try self.tryEncode(
            allocator,
            model,
            scratch,
            bytes,
            out,
            pair_check,
            output_reserved,
        );
        if (accepted) return true;
        if (output_reserved) {
            try bpe.encodeReserved(allocator, model, ranked_scratch, bytes, out);
        } else {
            try bpe.encode(allocator, model, ranked_scratch, bytes, out);
        }
        return false;
    }

    fn longestTerminal(
        self: *const Proposal,
        scratch: *Scratch,
        bytes: []const u8,
        start: usize,
        work_used: *usize,
    ) ?Candidate {
        var best: ?Candidate = null;
        var node_index: u32 = 0;
        var cursor = start;
        while (cursor < bytes.len) {
            work_used.* += 1;
            if (scratch.statistics) |stats| stats.trie_steps += 1;
            const child = if (node_index == 0)
                self.root[bytes[cursor]]
            else
                self.findEdge(node_index, bytes[cursor]);
            if (child == no_id) break;
            node_index = child;
            cursor += 1;
            const terminal = self.nodes[node_index].terminal;
            if (terminal != no_id) {
                best = .{
                    .id = terminal,
                    .len = @intCast(cursor - start),
                };
            }
        }
        return best;
    }

    fn findEdge(self: *const Proposal, node_index: u32, byte: u8) u32 {
        const node = self.nodes[node_index];
        const node_edges = self.edges[node.edge_start..][0..node.edge_count];
        for (node_edges) |edge| {
            if (edge.byte == byte) return edge.child;
        }
        return no_id;
    }
};

pub const Scratch = struct {
    candidate_ids: std.ArrayList(u32) = .empty,
    oracle_ids: std.ArrayList(u32) = .empty,
    pair_bytes: std.ArrayList(u8) = .empty,
    oracle_scratch: bpe.Scratch = .{ .algorithm = .scan },
    pair_entries: []PairEntry = &.{},
    canonical_known: []u64 = &.{},
    canonical_values: []u64 = &.{},
    model_identity: ?*const anyopaque = null,
    pair_check: ?PairCheck = null,
    statistics: ?*Stats = null,
    work_limit_override: ?usize = null,

    pub fn initCache(self: *Scratch, allocator: std.mem.Allocator, capacity: usize) !void {
        std.debug.assert(capacity > 0);
        std.debug.assert(std.math.isPowerOfTwo(capacity));
        std.debug.assert(self.pair_entries.len == 0);
        const entries = try allocator.alloc(PairEntry, capacity);
        @memset(entries, .{});
        self.pair_entries = entries;
    }

    pub fn deinit(self: *Scratch, allocator: std.mem.Allocator) void {
        self.candidate_ids.deinit(allocator);
        self.oracle_ids.deinit(allocator);
        self.pair_bytes.deinit(allocator);
        self.oracle_scratch.deinit(allocator);
        if (self.pair_entries.len != 0) allocator.free(self.pair_entries);
        if (self.canonical_known.len != 0) allocator.free(self.canonical_known);
        if (self.canonical_values.len != 0) allocator.free(self.canonical_values);
        self.* = undefined;
    }

    pub fn clearPairCache(self: *Scratch) void {
        if (self.pair_entries.len != 0) @memset(self.pair_entries, .{});
        if (self.canonical_known.len != 0) @memset(self.canonical_known, 0);
        if (self.canonical_values.len != 0) @memset(self.canonical_values, 0);
        self.model_identity = null;
        self.pair_check = null;
    }

    pub fn workerByteCount(self: *const Scratch) usize {
        return self.candidate_ids.capacity * @sizeOf(u32) +
            self.oracle_ids.capacity * @sizeOf(u32) +
            self.pair_bytes.capacity +
            self.pair_entries.len * @sizeOf(PairEntry);
    }

    fn prepare(self: *Scratch, model: anytype, pair_check: PairCheck) void {
        const identity: *const anyopaque = @ptrCast(model);
        if (self.model_identity != identity or self.pair_check != pair_check) {
            self.clearPairCache();
            self.model_identity = identity;
            self.pair_check = pair_check;
        }
    }
};

/// E5 hook: exact ordered-pair compatibility over one finalized model-stage
/// pair. It performs no splitting, normalization, added-token handling, or
/// whole-piece speculation. Cached mode still resolves unknown entries with R.
pub fn pairCompatible(
    allocator: std.mem.Allocator,
    model: anytype,
    scratch: *Scratch,
    left_id: u32,
    right_id: u32,
    pair_check: PairCheck,
) !bool {
    std.debug.assert(left_id < model.vocab_len);
    std.debug.assert(right_id < model.vocab_len);
    scratch.prepare(model, pair_check);
    if (pair_check == .cached) {
        // The bitmap is only a boundary theorem for canonical operands. The
        // public E5 hook accepts arbitrary external IDs, so certify them before
        // allowing V1 to short-circuit the ground-truth re-encode.
        if (!try canonicalForValidation(allocator, model, scratch, left_id)) return false;
        if (!try canonicalForValidation(allocator, model, scratch, right_id)) return false;
    }
    return validatePair(allocator, model, scratch, left_id, right_id, pair_check);
}

fn canonicalForValidation(
    allocator: std.mem.Allocator,
    model: anytype,
    scratch: *Scratch,
    id: u32,
) !bool {
    const word_count = (@as(usize, model.vocab_len) + 63) / 64;
    if (scratch.canonical_known.len < word_count) {
        const known = try allocator.alloc(u64, word_count);
        errdefer allocator.free(known);
        const values = try allocator.alloc(u64, word_count);
        errdefer allocator.free(values);
        @memset(known, 0);
        @memset(values, 0);
        if (scratch.canonical_known.len != 0) allocator.free(scratch.canonical_known);
        if (scratch.canonical_values.len != 0) allocator.free(scratch.canonical_values);
        scratch.canonical_known = known;
        scratch.canonical_values = values;
    }
    const word_index = @as(usize, id) >> 6;
    const bit_index: u6 = @intCast(id & 63);
    const mask = @as(u64, 1) << bit_index;
    if ((scratch.canonical_known[word_index] & mask) != 0) {
        return (scratch.canonical_values[word_index] & mask) != 0;
    }

    scratch.oracle_ids.clearRetainingCapacity();
    try bpe.encodeRanked(
        allocator,
        model,
        &scratch.oracle_scratch,
        model.vocabString(id),
        &scratch.oracle_ids,
    );
    const canonical = scratch.oracle_ids.items.len == 1 and
        scratch.oracle_ids.items[0] == id;
    scratch.canonical_known[word_index] |= mask;
    if (canonical) scratch.canonical_values[word_index] |= mask;
    return canonical;
}

/// The checklist is deliberately model-local. Upstream split/normalization
/// boundaries remain outside this module and can never be certified by V0/V1/V2.
pub fn eligible(model: anytype) bool {
    if (model.ignore_merges) return false;
    for (0..model.vocab_len) |id_usize| {
        if (model.vocabString(@intCast(id_usize)).len == 0) return false;
    }
    for (0..256) |byte_index| {
        const id = model.byte_to_id[byte_index];
        if (id >= model.vocab_len) return false;
        const surface = model.vocabString(id);
        if (surface.len != 1) return false;
        if (surface[0] != byte_index) return false;
    }
    for (model.merges, 0..) |merge, rank| {
        const left = model.vocabString(merge.left_id);
        const right = model.vocabString(merge.right_id);
        const result = model.vocabString(merge.result_id);
        if (left.len == 0 or right.len == 0 or result.len == 0) return false;
        if (!pair_index_module.eqlConcat(result, left, right)) return false;
        if (model.pair_rank.rankUnfiltered(merge.left_id, merge.right_id) != rank) {
            return false;
        }
    }
    return true;
}

fn isCanonical(
    model: anytype,
    scratch: *bpe.Scratch,
    ids: *std.ArrayList(u32),
    allocator: std.mem.Allocator,
    id: u32,
    surface: []const u8,
) !bool {
    std.debug.assert(surface.len > 0);
    if (surface.len == 1) return true;
    ids.clearRetainingCapacity();
    try bpe.encodeRanked(allocator, model, scratch, surface, ids);
    return ids.items.len == 1 and ids.items[0] == id;
}

fn insertCanonical(
    allocator: std.mem.Allocator,
    nodes: *std.ArrayList(BuildNode),
    edges: *std.ArrayList(BuildEdge),
    surface: []const u8,
    id: u32,
) !void {
    std.debug.assert(surface.len > 0);
    var node_index: u32 = 0;
    for (surface) |byte| {
        var previous_edge: u32 = no_id;
        var edge_index = nodes.items[node_index].first_edge;
        while (edge_index != no_id) {
            const edge = edges.items[edge_index];
            if (edge.byte == byte) break;
            previous_edge = edge_index;
            edge_index = edge.next;
        }
        if (edge_index == no_id) {
            if (nodes.items.len == no_id or edges.items.len == no_id) {
                return error.Unsupported;
            }
            const child: u32 = @intCast(nodes.items.len);
            try nodes.append(allocator, .{});
            const new_edge_index: u32 = @intCast(edges.items.len);
            try edges.append(allocator, .{
                .child = child,
                .byte = byte,
                .next = no_id,
            });
            if (previous_edge == no_id) {
                nodes.items[node_index].first_edge = new_edge_index;
            } else {
                edges.items[previous_edge].next = new_edge_index;
            }
            nodes.items[node_index].edge_count += 1;
            edge_index = new_edge_index;
        }
        node_index = edges.items[edge_index].child;
    }
    std.debug.assert(nodes.items[node_index].terminal == no_id);
    nodes.items[node_index].terminal = id;
}

fn validatePair(
    allocator: std.mem.Allocator,
    model: anytype,
    scratch: *Scratch,
    left_id: u32,
    right_id: u32,
    pair_check: PairCheck,
) !bool {
    switch (pair_check) {
        .reencode => return oraclePair(allocator, model, scratch, left_id, right_id),
        .cached => {
            const left = model.vocabString(left_id);
            const right = model.vocabString(right_id);
            if (!model.boundary_bitmap.mayMerge(left[left.len - 1], right[0])) {
                if (scratch.statistics) |stats| stats.v1_accepted += 1;
                return true;
            }

            if (scratch.pair_entries.len == 0) {
                return oraclePair(allocator, model, scratch, left_id, right_id);
            }
            const key = (@as(u64, left_id) << 32) | right_id;
            const mask = scratch.pair_entries.len - 1;
            const slot: usize = @intCast(hashPair(key) & mask);
            const entry = &scratch.pair_entries[slot];
            if (entry.occupied and entry.key == key) {
                if (scratch.statistics) |stats| {
                    stats.v2_hits += 1;
                    if (entry.compatible) {
                        stats.v2_valid_hits += 1;
                    } else {
                        stats.v2_invalid_hits += 1;
                    }
                }
                return entry.compatible;
            }
            if (scratch.statistics) |stats| stats.v2_misses += 1;
            const compatible = try oraclePair(allocator, model, scratch, left_id, right_id);
            entry.* = .{
                .key = key,
                .occupied = true,
                .compatible = compatible,
            };
            return compatible;
        },
    }
}

fn oraclePair(
    allocator: std.mem.Allocator,
    model: anytype,
    scratch: *Scratch,
    left_id: u32,
    right_id: u32,
) !bool {
    const left = model.vocabString(left_id);
    const right = model.vocabString(right_id);
    const pair_len = try std.math.add(usize, left.len, right.len);
    try scratch.pair_bytes.resize(allocator, pair_len);
    @memcpy(scratch.pair_bytes.items[0..left.len], left);
    @memcpy(scratch.pair_bytes.items[left.len..], right);
    scratch.oracle_ids.clearRetainingCapacity();
    try bpe.encodeRanked(
        allocator,
        model,
        &scratch.oracle_scratch,
        scratch.pair_bytes.items,
        &scratch.oracle_ids,
    );
    if (scratch.statistics) |stats| stats.v0_checks += 1;
    const compatible = scratch.oracle_ids.items.len == 2 and
        scratch.oracle_ids.items[0] == left_id and
        scratch.oracle_ids.items[1] == right_id;
    if (scratch.statistics) |stats| {
        if (compatible) {
            stats.v0_valid += 1;
        } else {
            stats.v0_invalid += 1;
        }
    }
    return compatible;
}

fn reject(
    scratch: *Scratch,
    bytes: []const u8,
    reason: RejectionReason,
    position: usize,
    end_position: usize,
) bool {
    if (scratch.statistics) |stats| {
        stats.fallback_pieces += 1;
        stats.fallback_bytes += bytes.len;
        stats.rejection_byte_total += position;
        if (end_position == bytes.len) stats.final_byte_rejections += 1;
        switch (reason) {
            .no_terminal => stats.no_terminal_rejections += 1,
            .incompatible_pair => stats.incompatible_pair_rejections += 1,
            .work_limit => stats.work_limit_rejections += 1,
        }
    }
    return false;
}

fn hashPair(key: u64) u64 {
    var value = key;
    value ^= value >> 30;
    value *%= 0xbf58476d1ce4e5b9;
    value ^= value >> 27;
    value *%= 0x94d049bb133111eb;
    return value ^ (value >> 31);
}

test "E4 minimal crossing-rank counterexample rejects greedy ab plus c" {
    // b+c outranks a+b. Although ab+c is not itself a merge, the earlier b+c
    // operation crosses the proposed boundary, so only [a,bc] is correct.
    const allocator = std.testing.allocator;
    const pieces = [_][]const u8{ "bc", "ab", "abc" };
    const merges = [_]model_module.Merge{
        .{ .left_id = 'b', .right_id = 'c', .result_id = 256 },
        .{ .left_id = 'a', .right_id = 'b', .result_id = 257 },
    };
    const model = try createTestModel(allocator, &pieces, &merges, false);
    defer model.deinit();
    try std.testing.expectEqual(no_id, model.pair_rank.rankUnfiltered(257, 'c'));
    var proposal = (try Proposal.build(allocator, model)).?;
    defer proposal.deinit();
    try std.testing.expectEqual(@as(u32, 258), proposal.canonical_count);

    for ([_]PairCheck{ .reencode, .cached }) |pair_check| {
        var scratch: Scratch = .{};
        defer scratch.deinit(allocator);
        try scratch.initCache(allocator, 1);
        var stats: Stats = .{};
        scratch.statistics = &stats;
        var ranked_scratch: bpe.Scratch = .{};
        defer ranked_scratch.deinit(allocator);
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(allocator);
        const accepted = try proposal.encode(
            allocator,
            model,
            &scratch,
            &ranked_scratch,
            "abc",
            &ids,
            pair_check,
            false,
        );
        try std.testing.expect(!accepted);
        try std.testing.expectEqualSlices(u32, &.{ 'a', 256 }, ids.items);
        try std.testing.expectEqual(@as(u64, 1), stats.final_byte_rejections);
    }
}

test "E4 intermediate symbol still rejects missing final-byte merge" {
    // b+c, bc+d, and a+bc apply in that order. Greedy longest match proposes
    // [abc,d], but the intermediate bc+d crosses its c|d boundary. No direct
    // c+d merge exists, so an immediate-pair-only check would be unsound.
    const allocator = std.testing.allocator;
    const pieces = [_][]const u8{ "bc", "bcd", "abc" };
    const merges = [_]model_module.Merge{
        .{ .left_id = 'b', .right_id = 'c', .result_id = 256 },
        .{ .left_id = 256, .right_id = 'd', .result_id = 257 },
        .{ .left_id = 'a', .right_id = 256, .result_id = 258 },
    };
    const model = try createTestModel(allocator, &pieces, &merges, false);
    defer model.deinit();
    try std.testing.expectEqual(no_id, model.pair_rank.rankUnfiltered('c', 'd'));
    var proposal = (try Proposal.build(allocator, model)).?;
    defer proposal.deinit();
    for ([_]PairCheck{ .reencode, .cached }) |pair_check| {
        var scratch: Scratch = .{};
        defer scratch.deinit(allocator);
        try scratch.initCache(allocator, 1);
        var ranked_scratch: bpe.Scratch = .{};
        defer ranked_scratch.deinit(allocator);
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(allocator);
        const accepted = try proposal.encode(
            allocator,
            model,
            &scratch,
            &ranked_scratch,
            "abcd",
            &ids,
            pair_check,
            false,
        );
        try std.testing.expect(!accepted);
        try std.testing.expectEqualSlices(u32, &.{ 'a', 257 }, ids.items);
    }
}

test "E4 public V1 path rejects noncanonical operands" {
    const allocator = std.testing.allocator;
    const pieces = [_][]const u8{ "bc", "ab", "abc" };
    const merges = [_]model_module.Merge{
        .{ .left_id = 'b', .right_id = 'c', .result_id = 256 },
        .{ .left_id = 'a', .right_id = 'b', .result_id = 257 },
    };
    const model = try createTestModel(allocator, &pieces, &merges, false);
    defer model.deinit();
    var ranked_scratch: bpe.Scratch = .{};
    defer ranked_scratch.deinit(allocator);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(allocator);
    try bpe.encodeRanked(allocator, model, &ranked_scratch, "abc", &ids);
    try std.testing.expectEqualSlices(u32, &.{ 'a', 256 }, ids.items);
    var scratch: Scratch = .{};
    defer scratch.deinit(allocator);
    try scratch.initCache(allocator, 1);
    // c+x has no merge adjacency, but abc is not canonical. V1 must not turn
    // that absent adjacency into acceptance of a noncanonical operand.
    try std.testing.expect(!try pairCompatible(
        allocator,
        model,
        &scratch,
        258,
        'x',
        .cached,
    ));
}

test "E4 adjacency absence accepts only an exact canonical segmentation" {
    const allocator = std.testing.allocator;
    const pieces = [_][]const u8{"ab"};
    const merges = [_]model_module.Merge{
        .{ .left_id = 'a', .right_id = 'b', .result_id = 256 },
    };
    const model = try createTestModel(allocator, &pieces, &merges, false);
    defer model.deinit();
    var proposal = (try Proposal.build(allocator, model)).?;
    defer proposal.deinit();
    var scratch: Scratch = .{};
    defer scratch.deinit(allocator);
    try scratch.initCache(allocator, 1);
    var stats: Stats = .{};
    scratch.statistics = &stats;
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(allocator);
    const accepted = try proposal.tryEncode(
        allocator,
        model,
        &scratch,
        "abc",
        &ids,
        .cached,
        false,
    );
    try std.testing.expect(accepted);
    try std.testing.expectEqualSlices(u32, &.{ 256, 'c' }, ids.items);
    try std.testing.expectEqual(@as(u64, 1), stats.v1_accepted);
    try std.testing.expectEqual(@as(u64, 0), stats.v0_checks);
}

test "E4 work exhaustion performs one exact ranked fallback" {
    const allocator = std.testing.allocator;
    const pieces = [_][]const u8{"ab"};
    const merges = [_]model_module.Merge{
        .{ .left_id = 'a', .right_id = 'b', .result_id = 256 },
    };
    const model = try createTestModel(allocator, &pieces, &merges, false);
    defer model.deinit();
    var proposal = (try Proposal.build(allocator, model)).?;
    defer proposal.deinit();
    var scratch: Scratch = .{ .work_limit_override = 1 };
    defer scratch.deinit(allocator);
    try scratch.initCache(allocator, 1);
    var proposal_stats: Stats = .{};
    scratch.statistics = &proposal_stats;
    var ranked_scratch: bpe.Scratch = .{};
    defer ranked_scratch.deinit(allocator);
    var ranked_stats: bpe.Stats = .{};
    ranked_scratch.statistics = &ranked_stats;
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(allocator);
    try ids.append(allocator, 0xdeadbeef);
    const accepted = try proposal.encode(
        allocator,
        model,
        &scratch,
        &ranked_scratch,
        "abc",
        &ids,
        .cached,
        false,
    );
    try std.testing.expect(!accepted);
    try std.testing.expectEqualSlices(u32, &.{ 0xdeadbeef, 256, 'c' }, ids.items);
    try std.testing.expectEqual(@as(u64, 1), proposal_stats.work_limit_rejections);
    try std.testing.expectEqual(@as(u64, 1), proposal_stats.fallback_pieces);
    try std.testing.expectEqual(@as(u64, 1), ranked_stats.pre_token_count);
}

test "E4 ignore-merges and nonconcatenative models stay ineligible" {
    const allocator = std.testing.allocator;
    const ignored = try createTestModel(allocator, &.{}, &.{}, true);
    defer ignored.deinit();
    try std.testing.expect(!eligible(ignored));
    try std.testing.expect((try Proposal.build(allocator, ignored)) == null);

    const pieces = [_][]const u8{"ab"};
    const merges = [_]model_module.Merge{
        .{ .left_id = 'a', .right_id = 'b', .result_id = 256 },
    };
    const nonconcat = try createTestModel(allocator, &pieces, &merges, false);
    defer nonconcat.deinit();
    @constCast(nonconcat.vocab_strings)[nonconcat.vocab_offsets[256]] = 'x';
    try std.testing.expect(!eligible(nonconcat));
    try std.testing.expect((try Proposal.build(allocator, nonconcat)) == null);

    const wrong_atom = try createTestModel(allocator, &.{}, &.{}, false);
    defer wrong_atom.deinit();
    wrong_atom.byte_to_id['a'] = wrong_atom.byte_to_id['b'];
    try std.testing.expect(!eligible(wrong_atom));
    try std.testing.expect((try Proposal.build(allocator, wrong_atom)) == null);
}

const ToyRule = struct {
    left: []const u8,
    right: []const u8,
};

const ToySymbol = struct {
    bytes: [16]u8 = @splat(0),
    len: u8,

    fn init(bytes: []const u8) ToySymbol {
        std.debug.assert(bytes.len > 0);
        std.debug.assert(bytes.len <= 16);
        var result: ToySymbol = .{ .len = @intCast(bytes.len) };
        @memcpy(result.bytes[0..bytes.len], bytes);
        return result;
    }

    fn slice(self: *const ToySymbol) []const u8 {
        return self.bytes[0..self.len];
    }
};

fn toyRanked(
    text: []const u8,
    rules: []const ToyRule,
    storage: *[16]ToySymbol,
) []const ToySymbol {
    std.debug.assert(text.len > 0);
    std.debug.assert(text.len <= storage.len);
    var count = text.len;
    for (text, 0..) |byte, index| storage[index] = ToySymbol.init(&.{byte});
    while (count > 1) {
        var best_rank: usize = no_id;
        var best_index: usize = 0;
        for (0..count - 1) |index| {
            for (rules, 0..) |rule, rank| {
                if (rank >= best_rank) continue;
                if (!std.mem.eql(u8, storage[index].slice(), rule.left)) continue;
                if (!std.mem.eql(u8, storage[index + 1].slice(), rule.right)) continue;
                best_rank = rank;
                best_index = index;
            }
        }
        if (best_rank == no_id) break;
        var merged_bytes: [32]u8 = undefined;
        const left = storage[best_index].slice();
        const right = storage[best_index + 1].slice();
        @memcpy(merged_bytes[0..left.len], left);
        @memcpy(merged_bytes[left.len..][0..right.len], right);
        storage[best_index] = ToySymbol.init(merged_bytes[0 .. left.len + right.len]);
        std.mem.copyForwards(
            ToySymbol,
            storage[best_index + 1 .. count - 1],
            storage[best_index + 2 .. count],
        );
        count -= 1;
    }
    return storage[0..count];
}

fn toyPartsEqual(left: []const ToySymbol, right: []const ToySymbol) bool {
    if (left.len != right.len) return false;
    for (left, right) |a, b| {
        if (!std.mem.eql(u8, a.slice(), b.slice())) return false;
    }
    return true;
}

fn toyPairwise(parts: []const ToySymbol, rules: []const ToyRule) bool {
    var storage: [16]ToySymbol = undefined;
    for (parts) |*part| {
        const ranked = toyRanked(part.slice(), rules, &storage);
        if (ranked.len != 1) return false;
        if (!std.mem.eql(u8, ranked[0].slice(), part.slice())) return false;
    }
    for (0..parts.len - 1) |index| {
        var text: [32]u8 = undefined;
        const left = parts[index].slice();
        const right = parts[index + 1].slice();
        @memcpy(text[0..left.len], left);
        @memcpy(text[left.len..][0..right.len], right);
        const ranked = toyRanked(text[0 .. left.len + right.len], rules, &storage);
        if (ranked.len != 2) return false;
        if (!std.mem.eql(u8, ranked[0].slice(), left)) return false;
        if (!std.mem.eql(u8, ranked[1].slice(), right)) return false;
    }
    return true;
}

fn toySegmentationIsExact(parts: []const ToySymbol, rules: []const ToyRule) bool {
    var text: [32]u8 = undefined;
    var text_len: usize = 0;
    for (parts) |*part| {
        const bytes = part.slice();
        @memcpy(text[text_len..][0..bytes.len], bytes);
        text_len += bytes.len;
    }
    var storage: [16]ToySymbol = undefined;
    return toyPartsEqual(toyRanked(text[0..text_len], rules, &storage), parts);
}

test "E4 appendix B exhaustive pairwise premise and non-rank id differential" {
    // This ports Appendix B's 24 rule orders and 4,680 segmentations per order,
    // then exercises the actual trie/validators with reversed external ids.
    const allocator = std.testing.allocator;
    const atoms = [_][]const u8{ "a", "b" };
    const pairs = [_][2][]const u8{
        .{ "a", "a" },
        .{ "a", "b" },
        .{ "b", "a" },
        .{ "b", "b" },
    };
    const tokens = [_][]const u8{ "a", "b", "aa", "ab", "ba", "bb", "aba", "baab" };
    const extra_pieces = [_][]const u8{ "aa", "ab", "ba", "bb", "aba", "baab" };
    var checks: u32 = 0;
    var accepted_proposals: u32 = 0;
    var rejected_proposals: u32 = 0;

    for (0..256) |order_code| {
        var order: [4]u8 = undefined;
        var remaining = order_code;
        var distinct = true;
        for (0..4) |index| {
            order[index] = @intCast(remaining & 3);
            remaining >>= 2;
            for (0..index) |previous| {
                if (order[previous] == order[index]) distinct = false;
            }
        }
        if (!distinct) continue;

        var rules: [7]ToyRule = undefined;
        var merges: [7]model_module.Merge = undefined;
        for (order, 0..) |pair_index, rank| {
            const pair = pairs[pair_index];
            rules[rank] = .{ .left = pair[0], .right = pair[1] };
            const left_id: u32 = pair[0][0];
            const right_id: u32 = pair[1][0];
            merges[rank] = .{
                .left_id = left_id,
                .right_id = right_id,
                .result_id = 256 + @as(u32, pair_index),
            };
        }
        rules[4] = .{ .left = "ab", .right = "a" };
        rules[5] = .{ .left = "a", .right = "ba" };
        rules[6] = .{ .left = "ba", .right = "ab" };
        merges[4] = .{ .left_id = 257, .right_id = 'a', .result_id = 260 };
        merges[5] = .{ .left_id = 'a', .right_id = 258, .result_id = 260 };
        merges[6] = .{ .left_id = 258, .right_id = 257, .result_id = 261 };

        var parts: [4]ToySymbol = undefined;
        for (1..5) |width| {
            var combination_count: usize = 1;
            for (0..width) |_| combination_count *= tokens.len;
            for (0..combination_count) |combination_code| {
                var code = combination_code;
                var text: [32]u8 = undefined;
                var text_len: usize = 0;
                for (0..width) |index| {
                    const token = tokens[code % tokens.len];
                    code /= tokens.len;
                    parts[index] = ToySymbol.init(token);
                    @memcpy(text[text_len..][0..token.len], token);
                    text_len += token.len;
                }
                const exact = toySegmentationIsExact(parts[0..width], &rules);
                try std.testing.expectEqual(exact, toyPairwise(parts[0..width], &rules));
                checks += 1;
            }
        }

        const base_model = try createTestModel(allocator, &extra_pieces, &merges, false);
        defer base_model.deinit();
        const model = try createReversedIdModel(allocator, base_model);
        defer model.deinit();
        var proposal = (try Proposal.build(allocator, model)).?;
        defer proposal.deinit();
        var scratch: Scratch = .{};
        defer scratch.deinit(allocator);
        try scratch.initCache(allocator, 1);
        var oracle_scratch: bpe.Scratch = .{};
        defer oracle_scratch.deinit(allocator);
        var expected: std.ArrayList(u32) = .empty;
        defer expected.deinit(allocator);
        var actual: std.ArrayList(u32) = .empty;
        defer actual.deinit(allocator);

        for ([_]PairCheck{ .reencode, .cached }) |pair_check| {
            for (1..6) |width| {
                const combination_count = @as(usize, 1) << @intCast(width);
                for (0..combination_count) |combination_code| {
                    var bytes: [5]u8 = undefined;
                    for (0..width) |index| {
                        const shift: u6 = @intCast(index);
                        bytes[index] = atoms[(combination_code >> shift) & 1][0];
                    }
                    const input = bytes[0..width];
                    expected.clearRetainingCapacity();
                    try bpe.encodeRanked(allocator, model, &oracle_scratch, input, &expected);
                    actual.clearRetainingCapacity();
                    const accepted = try proposal.tryEncode(
                        allocator,
                        model,
                        &scratch,
                        input,
                        &actual,
                        pair_check,
                        false,
                    );
                    if (accepted) {
                        accepted_proposals += 1;
                        try std.testing.expectEqualSlices(u32, expected.items, actual.items);
                    } else {
                        rejected_proposals += 1;
                        try std.testing.expectEqual(@as(usize, 0), actual.items.len);
                    }
                }
            }
        }
    }
    try std.testing.expectEqual(@as(u32, 112320), checks);
    try std.testing.expect(accepted_proposals > 0);
    try std.testing.expect(rejected_proposals > 0);
}

fn createReversedIdModel(
    allocator: std.mem.Allocator,
    base: *const model_module.Model,
) !*model_module.Model {
    const count: u32 = base.vocab_len;
    var pool_size: usize = 0;
    for (0..count) |id| pool_size += base.vocabString(@intCast(id)).len;
    const pool = try allocator.alloc(u8, pool_size);
    errdefer allocator.free(pool);
    const offsets = try allocator.alloc(u32, @as(usize, count) + 1);
    errdefer allocator.free(offsets);
    const merges = try allocator.alloc(model_module.Merge, base.merges.len);
    errdefer allocator.free(merges);
    const added = try allocator.alloc(model_module.AddedToken, 0);
    errdefer allocator.free(added);

    var pool_offset: usize = 0;
    var byte_to_id: [256]u32 = undefined;
    for (0..count) |external_id| {
        const internal_id = count - 1 - @as(u32, @intCast(external_id));
        const surface = base.vocabString(internal_id);
        offsets[external_id] = @intCast(pool_offset);
        @memcpy(pool[pool_offset..][0..surface.len], surface);
        pool_offset += surface.len;
        if (surface.len == 1) byte_to_id[surface[0]] = @intCast(external_id);
    }
    offsets[count] = @intCast(pool_offset);
    for (base.merges, 0..) |merge, rank| {
        merges[rank] = .{
            .left_id = count - 1 - merge.left_id,
            .right_id = count - 1 - merge.right_id,
            .result_id = count - 1 - merge.result_id,
        };
    }
    return model_module.Model.createOwned(allocator, .{
        .vocab_strings = pool,
        .vocab_offsets = offsets,
        .merges = merges,
        .byte_to_id = byte_to_id,
        .added = added,
        .unicode_version = model_module.default_unicode_version,
    });
}

fn createTestModel(
    allocator: std.mem.Allocator,
    extra_pieces: []const []const u8,
    merges: []const model_module.Merge,
    ignore_merges: bool,
) !*model_module.Model {
    const vocab_count = 256 + extra_pieces.len;
    var pool_size: usize = 256;
    for (extra_pieces) |piece| pool_size += piece.len;
    const pool = try allocator.alloc(u8, pool_size);
    errdefer allocator.free(pool);
    const offsets = try allocator.alloc(u32, vocab_count + 1);
    errdefer allocator.free(offsets);
    const owned_merges = try allocator.dupe(model_module.Merge, merges);
    errdefer allocator.free(owned_merges);
    const added = try allocator.alloc(model_module.AddedToken, 0);
    errdefer allocator.free(added);

    var byte_to_id: [256]u32 = undefined;
    var pool_offset: usize = 256;
    for (0..256) |byte_index| {
        pool[byte_index] = @intCast(byte_index);
        offsets[byte_index] = @intCast(byte_index);
        byte_to_id[byte_index] = @intCast(byte_index);
    }
    for (extra_pieces, 0..) |piece, piece_index| {
        offsets[256 + piece_index] = @intCast(pool_offset);
        @memcpy(pool[pool_offset..][0..piece.len], piece);
        pool_offset += piece.len;
    }
    offsets[vocab_count] = @intCast(pool_offset);
    return model_module.Model.createOwned(allocator, .{
        .vocab_strings = pool,
        .vocab_offsets = offsets,
        .merges = owned_merges,
        .byte_to_id = byte_to_id,
        .added = added,
        .unicode_version = model_module.default_unicode_version,
        .ignore_merges = ignore_merges,
    });
}
