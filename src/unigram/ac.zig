const std = @import("std");

pub const none = std.math.maxInt(u32);

pub const Kernel = enum {
    current,
    ac_outputs,
    ac_outputs_ring,
};

pub const EdgeKind = enum(u8) {
    known,
    unknown,
};

/// One candidate in the start-oriented oracle's insertion sequence. Scores are
/// weights, not cumulative path scores; cumulative scores live in TraceNode.
pub const TraceEdge = struct {
    begin: u32,
    end: u32,
    id: u32,
    score_bits: u64,
    kind: EdgeKind,
    insertion_order: u64,
};

pub const TraceNode = struct {
    reachable: bool,
    score_bits: u64,
    predecessor: u32,
    token_id: u32,
    unknown: bool,
};

pub const Trace = struct {
    edges: std.ArrayList(TraceEdge) = .empty,
    nodes: std.ArrayList(TraceNode) = .empty,
    insertion_order: u64 = 0,

    pub const empty: Trace = .{};

    pub fn deinit(self: *Trace, allocator: std.mem.Allocator) void {
        self.nodes.deinit(allocator);
        self.edges.deinit(allocator);
        self.* = undefined;
    }

    pub fn appendEdge(
        self: *Trace,
        allocator: std.mem.Allocator,
        begin: usize,
        end: usize,
        id: u32,
        score: f64,
        kind: EdgeKind,
    ) !void {
        try self.edges.append(allocator, .{
            .begin = @intCast(begin),
            .end = @intCast(end),
            .id = id,
            .score_bits = @bitCast(score),
            .kind = kind,
            .insertion_order = self.insertion_order,
        });
        self.insertion_order += 1;
    }
};

/// A predecessor is separate from reachability: zero and negative infinity are
/// both potentially valid scores after a long finite-score path. The start
/// offset is also the explicit equal-score priority: a smaller start was
/// inserted first by the reference loop; equal starts retain insertion order.
pub const BackEdge = struct {
    predecessor: u32 = none,
    token_id: u32 = none,
    unknown: bool = false,
};

/// E7 must consult this original-vocabulary fact before suppressing a piece.
/// In particular, a suppressed one-unit piece still suppresses the unknown arc.
pub const UnitFact = struct {
    token_id: u32 = none,
    present: bool = false,
};

pub const PositionMap = struct {
    previous: std.ArrayList(u32) = .empty,
    units: std.ArrayList(UnitFact) = .empty,

    pub const empty: PositionMap = .{};

    pub fn deinit(self: *PositionMap, allocator: std.mem.Allocator) void {
        self.units.deinit(allocator);
        self.previous.deinit(allocator);
        self.* = undefined;
    }

    pub fn isLegal(self: *const PositionMap, offset: usize) bool {
        std.debug.assert(offset < self.previous.items.len);
        return offset == 0 or self.previous.items[offset] != none;
    }

    pub fn bytes(self: *const PositionMap) usize {
        return self.previous.capacity * @sizeOf(u32) +
            self.units.capacity * @sizeOf(UnitFact);
    }
};

pub const Terminal = struct {
    id: u32 = none,
    byte_len: u32 = 0,
    score_bits: u64 = 0,
    /// The search-eligibility flag E7 may clear after a proof. UnitFact keeps
    /// the independent original-vocabulary presence bit used for unknown arcs.
    eligible: bool = false,
    present: bool = false,
};

pub const CompilationStats = struct {
    states: u32,
    failure_links: u32,
    output_links: u32,
    flat_output_entries: u64,
    max_output_list_length: u32,
    shared_bytes: usize,
};

const CompactNode = struct {
    terminal_id: u32 = none,
    child_offset: u32 = none,
    child_count: u16 = 0,
};

const BuildNode = struct {
    terminal_id: u32 = none,
    first_edge: u32 = none,
};

const BuildEdge = struct {
    byte: u8,
    target: u32,
    next: u32,
};

/// A separately owned trie containing only active terminal payloads. Nodes are
/// retained precisely when needed by an active piece or a longer active piece.
pub const CompactTrie = struct {
    nodes: []CompactNode,
    child_keys: []u8,
    child_targets: []u32,
    root_edges: [256]u32,
    allocator: std.mem.Allocator,

    pub fn init(
        allocator: std.mem.Allocator,
        strings: []const u8,
        offsets: []const u32,
        static_words: []const u64,
    ) !CompactTrie {
        var nodes: std.ArrayList(BuildNode) = .empty;
        defer nodes.deinit(allocator);
        var edges: std.ArrayList(BuildEdge) = .empty;
        defer edges.deinit(allocator);
        try nodes.append(allocator, .{});
        for (0..offsets.len - 1) |id| {
            const word = id / 64;
            const bit: u6 = @intCast(id % 64);
            if ((static_words[word] & (@as(u64, 1) << bit)) != 0) continue;
            const begin = offsets[id];
            const end = offsets[id + 1];
            if (end < begin or end > strings.len) return error.InvalidVocab;
            if (begin == end) return error.EmptyToken;
            var state: u32 = 0;
            for (strings[begin..end]) |byte| {
                var edge_index = nodes.items[state].first_edge;
                var target: u32 = none;
                while (edge_index != none) {
                    const edge = edges.items[edge_index];
                    if (edge.byte == byte) {
                        target = edge.target;
                        break;
                    }
                    edge_index = edge.next;
                }
                if (target == none) {
                    if (nodes.items.len >= none or edges.items.len >= none) {
                        return error.InvalidVocab;
                    }
                    target = @intCast(nodes.items.len);
                    try nodes.append(allocator, .{});
                    const new_edge: u32 = @intCast(edges.items.len);
                    try edges.append(allocator, .{
                        .byte = byte,
                        .target = target,
                        .next = nodes.items[state].first_edge,
                    });
                    nodes.items[state].first_edge = new_edge;
                }
                state = target;
            }
            if (nodes.items[state].terminal_id != none) return error.DuplicateEntry;
            nodes.items[state].terminal_id = @intCast(id);
        }

        const final_nodes = try allocator.alloc(CompactNode, nodes.items.len);
        errdefer allocator.free(final_nodes);
        const child_keys = try allocator.alloc(u8, edges.items.len);
        errdefer allocator.free(child_keys);
        const child_targets = try allocator.alloc(u32, edges.items.len);
        errdefer allocator.free(child_targets);
        var root_edges: [256]u32 = @splat(none);
        var child_offset: usize = 0;
        for (nodes.items, 0..) |node, state| {
            var child_count: u16 = 0;
            var edge_index = node.first_edge;
            var remaining = edges.items.len;
            while (edge_index != none) {
                if (remaining == 0) return error.InvalidVocab;
                remaining -= 1;
                if (child_count == 256) return error.InvalidVocab;
                child_count += 1;
                edge_index = edges.items[edge_index].next;
            }
            final_nodes[state] = .{
                .terminal_id = node.terminal_id,
                .child_offset = if (child_count == 0) none else @intCast(child_offset),
                .child_count = child_count,
            };
            edge_index = node.first_edge;
            var position: usize = 0;
            while (position < child_count) : (position += 1) {
                if (edge_index == none) return error.InvalidVocab;
                const edge = edges.items[edge_index];
                var insertion = child_offset + position;
                while (insertion > child_offset and child_keys[insertion - 1] > edge.byte) {
                    child_keys[insertion] = child_keys[insertion - 1];
                    child_targets[insertion] = child_targets[insertion - 1];
                    insertion -= 1;
                }
                child_keys[insertion] = edge.byte;
                child_targets[insertion] = edge.target;
                if (state == 0) root_edges[edge.byte] = edge.target;
                edge_index = edge.next;
            }
            if (edge_index != none) return error.InvalidVocab;
            child_offset += child_count;
        }
        if (child_offset != edges.items.len) return error.InvalidVocab;
        return .{
            .nodes = final_nodes,
            .child_keys = child_keys,
            .child_targets = child_targets,
            .root_edges = root_edges,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *CompactTrie) void {
        self.allocator.free(self.child_targets);
        self.allocator.free(self.child_keys);
        self.allocator.free(self.nodes);
        self.* = undefined;
    }

    pub fn childAt(self: *const CompactTrie, state: u32, position: usize) struct {
        byte: u8,
        target: u32,
    } {
        const node = self.nodes[state];
        std.debug.assert(position < node.child_count);
        const offset = @as(usize, node.child_offset) + position;
        return .{ .byte = self.child_keys[offset], .target = self.child_targets[offset] };
    }

    pub fn findChild(self: *const CompactTrie, state: u32, byte: u8, use_root: bool) ?u32 {
        if (use_root and state == 0) {
            const target = self.root_edges[byte];
            return if (target == none) null else target;
        }
        const node = self.nodes[state];
        var left: usize = 0;
        var right: usize = node.child_count;
        while (left < right) {
            const middle = left + (right - left) / 2;
            const key = self.child_keys[node.child_offset + middle];
            if (key < byte) {
                left = middle + 1;
            } else {
                right = middle;
            }
        }
        if (left == node.child_count) return null;
        if (self.child_keys[node.child_offset + left] != byte) return null;
        return self.child_targets[node.child_offset + left];
    }

    pub fn bytes(self: *const CompactTrie) usize {
        return self.nodes.len * @sizeOf(CompactNode) +
            self.child_keys.len * @sizeOf(u8) +
            self.child_targets.len * @sizeOf(u32) + @sizeOf(@TypeOf(self.root_edges));
    }
};

/// AC metadata augments the already validated forward byte trie. The model
/// retains ownership of that trie and of all token strings and scores.
pub const Matcher = struct {
    failure: []u32,
    output_link: []u32,
    output_count: []u32,
    depth: []u32,
    terminals: []Terminal,
    compact_trie: ?CompactTrie = null,
    stats: CompilationStats,
    allocator: std.mem.Allocator,

    pub fn init(
        allocator: std.mem.Allocator,
        trie: anytype,
        offsets: []const u32,
        scores: []const f64,
    ) !Matcher {
        const state_count = trie.nodes.len;
        if (state_count == 0) return error.InvalidVocab;
        if (state_count > none) return error.InvalidVocab;

        const failure = try allocator.alloc(u32, state_count);
        errdefer allocator.free(failure);
        const output_link = try allocator.alloc(u32, state_count);
        errdefer allocator.free(output_link);
        const output_count = try allocator.alloc(u32, state_count);
        errdefer allocator.free(output_count);
        const depth = try allocator.alloc(u32, state_count);
        errdefer allocator.free(depth);
        const terminals = try allocator.alloc(Terminal, state_count);
        errdefer allocator.free(terminals);
        const queue = try allocator.alloc(u32, state_count);
        defer allocator.free(queue);

        @memset(failure, 0);
        @memset(output_link, none);
        @memset(output_count, 0);
        @memset(depth, 0);
        for (trie.nodes, 0..) |node, state| {
            const id = node.terminal_id;
            terminals[state] = .{};
            if (id == none) continue;
            if (@as(usize, id) >= scores.len) return error.InvalidVocab;
            if (@as(usize, id) + 1 >= offsets.len) return error.InvalidVocab;
            const byte_len = offsets[@as(usize, id) + 1] - offsets[id];
            if (byte_len == 0) return error.EmptyToken;
            terminals[state] = .{
                .id = id,
                .byte_len = byte_len,
                .score_bits = @bitCast(scores[id]),
                .eligible = true,
                .present = true,
            };
        }

        var queue_len: usize = 0;
        const root_children: usize = trie.nodes[0].child_count;
        for (0..root_children) |child_position| {
            const child = trie.childAt(0, child_position);
            if (@as(usize, child.target) >= state_count) return error.InvalidVocab;
            depth[child.target] = 1;
            output_count[child.target] = if (terminals[child.target].present) 1 else 0;
            queue[queue_len] = child.target;
            queue_len += 1;
        }

        var flat_output_entries: u64 = output_count[0];
        var max_output_list_length = output_count[0];
        for (queue[0..queue_len]) |state| {
            flat_output_entries += output_count[state];
            max_output_list_length = @max(max_output_list_length, output_count[state]);
        }

        var head: usize = 0;
        var output_links: u32 = 0;
        while (head < queue_len) : (head += 1) {
            const state = queue[head];
            const child_count: usize = trie.nodes[state].child_count;
            for (0..child_count) |child_position| {
                const child = trie.childAt(state, child_position);
                if (@as(usize, child.target) >= state_count) return error.InvalidVocab;
                if (depth[child.target] != 0) return error.InvalidVocab;
                depth[child.target] = depth[state] + 1;

                var fallback = failure[state];
                while (fallback != 0 and trie.findChild(fallback, child.byte, false) == null) {
                    fallback = failure[fallback];
                }
                const fallback_child = trie.findChild(fallback, child.byte, false);
                failure[child.target] = if (fallback_child) |target|
                    (if (target == child.target) 0 else target)
                else
                    0;
                const failure_state = failure[child.target];
                output_link[child.target] = if (terminals[failure_state].present)
                    failure_state
                else
                    output_link[failure_state];
                if (output_link[child.target] != none) output_links += 1;
                output_count[child.target] = output_count[failure_state] +
                    @intFromBool(terminals[child.target].present);
                flat_output_entries += output_count[child.target];
                max_output_list_length = @max(
                    max_output_list_length,
                    output_count[child.target],
                );
                queue[queue_len] = child.target;
                queue_len += 1;
            }
        }
        if (head != state_count - 1) return error.InvalidVocab;

        var matcher: Matcher = .{
            .failure = failure,
            .output_link = output_link,
            .output_count = output_count,
            .depth = depth,
            .terminals = terminals,
            .stats = .{
                .states = @intCast(state_count),
                .failure_links = @intCast(state_count - 1),
                .output_links = output_links,
                .flat_output_entries = flat_output_entries,
                .max_output_list_length = max_output_list_length,
                .shared_bytes = state_count * (@sizeOf(u32) * 4 + @sizeOf(Terminal)),
            },
            .allocator = allocator,
        };
        errdefer matcher.deinit();
        try matcher.validate();
        return matcher;
    }

    pub fn initCompact(
        allocator: std.mem.Allocator,
        strings: []const u8,
        offsets: []const u32,
        scores: []const f64,
        static_words: []const u64,
    ) !Matcher {
        var compact = try CompactTrie.init(allocator, strings, offsets, static_words);
        errdefer compact.deinit();
        var matcher = try init(allocator, &compact, offsets, scores);
        errdefer matcher.deinit();
        matcher.compact_trie = compact;
        matcher.stats.shared_bytes += compact.bytes();
        return matcher;
    }

    pub fn applyMask(self: *Matcher, static_words: ?[]const u64) void {
        std.debug.assert(self.compact_trie == null);
        for (self.terminals) |*terminal| {
            if (!terminal.present) continue;
            if (static_words) |words| {
                const word = @as(usize, terminal.id) / 64;
                const bit: u6 = @intCast(terminal.id % 64);
                terminal.eligible = (words[word] & (@as(u64, 1) << bit)) == 0;
            } else {
                terminal.eligible = true;
            }
        }
    }

    pub fn deinit(self: *Matcher) void {
        if (self.compact_trie) |*compact| compact.deinit();
        self.allocator.free(self.terminals);
        self.allocator.free(self.depth);
        self.allocator.free(self.output_count);
        self.allocator.free(self.output_link);
        self.allocator.free(self.failure);
        self.* = undefined;
    }

    pub fn validate(self: *const Matcher) !void {
        const state_count = self.failure.len;
        if (state_count == 0) return error.InvalidVocab;
        if (self.output_link.len != state_count) return error.InvalidVocab;
        if (self.output_count.len != state_count) return error.InvalidVocab;
        if (self.depth.len != state_count) return error.InvalidVocab;
        if (self.terminals.len != state_count) return error.InvalidVocab;
        if (self.failure[0] != 0) return error.InvalidFailureLink;
        if (self.output_link[0] != none) return error.InvalidOutputLink;
        if (self.terminals[0].present) return error.EmptyToken;

        for (1..state_count) |state| {
            const failure = self.failure[state];
            if (@as(usize, failure) >= state_count) return error.InvalidFailureLink;
            if (self.depth[failure] >= self.depth[state]) return error.InvalidFailureLink;
            const terminal = self.terminals[state];
            if (terminal.present) {
                if (terminal.id == none) return error.InvalidVocab;
                if (terminal.byte_len == 0) return error.EmptyToken;
                if (terminal.byte_len != self.depth[state]) return error.InvalidVocab;
            } else {
                if (terminal.eligible) return error.InvalidVocab;
            }

            const output = self.output_link[state];
            if (output != none) {
                if (@as(usize, output) >= state_count) return error.InvalidOutputLink;
                if (self.depth[output] >= self.depth[state]) return error.InvalidOutputLink;
                if (!self.terminals[output].present) return error.InvalidOutputLink;
            }
            const expected_output = if (self.terminals[failure].present)
                failure
            else
                self.output_link[failure];
            if (output != expected_output) return error.InvalidOutputLink;

            var expected_count: u32 = @intFromBool(terminal.present);
            var output_state = output;
            var remaining = state_count;
            while (output_state != none) {
                if (remaining == 0) return error.OutputCycle;
                if (@as(usize, output_state) >= state_count) {
                    return error.InvalidOutputLink;
                }
                if (!self.terminals[output_state].present) return error.InvalidOutputLink;
                expected_count += 1;
                remaining -= 1;
                output_state = self.output_link[output_state];
            }
            if (expected_count != self.output_count[state]) {
                return error.InvalidOutputCount;
            }
        }
    }

    fn stepOn(self: *const Matcher, trie: anytype, state: u32, byte: u8) u32 {
        var current = state;
        while (current != 0) {
            if (trie.findChild(current, byte, true)) |target| return target;
            current = self.failure[current];
        }
        return trie.findChild(0, byte, true) orelse 0;
    }

    pub fn step(self: *const Matcher, trie: anytype, state: u32, byte: u8) u32 {
        if (self.compact_trie) |*compact| return self.stepOn(compact, state, byte);
        return self.stepOn(trie, state, byte);
    }

    pub fn firstOutput(self: *const Matcher, state: u32) u32 {
        if (self.terminals[state].present) return state;
        return self.output_link[state];
    }

    pub fn nextOutput(self: *const Matcher, output_state: u32) u32 {
        std.debug.assert(output_state != none);
        std.debug.assert(self.terminals[output_state].present);
        return self.output_link[output_state];
    }
};

pub const FullStorage = struct {
    scores: std.ArrayList(f64) = .empty,
    edges: std.ArrayList(BackEdge) = .empty,
    reachable: std.ArrayList(bool) = .empty,

    pub const empty: FullStorage = .{};

    pub fn deinit(self: *FullStorage, allocator: std.mem.Allocator) void {
        self.reachable.deinit(allocator);
        self.edges.deinit(allocator);
        self.scores.deinit(allocator);
        self.* = undefined;
    }

    pub fn reset(self: *FullStorage, allocator: std.mem.Allocator, byte_len: usize) !void {
        try self.scores.resize(allocator, byte_len + 1);
        try self.edges.resize(allocator, byte_len + 1);
        try self.reachable.resize(allocator, byte_len + 1);
        @memset(self.scores.items, 0);
        @memset(self.edges.items, .{});
        @memset(self.reachable.items, false);
        self.reachable.items[0] = true;
    }

    pub fn begin(self: *FullStorage, end: usize) void {
        _ = self;
        _ = end;
    }

    pub fn score(self: *const FullStorage, start: usize) ?f64 {
        if (!self.reachable.items[start]) return null;
        return self.scores.items[start];
    }

    pub fn relax(
        self: *FullStorage,
        end: usize,
        start: usize,
        token_id: u32,
        candidate: f64,
        unknown: bool,
    ) void {
        @setFloatMode(.strict);
        if (self.reachable.items[end]) {
            if (candidate > self.scores.items[end]) {
                // Strict score improvement always wins.
            } else {
                const winner = self.edges.items[end];
                const earlier_start_wins = candidate == self.scores.items[end] and
                    start < winner.predecessor;
                if (!earlier_start_wins) return;
            }
        }
        self.scores.items[end] = candidate;
        self.edges.items[end] = .{
            .predecessor = @intCast(start),
            .token_id = token_id,
            .unknown = unknown,
        };
        self.reachable.items[end] = true;
    }

    pub fn edge(self: *const FullStorage, end: usize) BackEdge {
        return self.edges.items[end];
    }

    pub fn bytes(self: *const FullStorage) usize {
        return self.scores.capacity * @sizeOf(f64) +
            self.edges.capacity * @sizeOf(BackEdge) +
            self.reachable.capacity * @sizeOf(bool);
    }
};

const RingScore = struct {
    value: f64,
    absolute_index: u32,
    reachable: bool,
};

pub const RingStorage = struct {
    slots: std.ArrayList(RingScore) = .empty,
    edges: std.ArrayList(BackEdge) = .empty,

    pub const empty: RingStorage = .{};

    pub fn deinit(self: *RingStorage, allocator: std.mem.Allocator) void {
        self.edges.deinit(allocator);
        self.slots.deinit(allocator);
        self.* = undefined;
    }

    pub fn reset(
        self: *RingStorage,
        allocator: std.mem.Allocator,
        byte_len: usize,
        edge_span_max: usize,
    ) !void {
        if (edge_span_max == 0) return error.InvalidVocab;
        const ring_len = edge_span_max + 1;
        if (ring_len <= edge_span_max) return error.InputTooLong;
        try self.slots.resize(allocator, ring_len);
        try self.edges.resize(allocator, byte_len + 1);
        @memset(self.edges.items, .{});
        for (self.slots.items) |*slot| {
            slot.* = .{
                .value = 0,
                .absolute_index = none,
                .reachable = false,
            };
        }
        self.begin(0);
        self.slots.items[0].reachable = true;
    }

    pub fn begin(self: *RingStorage, end: usize) void {
        const slot = &self.slots.items[end % self.slots.items.len];
        slot.* = .{
            .value = 0,
            .absolute_index = @intCast(end),
            .reachable = false,
        };
    }

    pub fn score(self: *const RingStorage, start: usize) ?f64 {
        const slot = self.slots.items[start % self.slots.items.len];
        std.debug.assert(slot.absolute_index == start);
        if (!slot.reachable) return null;
        return slot.value;
    }

    pub fn relax(
        self: *RingStorage,
        end: usize,
        start: usize,
        token_id: u32,
        candidate: f64,
        unknown: bool,
    ) void {
        @setFloatMode(.strict);
        const slot = &self.slots.items[end % self.slots.items.len];
        std.debug.assert(slot.absolute_index == end);
        if (slot.reachable) {
            if (candidate > slot.value) {
                // Strict score improvement always wins.
            } else {
                const winner = self.edges.items[end];
                const earlier_start_wins = candidate == slot.value and
                    start < winner.predecessor;
                if (!earlier_start_wins) return;
            }
        }
        slot.value = candidate;
        slot.reachable = true;
        self.edges.items[end] = .{
            .predecessor = @intCast(start),
            .token_id = token_id,
            .unknown = unknown,
        };
    }

    pub fn edge(self: *const RingStorage, end: usize) BackEdge {
        return self.edges.items[end];
    }

    pub fn validateTags(self: *const RingStorage, byte_len: usize) bool {
        if (self.slots.items.len == 0) return false;
        const live_count = @min(byte_len + 1, self.slots.items.len);
        const live_begin = byte_len + 1 - live_count;
        for (live_begin..byte_len + 1) |absolute_index| {
            const slot = self.slots.items[absolute_index % self.slots.items.len];
            if (slot.absolute_index != absolute_index) return false;
        }
        for (self.slots.items) |slot| {
            if (slot.absolute_index == none) continue;
            if (slot.absolute_index > byte_len) return false;
            if (slot.absolute_index < live_begin) return false;
        }
        return true;
    }

    pub fn bytes(self: *const RingStorage) usize {
        return self.slots.capacity * @sizeOf(RingScore) +
            self.edges.capacity * @sizeOf(BackEdge);
    }
};

fn traceEdgeLessThan(_: void, left: TraceEdge, right: TraceEdge) bool {
    if (left.begin != right.begin) return left.begin < right.begin;
    if (left.end != right.end) return left.end < right.end;
    if (left.id != right.id) return left.id < right.id;
    if (left.score_bits != right.score_bits) return left.score_bits < right.score_bits;
    return @backingInt(left.kind) < @backingInt(right.kind);
}

/// Compares edge multisets first, deliberately ignoring traversal order. Only
/// after that succeeds does it compare every winning predecessor and f64 bits.
pub fn expectTracesEqual(
    allocator: std.mem.Allocator,
    expected: *const Trace,
    actual: *const Trace,
) !void {
    var expected_edges: std.ArrayList(TraceEdge) = .empty;
    defer expected_edges.deinit(allocator);
    var actual_edges: std.ArrayList(TraceEdge) = .empty;
    defer actual_edges.deinit(allocator);
    try expected_edges.appendSlice(allocator, expected.edges.items);
    try actual_edges.appendSlice(allocator, actual.edges.items);
    std.sort.pdq(TraceEdge, expected_edges.items, {}, traceEdgeLessThan);
    std.sort.pdq(TraceEdge, actual_edges.items, {}, traceEdgeLessThan);
    if (expected_edges.items.len != actual_edges.items.len) {
        std.debug.print("lattice edge counts differ: {d} != {d}\n", .{
            expected_edges.items.len,
            actual_edges.items.len,
        });
        return error.LatticeEdgeMismatch;
    }
    for (expected_edges.items, actual_edges.items, 0..) |left, right, index| {
        if (left.begin != right.begin or left.end != right.end or
            left.id != right.id or left.score_bits != right.score_bits or
            left.kind != right.kind)
        {
            std.debug.print(
                "lattice edge {d}: [{d},{d}) id={d} bits={x} {s} != " ++
                    "[{d},{d}) id={d} bits={x} {s}\n",
                .{
                    index,
                    left.begin,
                    left.end,
                    left.id,
                    left.score_bits,
                    @tagName(left.kind),
                    right.begin,
                    right.end,
                    right.id,
                    right.score_bits,
                    @tagName(right.kind),
                },
            );
            return error.LatticeEdgeMismatch;
        }
    }

    try std.testing.expectEqual(expected.nodes.items.len, actual.nodes.items.len);
    for (expected.nodes.items, actual.nodes.items, 0..) |left, right, end| {
        if (left.reachable != right.reachable or
            (left.reachable and left.score_bits != right.score_bits) or
            left.predecessor != right.predecessor or
            left.token_id != right.token_id or left.unknown != right.unknown)
        {
            std.debug.print(
                "winner at {d}: reachable={} bits={x} pred={d} id={d} unk={} != " ++
                    "reachable={} bits={x} pred={d} id={d} unk={}\n",
                .{
                    end,
                    left.reachable,
                    left.score_bits,
                    left.predecessor,
                    left.token_id,
                    left.unknown,
                    right.reachable,
                    right.score_bits,
                    right.predecessor,
                    right.token_id,
                    right.unknown,
                },
            );
            return error.ViterbiWinnerMismatch;
        }
    }
}
