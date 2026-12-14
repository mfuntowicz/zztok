const std = @import("std");
const builtin = @import("builtin");

const none = std.math.maxInt(u32);
const alphabet_size = 256;
const pop_length_bucket_count = 128;
const empty_slot: u32 = 0;
const slot_bias: u32 = 1;
const slot_stride_bytes: usize = @sizeOf(u32);
const max_state_index: usize = std.math.maxInt(u32) - 1;

comptime {
    std.debug.assert(empty_slot == 0);
    std.debug.assert(slot_bias == 1);
    std.debug.assert(slot_stride_bytes == 4);
    std.debug.assert(max_state_index < std.math.maxInt(u32));
    std.debug.assert(alphabet_size == (@as(usize, std.math.maxInt(u8)) + 1));
    std.debug.assert(pop_length_bucket_count > 2);
}

/// The hot arrays have fixed four-byte strides and contain no pointers. A future
/// image writer can therefore emit their POD contents without relocation:
///
///   base[state]       = transition offset + 1; zero means no outgoing edges.
///   check[slot]       = parent state + 1; zero is an unambiguously empty slot.
///   value_or_id[state]= vocabulary id + 1; zero means a nonterminal state.
///
/// A transition on `byte` probes `(base[state] - 1) + byte` and accepts it only
/// when `check` names the same parent. State zero is the reserved base root.
const Hot = struct {
    base: []u32,
    check: []u32,
    value_or_id: []u32,
};

/// Failure data is touched only after a hot transition misses. Measurement over
/// the BERT vocabulary observed 30,522 transitions and 30,522 popped ids (all
/// length 1). fixtures/english.txt observed 1,143,724 transitions and 1,146,063
/// ids (mean about 1.002, maximum 4), justifying the `==1` fast path while keeping
/// general offset/count slices in the flat `pops` array for longer sequences.
/// All four arrays are pointer-free POD with fixed strides and are mmap-ready.
const Cold = struct {
    failure: []u32,
    pop_offsets: []u32,
    pop_counts: []u32,
    pops: []u32,
};

pub const PopStats = struct {
    transitions: u64 = 0,
    emitted: u64 = 0,
    max_length: u32 = 0,
    lengths: [pop_length_bucket_count]u64 = @splat(0),

    fn observe(self: *PopStats, count: u32) void {
        std.debug.assert(count > 0);
        self.transitions += 1;
        self.emitted += count;
        self.max_length = @max(self.max_length, count);
        const bucket: usize = @min(count, pop_length_bucket_count - 1);
        self.lengths[bucket] += 1;
    }

    pub fn print(self: *const PopStats, label: []const u8) void {
        std.debug.print(
            "LinMaxMatch {s}: failure_transitions={d} popped_ids={d} max_pop={d}\n",
            .{ label, self.transitions, self.emitted, self.max_length },
        );
        for (self.lengths, 0..) |count, length| {
            if (count == 0) continue;
            if (length == pop_length_bucket_count - 1) {
                std.debug.print("  pop_len>= {d}: {d}\n", .{ length, count });
            } else {
                std.debug.print("  pop_len== {d}: {d}\n", .{ length, count });
            }
        }
    }
};

pub const StatsParameter = if (builtin.is_test) ?*PopStats else void;

/// END is outside the byte alphabet, so resolving end-of-word never aliases NUL.
pub const end_symbol: u16 = alphabet_size;

pub const StepStatus = enum {
    step,
    finish,
    reject,
};

/// The E3-facing scalar transition contract. A caller presents exactly one byte
/// or END, receives all ordered failure pops, and advances its source only on
/// `.step`. Multi-byte composition can therefore replay this interface without
/// reproducing failure handling or conflating END with an input byte.
pub const Step = struct {
    status: StepStatus,
    next_state: u32,
    failure_steps: u32,
};

fn noStats() StatsParameter {
    return if (builtin.is_test) null else {};
}

pub const Automaton = struct {
    hot: Hot,
    cold: Cold,
    base_root: u32,
    continuation_root: u32,
    state_count: u32,
    vocab_len: u32,

    pub fn deinit(self: *Automaton, allocator: std.mem.Allocator) void {
        allocator.free(self.cold.pops);
        allocator.free(self.cold.pop_counts);
        allocator.free(self.cold.pop_offsets);
        allocator.free(self.cold.failure);
        allocator.free(self.hot.value_or_id);
        allocator.free(self.hot.check);
        allocator.free(self.hot.base);
        self.* = undefined;
    }

    /// Resolves one symbol from one automaton state. Failure pops are appended
    /// provisionally to `out`; on `.reject` the caller must rewind its own word
    /// checkpoint. No whole-word retry is hidden behind this step interface.
    pub fn resolve(
        self: *const Automaton,
        allocator: std.mem.Allocator,
        state: u32,
        symbol: u16,
        out: *std.ArrayList(u32),
    ) !Step {
        std.debug.assert(state < self.hot.check.len);
        std.debug.assert(self.hot.check[state] != empty_slot);
        std.debug.assert(symbol <= end_symbol);

        var current_state = state;
        var failure_steps: u32 = 0;
        while (true) {
            if (symbol == end_symbol) {
                if (current_state == self.base_root or
                    current_state == self.continuation_root)
                {
                    return .{
                        .status = .finish,
                        .next_state = current_state,
                        .failure_steps = failure_steps,
                    };
                }
            } else if (transition(&self.hot, current_state, @intCast(symbol))) |next| {
                return .{
                    .status = .step,
                    .next_state = next,
                    .failure_steps = failure_steps,
                };
            }

            const failure_code = self.cold.failure[current_state];
            if (failure_code == 0) {
                return .{
                    .status = .reject,
                    .next_state = current_state,
                    .failure_steps = failure_steps,
                };
            }
            _ = try self.appendFailurePops(allocator, current_state, out, noStats());
            current_state = failure_code - slot_bias;
            failure_steps += 1;
            // Table construction separately proves the stronger rank descent.
            // This independent bound also fail-closes a corrupted runtime image.
            if (failure_steps > self.state_count) {
                @panic("cycle in LinMaxMatch symbol resolution");
            }
        }
    }

    /// Runs LinMaxMatch without constructing scratch buffers. The only possible
    /// allocation is growth of the caller's id output, exactly as in the original
    /// encoder; automaton state itself is a node cursor and two bounded counters.
    /// Model-load UTF-8 validation makes every terminal scalar-aligned, so byte
    /// transitions never need the old backward UTF-8 boundary scan.
    pub fn encode(
        self: *const Automaton,
        allocator: std.mem.Allocator,
        word: []const u8,
        unk_id: u32,
        out: *std.ArrayList(u32),
    ) !u32 {
        return self.encodeWithStats(allocator, word, unk_id, out, noStats());
    }

    pub fn encodeWithStats(
        self: *const Automaton,
        allocator: std.mem.Allocator,
        word: []const u8,
        unk_id: u32,
        out: *std.ArrayList(u32),
        stats: StatsParameter,
    ) !u32 {
        std.debug.assert(word.len > 0);
        std.debug.assert(unk_id < self.vocab_len);
        const first_new_id = out.items.len;
        var state = self.base_root;
        var offset: usize = 0;
        var piece_count: u32 = 0;

        while (offset < word.len) {
            const byte = word[offset];
            var failure_steps: usize = 0;
            while (true) {
                if (transition(&self.hot, state, byte)) |next| {
                    state = next;
                    break;
                }

                const failure_code = self.cold.failure[state];
                if (failure_code == 0) {
                    return emitUnknown(allocator, first_new_id, unk_id, out);
                }
                piece_count += try self.appendFailurePops(
                    allocator,
                    state,
                    out,
                    stats,
                );
                state = failure_code - slot_bias;
                failure_steps += 1;
                // Every failure strictly shortens the matched byte prefix. The
                // continuation root contributes its two marker bytes as well.
                if (failure_steps > word.len + 2) {
                    @panic("cycle in LinMaxMatch failure links");
                }
            }
            offset += 1;
        }

        // The paper appends whitespace to force this final flush. Doing the same
        // pops at end-of-input avoids mutating or copying the normalized word.
        var flush_steps: usize = 0;
        while (state != self.base_root and state != self.continuation_root) {
            const failure_code = self.cold.failure[state];
            if (failure_code == 0) {
                return emitUnknown(allocator, first_new_id, unk_id, out);
            }
            piece_count += try self.appendFailurePops(
                allocator,
                state,
                out,
                stats,
            );
            state = failure_code - slot_bias;
            flush_steps += 1;
            if (flush_steps > word.len + 2) {
                @panic("cycle in LinMaxMatch final failure pops");
            }
        }

        if (piece_count == 0) {
            // Only the bare suffix marker can land on its root without emitting
            // a token. Preserve the original two-byte greedy probe, including a
            // literal "##" vocabulary entry and the unusual "#" + "###" split.
            if (state != self.continuation_root) {
                return emitUnknown(allocator, first_new_id, unk_id, out);
            }
            std.debug.assert(std.mem.eql(u8, word, "##"));
            return self.encodeBareSuffixMarker(allocator, unk_id, out);
        }
        return piece_count;
    }

    fn appendFailurePops(
        self: *const Automaton,
        allocator: std.mem.Allocator,
        state: u32,
        out: *std.ArrayList(u32),
        stats: StatsParameter,
    ) !u32 {
        const pop_offset = self.cold.pop_offsets[state];
        const pop_count = self.cold.pop_counts[state];
        std.debug.assert(pop_count > 0);
        if (comptime builtin.is_test) {
            if (stats) |pop_stats| pop_stats.observe(pop_count);
        }

        const start: usize = pop_offset;
        const count: usize = pop_count;
        std.debug.assert(start + count <= self.cold.pops.len);
        if (pop_count == 1) {
            // Every terminal failure has exactly one pop by construction. Keep
            // that hot failure case free of slice setup and a multi-id loop.
            try out.append(allocator, self.cold.pops[start]);
        } else {
            try out.appendSlice(allocator, self.cold.pops[start..][0..count]);
        }
        return pop_count;
    }

    pub fn encodeBareSuffixMarker(
        self: *const Automaton,
        allocator: std.mem.Allocator,
        unk_id: u32,
        out: *std.ArrayList(u32),
    ) !u32 {
        if (terminalId(&self.hot, self.continuation_root)) |id| {
            try out.append(allocator, id);
            return 1;
        }

        const first_state = transition(&self.hot, self.base_root, '#');
        const second_state = transition(&self.hot, self.continuation_root, '#');
        if (first_state != null and second_state != null) {
            const first_id = terminalId(&self.hot, first_state.?);
            const second_id = terminalId(&self.hot, second_state.?);
            if (first_id != null and second_id != null) {
                try out.append(allocator, first_id.?);
                try out.append(allocator, second_id.?);
                return 2;
            }
        }
        try out.append(allocator, unk_id);
        return 1;
    }
};

fn emitUnknown(
    allocator: std.mem.Allocator,
    first_new_id: usize,
    unk_id: u32,
    out: *std.ArrayList(u32),
) !u32 {
    // WordPiece OOV is word-atomic, including ids emitted by earlier failures.
    out.items.len = first_new_id;
    try out.append(allocator, unk_id);
    return 1;
}

pub fn transition(hot: *const Hot, state: u32, byte: u8) ?u32 {
    const state_index: usize = state;
    std.debug.assert(state_index < hot.base.len);
    const biased_offset = hot.base[state_index];
    if (biased_offset == empty_slot) return null;
    const slot = @as(usize, biased_offset - slot_bias) + @as(usize, byte);
    if (slot >= hot.check.len) return null;
    if (hot.check[slot] != state + slot_bias) return null;
    return @intCast(slot);
}

fn terminalId(hot: *const Hot, state: u32) ?u32 {
    const value = hot.value_or_id[state];
    if (value == empty_slot) return null;
    return value - slot_bias;
}

fn follow(hot: *const Hot, initial_state: u32, bytes: []const u8) ?u32 {
    var state = initial_state;
    for (bytes) |byte| {
        state = transition(hot, state, byte) orelse return null;
    }
    return state;
}

const TrieNode = struct {
    first_child: u32 = none,
    next_sibling: u32 = none,
    parent: u32 = none,
    dat_state: u32 = none,
    terminal_id: u32 = none,
    byte_depth: u32 = 0,
    byte: u8 = 0,
    is_continuation: bool = false,
};

const DatBuilder = struct {
    base: std.ArrayList(u32) = .empty,
    check: std.ArrayList(u32) = .empty,
    value_or_id: std.ArrayList(u32) = .empty,
    next_empty: usize = 1,

    fn init(self: *DatBuilder, allocator: std.mem.Allocator) !void {
        try self.base.append(allocator, 0);
        try self.check.append(allocator, slot_bias);
        try self.value_or_id.append(allocator, 0);
    }

    fn deinit(self: *DatBuilder, allocator: std.mem.Allocator) void {
        self.value_or_id.deinit(allocator);
        self.check.deinit(allocator);
        self.base.deinit(allocator);
    }

    fn ensureLengthZeroed(
        self: *DatBuilder,
        allocator: std.mem.Allocator,
        new_len: usize,
    ) !void {
        const old_len = self.check.items.len;
        // A valid placement can backfill a free region below the DAT high-water
        // mark. Its required length is a minimum, not a request to shrink.
        if (old_len >= new_len) return;
        try self.base.resize(allocator, new_len);
        try self.check.resize(allocator, new_len);
        try self.value_or_id.resize(allocator, new_len);
        @memset(self.base.items[old_len..new_len], 0);
        @memset(self.check.items[old_len..new_len], 0);
        @memset(self.value_or_id.items[old_len..new_len], 0);
    }

    fn isEmpty(self: *const DatBuilder, slot: usize) bool {
        return slot >= self.check.items.len or self.check.items[slot] == empty_slot;
    }

    fn placeChildren(
        self: *DatBuilder,
        allocator: std.mem.Allocator,
        nodes: []TrieNode,
        parent: u32,
    ) !void {
        var children: [alphabet_size]u32 = undefined;
        var child_count: usize = 0;
        var min_byte: u8 = std.math.maxInt(u8);
        var max_byte: u8 = 0;
        var child = nodes[parent].first_child;
        while (child != none) {
            std.debug.assert(child_count < children.len);
            children[child_count] = child;
            const byte = nodes[child].byte;
            min_byte = @min(min_byte, byte);
            max_byte = @max(max_byte, byte);
            child_count += 1;
            child = nodes[child].next_sibling;
        }
        if (child_count == 0) return;

        const parent_state = nodes[parent].dat_state;
        std.debug.assert(parent_state != none);
        std.debug.assert(self.base.items[parent_state] == empty_slot);
        var first_empty = @max(self.next_empty, @as(usize, min_byte) + 1);
        var placed = false;
        while (first_empty <= max_state_index) : (first_empty += 1) {
            if (!self.isEmpty(first_empty)) continue;
            const transition_offset = first_empty - @as(usize, min_byte);
            if (transition_offset == 0) continue;
            if (transition_offset > max_state_index - @as(usize, max_byte)) {
                return error.InvalidVocab;
            }

            var fits = true;
            for (children[0..child_count]) |child_index| {
                const slot = transition_offset + @as(usize, nodes[child_index].byte);
                if (!self.isEmpty(slot)) {
                    fits = false;
                    break;
                }
            }
            if (!fits) continue;

            const required_len = transition_offset + @as(usize, max_byte) + 1;
            try self.ensureLengthZeroed(allocator, required_len);
            self.base.items[parent_state] = @intCast(transition_offset + slot_bias);
            for (children[0..child_count]) |child_index| {
                const slot = transition_offset + @as(usize, nodes[child_index].byte);
                std.debug.assert(self.check.items[slot] == empty_slot);
                self.check.items[slot] = parent_state + slot_bias;
                const terminal = nodes[child_index].terminal_id;
                self.value_or_id.items[slot] = if (terminal == none)
                    empty_slot
                else
                    terminal + slot_bias;
                nodes[child_index].dat_state = @intCast(slot);
            }
            self.next_empty = first_empty;
            placed = true;
            break;
        }
        if (!placed) return error.InvalidVocab;
    }
};

const FailureBuilder = struct {
    failure: []u32,
    pop_offsets: []u32,
    pop_counts: []u32,
    pops: std.ArrayList(u32) = .empty,

    fn init(allocator: std.mem.Allocator, state_slots: usize) !FailureBuilder {
        const failure = try allocator.alloc(u32, state_slots);
        errdefer allocator.free(failure);
        const pop_offsets = try allocator.alloc(u32, state_slots);
        errdefer allocator.free(pop_offsets);
        const pop_counts = try allocator.alloc(u32, state_slots);
        errdefer allocator.free(pop_counts);
        @memset(failure, 0);
        @memset(pop_offsets, 0);
        @memset(pop_counts, 0);
        return .{
            .failure = failure,
            .pop_offsets = pop_offsets,
            .pop_counts = pop_counts,
        };
    }

    fn deinit(self: *FailureBuilder, allocator: std.mem.Allocator) void {
        self.pops.deinit(allocator);
        allocator.free(self.pop_counts);
        allocator.free(self.pop_offsets);
        allocator.free(self.failure);
    }

    fn compute(
        self: *FailureBuilder,
        allocator: std.mem.Allocator,
        hot: *const Hot,
        nodes: []const TrieNode,
        node_index: u32,
        continuation_root: u32,
    ) !void {
        const node = nodes[node_index];
        const state = node.dat_state;
        std.debug.assert(state != none);
        if (node.terminal_id != none) {
            const pop_offset = self.pops.items.len;
            if (pop_offset > std.math.maxInt(u32)) return error.InvalidVocab;
            try self.pops.append(allocator, node.terminal_id);
            self.failure[state] = continuation_root + slot_bias;
            self.pop_offsets[state] = @intCast(pop_offset);
            self.pop_counts[state] = 1;
            return;
        }

        const parent_state = nodes[node.parent].dat_state;
        const parent_count = self.pop_counts[parent_state];
        var target: u32 = none;
        var extra_count: u32 = 0;
        var failure_code = self.failure[parent_state];
        var failure_steps: usize = 0;
        while (failure_code != 0) {
            failure_steps += 1;
            if (failure_steps > nodes.len) return error.InvalidVocab;
            const failure_state = failure_code - slot_bias;
            if (transition(hot, failure_state, node.byte)) |next| {
                target = next;
                break;
            }
            const sum = @addWithOverflow(extra_count, self.pop_counts[failure_state]);
            if (sum[1] != 0) return error.InvalidVocab;
            extra_count = sum[0];
            failure_code = self.failure[failure_state];
        }
        if (target == none) return;

        const count_sum = @addWithOverflow(parent_count, extra_count);
        if (count_sum[1] != 0) return error.InvalidVocab;
        const pop_count = count_sum[0];
        if (pop_count == 0) return error.InvalidVocab;
        const pop_offset = self.pops.items.len;
        if (pop_offset > std.math.maxInt(u32)) return error.InvalidVocab;
        try self.pops.ensureUnusedCapacity(allocator, pop_count);

        const parent_offset: usize = self.pop_offsets[parent_state];
        const parent_count_usize: usize = parent_count;
        self.pops.appendSliceAssumeCapacity(
            self.pops.items[parent_offset..][0..parent_count_usize],
        );
        failure_code = self.failure[parent_state];
        failure_steps = 0;
        while (failure_code != 0) {
            failure_steps += 1;
            if (failure_steps > nodes.len) return error.InvalidVocab;
            const failure_state = failure_code - slot_bias;
            if (transition(hot, failure_state, node.byte) != null) break;
            const source_offset: usize = self.pop_offsets[failure_state];
            const source_count: usize = self.pop_counts[failure_state];
            self.pops.appendSliceAssumeCapacity(
                self.pops.items[source_offset..][0..source_count],
            );
            failure_code = self.failure[failure_state];
        }
        std.debug.assert(self.pops.items.len == pop_offset + @as(usize, pop_count));
        self.failure[state] = target + slot_bias;
        self.pop_offsets[state] = @intCast(pop_offset);
        self.pop_counts[state] = pop_count;
    }
};

pub const BuildError = error{
    OutOfMemory,
    InvalidVocab,
};

pub fn build(
    allocator: std.mem.Allocator,
    vocab_strings: []const u8,
    vocab_offsets: []const u32,
) BuildError!Automaton {
    return buildInternal(allocator, vocab_strings, vocab_offsets, false);
}

fn buildInternal(
    allocator: std.mem.Allocator,
    vocab_strings: []const u8,
    vocab_offsets: []const u32,
    comptime validate_reference: bool,
) BuildError!Automaton {
    if (vocab_offsets.len < 2) return error.InvalidVocab;
    const vocab_len = vocab_offsets.len - 1;
    if (vocab_len > std.math.maxInt(u32)) return error.InvalidVocab;
    if (vocab_offsets[0] != 0) return error.InvalidVocab;
    if (vocab_offsets[vocab_len] != vocab_strings.len) return error.InvalidVocab;
    for (vocab_offsets, 0..) |entry_offset, index| {
        if (entry_offset > vocab_strings.len) return error.InvalidVocab;
        if (index > 0 and vocab_offsets[index - 1] >= entry_offset) {
            return error.InvalidVocab;
        }
    }

    var nodes: std.ArrayList(TrieNode) = .empty;
    defer nodes.deinit(allocator);
    try nodes.append(allocator, .{});

    // Materialize the marker path even for a vocabulary with no continuation
    // entries. This gives every terminal a valid empty continuation root.
    const marker_parent = try findOrAddChild(&nodes, allocator, 0, '#');
    const continuation_trie = try findOrAddChild(&nodes, allocator, marker_parent, '#');
    nodes.items[continuation_trie].is_continuation = true;

    for (0..vocab_len) |id| {
        const full = entryBytes(vocab_strings, vocab_offsets, id);
        var node_index: u32 = 0;
        for (full) |byte| {
            node_index = try findOrAddChild(&nodes, allocator, node_index, byte);
        }
        if (nodes.items[node_index].terminal_id != none) return error.InvalidVocab;
        nodes.items[node_index].terminal_id = @intCast(id);
    }
    if (nodes.items.len > std.math.maxInt(u32)) return error.InvalidVocab;

    var dat: DatBuilder = .{};
    defer dat.deinit(allocator);
    try dat.init(allocator);
    var queue: std.ArrayList(u32) = .empty;
    defer queue.deinit(allocator);
    nodes.items[0].dat_state = 0;
    try queue.append(allocator, 0);
    var queue_head: usize = 0;
    while (queue_head < queue.items.len) {
        const parent = queue.items[queue_head];
        queue_head += 1;
        try dat.placeChildren(allocator, nodes.items, parent);
        var child = nodes.items[parent].first_child;
        while (child != none) {
            std.debug.assert(nodes.items[child].dat_state != none);
            try queue.append(allocator, child);
            child = nodes.items[child].next_sibling;
        }
    }

    const continuation_root = nodes.items[continuation_trie].dat_state;
    std.debug.assert(continuation_root != none);
    const hot = Hot{
        .base = dat.base.items,
        .check = dat.check.items,
        .value_or_id = dat.value_or_id.items,
    };
    var failures = try FailureBuilder.init(allocator, hot.check.len);
    errdefer failures.deinit(allocator);

    queue.clearRetainingCapacity();
    queue_head = 0;
    try queue.append(allocator, 0);
    try queue.append(allocator, continuation_trie);
    while (queue_head < queue.items.len) {
        const parent = queue.items[queue_head];
        queue_head += 1;
        var child = nodes.items[parent].first_child;
        while (child != none) {
            if (child != continuation_trie) {
                try failures.compute(
                    allocator,
                    &hot,
                    nodes.items,
                    child,
                    continuation_root,
                );
                try queue.append(allocator, child);
            }
            child = nodes.items[child].next_sibling;
        }
    }

    const hot_base = try dat.base.toOwnedSlice(allocator);
    errdefer allocator.free(hot_base);
    const hot_check = try dat.check.toOwnedSlice(allocator);
    errdefer allocator.free(hot_check);
    const hot_values = try dat.value_or_id.toOwnedSlice(allocator);
    errdefer allocator.free(hot_values);
    const cold_pops = try failures.pops.toOwnedSlice(allocator);
    errdefer allocator.free(cold_pops);

    const result = Automaton{
        .hot = .{
            .base = hot_base,
            .check = hot_check,
            .value_or_id = hot_values,
        },
        .cold = .{
            .failure = failures.failure,
            .pop_offsets = failures.pop_offsets,
            .pop_counts = failures.pop_counts,
            .pops = cold_pops,
        },
        .base_root = 0,
        .continuation_root = continuation_root,
        .state_count = @intCast(nodes.items.len),
        .vocab_len = @intCast(vocab_len),
    };
    validate(&result, vocab_strings, vocab_offsets);
    if (comptime validate_reference) {
        try validateReference(
            allocator,
            &result,
            nodes.items,
            vocab_strings,
            vocab_offsets,
        );
    }
    return result;
}

fn findOrAddChild(
    nodes: *std.ArrayList(TrieNode),
    allocator: std.mem.Allocator,
    parent: u32,
    byte: u8,
) !u32 {
    var child = nodes.items[parent].first_child;
    while (child != none) {
        if (nodes.items[child].byte == byte) return child;
        child = nodes.items[child].next_sibling;
    }
    if (nodes.items.len >= std.math.maxInt(u32)) return error.InvalidVocab;
    const new_child: u32 = @intCast(nodes.items.len);
    const byte_depth_sum = @addWithOverflow(nodes.items[parent].byte_depth, 1);
    if (byte_depth_sum[1] != 0) return error.InvalidVocab;
    try nodes.append(allocator, .{
        .next_sibling = nodes.items[parent].first_child,
        .parent = parent,
        .byte_depth = byte_depth_sum[0],
        .byte = byte,
        .is_continuation = nodes.items[parent].is_continuation,
    });
    nodes.items[parent].first_child = new_child;
    return new_child;
}

fn entryBytes(
    vocab_strings: []const u8,
    vocab_offsets: []const u32,
    id: usize,
) []const u8 {
    const start: usize = vocab_offsets[id];
    const end: usize = vocab_offsets[id + 1];
    return vocab_strings[start..end];
}

fn requireValid(condition: bool) void {
    if (!condition) @panic("invalid LinMaxMatch double-array automaton");
}

fn validate(
    self: *const Automaton,
    vocab_strings: []const u8,
    vocab_offsets: []const u32,
) void {
    const state_slots = self.hot.check.len;
    requireValid(state_slots > 0);
    requireValid(state_slots <= std.math.maxInt(u32));
    requireValid(self.hot.base.len == state_slots);
    requireValid(self.hot.value_or_id.len == state_slots);
    requireValid(self.cold.failure.len == state_slots);
    requireValid(self.cold.pop_offsets.len == state_slots);
    requireValid(self.cold.pop_counts.len == state_slots);
    requireValid(self.base_root == 0);
    requireValid(self.continuation_root < state_slots);
    requireValid(self.hot.check[0] == slot_bias);
    requireValid(self.cold.failure[0] == 0);
    requireValid(self.cold.pop_counts[0] == 0);
    requireValid(self.cold.failure[self.continuation_root] == 0);
    requireValid(self.cold.pop_counts[self.continuation_root] == 0);

    var occupied_count: usize = 0;
    for (0..state_slots) |slot| {
        const owner = self.hot.check[slot];
        if (owner == empty_slot) {
            requireValid(self.hot.base[slot] == empty_slot);
            requireValid(self.hot.value_or_id[slot] == empty_slot);
            requireValid(self.cold.failure[slot] == empty_slot);
            requireValid(self.cold.pop_counts[slot] == empty_slot);
            continue;
        }
        occupied_count += 1;
        const value = self.hot.value_or_id[slot];
        requireValid(value <= self.vocab_len);
        const failure_code = self.cold.failure[slot];
        requireValid(failure_code <= state_slots);
        const pop_offset: usize = self.cold.pop_offsets[slot];
        const pop_count: usize = self.cold.pop_counts[slot];
        requireValid(pop_offset <= self.cold.pops.len);
        requireValid(pop_count <= self.cold.pops.len - pop_offset);
        if (failure_code == 0) {
            requireValid(pop_count == 0);
        } else {
            requireValid(pop_count > 0);
        }

        if (slot != 0) {
            const parent = owner - slot_bias;
            requireValid(parent < state_slots);
            const biased_offset = self.hot.base[parent];
            requireValid(biased_offset != empty_slot);
            const transition_offset: usize = biased_offset - slot_bias;
            requireValid(slot >= transition_offset);
            const byte = slot - transition_offset;
            requireValid(byte <= std.math.maxInt(u8));
            requireValid(transition(&self.hot, parent, @intCast(byte)).? == slot);
        }
        if (slot != self.continuation_root and value != empty_slot) {
            requireValid(failure_code == self.continuation_root + slot_bias);
            requireValid(pop_count == 1);
            requireValid(self.cold.pops[pop_offset] == value - slot_bias);
        }
    }
    requireValid(occupied_count == self.state_count);
    for (self.cold.pops) |id| requireValid(id < self.vocab_len);

    // Replaying both key sets proves that DAT placement preserved the exact
    // BytesIndex semantics: base keys are full spellings, continuation keys drop
    // exactly two bytes, and even an empty stripped key lands on the marker root.
    for (0..self.vocab_len) |id| {
        const full = entryBytes(vocab_strings, vocab_offsets, id);
        const base_state = follow(&self.hot, self.base_root, full) orelse {
            @panic("missing base spelling in LinMaxMatch DAT");
        };
        requireValid(terminalId(&self.hot, base_state).? == id);
        if (std.mem.startsWith(u8, full, "##")) {
            const continuation_state = follow(
                &self.hot,
                self.continuation_root,
                full[2..],
            ) orelse @panic("missing continuation spelling in LinMaxMatch DAT");
            requireValid(terminalId(&self.hot, continuation_state).? == id);
        }
    }
}

const ReferenceMatch = struct {
    id: u32,
    len: usize,
};

fn lookupBaseReference(
    vocab_strings: []const u8,
    vocab_offsets: []const u32,
    bytes: []const u8,
) ?u32 {
    for (0..vocab_offsets.len - 1) |id| {
        if (std.mem.eql(u8, bytes, entryBytes(vocab_strings, vocab_offsets, id))) {
            return @intCast(id);
        }
    }
    return null;
}

fn lookupContinuationReference(
    vocab_strings: []const u8,
    vocab_offsets: []const u32,
    bytes: []const u8,
) ?u32 {
    for (0..vocab_offsets.len - 1) |id| {
        const full = entryBytes(vocab_strings, vocab_offsets, id);
        if (!std.mem.startsWith(u8, full, "##")) continue;
        if (std.mem.eql(u8, bytes, full[2..])) return @intCast(id);
    }
    return null;
}

fn longestPrefixReference(
    vocab_strings: []const u8,
    vocab_offsets: []const u32,
    bytes: []const u8,
    first_piece: bool,
) ?ReferenceMatch {
    var end = bytes.len;
    while (end > 0) {
        const candidate = bytes[0..end];
        const id = if (first_piece)
            lookupBaseReference(vocab_strings, vocab_offsets, candidate)
        else
            lookupContinuationReference(vocab_strings, vocab_offsets, candidate);
        if (id) |matched_id| return .{ .id = matched_id, .len = end };
        end -= 1;
    }
    return null;
}

fn encodeReference(
    allocator: std.mem.Allocator,
    vocab_strings: []const u8,
    vocab_offsets: []const u32,
    word: []const u8,
    unk_id: u32,
    out: *std.ArrayList(u32),
) !void {
    const first_new_id = out.items.len;
    var remaining = word;
    var first_piece = true;
    while (remaining.len > 0) {
        const matched = longestPrefixReference(
            vocab_strings,
            vocab_offsets,
            remaining,
            first_piece,
        ) orelse {
            out.items.len = first_new_id;
            try out.append(allocator, unk_id);
            return;
        };
        try out.append(allocator, matched.id);
        remaining = remaining[matched.len..];
        first_piece = false;
    }
}

fn nodeSpelling(
    nodes: []const TrieNode,
    node_index: u32,
    buffer: []u8,
) []const u8 {
    const depth: usize = nodes[node_index].byte_depth;
    if (depth > buffer.len) return &.{};
    var cursor = node_index;
    var write = depth;
    while (cursor != 0) {
        const parent = nodes[cursor].parent;
        if (parent == none or write == 0) return &.{};
        write -= 1;
        buffer[write] = nodes[cursor].byte;
        cursor = parent;
    }
    if (write != 0) return &.{};
    return buffer[0..depth];
}

fn validateReference(
    allocator: std.mem.Allocator,
    automaton: *const Automaton,
    nodes: []const TrieNode,
    vocab_strings: []const u8,
    vocab_offsets: []const u32,
) BuildError!void {
    const first_buffer = try allocator.alloc(u8, vocab_strings.len);
    defer allocator.free(first_buffer);
    const second_buffer = try allocator.alloc(u8, vocab_strings.len);
    defer allocator.free(second_buffer);
    const dat_to_trie = try allocator.alloc(u32, automaton.hot.check.len);
    defer allocator.free(dat_to_trie);
    @memset(dat_to_trie, none);
    for (nodes, 0..) |node, node_index| {
        if (node.dat_state != none) dat_to_trie[node.dat_state] = @intCast(node_index);
    }

    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(allocator);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(allocator);
    for (0..vocab_offsets.len - 1) |id| {
        const full = entryBytes(vocab_strings, vocab_offsets, id);
        expected.clearRetainingCapacity();
        actual.clearRetainingCapacity();
        try encodeReference(allocator, vocab_strings, vocab_offsets, full, 0, &expected);
        _ = try automaton.encode(allocator, full, 0, &actual);
        if (!std.mem.eql(u32, expected.items, actual.items)) return error.InvalidVocab;
    }

    for (nodes, 0..) |node, node_index_u32| {
        const full = nodeSpelling(nodes, @intCast(node_index_u32), first_buffer);
        if (node.byte_depth != full.len) return error.InvalidVocab;
        if (full.len > 0) {
            expected.clearRetainingCapacity();
            actual.clearRetainingCapacity();
            try encodeReference(allocator, vocab_strings, vocab_offsets, full, 0, &expected);
            _ = try automaton.encode(allocator, full, 0, &actual);
            if (!std.mem.eql(u32, expected.items, actual.items)) return error.InvalidVocab;
        }

        const state = node.dat_state;
        if (state == none) return error.InvalidVocab;
        const failure_code = automaton.cold.failure[state];
        const pop_offset: usize = automaton.cold.pop_offsets[state];
        const pop_count: usize = automaton.cold.pop_counts[state];
        if (failure_code == 0) {
            if (pop_count != 0) return error.InvalidVocab;
            if (node_index_u32 == 0 or state == automaton.continuation_root) continue;

            // A null link is valid only when greedy reference pops either cannot
            // start or reach a suffix that is not represented by any trie node.
            var remaining = full;
            var first_piece = true;
            var pop_steps: usize = 0;
            while (longestPrefixReference(
                vocab_strings,
                vocab_offsets,
                remaining,
                first_piece,
            )) |matched| {
                pop_steps += 1;
                if (pop_steps > full.len) return error.InvalidVocab;
                remaining = remaining[matched.len..];
                if (remaining.len == 0) return error.InvalidVocab;
                if (follow(&automaton.hot, automaton.base_root, remaining) != null) {
                    return error.InvalidVocab;
                }
                if (follow(&automaton.hot, automaton.continuation_root, remaining) != null) {
                    return error.InvalidVocab;
                }
                first_piece = false;
            }
            continue;
        }
        const failure_state = failure_code - slot_bias;
        const failure_trie = dat_to_trie[failure_state];
        if (failure_trie == none) return error.InvalidVocab;
        const failure_full = nodeSpelling(nodes, failure_trie, second_buffer);
        const prefix_len: usize = if (nodes[failure_trie].is_continuation) 2 else 0;
        if (failure_full.len < prefix_len) return error.InvalidVocab;
        const failure_logical = failure_full[prefix_len..];

        expected.clearRetainingCapacity();
        var remaining = full;
        var first_piece = true;
        var pop_steps: usize = 0;
        while (!std.mem.eql(u8, remaining, failure_logical)) {
            pop_steps += 1;
            if (pop_steps > full.len) return error.InvalidVocab;
            if (remaining.len <= failure_logical.len) return error.InvalidVocab;
            if (!std.mem.endsWith(u8, remaining, failure_logical)) {
                return error.InvalidVocab;
            }
            const matched = longestPrefixReference(
                vocab_strings,
                vocab_offsets,
                remaining,
                first_piece,
            ) orelse return error.InvalidVocab;
            if (matched.len > remaining.len - failure_logical.len) {
                return error.InvalidVocab;
            }
            try expected.append(allocator, matched.id);
            remaining = remaining[matched.len..];
            first_piece = false;
        }
        if (!std.mem.eql(
            u32,
            expected.items,
            automaton.cold.pops[pop_offset..][0..pop_count],
        )) return error.InvalidVocab;
    }
}

const TestVocab = struct {
    strings: []u8,
    offsets: []u32,

    fn init(allocator: std.mem.Allocator, entries: []const []const u8) !TestVocab {
        var strings: std.ArrayList(u8) = .empty;
        defer strings.deinit(allocator);
        var offsets: std.ArrayList(u32) = .empty;
        defer offsets.deinit(allocator);
        try offsets.append(allocator, 0);
        for (entries) |entry| {
            try strings.appendSlice(allocator, entry);
            if (strings.items.len > std.math.maxInt(u32)) return error.InvalidVocab;
            try offsets.append(allocator, @intCast(strings.items.len));
        }
        const owned_offsets = try offsets.toOwnedSlice(allocator);
        errdefer allocator.free(owned_offsets);
        const owned_strings = try strings.toOwnedSlice(allocator);
        return .{
            .strings = owned_strings,
            .offsets = owned_offsets,
        };
    }

    fn deinit(self: *TestVocab, allocator: std.mem.Allocator) void {
        allocator.free(self.offsets);
        allocator.free(self.strings);
    }
};

test "LinMaxMatch build certifies every spelling and failure-pop pair" {
    // This is the paper's multi-pop example, plus multibyte terminals. The
    // constructor differential checks every trie node, not just successful words.
    const entries = [_][]const u8{
        "[UNK]", "a", "abcdx", "##b", "##c", "##cdy", "##dz",
        "é",
        "##é",
    };
    var vocab = try TestVocab.init(std.testing.allocator, &entries);
    defer vocab.deinit(std.testing.allocator);
    var automaton = try buildInternal(
        std.testing.allocator,
        vocab.strings,
        vocab.offsets,
        true,
    );
    defer automaton.deinit(std.testing.allocator);

    var saw_multiple_pops = false;
    for (automaton.cold.pop_counts) |count| {
        if (count > 1) saw_multiple_pops = true;
    }
    try std.testing.expect(saw_multiple_pops);

    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(std.testing.allocator);
    _ = try automaton.encode(std.testing.allocator, "abcdz", 0, &out);
    try std.testing.expectEqualSlices(u32, &.{ 1, 3, 4, 6 }, out.items);
}

test "LinMaxMatch stats distinguish single and general failure pops" {
    const entries = [_][]const u8{ "[UNK]", "a", "abcdx", "##b", "##c", "##cdy", "##dz" };
    var vocab = try TestVocab.init(std.testing.allocator, &entries);
    defer vocab.deinit(std.testing.allocator);
    var automaton = try build(std.testing.allocator, vocab.strings, vocab.offsets);
    defer automaton.deinit(std.testing.allocator);
    var stats: PopStats = .{};
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(std.testing.allocator);
    _ = try automaton.encodeWithStats(
        std.testing.allocator,
        "abcdz",
        0,
        &out,
        &stats,
    );
    try std.testing.expect(stats.transitions > 0);
    try std.testing.expect(stats.lengths[1] > 0);
    try std.testing.expect(stats.lengths[2] > 0);
}
