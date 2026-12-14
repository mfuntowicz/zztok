const std = @import("std");
const bpe = @import("bpe.zig");
const proposal_module = @import("bpe_proposal.zig");
const model_module = @import("../model/model.zig");

pub const no_id = proposal_module.no_id;

/// Forward AC overlays the E4 canonical trie. The E4 proposal tables remain
/// unchanged; failure, output, and depth arrays are opt-in E5 allocations.
pub const Automaton = struct {
    allocator: std.mem.Allocator,
    proposal: proposal_module.Proposal,
    failure: []u32,
    output: []u32,
    depth: []u32,
    max_terminal_len: u32,

    pub fn build(allocator: std.mem.Allocator, model: *const model_module.Model) !?Automaton {
        var proposal = (try proposal_module.Proposal.build(allocator, model)) orelse {
            return null;
        };
        errdefer proposal.deinit();
        const node_count = proposal.nodes.len;
        const failure = try allocator.alloc(u32, node_count);
        errdefer allocator.free(failure);
        const output = try allocator.alloc(u32, node_count);
        errdefer allocator.free(output);
        const depth = try allocator.alloc(u32, node_count);
        errdefer allocator.free(depth);
        @memset(failure, 0);
        @memset(output, no_id);
        @memset(depth, 0);

        const queue = try allocator.alloc(u32, node_count);
        defer allocator.free(queue);
        var queue_begin: usize = 0;
        var queue_end: usize = 0;
        const root_edge_count = proposal.nodes[0].edge_count;
        for (0..root_edge_count) |edge_index| {
            const edge = proposal.edgeAt(0, @intCast(edge_index));
            depth[edge.child] = 1;
            queue[queue_end] = edge.child;
            queue_end += 1;
        }

        var max_terminal_len: u32 = 0;
        while (queue_begin < queue_end) {
            const parent = queue[queue_begin];
            queue_begin += 1;
            const terminal = proposal.terminalAt(parent);
            if (terminal != no_id) max_terminal_len = @max(max_terminal_len, depth[parent]);
            const parent_edge_count = proposal.nodes[parent].edge_count;
            for (0..parent_edge_count) |edge_index| {
                const edge = proposal.edgeAt(parent, @intCast(edge_index));
                std.debug.assert(depth[edge.child] == 0);
                depth[edge.child] = depth[parent] + 1;
                var candidate_failure = failure[parent];
                var next = proposal.transition(candidate_failure, edge.byte);
                while (next == no_id and candidate_failure != 0) {
                    candidate_failure = failure[candidate_failure];
                    next = proposal.transition(candidate_failure, edge.byte);
                }
                failure[edge.child] = if (next == no_id) 0 else next;
                const failed = failure[edge.child];
                if (proposal.terminalAt(failed) != no_id) {
                    output[edge.child] = failed;
                } else {
                    output[edge.child] = output[failed];
                }
                queue[queue_end] = edge.child;
                queue_end += 1;
            }
        }
        std.debug.assert(queue_end + 1 == node_count);
        for (1..node_count) |node_index| {
            if (proposal.terminalAt(@intCast(node_index)) != no_id) {
                max_terminal_len = @max(max_terminal_len, depth[node_index]);
            }
        }

        return .{
            .allocator = allocator,
            .proposal = proposal,
            .failure = failure,
            .output = output,
            .depth = depth,
            .max_terminal_len = max_terminal_len,
        };
    }

    pub fn deinit(self: *Automaton) void {
        self.proposal.deinit();
        self.allocator.free(self.failure);
        self.allocator.free(self.output);
        self.allocator.free(self.depth);
        self.* = undefined;
    }

    pub fn byteCount(self: *const Automaton) usize {
        return self.proposal.sharedByteCount() +
            self.failure.len * @sizeOf(u32) * 3;
    }

    pub fn step(self: *const Automaton, initial_state: u32, byte: u8) u32 {
        std.debug.assert(initial_state < self.failure.len);
        var state = initial_state;
        while (true) {
            const next = self.proposal.transition(state, byte);
            if (next != no_id) return next;
            if (state == 0) return 0;
            state = self.failure[state];
        }
    }
};

pub const PrefixNode = extern struct {
    last: u32 = no_id,
    parent: u32 = no_id,
    depth: u32 = 0,
    valid: bool = false,
};

const Candidate = struct {
    id: u32,
    parent: u32,
};

pub const Stats = struct {
    output_states_visited: u64 = 0,
    terminal_candidates: u64 = 0,
    nonterminal_output_states: u64 = 0,
    selected_candidates: u64 = 0,
    parent_invalid_candidates: u64 = 0,
    candidates_skipped: u64 = 0,
    compatibility_checks: u64 = 0,
    exact_fallbacks: u64 = 0,
    nonunique_candidates: u64 = 0,
    stable_queries: u64 = 0,
    lca_steps: u64 = 0,
    slow_path_comparisons: u64 = 0,
};

pub const AppendResult = struct {
    newly_stable_start: u32,
    newly_stable_count: u32,
    stable_token_count: u32,
    stable_byte_count: u32,
    pending_byte_count: u32,
};

/// One immutable-identity model-stage byte piece. Arbitrary bytes, including a
/// partial UTF-8 scalar, are legal input; text-level UTF-8 policy belongs to
/// the persistent Session API.
pub const PrefixIndex = struct {
    allocator: std.mem.Allocator,
    model: *const model_module.Model,
    automaton: *const Automaton,
    bytes: std.ArrayList(u8) = .empty,
    nodes: std.ArrayList(PrefixNode) = .empty,
    ac_state: u32 = 0,
    pair_scratch: proposal_module.Scratch = .{},
    pair_check: proposal_module.PairCheck,
    oracle_scratch: bpe.Scratch = .{},
    oracle_ids: std.ArrayList(u32) = .empty,
    slow_left: std.ArrayList(u32) = .empty,
    slow_right: std.ArrayList(u32) = .empty,
    committed_token_count: u32 = 0,
    committed_byte_count: u32 = 0,
    assert_unique: bool = false,
    statistics: ?*Stats = null,

    pub fn init(
        allocator: std.mem.Allocator,
        model: *const model_module.Model,
        automaton: *const Automaton,
        pair_check: proposal_module.PairCheck,
    ) !PrefixIndex {
        var result: PrefixIndex = .{
            .allocator = allocator,
            .model = model,
            .automaton = automaton,
            .pair_check = pair_check,
        };
        errdefer result.deinit();
        try result.nodes.append(allocator, .{ .valid = true });
        if (pair_check == .cached) {
            try result.pair_scratch.initCache(
                allocator,
                proposal_module.pair_cache_capacity_default,
            );
        }
        return result;
    }

    pub fn deinit(self: *PrefixIndex) void {
        self.bytes.deinit(self.allocator);
        self.nodes.deinit(self.allocator);
        self.pair_scratch.deinit(self.allocator);
        self.oracle_scratch.deinit(self.allocator);
        self.oracle_ids.deinit(self.allocator);
        self.slow_left.deinit(self.allocator);
        self.slow_right.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn reset(self: *PrefixIndex) void {
        self.bytes.clearRetainingCapacity();
        self.nodes.clearRetainingCapacity();
        self.nodes.appendAssumeCapacity(.{ .valid = true });
        self.ac_state = 0;
        self.committed_token_count = 0;
        self.committed_byte_count = 0;
        self.pair_scratch.clearPairCache();
    }

    /// Append raw model-stage bytes without publishing IDs. Call stableCount or
    /// appendStable to query the conservative commitment frontier.
    pub fn append(self: *PrefixIndex, input: []const u8) !void {
        if (input.len > std.math.maxInt(u32) - self.bytes.items.len) return error.Unsupported;
        try self.bytes.ensureUnusedCapacity(self.allocator, input.len);
        try self.nodes.ensureUnusedCapacity(self.allocator, input.len);
        for (input) |byte| try self.appendByte(byte);
    }

    fn appendByte(self: *PrefixIndex, byte: u8) !void {
        self.bytes.appendAssumeCapacity(byte);
        self.nodes.appendAssumeCapacity(.{});
        const prefix_end = self.bytes.items.len;
        self.ac_state = self.automaton.step(self.ac_state, byte);
        var candidate: ?Candidate = null;
        var terminal_state = self.ac_state;
        while (terminal_state != no_id) {
            if (self.statistics) |stats| stats.output_states_visited += 1;
            const id = self.automaton.proposal.terminalAt(terminal_state);
            if (self.statistics) |stats| {
                if (id == no_id) {
                    stats.nonterminal_output_states += 1;
                } else {
                    stats.terminal_candidates += 1;
                }
            }
            if (id != no_id) {
                const token_len = self.automaton.depth[terminal_state];
                if (token_len == 0 or token_len > prefix_end) return error.InvalidPrefix;
                const parent: u32 = @intCast(prefix_end - token_len);
                if (parent >= self.nodes.items.len) return error.InvalidPrefix;
                const parent_node = self.nodes.items[parent];
                if (parent_node.valid) {
                    var compatible = true;
                    if (parent != 0) {
                        if (self.statistics) |stats| stats.compatibility_checks += 1;
                        compatible = try proposal_module.pairCompatible(
                            self.allocator,
                            self.model,
                            &self.pair_scratch,
                            parent_node.last,
                            id,
                            self.pair_check,
                        );
                    }
                    if (compatible) {
                        if (candidate != null) {
                            if (self.statistics) |stats| stats.nonunique_candidates += 1;
                            if (self.assert_unique) return error.NonUniqueCandidate;
                        } else {
                            candidate = .{ .id = id, .parent = parent };
                            if (self.statistics) |stats| stats.selected_candidates += 1;
                            if (!self.assert_unique) break;
                        }
                    } else if (self.statistics) |stats| {
                        stats.candidates_skipped += 1;
                    }
                } else if (self.statistics) |stats| {
                    stats.parent_invalid_candidates += 1;
                }
            }
            if (terminal_state == self.automaton.output[terminal_state]) {
                return error.InvalidPrefix;
            }
            terminal_state = self.automaton.output[terminal_state];
        }

        if (candidate) |selected| {
            const parent_depth = self.nodes.items[selected.parent].depth;
            self.nodes.items[prefix_end] = .{
                .last = selected.id,
                .parent = selected.parent,
                .depth = parent_depth + 1,
                .valid = true,
            };
        } else {
            try self.reconstructExact(prefix_end);
        }
    }

    fn reconstructExact(self: *PrefixIndex, prefix_end: usize) !void {
        if (self.statistics) |stats| stats.exact_fallbacks += 1;
        self.oracle_ids.clearRetainingCapacity();
        try bpe.encodeRanked(
            self.allocator,
            self.model,
            &self.oracle_scratch,
            self.bytes.items[0..prefix_end],
            &self.oracle_ids,
        );
        var cursor: u32 = 0;
        for (self.oracle_ids.items) |id| {
            const surface = self.model.vocabString(id);
            if (surface.len == 0 or surface.len > prefix_end - cursor) {
                return error.InvalidPrefix;
            }
            const parent = cursor;
            if (!self.nodes.items[parent].valid) return error.InvalidPrefix;
            cursor += @intCast(surface.len);
            const parent_depth = self.nodes.items[parent].depth;
            self.nodes.items[cursor] = .{
                .last = id,
                .parent = parent,
                .depth = parent_depth + 1,
                .valid = true,
            };
        }
        if (cursor != prefix_end) return error.InvalidPrefix;
    }

    /// Materialize any prefix by depth, filling backward without a temporary
    /// reverse pass. Existing output is replaced, not appended.
    pub fn materialize(self: *const PrefixIndex, prefix_end: usize, out: *std.ArrayList(u32)) !void {
        if (prefix_end >= self.nodes.items.len) return error.InvalidPrefix;
        if (!self.nodes.items[prefix_end].valid) return error.InvalidPrefix;
        out.clearRetainingCapacity();
        try self.appendMaterialized(prefix_end, out);
    }

    fn appendMaterialized(
        self: *const PrefixIndex,
        prefix_end: usize,
        out: *std.ArrayList(u32),
    ) !void {
        const depth = self.nodes.items[prefix_end].depth;
        const old_len = out.items.len;
        try out.resize(self.allocator, old_len + depth);
        var output_index = old_len + depth;
        var cursor: u32 = @intCast(prefix_end);
        while (cursor != 0) {
            const node = self.nodes.items[cursor];
            if (!node.valid or output_index == old_len) return error.InvalidPrefix;
            output_index -= 1;
            out.items[output_index] = node.last;
            if (node.parent >= cursor) return error.InvalidPrefix;
            cursor = node.parent;
        }
        if (output_index != old_len) return error.InvalidPrefix;
    }

    /// Straightforward certificate reference: reconstruct every path in the
    /// conservative cut window and compare token IDs directly.
    pub fn stableCountSlow(self: *PrefixIndex, prefix_end: usize) !u32 {
        if (prefix_end >= self.nodes.items.len) return error.InvalidPrefix;
        const maximum = self.automaton.max_terminal_len;
        const first = if (prefix_end > maximum) prefix_end - maximum + 1 else 0;
        var common: ?u32 = null;
        for (first..prefix_end + 1) |endpoint| {
            try self.materialize(endpoint, &self.slow_left);
            if (common == null) {
                common = @intCast(self.slow_left.items.len);
                std.mem.swap(std.ArrayList(u32), &self.slow_left, &self.slow_right);
                continue;
            }
            var index: u32 = 0;
            const limit = @min(common.?, self.slow_left.items.len);
            while (index < limit) : (index += 1) {
                if (self.slow_left.items[index] != self.slow_right.items[index]) break;
            }
            common = index;
            if (self.statistics) |stats| stats.slow_path_comparisons += 1;
        }
        return common orelse return error.InvalidPrefix;
    }

    /// Optimized certificate: LCA on the immutable prefix tree. Aligning depths
    /// and walking parents computes exactly the same longest common token prefix
    /// without materializing any candidate path.
    pub fn stableCount(self: *PrefixIndex, prefix_end: usize) !u32 {
        if (prefix_end >= self.nodes.items.len) return error.InvalidPrefix;
        if (!self.nodes.items[prefix_end].valid) return error.InvalidPrefix;
        if (self.statistics) |stats| stats.stable_queries += 1;
        const maximum = self.automaton.max_terminal_len;
        const first = if (prefix_end > maximum) prefix_end - maximum + 1 else 0;
        var common: u32 = @intCast(first);
        for (first + 1..prefix_end + 1) |endpoint| {
            common = try self.lowestCommonAncestor(common, @intCast(endpoint));
        }
        return self.nodes.items[common].depth;
    }

    fn lowestCommonAncestor(self: *PrefixIndex, initial_left: u32, initial_right: u32) !u32 {
        var left = initial_left;
        var right = initial_right;
        var steps: u32 = 0;
        const step_limit: u32 = @intCast(self.nodes.items.len * 2);
        while (self.nodes.items[left].depth > self.nodes.items[right].depth) {
            left = self.nodes.items[left].parent;
            steps += 1;
            if (steps > step_limit) return error.InvalidPrefix;
        }
        while (self.nodes.items[right].depth > self.nodes.items[left].depth) {
            right = self.nodes.items[right].parent;
            steps += 1;
            if (steps > step_limit) return error.InvalidPrefix;
        }
        while (left != right) {
            if (left == 0 or right == 0) return error.InvalidPrefix;
            left = self.nodes.items[left].parent;
            right = self.nodes.items[right].parent;
            steps += 1;
            if (steps > step_limit) return error.InvalidPrefix;
        }
        if (self.statistics) |stats| stats.lca_steps += steps;
        return left;
    }

    fn stableEndpoint(self: *const PrefixIndex, prefix_end: usize, stable_count: u32) !u32 {
        if (stable_count > self.nodes.items[prefix_end].depth) return error.InvalidPrefix;
        var cursor: u32 = @intCast(prefix_end);
        const steps = self.nodes.items[prefix_end].depth - stable_count;
        for (0..steps) |_| cursor = self.nodes.items[cursor].parent;
        return cursor;
    }

    /// Append bytes and publish only the newly certified stable suffix of the
    /// common prefix. Previously emitted IDs are never rewritten.
    pub fn appendStable(self: *PrefixIndex, input: []const u8, out: *std.ArrayList(u32)) !AppendResult {
        const previous_count = self.committed_token_count;
        try self.append(input);
        const prefix_end = self.bytes.items.len;
        const stable_count = try self.stableCount(prefix_end);
        if (stable_count < previous_count) return error.InvalidPrefix;
        const stable_endpoint = try self.stableEndpoint(prefix_end, stable_count);
        if (stable_endpoint < self.committed_byte_count) return error.InvalidPrefix;
        try self.appendStableRange(stable_endpoint, previous_count, stable_count, out);
        self.committed_token_count = stable_count;
        self.committed_byte_count = stable_endpoint;
        return .{
            .newly_stable_start = previous_count,
            .newly_stable_count = stable_count - previous_count,
            .stable_token_count = stable_count,
            .stable_byte_count = stable_endpoint,
            .pending_byte_count = @intCast(prefix_end - stable_endpoint),
        };
    }

    fn appendStableRange(
        self: *const PrefixIndex,
        endpoint: u32,
        first_depth: u32,
        final_depth: u32,
        out: *std.ArrayList(u32),
    ) !void {
        if (first_depth > final_depth) return error.InvalidPrefix;
        if (final_depth > self.nodes.items[endpoint].depth) return error.InvalidPrefix;
        const old_len = out.items.len;
        const added = final_depth - first_depth;
        try out.resize(self.allocator, old_len + added);
        var cursor = endpoint;
        var depth = final_depth;
        while (depth > first_depth) {
            const node = self.nodes.items[cursor];
            if (!node.valid or cursor == 0) return error.InvalidPrefix;
            depth -= 1;
            out.items[old_len + depth - first_depth] = node.last;
            cursor = node.parent;
        }
        if (cursor == 0 and first_depth != 0) return error.InvalidPrefix;
    }

    /// Finalize a proven piece boundary. The entire path becomes stable, and a
    /// fresh ranked oracle checks every ID before publication.
    pub fn finish(self: *PrefixIndex, out: *std.ArrayList(u32)) !void {
        const prefix_end = self.bytes.items.len;
        self.oracle_ids.clearRetainingCapacity();
        try bpe.encodeRanked(
            self.allocator,
            self.model,
            &self.oracle_scratch,
            self.bytes.items,
            &self.oracle_ids,
        );
        var full_path: std.ArrayList(u32) = .empty;
        defer full_path.deinit(self.allocator);
        try self.materialize(prefix_end, &full_path);
        if (!std.mem.eql(u32, full_path.items, self.oracle_ids.items)) {
            return error.PrefixMismatch;
        }
        const final_depth = self.nodes.items[prefix_end].depth;
        try self.appendStableRange(
            @intCast(prefix_end),
            self.committed_token_count,
            final_depth,
            out,
        );
        self.committed_token_count = final_depth;
        self.committed_byte_count = @intCast(prefix_end);
    }
};

fn createTestModel(
    allocator: std.mem.Allocator,
    extra_pieces: []const []const u8,
    merges: []const model_module.Merge,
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
    });
}

fn expectPrefixParity(
    index: *PrefixIndex,
    oracle_scratch: *bpe.Scratch,
    expected: *std.ArrayList(u32),
    actual: *std.ArrayList(u32),
) !void {
    expected.clearRetainingCapacity();
    try bpe.encodeRanked(
        index.allocator,
        index.model,
        oracle_scratch,
        index.bytes.items,
        expected,
    );
    try index.materialize(index.bytes.items.len, actual);
    try std.testing.expectEqualSlices(u32, expected.items, actual.items);
}

test "E5 fixed-tail repair counterexample and per-prefix LCA parity" {
    // No fixed tail is safe: abcd is [ab,cd], while appending e changes the
    // first token and produces [a,bc,de] even though every token has length <= 2.
    const allocator = std.testing.allocator;
    const pieces = [_][]const u8{ "de", "cd", "bc", "ab" };
    const merges = [_]model_module.Merge{
        .{ .left_id = 'd', .right_id = 'e', .result_id = 256 },
        .{ .left_id = 'c', .right_id = 'd', .result_id = 257 },
        .{ .left_id = 'b', .right_id = 'c', .result_id = 258 },
        .{ .left_id = 'a', .right_id = 'b', .result_id = 259 },
    };
    const model = try createTestModel(allocator, &pieces, &merges);
    defer model.deinit();
    var automaton = (try Automaton.build(allocator, model)).?;
    defer automaton.deinit();
    try std.testing.expectEqual(@as(u32, 2), automaton.max_terminal_len);
    var index = try PrefixIndex.init(allocator, model, &automaton, .cached);
    defer index.deinit();
    index.assert_unique = true;
    var stats: Stats = .{};
    index.statistics = &stats;
    var oracle_scratch: bpe.Scratch = .{};
    defer oracle_scratch.deinit(allocator);
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(allocator);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(allocator);
    var committed: std.ArrayList(u32) = .empty;
    defer committed.deinit(allocator);

    const alphabet = "abcde";
    for (0..5) |prefix_len| {
        try index.append("abcde"[prefix_len .. prefix_len + 1]);
        try expectPrefixParity(&index, &oracle_scratch, &expected, &actual);
        const fast = try index.stableCount(prefix_len + 1);
        const slow = try index.stableCountSlow(prefix_len + 1);
        try std.testing.expectEqual(slow, fast);
        if (prefix_len == 3) {
            try std.testing.expectEqualSlices(u32, &.{ 259, 257 }, expected.items);
            try std.testing.expectEqual(@as(u32, 0), fast);
        }
        const stable_result = try index.appendStable("", &committed);
        try std.testing.expectEqual(fast, stable_result.stable_token_count);

        for (0..126) |continuation_code| {
            var code = continuation_code;
            var continuation: [3]u8 = undefined;
            var continuation_len: usize = 0;
            for (0..3) |position| {
                const choice = code % 6;
                code /= 6;
                if (choice == alphabet.len) continue;
                continuation[continuation_len] = alphabet[choice];
                continuation_len += 1;
                _ = position;
            }
            var future: std.ArrayList(u8) = .empty;
            defer future.deinit(allocator);
            try future.appendSlice(allocator, "abcde"[0 .. prefix_len + 1]);
            try future.appendSlice(allocator, continuation[0..continuation_len]);
            expected.clearRetainingCapacity();
            try bpe.encodeRanked(
                allocator,
                model,
                &oracle_scratch,
                future.items,
                &expected,
            );
            try std.testing.expect(expected.items.len >= committed.items.len);
            try std.testing.expectEqualSlices(u32, committed.items, expected.items[0..committed.items.len]);
        }
    }
    try index.finish(&committed);
    try std.testing.expectEqualSlices(u32, &.{ 'a', 258, 256 }, committed.items);
    try std.testing.expectEqual(@as(u64, 0), stats.exact_fallbacks);
    try std.testing.expectEqual(@as(u64, 0), stats.nonunique_candidates);
}

test "E5 byte prefixes accept partial UTF-8 and snapshots never mutate state" {
    const allocator = std.testing.allocator;
    const model = try createTestModel(allocator, &.{}, &.{});
    defer model.deinit();
    var automaton = (try Automaton.build(allocator, model)).?;
    defer automaton.deinit();
    var index = try PrefixIndex.init(allocator, model, &automaton, .reencode);
    defer index.deinit();
    index.assert_unique = true;
    var oracle_scratch: bpe.Scratch = .{};
    defer oracle_scratch.deinit(allocator);
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(allocator);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(allocator);
    const input = [_]u8{ 0xe4, 0xb8, 0xad, 0x00, 0xff };
    for (input) |byte| {
        try index.append(&.{byte});
        try expectPrefixParity(&index, &oracle_scratch, &expected, &actual);
        const before_len = index.bytes.items.len;
        try index.materialize(index.bytes.items.len, &actual);
        try std.testing.expectEqual(before_len, index.bytes.items.len);
        try std.testing.expectEqual(
            try index.stableCount(index.bytes.items.len),
            try index.stableCountSlow(index.bytes.items.len),
        );
    }
}
