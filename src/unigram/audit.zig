const std = @import("std");
const builtin = @import("builtin");
const viterbi = @import("viterbi.zig");
const dominance = @import("dominance.zig");

pub const Options = struct {
    ordinary_words: ?[]const u64 = null,
    corpus_frequencies: ?[]const u64 = null,
    input_bytes_max: u32 = dominance.default_input_bytes_max,
    recursive: bool = false,
};

fn bitIsSet(words: []const u64, id: u32) bool {
    const word = @as(usize, id) / 64;
    const bit: u6 = @intCast(id % 64);
    return (words[word] & (@as(u64, 1) << bit)) != 0;
}

fn setBit(words: []u64, id: u32) void {
    const word = @as(usize, id) / 64;
    const bit: u6 = @intCast(id % 64);
    words[word] |= @as(u64, 1) << bit;
}

fn clearBit(words: []u64, id: u32) void {
    const word = @as(usize, id) / 64;
    const bit: u6 = @intCast(id % 64);
    words[word] &= ~(@as(u64, 1) << bit);
}

fn ordinaryAllowed(
    vocabulary: *const viterbi.Vocabulary,
    ordinary_words: ?[]const u64,
    id: u32,
) bool {
    if (id == vocabulary.unk_id) return false;
    if (ordinary_words) |words| return bitIsSet(words, id);
    return true;
}

fn unitCount(bytes: []const u8) u32 {
    std.debug.assert(std.unicode.utf8ValidateSlice(bytes));
    var count: u32 = 0;
    for (bytes) |byte| {
        if ((byte & 0xc0) != 0x80) count += 1;
    }
    return count;
}

const SortContext = struct {
    vocabulary: *const viterbi.Vocabulary,

    fn lessThan(self: SortContext, left: u32, right: u32) bool {
        const left_bytes = self.vocabulary.string(left);
        const right_bytes = self.vocabulary.string(right);
        const left_units = unitCount(left_bytes);
        const right_units = unitCount(right_bytes);
        if (left_units != right_units) return left_units < right_units;
        if (left_bytes.len != right_bytes.len) return left_bytes.len < right_bytes.len;
        return left < right;
    }
};

fn expandId(
    vocabulary: *const viterbi.Vocabulary,
    candidates: []const dominance.Candidate,
    witness_spans: []const dominance.WitnessSpan,
    candidate_by_id: []const u32,
    id: u32,
    depth: u32,
    out: *std.ArrayList(u32),
    allocator: std.mem.Allocator,
) !void {
    if (depth >= 64) return error.WitnessRecursionTooDeep;
    const candidate_index = candidate_by_id[id];
    if (candidate_index == dominance.none) {
        try out.append(allocator, id);
        return;
    }
    const candidate = &candidates[candidate_index];
    for (witness_spans[candidate.witness_offset..][0..candidate.witness_count]) |span| {
        if (unitCount(vocabulary.string(span.id)) >= unitCount(vocabulary.string(id))) {
            return error.InvalidWitness;
        }
        try expandId(
            vocabulary,
            candidates,
            witness_spans,
            candidate_by_id,
            span.id,
            depth + 1,
            out,
            allocator,
        );
    }
}

/// Replays exact imported surfaces with only the candidate disabled. Witnesses
/// therefore use model-stage UTF-8 boundaries and stored scores, never a fresh
/// normalizer, dummy prefix, or artificial word boundary.
pub fn build(
    vocabulary: *viterbi.Vocabulary,
    options: Options,
) !*dominance.Audit {
    const allocator = vocabulary.allocator;
    var ordered_ids: std.ArrayList(u32) = .empty;
    defer ordered_ids.deinit(allocator);
    var ordinary_count: u32 = 0;
    for (0..vocabulary.scores.len) |id_index| {
        const id: u32 = @intCast(id_index);
        if (!ordinaryAllowed(vocabulary, options.ordinary_words, id)) continue;
        if (unitCount(vocabulary.string(id)) < 2) continue;
        ordinary_count += 1;
        try ordered_ids.append(allocator, id);
    }
    std.sort.pdq(u32, ordered_ids.items, SortContext{ .vocabulary = vocabulary }, SortContext.lessThan);

    var candidates: std.ArrayList(dominance.Candidate) = .empty;
    defer candidates.deinit(allocator);
    var witness_spans: std.ArrayList(dominance.WitnessSpan) = .empty;
    defer witness_spans.deinit(allocator);
    var direct_steps: std.ArrayList(dominance.ProofStep) = .empty;
    defer direct_steps.deinit(allocator);
    var proof_steps: std.ArrayList(dominance.ProofStep) = .empty;
    defer proof_steps.deinit(allocator);
    const word_count = (vocabulary.scores.len + 63) / 64;
    const protected_words = try allocator.alloc(u64, word_count);
    defer allocator.free(protected_words);
    @memset(protected_words, 0);
    const static_words = try allocator.alloc(u64, word_count);
    errdefer allocator.free(static_words);
    @memset(static_words, 0);
    const candidate_by_id = try allocator.alloc(u32, vocabulary.scores.len);
    errdefer allocator.free(candidate_by_id);
    @memset(candidate_by_id, dominance.none);
    const unknown_weight = unknown_weight: {
        @setFloatMode(.strict);
        break :unknown_weight vocabulary.min_score - 10.0;
    };
    const domain = try dominance.Domain.init(
        vocabulary.scores,
        unknown_weight,
        options.input_bytes_max,
    );

    var scratch: viterbi.Scratch = .empty;
    defer scratch.deinit(allocator);
    var reverse_spans: std.ArrayList(dominance.WitnessSpan) = .empty;
    defer reverse_spans.deinit(allocator);
    var ordered_spans: std.ArrayList(dominance.WitnessSpan) = .empty;
    defer ordered_spans.deinit(allocator);
    var expanded_ids: std.ArrayList(u32) = .empty;
    defer expanded_ids.deinit(allocator);
    var unsupported_count: u32 = 0;
    var eligible_count: u32 = 0;
    var proven_count: u32 = 0;

    for (ordered_ids.items) |id| {
        const surface = vocabulary.string(id);
        var trace: viterbi.Trace = .empty;
        defer trace.deinit(allocator);
        try vocabulary.traceWithoutPiece(allocator, &scratch, surface, id, &trace);
        if (!trace.nodes.items[surface.len].reachable) continue;

        reverse_spans.clearRetainingCapacity();
        var end = surface.len;
        var remaining = surface.len + 1;
        var witness_legal = true;
        while (end > 0) {
            if (remaining == 0) return error.InvalidWitness;
            remaining -= 1;
            const node = trace.nodes.items[end];
            if (!node.reachable or node.predecessor == dominance.none or node.predecessor >= end) {
                return error.InvalidWitness;
            }
            if (node.unknown or node.token_id == vocabulary.unk_id) {
                witness_legal = false;
                break;
            }
            if (!ordinaryAllowed(vocabulary, options.ordinary_words, node.token_id)) {
                witness_legal = false;
                break;
            }
            if (unitCount(vocabulary.string(node.token_id)) >= unitCount(surface)) {
                witness_legal = false;
                break;
            }
            try reverse_spans.append(allocator, .{
                .id = node.token_id,
                .begin = node.predecessor,
                .end = @intCast(end),
            });
            end = node.predecessor;
        }
        if (!witness_legal or reverse_spans.items.len < 2) continue;
        ordered_spans.clearRetainingCapacity();
        for (0..reverse_spans.items.len) |index| {
            try ordered_spans.append(
                allocator,
                reverse_spans.items[reverse_spans.items.len - index - 1],
            );
        }

        var recursion_eligible = true;
        if (!options.recursive) {
            for (ordered_spans.items) |span| {
                if (bitIsSet(protected_words, span.id)) continue;
                setBit(protected_words, span.id);
                const referenced_index = candidate_by_id[span.id];
                if (referenced_index != dominance.none) {
                    const referenced = &candidates.items[referenced_index];
                    if (referenced.suppression_eligible) eligible_count -= 1;
                    if (referenced.static_proven) {
                        proven_count -= 1;
                        clearBit(static_words, span.id);
                    }
                    referenced.suppression_eligible = false;
                    referenced.static_proven = false;
                }
            }
        } else {
            expanded_ids.clearRetainingCapacity();
            var expansion_supported = true;
            for (ordered_spans.items) |span| {
                expandId(
                    vocabulary,
                    candidates.items,
                    witness_spans.items,
                    candidate_by_id,
                    span.id,
                    0,
                    &expanded_ids,
                    allocator,
                ) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => {
                        expansion_supported = false;
                        break;
                    },
                };
            }
            if (expansion_supported and expanded_ids.items.len >= 2) {
                ordered_spans.clearRetainingCapacity();
                var begin: u32 = 0;
                for (expanded_ids.items) |witness_id| {
                    const witness_end = begin + @as(u32, @intCast(vocabulary.string(witness_id).len));
                    if (witness_end > surface.len) return error.InvalidWitness;
                    try ordered_spans.append(allocator, .{
                        .id = witness_id,
                        .begin = begin,
                        .end = witness_end,
                    });
                    begin = witness_end;
                }
                if (begin != surface.len) return error.InvalidWitness;
            } else {
                recursion_eligible = false;
            }
        }

        const weights = try allocator.alloc(f64, ordered_spans.items.len + 1);
        defer allocator.free(weights);
        for (ordered_spans.items, 0..) |span, index| weights[index] = vocabulary.scores[span.id];
        weights[ordered_spans.items.len] = vocabulary.scores[id];
        var exact_sum = dominance.ExactSum.init(weights) catch {
            unsupported_count += 1;
            continue;
        };
        var exact_supported = true;
        for (ordered_spans.items) |span| {
            exact_sum.add(vocabulary.scores[span.id], false) catch {
                exact_supported = false;
                break;
            };
        }
        if (!exact_supported) {
            unsupported_count += 1;
            continue;
        }
        exact_sum.add(vocabulary.scores[id], true) catch {
            unsupported_count += 1;
            continue;
        };
        const mathematical_margin = exact_sum.value();
        if (mathematical_margin.coefficient <= 0) continue;

        const suppression_eligible = if (options.recursive)
            recursion_eligible
        else
            !bitIsSet(protected_words, id);
        const witness_offset: u32 = @intCast(witness_spans.items.len);
        try witness_spans.appendSlice(allocator, ordered_spans.items);
        const proof_offset: u32 = @intCast(proof_steps.items.len);
        var proof_valid = true;
        var direct_step: dominance.ProofStep = .{
            .input_bound = 0,
            .sum_bound = 0,
            .error_bound = 0,
        };
        var margin_after = mathematical_margin;
        var proof = dominance.prove(
            allocator,
            domain,
            vocabulary.scores[id],
            weights[0..ordered_spans.items.len],
            mathematical_margin,
        ) catch |err| switch (err) {
            error.UnsupportedArithmetic => null,
            else => return err,
        };
        if (proof) |*value| {
            defer value.deinit();
            direct_step = value.direct_step;
            try proof_steps.appendSlice(allocator, value.steps);
            margin_after = value.margin_after_error;
            if (!value.proven) proof_valid = false;
        } else {
            proof_valid = false;
            unsupported_count += 1;
        }
        try direct_steps.append(allocator, direct_step);
        const candidate_index: u32 = @intCast(candidates.items.len);
        const eligible = suppression_eligible and proof != null;
        const static_proven = eligible and proof_valid;
        const candidate: dominance.Candidate = .{
            .id = id,
            .unit_len = unitCount(surface),
            .direct_score_bits = @bitCast(vocabulary.scores[id]),
            .audit_score_bits = trace.nodes.items[surface.len].score_bits,
            .witness_offset = witness_offset,
            .witness_count = @intCast(ordered_spans.items.len),
            .proof_offset = proof_offset,
            .proof_count = if (proof == null) 0 else @intCast(ordered_spans.items.len),
            .mathematical_margin = mathematical_margin,
            .margin_after_error = margin_after,
            .exact_arithmetic = proof != null,
            .suppression_eligible = eligible,
            .static_proven = static_proven,
            .corpus_frequency = if (options.corpus_frequencies) |frequencies| frequencies[id] else 0,
        };
        try candidates.append(allocator, candidate);
        candidate_by_id[id] = candidate_index;
        if (eligible) eligible_count += 1;
        if (static_proven) {
            proven_count += 1;
            setBit(static_words, id);
        }
    }

    const owned_candidates = try candidates.toOwnedSlice(allocator);
    errdefer allocator.free(owned_candidates);
    const owned_witnesses = try witness_spans.toOwnedSlice(allocator);
    errdefer allocator.free(owned_witnesses);
    const owned_direct = try direct_steps.toOwnedSlice(allocator);
    errdefer allocator.free(owned_direct);
    const owned_steps = try proof_steps.toOwnedSlice(allocator);
    errdefer allocator.free(owned_steps);
    const audit = try allocator.create(dominance.Audit);
    errdefer allocator.destroy(audit);
    audit.* = .{
        .candidates = owned_candidates,
        .witness_spans = owned_witnesses,
        .direct_steps = owned_direct,
        .proof_steps = owned_steps,
        .candidate_by_id = candidate_by_id,
        .static_words = static_words,
        .model_digest = vocabulary.model_digest,
        .domain = domain,
        .ordinary_count = ordinary_count,
        .raw_count = @intCast(owned_candidates.len),
        .eligible_count = eligible_count,
        .proven_count = proven_count,
        .unsupported_count = unsupported_count,
        .recursive = options.recursive,
        .allocator = allocator,
    };
    return audit;
}

fn expectIds(
    vocabulary: *viterbi.Vocabulary,
    kernel: viterbi.Kernel,
    input: []const u8,
    expected: []const u32,
) !void {
    try vocabulary.setKernel(kernel);
    var scratch: viterbi.Scratch = .empty;
    defer scratch.deinit(std.testing.allocator);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    const stats: viterbi.StatsParameter = if (builtin.is_test) null else {};
    try vocabulary.encodeWithScratch(
        std.testing.allocator,
        std.testing.allocator,
        &scratch,
        input,
        &actual,
        .{ .use_certified = false, .stats = stats },
    );
    try std.testing.expectEqualSlices(u32, expected, actual.items);
}

test "E7 simple witnesses stay active and recursive witnesses are re-proved" {
    const entries = [_]viterbi.Entry{
        .{ .bytes = "<unk>", .score = 0 },
        .{ .bytes = "a", .score = -1 },
        .{ .bytes = "b", .score = -1 },
        .{ .bytes = "ab", .score = -3 },
        .{ .bytes = "c", .score = -1 },
        .{ .bytes = "abc", .score = -10 },
    };
    var vocabulary = try viterbi.Vocabulary.init(std.testing.allocator, &entries, 0);
    defer vocabulary.deinit();
    const original_minimum = vocabulary.min_score;
    const audit = try build(&vocabulary, .{});
    try std.testing.expectEqual(@as(u32, 2), audit.raw_count);
    try std.testing.expectEqual(@as(u32, 2), audit.eligible_count);
    try std.testing.expectEqual(@as(u32, 2), audit.proven_count);
    try std.testing.expect(audit.isStaticallySuppressed(3));
    try std.testing.expect(audit.isStaticallySuppressed(5));
    try vocabulary.installDominanceAudit(audit);
    try vocabulary.setDominance(.certified, .masked, false, .deterministic);
    try std.testing.expectEqual(original_minimum, vocabulary.min_score);
    try std.testing.expectEqualStrings("abc", vocabulary.string(5));
    for ([_]viterbi.Kernel{ .current, .ac_outputs, .ac_outputs_ring }) |kernel| {
        try expectIds(&vocabulary, kernel, "abc", &.{ 1, 2, 4 });
    }
    try vocabulary.setDominance(.certified, .compact, false, .deterministic);
    for ([_]viterbi.Kernel{ .ac_outputs, .ac_outputs_ring }) |kernel| {
        try expectIds(&vocabulary, kernel, "abc", &.{ 1, 2, 4 });
    }
    const replacement = try build(&vocabulary, .{ .recursive = true });
    try vocabulary.installDominanceAudit(replacement);
    try std.testing.expect(vocabulary.ac_compact_matcher == null);

    var recursive_vocabulary = try viterbi.Vocabulary.init(std.testing.allocator, &entries, 0);
    defer recursive_vocabulary.deinit();
    const recursive = try build(&recursive_vocabulary, .{ .recursive = true });
    defer {
        recursive.deinit();
        std.testing.allocator.destroy(recursive);
    }
    try std.testing.expectEqual(@as(u32, 2), recursive.proven_count);
    const abc = recursive.candidate(5).?;
    try std.testing.expectEqual(@as(u32, 3), abc.witness_count);
    try std.testing.expectEqual(@as(u32, 3), abc.proof_count);
    try std.testing.expectEqual(@as(u32, 1), recursive.witness(abc)[0].id);
    try std.testing.expectEqual(@as(u32, 2), recursive.witness(abc)[1].id);
    try std.testing.expectEqual(@as(u32, 4), recursive.witness(abc)[2].id);
}

test "E7 runtime guard preserves the binary64 rounding counterexample" {
    const entries = [_]viterbi.Entry{
        .{ .bytes = "<unk>", .score = 0 },
        .{ .bytes = "p", .score = -@as(f64, 1 << 54) },
        .{ .bytes = "a", .score = -0.5 },
        .{ .bytes = "b", .score = -0.5 },
        .{ .bytes = "ab", .score = -2 },
    };
    var vocabulary = try viterbi.Vocabulary.init(std.testing.allocator, &entries, 0);
    defer vocabulary.deinit();
    const audit = try build(&vocabulary, .{});
    try std.testing.expectEqual(@as(u32, 1), audit.raw_count);
    try std.testing.expectEqual(@as(u32, 0), audit.proven_count);
    try vocabulary.installDominanceAudit(audit);
    try vocabulary.setDominance(.certified, .compact, false, .deterministic);
    var scratch: viterbi.Scratch = .empty;
    defer scratch.deinit(std.testing.allocator);
    var trace: viterbi.Trace = .empty;
    defer trace.deinit(std.testing.allocator);
    try vocabulary.traceCurrentLattice(std.testing.allocator, &scratch, "pab", &trace);
    var direct_edge_present = false;
    for (trace.edges.items) |edge| {
        if (edge.id == 4 and edge.begin == 1 and edge.end == 3 and edge.kind == .known) {
            direct_edge_present = true;
        }
    }
    try std.testing.expect(direct_edge_present);
    for ([_]viterbi.Kernel{ .ac_outputs, .ac_outputs_ring }) |kernel| {
        try expectIds(&vocabulary, kernel, "pab", &.{ 1, 4 });
    }

    try vocabulary.setDominance(.audit, .masked, true, .deterministic);
    for ([_]viterbi.Kernel{ .current, .ac_outputs, .ac_outputs_ring }) |kernel| {
        try expectIds(&vocabulary, kernel, "pab", &.{ 1, 4 });
    }
    try std.testing.expectError(
        error.UnsupportedDominanceSemantics,
        vocabulary.setDominance(.certified, .masked, false, .sampling),
    );
    try std.testing.expectEqual(viterbi.DominanceMode.off, vocabulary.dominance_mode);

    @constCast(vocabulary.scores)[2] = -0.75;
    try std.testing.expectError(
        error.ModelDigestMismatch,
        vocabulary.setDominance(.certified, .masked, false, .deterministic),
    );
    try std.testing.expectEqual(viterbi.DominanceMode.off, vocabulary.dominance_mode);
}
