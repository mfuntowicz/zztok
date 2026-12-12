// Raw UTF-8 validation precedes literal added-token matching. The authoritative
// docs/oracle-semantics.md §2 probes show each ordinary gap is normalized,
// split, and BPE-encoded
// independently: added tokens are hard normalization boundaries, so gaps must
// NOT be concatenated. In particular, `e<added>U+0301` does not compose to é.
// Processing each gap in raw order therefore both preserves NFC semantics and
// interleaves added ids without any output-offset map.
const std = @import("std");
const scanner = @import("scanner.zig");
const added = @import("added.zig");
const bpe = @import("bpe.zig");
const nfc = @import("../unicode/nfc.zig");
const model_module = @import("../model/model.zig");
const nfc_tables = @import("../unicode/nfc_tables.zig");

pub const SliceOutcome = union(enum) {
    ok: usize,
    space_left: usize,
};

pub const ProfileStage = enum {
    total,
    validation,
    added_scan,
    nfc_verdict,
    nfc_normalize,
    scanner,
    pre_tokens,
    cache_lookup,
    bpe,
    cache_insert,
    id_emit,
    output_copy,
};

pub const ProfileStats = struct {
    elapsed_ns: [std.meta.tags(ProfileStage).len]u64 = @splat(0),
    calls: [std.meta.tags(ProfileStage).len]u64 = @splat(0),
};

const ProfileMode = enum {
    none,
    coarse,
    fine,
};

const ProfileContext = struct {
    io: std.Io,
    stats: *ProfileStats,
};

pub fn encodeSlice(worker: anytype, text: []const u8, out: []u32) !SliceOutcome {
    return encodeSliceImpl(worker, text, out, .none, undefined);
}

/// Profile the production path without adding counter or clock traffic to
/// ordinary encodes. Coarse mode times the whole pre-token loop; fine mode
/// splits its cache, BPE, and emission costs at the cost of more clock calls.
pub fn encodeSliceProfiled(
    worker: anytype,
    text: []const u8,
    out: []u32,
    io: std.Io,
    stats: *ProfileStats,
    comptime fine: bool,
) !SliceOutcome {
    const mode: ProfileMode = if (fine) .fine else .coarse;
    return encodeSliceImpl(worker, text, out, mode, .{ .io = io, .stats = stats });
}

fn encodeSliceImpl(
    worker: anytype,
    text: []const u8,
    out: []u32,
    comptime mode: ProfileMode,
    context: ProfileContext,
) !SliceOutcome {
    const total_start = profileNow(mode, context);
    defer profileRecord(mode, context, .total, total_start);
    const required = try encodeIntoScratch(worker, text, mode, context);
    if (required > out.len) return .{ .space_left = required };
    const output_start = profileNow(mode, context);
    @memcpy(out[0..required], worker.ids_scratch.items);
    profileRecord(mode, context, .output_copy, output_start);
    return .{ .ok = required };
}

pub fn encodeAppend(
    worker: anytype,
    text: []const u8,
    out: *std.ArrayList(u32),
) !void {
    const required = try encodeIntoScratch(worker, text, .none, undefined);
    std.debug.assert(required == worker.ids_scratch.items.len);
    try out.appendSlice(worker.gpa, worker.ids_scratch.items);
}

pub fn count(worker: anytype, text: []const u8) !usize {
    return encodeIntoScratch(worker, text, .none, undefined);
}

/// Run the complete encode semantics into worker-owned id scratch. Returning
/// the length instead of writing caller output keeps short-buffer outcomes
/// atomic and makes count use exactly the same code path as materialization.
fn encodeIntoScratch(
    worker: anytype,
    text: []const u8,
    comptime mode: ProfileMode,
    context: ProfileContext,
) !usize {
    const validation_start = profileNow(mode, context);
    try scanner.validateUtf8(text);
    profileRecord(mode, context, .validation, validation_start);
    worker.added_events.clearRetainingCapacity();
    worker.ids_scratch.clearRetainingCapacity();
    const added_start = profileNow(mode, context);
    try scanAddedTokens(worker, text);
    profileRecord(mode, context, .added_scan, added_start);

    var gap_start: usize = 0;
    for (worker.added_events.items) |event| {
        std.debug.assert(event.start >= gap_start);
        std.debug.assert(event.end > event.start);
        std.debug.assert(event.end <= text.len);
        if (event.start > gap_start) {
            try encodeGap(worker, text[gap_start..event.start], mode, context);
        }
        const emit_start = profileNowFine(mode, context);
        try worker.ids_scratch.append(worker.gpa, event.id);
        profileRecordFine(mode, context, .id_emit, emit_start);
        gap_start = event.end;
    }
    if (gap_start < text.len) {
        try encodeGap(worker, text[gap_start..], mode, context);
    }
    return worker.ids_scratch.items.len;
}

fn scanAddedTokens(worker: anytype, text: []const u8) !void {
    const tokens = worker.model.added;
    if (worker.use_added_first_byte_skip) {
        if (singleFirstByte(tokens)) |first_byte| {
            try scanAddedSingleFirstByte(
                worker.gpa,
                tokens,
                text,
                first_byte,
                &worker.added_events,
            );
            return;
        }
    }
    try added.scan(
        worker.gpa,
        tokens,
        text,
        &worker.added_events,
    );
}

fn singleFirstByte(tokens: []const model_module.AddedToken) ?u8 {
    if (tokens.len == 0) return null;
    std.debug.assert(tokens[0].content.len > 0);
    const first_byte = tokens[0].content[0];
    for (tokens) |token| {
        std.debug.assert(token.content.len > 0);
        if (token.content[0] != first_byte) return null;
    }
    return first_byte;
}

/// Find only positions that can start any literal, then apply the original
/// longest-first, non-overlapping policy. The fallback remains byte-for-byte
/// identical for models whose added tokens have different initial bytes.
fn scanAddedSingleFirstByte(
    allocator: std.mem.Allocator,
    tokens: []const model_module.AddedToken,
    text: []const u8,
    first_byte: u8,
    out: *std.ArrayList(added.Event),
) !void {
    if (text.len > std.math.maxInt(u32)) return error.Unsupported;
    var search_start: usize = 0;
    while (search_start < text.len) {
        const match_start = std.mem.findScalarPos(
            u8,
            text,
            search_start,
            first_byte,
        ) orelse break;
        var matched = false;
        for (tokens) |token| {
            const content = token.content;
            if (content.len > text.len - match_start) continue;
            if (std.mem.eql(u8, content, text[match_start..][0..content.len])) {
                try out.append(allocator, .{
                    .start = @intCast(match_start),
                    .end = @intCast(match_start + content.len),
                    .id = token.id,
                });
                search_start = match_start + content.len;
                matched = true;
                break;
            }
        }
        if (!matched) search_start = match_start + 1;
    }
}

const identity_pending_max = 64;

const HangulIdentityDecomposition = struct {
    values: [3]u21,
    length: u8,
};

const NfcIdentityState = struct {
    input: []const u8,
    pending: [identity_pending_max]u21 = undefined,
    pending_len: usize = 0,
    expected: [identity_pending_max]u21 = undefined,
    expected_len: usize = 0,
    has_starter: bool = false,
    starter_index: usize = 0,
    starter: u21 = 0,
    compose_last_class: u8 = 0,
    decomposed_last_class: u8 = 0,

    /// Feed one canonically decomposed scalar through UAX #15 composition. The
    /// active starter remains pending because a later scalar can still change
    /// it; every earlier completed span is compared directly with the input.
    fn feed(self: *NfcIdentityState, code_point: u21) bool {
        const combining_class = nfc_tables.combiningClass(code_point);
        if (combining_class != 0) {
            if (self.decomposed_last_class > combining_class) return false;
        }
        self.decomposed_last_class = combining_class;

        if (self.has_starter) {
            if (identityCompositionAllowed(
                self.compose_last_class,
                combining_class,
            )) {
                if (composePair(self.starter, code_point)) |composite| {
                    self.pending[self.starter_index] = composite;
                    self.starter = composite;
                    return true;
                }
            }
        }

        if (combining_class == 0) {
            if (!self.flushPending()) return false;
            self.has_starter = true;
            self.starter_index = 0;
            self.starter = code_point;
        }
        if (self.pending_len == self.pending.len) return false;
        self.pending[self.pending_len] = code_point;
        self.pending_len += 1;
        self.compose_last_class = combining_class;
        return true;
    }

    fn flushPending(self: *NfcIdentityState) bool {
        if (self.pending_len != self.expected_len) return false;
        for (
            self.pending[0..self.pending_len],
            self.expected[0..self.expected_len],
        ) |actual, expected| {
            if (actual != expected) return false;
        }
        self.pending_len = 0;
        self.expected_len = 0;
        self.has_starter = false;
        self.starter_index = 0;
        self.starter = 0;
        self.compose_last_class = 0;
        return true;
    }

    /// ASCII scalars cannot decompose or compose as the second half of a pair.
    /// Only the final starter must remain pending for a following non-ASCII mark.
    fn feedAsciiRun(self: *NfcIdentityState, start: usize, end: usize) bool {
        std.debug.assert(start < end);
        if (!self.flushPending()) return false;
        const last = end - 1;
        self.pending[0] = self.input[last];
        self.pending_len = 1;
        self.expected[0] = self.input[last];
        self.expected_len = 1;
        self.has_starter = true;
        self.starter_index = 0;
        self.starter = self.input[last];
        self.compose_last_class = 0;
        self.decomposed_last_class = 0;
        return true;
    }
};

/// Return true only when full NFC is provably the identity. Unlike the public
/// quick check, this accepts precomposed scalars whose decomposition recomposes
/// to the same input. Any reorder, mismatch, invalid sequence, or unusually
/// long unresolved combining span conservatively selects the original NFC path.
pub fn isNfcIdentity(text: []const u8) bool {
    if (nfc.isNfcQuickCheck(text)) return true;
    var state: NfcIdentityState = .{ .input = text };
    var byte_offset: usize = 0;
    while (byte_offset < text.len) {
        if (text[byte_offset] < 0x80) {
            const run_end = asciiRunEnd(text, byte_offset);
            if (!state.feedAsciiRun(byte_offset, run_end)) return false;
            byte_offset = run_end;
            continue;
        }
        const code_point = nextIdentityCodePoint(text, &byte_offset) catch return false;
        if (!appendIdentityDecomposition(&state, code_point, 0)) return false;
        if (state.expected_len == state.expected.len) return false;
        state.expected[state.expected_len] = code_point;
        state.expected_len += 1;
    }
    return state.flushPending();
}

fn appendIdentityDecomposition(
    state: *NfcIdentityState,
    code_point: u21,
    depth: u8,
) bool {
    if (decomposeHangul(code_point)) |hangul| {
        for (hangul.values[0..hangul.length]) |child| {
            if (!state.feed(child)) return false;
        }
        return true;
    }
    if (nfc_tables.canonicalDecomposition(code_point)) |mapping| {
        if (depth >= nfc_tables.max_canonical_decomposition_depth) return false;
        for (mapping) |child| {
            if (!appendIdentityDecomposition(state, child, depth + 1)) return false;
        }
        return true;
    }
    return state.feed(code_point);
}

fn identityCompositionAllowed(last_class: u8, combining_class: u8) bool {
    if (last_class == 0) return true;
    return last_class < combining_class;
}

fn decomposeHangul(code_point: u21) ?HangulIdentityDecomposition {
    if (code_point < nfc_tables.S_BASE) return null;
    if (code_point >= nfc_tables.S_BASE + nfc_tables.S_COUNT) return null;
    const syllable_index = @as(u32, code_point) - nfc_tables.S_BASE;
    const trailing_index = syllable_index % nfc_tables.T_COUNT;
    return .{
        .values = .{
            @intCast(nfc_tables.L_BASE + syllable_index / nfc_tables.N_COUNT),
            @intCast(nfc_tables.V_BASE +
                (syllable_index % nfc_tables.N_COUNT) / nfc_tables.T_COUNT),
            if (trailing_index == 0)
                0
            else
                @intCast(nfc_tables.T_BASE + trailing_index),
        },
        .length = if (trailing_index == 0) 2 else 3,
    };
}

fn composePair(first: u21, second: u21) ?u21 {
    if (first >= nfc_tables.L_BASE) {
        if (first < nfc_tables.L_BASE + nfc_tables.L_COUNT) {
            if (second >= nfc_tables.V_BASE) {
                if (second < nfc_tables.V_BASE + nfc_tables.V_COUNT) {
                    const leading_index = @as(u32, first) - nfc_tables.L_BASE;
                    const vowel_index = @as(u32, second) - nfc_tables.V_BASE;
                    const syllable_index =
                        (leading_index * nfc_tables.V_COUNT + vowel_index) *
                        nfc_tables.T_COUNT;
                    return @intCast(nfc_tables.S_BASE + syllable_index);
                }
            }
        }
    }
    if (first >= nfc_tables.S_BASE) {
        if (first < nfc_tables.S_BASE + nfc_tables.S_COUNT) {
            if (second > nfc_tables.T_BASE) {
                if (second < nfc_tables.T_BASE + nfc_tables.T_COUNT) {
                    const syllable_index = @as(u32, first) - nfc_tables.S_BASE;
                    if (syllable_index % nfc_tables.T_COUNT == 0) {
                        return @intCast(@as(u32, first) + second - nfc_tables.T_BASE);
                    }
                }
            }
        }
    }
    return nfc_tables.composeCanonical(first, second);
}

fn asciiRunEnd(text: []const u8, start: usize) usize {
    const block_len = 16;
    const Block = @Vector(block_len, u8);
    var offset = start;
    while (offset + block_len <= text.len) {
        const block: Block = text[offset..][0..block_len].*;
        const non_ascii = block >= @as(Block, @splat(0x80));
        if (@reduce(.Or, non_ascii)) {
            return offset + std.simd.firstTrue(non_ascii).?;
        }
        offset += block_len;
    }
    while (offset < text.len) {
        if (text[offset] >= 0x80) break;
        offset += 1;
    }
    return offset;
}

fn nextIdentityCodePoint(text: []const u8, byte_offset: *usize) !u21 {
    std.debug.assert(byte_offset.* < text.len);
    const sequence_length = std.unicode.utf8ByteSequenceLength(text[byte_offset.*]) catch {
        return error.InvalidUtf8;
    };
    const length: usize = sequence_length;
    if (length > text.len - byte_offset.*) return error.InvalidUtf8;
    const code_point = std.unicode.utf8Decode(text[byte_offset.*..][0..length]) catch {
        return error.InvalidUtf8;
    };
    byte_offset.* += length;
    return code_point;
}

fn encodeGap(
    worker: anytype,
    gap: []const u8,
    comptime mode: ProfileMode,
    context: ProfileContext,
) !void {
    std.debug.assert(gap.len > 0);
    // The arena retains the high-water NFC temporary storage. Resetting it
    // per gap bounds decomposition scratch without allocator calls once the
    // largest gap has been seen; cached ids are copied before the next reset.
    if (!worker.normalization_arena.reset(.retain_capacity)) {
        const released = worker.normalization_arena.reset(.free_all);
        std.debug.assert(released);
    }
    worker.normalized = .empty;
    const normalization_allocator = worker.normalization_arena.allocator();
    switch (worker.model.normalizer) {
        .nfc => try normalizeNfc(worker, gap, mode, context),
        .none, .identity => {
            try worker.normalized.appendSlice(normalization_allocator, gap);
        },
    }

    worker.splits.clearRetainingCapacity();
    const grammar: scanner.Grammar = switch (worker.model.grammar) {
        .gpt2_split_byte_level => .qwen,
        .gpt2_plain_byte_level => .gpt2,
        .llama3_split_byte_level => .llama3,
        .deepseek_v4_triple_split => .deepseek_v4,
    };
    const scanner_start = profileNow(mode, context);
    try scanner.splitWithGrammar(
        worker.gpa,
        worker.normalized.items,
        grammar,
        &worker.splits,
    );
    profileRecord(mode, context, .scanner, scanner_start);
    const pre_tokens_start = profileNowCoarse(mode, context);
    for (worker.splits.items) |range| {
        std.debug.assert(range.start < range.end);
        std.debug.assert(range.end <= worker.normalized.items.len);
        const bytes = worker.normalized.items[range.start..range.end];
        try encodePreToken(worker, bytes, mode, context);
    }
    profileRecordCoarse(mode, context, .pre_tokens, pre_tokens_start);
}

fn encodePreToken(
    worker: anytype,
    bytes: []const u8,
    comptime mode: ProfileMode,
    context: ProfileContext,
) !void {
    std.debug.assert(bytes.len > 0);
    if (worker.model.ignore_merges) {
        if (worker.model.bytes_to_id.get(bytes)) |id| {
            try worker.ids_scratch.append(worker.gpa, id);
            return;
        }
    }
    if (worker.cache) |*cache| {
        const lookup_start = profileNowFine(mode, context);
        const cached = cache.get(bytes);
        profileRecordFine(mode, context, .cache_lookup, lookup_start);
        if (cached) |cached_ids| {
            const emit_start = profileNowFine(mode, context);
            try worker.ids_scratch.appendSlice(worker.gpa, cached_ids);
            profileRecordFine(mode, context, .id_emit, emit_start);
            return;
        }
    }

    const first_new_id = worker.ids_scratch.items.len;
    const bpe_start = profileNowFine(mode, context);
    try bpe.encode(
        worker.gpa,
        worker.model,
        &worker.bpe_scratch,
        bytes,
        &worker.ids_scratch,
    );
    profileRecordFine(mode, context, .bpe, bpe_start);
    if (worker.cache) |*cache| {
        const insert_start = profileNowFine(mode, context);
        try cache.put(bytes, worker.ids_scratch.items[first_new_id..]);
        profileRecordFine(mode, context, .cache_insert, insert_start);
    }
}

fn normalizeNfc(
    worker: anytype,
    gap: []const u8,
    comptime mode: ProfileMode,
    context: ProfileContext,
) !void {
    const allocator = worker.normalization_arena.allocator();
    const verdict_start = profileNow(mode, context);
    const is_nfc = if (worker.use_nfc_identity_check)
        isNfcIdentity(gap)
    else
        nfc.isNfcQuickCheck(gap);
    profileRecord(mode, context, .nfc_verdict, verdict_start);
    if (is_nfc) {
        const normalize_start = profileNow(mode, context);
        try worker.normalized.appendSlice(allocator, gap);
        profileRecord(mode, context, .nfc_normalize, normalize_start);
        return;
    }
    if (worker.use_nfc_identity_check) {
        if (worker.use_nfc_islands) {
            try normalizeNfcSegments(worker, gap, mode, context);
            return;
        }
    }
    const normalize_start = profileNow(mode, context);
    try nfc.nfc(allocator, gap, &worker.normalized);
    profileRecord(mode, context, .nfc_normalize, normalize_start);
}

/// An ASCII scalar cannot compose as the second code point, so a boundary
/// before ASCII is independent of the preceding non-ASCII segment. Each segment
/// includes its leading ASCII run and the following non-ASCII run, preserving
/// every composition that can cross an ASCII/non-ASCII transition.
fn normalizeNfcSegments(
    worker: anytype,
    gap: []const u8,
    comptime mode: ProfileMode,
    context: ProfileContext,
) !void {
    var segment_start: usize = 0;
    var byte_offset: usize = 0;
    var previous_non_ascii = false;
    while (byte_offset < gap.len) {
        if (gap[byte_offset] < 0x80) {
            const run_end = asciiRunEnd(gap, byte_offset);
            if (previous_non_ascii) {
                try normalizeNfcSegment(
                    worker,
                    gap[segment_start..byte_offset],
                    mode,
                    context,
                );
                segment_start = byte_offset;
            }
            byte_offset = run_end;
            previous_non_ascii = false;
            continue;
        }
        _ = nextIdentityCodePoint(gap, &byte_offset) catch return error.InvalidUtf8;
        previous_non_ascii = true;
    }
    if (segment_start < gap.len) {
        try normalizeNfcSegment(worker, gap[segment_start..], mode, context);
    }
}

fn normalizeNfcSegment(
    worker: anytype,
    segment: []const u8,
    comptime mode: ProfileMode,
    context: ProfileContext,
) !void {
    std.debug.assert(segment.len > 0);
    const verdict_start = profileNow(mode, context);
    const is_nfc = isNfcIdentity(segment);
    profileRecord(mode, context, .nfc_verdict, verdict_start);
    const normalize_start = profileNow(mode, context);
    const allocator = worker.normalization_arena.allocator();
    if (is_nfc) {
        try worker.normalized.appendSlice(allocator, segment);
    } else {
        try nfc.nfc(allocator, segment, &worker.normalized);
    }
    profileRecord(mode, context, .nfc_normalize, normalize_start);
}

fn profileNow(comptime mode: ProfileMode, context: ProfileContext) i128 {
    if (mode == .none) return 0;
    return std.Io.Clock.awake.now(context.io).nanoseconds;
}

fn profileNowCoarse(comptime mode: ProfileMode, context: ProfileContext) i128 {
    if (mode != .coarse) return 0;
    return profileNow(mode, context);
}

fn profileNowFine(comptime mode: ProfileMode, context: ProfileContext) i128 {
    if (mode != .fine) return 0;
    return profileNow(mode, context);
}

fn profileRecord(
    comptime mode: ProfileMode,
    context: ProfileContext,
    stage: ProfileStage,
    started_ns: i128,
) void {
    if (mode == .none) return;
    const elapsed_ns = std.Io.Clock.awake.now(context.io).nanoseconds - started_ns;
    std.debug.assert(elapsed_ns >= 0);
    const stage_index = @backingInt(stage);
    context.stats.elapsed_ns[stage_index] += @intCast(elapsed_ns);
    context.stats.calls[stage_index] += 1;
}

fn profileRecordCoarse(
    comptime mode: ProfileMode,
    context: ProfileContext,
    stage: ProfileStage,
    started_ns: i128,
) void {
    if (mode != .coarse) return;
    profileRecord(mode, context, stage, started_ns);
}

fn profileRecordFine(
    comptime mode: ProfileMode,
    context: ProfileContext,
    stage: ProfileStage,
    started_ns: i128,
) void {
    if (mode != .fine) return;
    profileRecord(mode, context, stage, started_ns);
}
