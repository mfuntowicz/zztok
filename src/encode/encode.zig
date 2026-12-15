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

pub const CertifiedStats = struct {
    pub const length_bucket_count = 18;

    attempted_lookup_count: u64 = 0,
    attempted_byte_count: u64 = 0,
    certified_hit_count: u64 = 0,
    certified_hit_byte_count: u64 = 0,
    uncertified_vocab_hit_count: u64 = 0,
    uncertified_vocab_hit_byte_count: u64 = 0,
    vocab_miss_count: u64 = 0,
    vocab_miss_byte_count: u64 = 0,
    /// Length 17 aggregates every pretoken of seventeen bytes or longer.
    attempted_by_length: [length_bucket_count]u64 = @splat(0),
    certified_hit_by_length: [length_bucket_count]u64 = @splat(0),
    uncertified_vocab_hit_by_length: [length_bucket_count]u64 = @splat(0),
};

pub const ProfileStats = struct {
    elapsed_ns: [std.meta.tags(ProfileStage).len]u64 = @splat(0),
    calls: [std.meta.tags(ProfileStage).len]u64 = @splat(0),
    certified: CertifiedStats = .{},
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

pub fn encodeSlice(
    worker: anytype,
    text: []const u8,
    out: []u32,
    use_ascii_proof: bool,
) !SliceOutcome {
    return encodeSliceImpl(worker, text, out, .none, undefined, use_ascii_proof);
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
    use_ascii_proof: bool,
) !SliceOutcome {
    const mode: ProfileMode = if (fine) .fine else .coarse;
    return encodeSliceImpl(
        worker,
        text,
        out,
        mode,
        .{ .io = io, .stats = stats },
        use_ascii_proof,
    );
}

fn encodeSliceImpl(
    worker: anytype,
    text: []const u8,
    out: []u32,
    comptime mode: ProfileMode,
    context: ProfileContext,
    use_ascii_proof: bool,
) !SliceOutcome {
    const total_start = profileNow(mode, context);
    defer profileRecord(mode, context, .total, total_start);
    const required = try encodeIntoScratch(
        worker,
        text,
        true,
        mode,
        context,
        use_ascii_proof,
    );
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
    use_ascii_proof: bool,
) !void {
    const required = try encodeIntoScratch(
        worker,
        text,
        true,
        .none,
        undefined,
        use_ascii_proof,
    );
    std.debug.assert(required == worker.ids_scratch.items.len);
    try out.appendSlice(worker.gpa, worker.ids_scratch.items);
}

/// Append one complete text to the worker's ID scratch without an intermediate
/// copy. Batch lanes clear once per batch, so a failed text must not expose its
/// partial output to the next job or to ordered result assembly.
pub fn encodeAppendToScratch(
    worker: anytype,
    text: []const u8,
    use_ascii_proof: bool,
) !void {
    const original_len = worker.ids_scratch.items.len;
    errdefer worker.ids_scratch.items.len = original_len;
    _ = try encodeIntoScratch(
        worker,
        text,
        false,
        .none,
        undefined,
        use_ascii_proof,
    );
}

pub fn count(
    worker: anytype,
    text: []const u8,
    use_ascii_proof: bool,
) !usize {
    return encodeIntoScratch(worker, text, true, .none, undefined, use_ascii_proof);
}

/// Run the complete encode semantics into worker-owned id scratch. Returning
/// the length instead of writing caller output keeps short-buffer outcomes
/// atomic and makes count use exactly the same code path as materialization.
fn encodeIntoScratch(
    worker: anytype,
    text: []const u8,
    comptime reset_output: bool,
    comptime mode: ProfileMode,
    context: ProfileContext,
    use_ascii_proof: bool,
) !usize {
    const validation_start = profileNow(mode, context);
    const text_is_ascii = try scanner.validateUtf8WithAsciiProof(text, use_ascii_proof);
    profileRecord(mode, context, .validation, validation_start);
    worker.added_events.clearRetainingCapacity();
    if (comptime reset_output) worker.ids_scratch.clearRetainingCapacity();
    const added_start = profileNow(mode, context);
    try scanAddedTokens(worker, text);
    profileRecord(mode, context, .added_scan, added_start);

    // Select the normalization path once rather than branching in every gap.
    const bypass_nfc = text_is_ascii and worker.model.normalizer == .nfc;
    if (bypass_nfc) {
        try encodeGaps(worker, text, true, mode, context);
    } else {
        try encodeGaps(worker, text, false, mode, context);
    }
    return worker.ids_scratch.items.len;
}

fn encodeGaps(
    worker: anytype,
    text: []const u8,
    comptime bypass_nfc: bool,
    comptime mode: ProfileMode,
    context: ProfileContext,
) !void {
    var gap_start: usize = 0;
    for (worker.added_events.items) |event| {
        std.debug.assert(event.start >= gap_start);
        std.debug.assert(event.end > event.start);
        std.debug.assert(event.end <= text.len);
        if (event.start > gap_start) {
            try encodeGap(
                worker,
                text[gap_start..event.start],
                bypass_nfc,
                mode,
                context,
            );
        }
        const emit_start = profileNowFine(mode, context);
        try worker.ids_scratch.append(worker.gpa, event.id);
        profileRecordFine(mode, context, .id_emit, emit_start);
        gap_start = event.end;
    }
    if (gap_start < text.len) {
        try encodeGap(worker, text[gap_start..], bypass_nfc, mode, context);
    }
}

fn scanAddedTokens(worker: anytype, text: []const u8) !void {
    if (worker.use_added_first_byte_skip) {
        try worker.added_matcher.scan(
            worker.gpa,
            text,
            &worker.added_events,
        );
        return;
    }
    try added.scan(
        worker.gpa,
        worker.model.added,
        text,
        &worker.added_events,
    );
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
    comptime bypass_nfc: bool,
    comptime mode: ProfileMode,
    context: ProfileContext,
) !void {
    std.debug.assert(gap.len > 0);
    // Whole-text ASCII validation proves that every gap is unchanged by NFC.
    // The comptime path reuses those bytes without inspection or arena work.
    // Other identity paths borrow the gap too; only changed NFC needs storage.
    const normalized_bytes = if (comptime bypass_nfc) gap else switch (worker.model.normalizer) {
        .nfc => try normalizeNfc(worker, gap, mode, context),
        .none, .identity => gap,
    };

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
        normalized_bytes,
        grammar,
        &worker.splits,
    );
    profileRecord(mode, context, .scanner, scanner_start);
    const pre_tokens_start = profileNowCoarse(mode, context);
    if (worker.model.ignore_merges) {
        if (worker.cache == null) {
            try encodeRanges(
                worker,
                normalized_bytes,
                worker.splits.items,
                true,
                false,
                mode,
                context,
            );
        } else {
            try encodeRanges(
                worker,
                normalized_bytes,
                worker.splits.items,
                true,
                true,
                mode,
                context,
            );
        }
    } else {
        if (worker.cache == null) {
            try encodeRanges(
                worker,
                normalized_bytes,
                worker.splits.items,
                false,
                false,
                mode,
                context,
            );
        } else {
            try encodeRanges(
                worker,
                normalized_bytes,
                worker.splits.items,
                false,
                true,
                mode,
                context,
            );
        }
    }
    profileRecordCoarse(mode, context, .pre_tokens, pre_tokens_start);
}

const pre_token_block_max: usize = 256;

fn encodeRanges(
    worker: anytype,
    normalized_bytes: []const u8,
    ranges: []const scanner.Split,
    comptime ignore_merges: bool,
    comptime use_cache: bool,
    comptime mode: ProfileMode,
    context: ProfileContext,
) !void {
    if (!ignore_merges) {
        var block_start: usize = 0;
        while (block_start < ranges.len) {
            const block_end = @min(block_start + pre_token_block_max, ranges.len);
            const first_range = ranges[block_start];
            const last_range = ranges[block_end - 1];
            std.debug.assert(first_range.start <= last_range.end);
            // The span includes any skipped bytes between ranges, so it is a
            // conservative one-id-per-byte bound for the whole bounded block.
            const reserve_count = @as(usize, last_range.end - first_range.start);
            try worker.ids_scratch.ensureUnusedCapacity(worker.gpa, reserve_count);
            for (ranges[block_start..block_end]) |range| {
                std.debug.assert(range.start < range.end);
                std.debug.assert(range.end <= normalized_bytes.len);
                const bytes = normalized_bytes[range.start..range.end];
                try encodePreTokenImpl(
                    worker,
                    bytes,
                    &worker.ids_scratch,
                    false,
                    use_cache,
                    true,
                    mode,
                    context,
                );
            }
            block_start = block_end;
        }
        return;
    }

    // Non-ordinary models retain checked emission and the original fallback.
    for (ranges) |range| {
        std.debug.assert(range.start < range.end);
        std.debug.assert(range.end <= normalized_bytes.len);
        const bytes = normalized_bytes[range.start..range.end];
        try encodePreTokenImpl(
            worker,
            bytes,
            &worker.ids_scratch,
            true,
            use_cache,
            false,
            mode,
            context,
        );
    }
}

/// Consume certified normalized bytes and pre-token spans from the experimental
/// N3 driver. This keeps the established reserve, cache, BPE, and ID-emission
/// path identical to staged encoding; it performs no normalization or scanning.
pub fn encodeFusedRanges(
    worker: anytype,
    normalized_bytes: []const u8,
    ranges: []const scanner.Split,
) !void {
    if (worker.model.ignore_merges) {
        if (worker.cache == null) {
            return encodeRanges(
                worker,
                normalized_bytes,
                ranges,
                true,
                false,
                .none,
                undefined,
            );
        }
        return encodeRanges(
            worker,
            normalized_bytes,
            ranges,
            true,
            true,
            .none,
            undefined,
        );
    }
    if (worker.cache == null) {
        return encodeRanges(
            worker,
            normalized_bytes,
            ranges,
            false,
            false,
            .none,
            undefined,
        );
    }
    return encodeRanges(
        worker,
        normalized_bytes,
        ranges,
        false,
        true,
        .none,
        undefined,
    );
}

fn encodePreToken(
    worker: anytype,
    bytes: []const u8,
    comptime mode: ProfileMode,
    context: ProfileContext,
) !void {
    if (worker.model.ignore_merges) {
        if (worker.cache == null) {
            return encodePreTokenImpl(
                worker,
                bytes,
                &worker.ids_scratch,
                true,
                false,
                false,
                mode,
                context,
            );
        }
        return encodePreTokenImpl(
            worker,
            bytes,
            &worker.ids_scratch,
            true,
            true,
            false,
            mode,
            context,
        );
    }
    if (worker.cache == null) {
        return encodePreTokenImpl(
            worker,
            bytes,
            &worker.ids_scratch,
            false,
            false,
            false,
            mode,
            context,
        );
    }
    return encodePreTokenImpl(
        worker,
        bytes,
        &worker.ids_scratch,
        false,
        true,
        false,
        mode,
        context,
    );
}

inline fn appendPreTokenId(
    worker: anytype,
    destination: *std.ArrayList(u32),
    id: u32,
    comptime output_reserved: bool,
) !void {
    if (output_reserved) {
        destination.appendAssumeCapacity(id);
    } else {
        try destination.append(worker.gpa, id);
    }
}

inline fn appendPreTokenIds(
    worker: anytype,
    destination: *std.ArrayList(u32),
    ids: []const u32,
    comptime output_reserved: bool,
) !void {
    if (output_reserved) {
        destination.appendSliceAssumeCapacity(ids);
    } else {
        try destination.appendSlice(worker.gpa, ids);
    }
}

/// The intra-text parallel path selects model and cache policy once per job,
/// then uses this exact serial kernel with its own ordered destination.
pub fn encodeOrdinaryPiece(
    worker: anytype,
    bytes: []const u8,
    destination: *std.ArrayList(u32),
    comptime ignore_merges: bool,
    comptime use_cache: bool,
    comptime output_reserved: bool,
) !void {
    return encodePreTokenImpl(
        worker,
        bytes,
        destination,
        ignore_merges,
        use_cache,
        output_reserved,
        .none,
        undefined,
    );
}

fn encodePreTokenImpl(
    worker: anytype,
    bytes: []const u8,
    destination: *std.ArrayList(u32),
    comptime ignore_merges: bool,
    comptime use_cache: bool,
    comptime output_reserved: bool,
    comptime mode: ProfileMode,
    context: ProfileContext,
) !void {
    std.debug.assert(bytes.len > 0);
    std.debug.assert(worker.model.ignore_merges == ignore_merges);
    std.debug.assert((worker.cache != null) == use_cache);
    if (ignore_merges) {
        if (worker.model.bytes_to_id.get(bytes)) |id| {
            try appendPreTokenId(worker, destination, id, output_reserved);
            return;
        }
    } else {
        if (bytes.len == 1) {
            const id = worker.single_byte_ids[bytes[0]];
            if (id != std.math.maxInt(u32)) {
                const emit_start = profileNowFine(mode, context);
                try appendPreTokenId(worker, destination, id, output_reserved);
                profileRecordFine(mode, context, .id_emit, emit_start);
                return;
            }
        }
        if (bytes.len >= 2) {
            if (mode != .none) {
                context.stats.certified.attempted_lookup_count += 1;
                context.stats.certified.attempted_byte_count += bytes.len;
                context.stats.certified.attempted_by_length[
                    @min(bytes.len, 17)
                ] += 1;
            }
            if (worker.model.bytes_to_id.get(bytes)) |id| {
                if (worker.model.certified.contains(id)) {
                    if (mode != .none) {
                        context.stats.certified.certified_hit_count += 1;
                        context.stats.certified.certified_hit_byte_count += bytes.len;
                        context.stats.certified.certified_hit_by_length[
                            @min(bytes.len, 17)
                        ] += 1;
                    }
                    const emit_start = profileNowFine(mode, context);
                    try appendPreTokenId(worker, destination, id, output_reserved);
                    profileRecordFine(mode, context, .id_emit, emit_start);
                    return;
                }
                if (mode != .none) {
                    context.stats.certified.uncertified_vocab_hit_count += 1;
                    context.stats.certified.uncertified_vocab_hit_byte_count += bytes.len;
                    context.stats.certified.uncertified_vocab_hit_by_length[
                        @min(bytes.len, 17)
                    ] += 1;
                }
            } else if (mode != .none) {
                context.stats.certified.vocab_miss_count += 1;
                context.stats.certified.vocab_miss_byte_count += bytes.len;
            }
        }
    }

    if (use_cache) {
        const cache = &worker.cache.?;
        const lookup_start = profileNowFine(mode, context);
        const cached = cache.get(bytes);
        profileRecordFine(mode, context, .cache_lookup, lookup_start);
        if (cached) |cached_ids| {
            const emit_start = profileNowFine(mode, context);
            try appendPreTokenIds(worker, destination, cached_ids, output_reserved);
            profileRecordFine(mode, context, .id_emit, emit_start);
            return;
        }
    }

    const first_new_id = destination.items.len;
    const bpe_start = profileNowFine(mode, context);
    if (!ignore_merges and worker.bpe_kernel == .propose) {
        if (worker.proposal) |*proposal| {
            _ = try proposal.encode(
                worker.gpa,
                worker.model,
                &worker.proposal_scratch,
                &worker.bpe_scratch,
                bytes,
                destination,
                worker.pair_check,
                output_reserved,
            );
        } else if (output_reserved) {
            try bpe.encodeReserved(
                worker.gpa,
                worker.model,
                &worker.bpe_scratch,
                bytes,
                destination,
            );
        } else {
            try bpe.encode(
                worker.gpa,
                worker.model,
                &worker.bpe_scratch,
                bytes,
                destination,
            );
        }
    } else if (output_reserved) {
        try bpe.encodeReserved(
            worker.gpa,
            worker.model,
            &worker.bpe_scratch,
            bytes,
            destination,
        );
    } else {
        try bpe.encode(
            worker.gpa,
            worker.model,
            &worker.bpe_scratch,
            bytes,
            destination,
        );
    }
    profileRecordFine(mode, context, .bpe, bpe_start);
    if (use_cache) {
        const cache = &worker.cache.?;
        const insert_start = profileNowFine(mode, context);
        try cache.put(bytes, destination.items[first_new_id..]);
        profileRecordFine(mode, context, .cache_insert, insert_start);
    }
}

fn resetNormalizationScratch(worker: anytype) void {
    // The arena retains the high-water NFC temporary storage. Reset only when
    // changed bytes need that storage; borrowed gaps leave prior scratch intact.
    if (!worker.normalization_arena.reset(.retain_capacity)) {
        const released = worker.normalization_arena.reset(.free_all);
        std.debug.assert(released);
    }
    worker.normalized = .empty;
}

fn normalizeNfc(
    worker: anytype,
    gap: []const u8,
    comptime mode: ProfileMode,
    context: ProfileContext,
) ![]const u8 {
    const verdict_start = profileNow(mode, context);
    const is_nfc = if (worker.use_nfc_identity_check)
        isNfcIdentity(gap)
    else
        nfc.isNfcQuickCheck(gap);
    profileRecord(mode, context, .nfc_verdict, verdict_start);
    if (is_nfc) return gap;
    if (worker.use_nfc_identity_check) {
        if (worker.use_nfc_islands) {
            return normalizeNfcSegments(worker, gap, mode, context);
        }
    }
    const normalize_start = profileNow(mode, context);
    resetNormalizationScratch(worker);
    try nfc.nfc(
        worker.normalization_arena.allocator(),
        gap,
        &worker.normalized,
    );
    profileRecord(mode, context, .nfc_normalize, normalize_start);
    return worker.normalized.items;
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
) ![]const u8 {
    std.debug.assert(gap.len > 0);
    var materialized = false;
    var segment_start: usize = 0;
    var byte_offset: usize = 0;
    var previous_non_ascii = false;
    while (byte_offset < gap.len) {
        if (gap[byte_offset] < 0x80) {
            const run_end = asciiRunEnd(gap, byte_offset);
            if (previous_non_ascii) {
                try normalizeNfcSegment(
                    worker,
                    gap[0..segment_start],
                    gap[segment_start..byte_offset],
                    &materialized,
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
        try normalizeNfcSegment(
            worker,
            gap[0..segment_start],
            gap[segment_start..],
            &materialized,
            mode,
            context,
        );
    }
    if (!materialized) return gap;
    return worker.normalized.items;
}

fn normalizeNfcSegment(
    worker: anytype,
    unchanged_prefix: []const u8,
    segment: []const u8,
    materialized: *bool,
    comptime mode: ProfileMode,
    context: ProfileContext,
) !void {
    std.debug.assert(segment.len > 0);
    const verdict_start = profileNow(mode, context);
    const is_nfc = isNfcIdentity(segment);
    profileRecord(mode, context, .nfc_verdict, verdict_start);
    if (is_nfc and !materialized.*) return;

    const normalize_start = profileNow(mode, context);
    if (is_nfc) {
        try worker.normalized.appendSlice(
            worker.normalization_arena.allocator(),
            segment,
        );
    } else {
        if (!materialized.*) {
            resetNormalizationScratch(worker);
            try worker.normalized.appendSlice(
                worker.normalization_arena.allocator(),
                unchanged_prefix,
            );
            materialized.* = true;
        }
        try nfc.nfc(
            worker.normalization_arena.allocator(),
            segment,
            &worker.normalized,
        );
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

const test_model_module = @import("../model/model.zig");
const test_worker_module = @import("../model/worker.zig");

fn createPiecesTestData(
    allocator: std.mem.Allocator,
    extra_pieces: []const []const u8,
    merges: []const test_model_module.Merge,
) !test_model_module.OwnedData {
    const vocab_count = 256 + extra_pieces.len;
    var pool_size: usize = 256;
    for (extra_pieces) |piece| pool_size += piece.len;

    const vocab_strings = try allocator.alloc(u8, pool_size);
    errdefer allocator.free(vocab_strings);
    const vocab_offsets = try allocator.alloc(u32, vocab_count + 1);
    errdefer allocator.free(vocab_offsets);
    const owned_merges = try allocator.dupe(test_model_module.Merge, merges);
    errdefer allocator.free(owned_merges);
    const owned_added = try allocator.alloc(test_model_module.AddedToken, 0);
    errdefer allocator.free(owned_added);

    var byte_to_id: [256]u32 = undefined;
    var pool_offset: usize = 256;
    for (0..256) |byte_index| {
        vocab_strings[byte_index] = @intCast(byte_index);
        vocab_offsets[byte_index] = @intCast(byte_index);
        byte_to_id[byte_index] = @intCast(byte_index);
    }
    for (extra_pieces, 0..) |piece, piece_index| {
        vocab_offsets[256 + piece_index] = @intCast(pool_offset);
        @memcpy(vocab_strings[pool_offset..][0..piece.len], piece);
        pool_offset += piece.len;
    }
    vocab_offsets[vocab_count] = @intCast(pool_offset);
    std.debug.assert(pool_offset == pool_size);

    return .{
        .vocab_strings = vocab_strings,
        .vocab_offsets = vocab_offsets,
        .merges = owned_merges,
        .byte_to_id = byte_to_id,
        .added = owned_added,
        .unicode_version = test_model_module.default_unicode_version,
    };
}

fn createPiecesTestModel(
    allocator: std.mem.Allocator,
    extra_pieces: []const []const u8,
    merges: []const test_model_module.Merge,
) !*test_model_module.Model {
    var owned = try createPiecesTestData(allocator, extra_pieces, merges);
    errdefer owned.deinit(allocator);
    return test_model_module.Model.createOwned(allocator, owned);
}

fn expectPreTokenMatchesBaseline(
    worker: anytype,
    bytes: []const u8,
    expected: *std.ArrayList(u32),
) !void {
    expected.clearRetainingCapacity();
    try bpe.encode(
        std.testing.allocator,
        worker.model,
        &worker.bpe_scratch,
        bytes,
        expected,
    );
    worker.ids_scratch.clearRetainingCapacity();
    try encodePreToken(worker, bytes, .none, undefined);
    try std.testing.expectEqualSlices(u32, expected.items, worker.ids_scratch.items);
}

fn expectReservedBlocksMatchGeneric(
    model: *const test_model_module.Model,
    text: []const u8,
    comptime use_cache: bool,
) !void {
    const cache_bytes: usize = if (use_cache) 16 * test_worker_module.cache_entry_bytes else 0;
    var reference = try test_worker_module.Worker.init(
        model,
        .{ .cache_bytes = cache_bytes },
    );
    defer reference.deinit();
    var actual = try test_worker_module.Worker.init(
        model,
        .{ .cache_bytes = cache_bytes },
    );
    defer actual.deinit();
    var splits: std.ArrayList(scanner.Split) = .empty;
    defer splits.deinit(std.testing.allocator);
    try scanner.splitWithGrammar(
        std.testing.allocator,
        text,
        .qwen,
        &splits,
    );
    try std.testing.expect(splits.items.len > 2 * pre_token_block_max);

    for (splits.items) |range| {
        try encodePreToken(
            &reference,
            text[range.start..range.end],
            .none,
            undefined,
        );
    }
    try encodeRanges(
        &actual,
        text,
        splits.items,
        false,
        use_cache,
        .none,
        undefined,
    );
    try std.testing.expectEqualSlices(
        u32,
        reference.ids_scratch.items,
        actual.ids_scratch.items,
    );
}

fn createByteTableTestModel(
    allocator: std.mem.Allocator,
    byte_to_id: [256]u32,
) !*test_model_module.Model {
    var vocab_strings: [256]u8 = undefined;
    var vocab_offsets: [257]u32 = undefined;
    var seen_ids: [256]bool = @splat(false);
    for (0..256) |byte_index| {
        const id = byte_to_id[byte_index];
        std.debug.assert(id < 256);
        std.debug.assert(!seen_ids[id]);
        seen_ids[id] = true;
        vocab_strings[id] = @intCast(byte_index);
        vocab_offsets[byte_index] = @intCast(byte_index);
    }
    vocab_offsets[256] = 256;

    const owned_pool = try allocator.dupe(u8, &vocab_strings);
    errdefer allocator.free(owned_pool);
    const owned_offsets = try allocator.dupe(u32, &vocab_offsets);
    errdefer allocator.free(owned_offsets);
    const owned_merges = try allocator.alloc(test_model_module.Merge, 0);
    errdefer allocator.free(owned_merges);
    const owned_added = try allocator.alloc(test_model_module.AddedToken, 1);
    errdefer allocator.free(owned_added);
    const owned_content = try allocator.dupe(u8, "<x>");
    errdefer allocator.free(owned_content);
    owned_added[0] = .{
        .id = 256,
        .content = owned_content,
        .special = true,
    };

    return test_model_module.Model.createOwned(allocator, .{
        .vocab_strings = owned_pool,
        .vocab_offsets = owned_offsets,
        .merges = owned_merges,
        .byte_to_id = byte_to_id,
        .added = owned_added,
        .unicode_version = test_model_module.default_unicode_version,
    });
}

fn createAsciiProofTestModel(allocator: std.mem.Allocator) !*test_model_module.Model {
    var byte_to_id: [256]u32 = undefined;
    for (0..256) |byte_index| byte_to_id[byte_index] = @intCast(byte_index);
    return createByteTableTestModel(allocator, byte_to_id);
}

fn primeAsciiProofNormalizationScratch(worker: anytype, content: []const u8) !void {
    worker.normalized.clearRetainingCapacity();
    try worker.normalized.appendSlice(
        worker.normalization_arena.allocator(),
        content,
    );
}

fn expectAsciiProofEncodeMatches(worker: anytype, text: []const u8) !void {
    try std.testing.expect(worker.model.normalizer == .nfc);

    var actual: [512]u32 = undefined;
    try primeAsciiProofNormalizationScratch(worker, "stale encode-slice proof-on");
    const actual_count = switch (try encodeSlice(worker, text, &actual, true)) {
        .ok => |encoded_count| encoded_count,
        .space_left => return error.TestUnexpectedResult,
    };
    var expected: [512]u32 = undefined;
    try primeAsciiProofNormalizationScratch(worker, "stale encode-slice proof-off");
    const expected_count = switch (try encodeSlice(worker, text, &expected, false)) {
        .ok => |encoded_count| encoded_count,
        .space_left => return error.TestUnexpectedResult,
    };
    try std.testing.expectEqualSlices(
        u32,
        expected[0..expected_count],
        actual[0..actual_count],
    );

    var appended_on: std.ArrayList(u32) = .empty;
    defer appended_on.deinit(std.testing.allocator);
    var appended_off: std.ArrayList(u32) = .empty;
    defer appended_off.deinit(std.testing.allocator);
    try primeAsciiProofNormalizationScratch(worker, "stale encode-append proof-on");
    try encodeAppend(worker, text, &appended_on, true);
    try primeAsciiProofNormalizationScratch(worker, "stale encode-append proof-off");
    try encodeAppend(worker, text, &appended_off, false);
    try std.testing.expectEqualSlices(u32, appended_off.items, appended_on.items);
    try std.testing.expectEqualSlices(u32, expected[0..expected_count], appended_on.items);

    try primeAsciiProofNormalizationScratch(worker, "stale count proof-on");
    const counted_on = try count(worker, text, true);
    try primeAsciiProofNormalizationScratch(worker, "stale count proof-off");
    const counted_off = try count(worker, text, false);
    try std.testing.expectEqual(expected_count, counted_off);
    try std.testing.expectEqual(expected_count, counted_on);
}

test "ASCII proof bypass activation controls normalization scratch" {
    // Distinct sentinels expose stale scratch reads. Pure ASCII and identity
    // gaps borrow their input, while a decomposed gap materializes NFC bytes.
    const model = try createAsciiProofTestModel(std.testing.allocator);
    defer model.deinit();
    try std.testing.expect(model.normalizer == .nfc);
    var worker = try test_worker_module.Worker.init(model, .{ .cache_bytes = 0 });
    defer worker.deinit();
    var encoded: std.ArrayList(u32) = .empty;
    defer encoded.deinit(std.testing.allocator);

    const ascii_sentinel = "stale pure ASCII normalization scratch";
    try primeAsciiProofNormalizationScratch(&worker, ascii_sentinel);
    try encodeAppend(&worker, "left<x>right", &encoded, true);
    try std.testing.expectEqualStrings(ascii_sentinel, worker.normalized.items);

    encoded.clearRetainingCapacity();
    try primeAsciiProofNormalizationScratch(&worker, "stale mixed normalization scratch");
    try encodeAppend(
        &worker,
        "abcdefghijklmnopqrstuvwxyz0123456789e\u{0301}<x>right",
        &encoded,
        true,
    );
    try std.testing.expectEqualStrings(
        "abcdefghijklmnopqrstuvwxyz0123456789\u{00E9}",
        worker.normalized.items,
    );
}

test "ASCII proof preserves pure ASCII encode output and added tokens" {
    // The scalar-proof-off path is the reference for every public encode entry.
    // Literal added tokens also verify that proof propagation preserves gap IDs.
    const model = try createAsciiProofTestModel(std.testing.allocator);
    defer model.deinit();
    var worker = try test_worker_module.Worker.init(model, .{ .cache_bytes = 0 });
    defer worker.deinit();

    for ([_][]const u8{
        "",
        "plain ASCII 123\r\n",
        "<x>",
        "left<x>right<x>tail",
    }) |text| {
        try expectAsciiProofEncodeMatches(&worker, text);
    }
    var blocks: [65]u8 = @splat('a');
    for ([_]usize{ 15, 16, 17, 31, 32, 33, 64, 65 }) |length| {
        try expectAsciiProofEncodeMatches(&worker, blocks[0..length]);
    }
}

test "ASCII proof preserves NFC combining and Hangul encode output" {
    // Decomposed and precomposed inputs exercise both full normalization and
    // identity detection; added tokens keep those operations inside each gap.
    const model = try createAsciiProofTestModel(std.testing.allocator);
    defer model.deinit();
    var worker = try test_worker_module.Worker.init(model, .{ .cache_bytes = 0 });
    defer worker.deinit();

    for ([_][]const u8{
        "e\u{0301}",
        "\u{00E9}",
        "A\u{030A}\u{0301}",
        "\u{1E0B}\u{0323}",
        "\u{1100}\u{1161}",
        "\u{AC00}",
        "\u{AC01}",
        "e<x>\u{0301}",
        "\u{0301}<x>e",
        "\u{1100}<x>\u{1161}",
    }) |text| {
        try expectAsciiProofEncodeMatches(&worker, text);
    }
}

test "ASCII proof remains disabled when any input byte is non-ASCII" {
    // ASCII-only gaps on either side of non-ASCII bytes must not inherit a
    // whole-text proof. Their output still has to match the scalar reference.
    const model = try createAsciiProofTestModel(std.testing.allocator);
    defer model.deinit();
    var worker = try test_worker_module.Worker.init(model, .{ .cache_bytes = 0 });
    defer worker.deinit();

    for ([_][]const u8{
        "ascii-before\u{00E9}",
        "\u{00E9}ascii-after",
        "left<x>right\u{0301}",
        "\u{0301}left<x>right",
        "abcdefghijklmnopqrstuvwxyz0123456789\u{00E9}tail",
        "abcdefghijklmnopqrstuvwxyz0123456789e\u{0301}tail",
    }) |text| {
        try expectAsciiProofEncodeMatches(&worker, text);
    }
}

test "single-byte fast path matches BPE with permuted byte ids" {
    // Reversing the vocabulary permutation makes an accidental byte-equals-id
    // table fail for every non-palindromic byte. Direct BPE is the reference,
    // and cache counters prove that the fast path performs no cache traffic.
    var byte_to_id: [256]u32 = undefined;
    for (0..256) |byte_index| {
        byte_to_id[byte_index] = @intCast(255 - byte_index);
    }
    const model = try createByteTableTestModel(std.testing.allocator, byte_to_id);
    defer model.deinit();
    var worker = try test_worker_module.Worker.init(model, .{ .cache_bytes = 4 * test_worker_module.cache_entry_bytes });
    defer worker.deinit();
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(std.testing.allocator);
    var stats: test_worker_module.CacheStats = .{};
    worker.setCacheStats(&stats);

    for (0..256) |byte_index| {
        const bytes = [1]u8{@intCast(byte_index)};
        const indexed_id = model.bytes_to_id.get(&bytes).?;
        try std.testing.expectEqual(indexed_id, worker.single_byte_ids[byte_index]);
        try std.testing.expectEqual(model.byte_to_id[byte_index], indexed_id);
        try std.testing.expectEqualSlices(u8, &bytes, model.vocabString(indexed_id));
        expected.clearRetainingCapacity();
        try bpe.encode(
            std.testing.allocator,
            model,
            &worker.bpe_scratch,
            &bytes,
            &expected,
        );
        worker.ids_scratch.clearRetainingCapacity();
        try encodePreToken(&worker, &bytes, .none, undefined);
        try std.testing.expectEqualSlices(u32, expected.items, worker.ids_scratch.items);
    }
    try std.testing.expectEqual(@as(u64, 0), stats.lookups);
    try std.testing.expectEqual(@as(u64, 0), stats.insertions);

    // With no merges, ignore_merges is an independent exact-index reference for
    // complete encode calls, including added-token boundaries and Unicode NFC.
    var actual_ids: std.ArrayList(u32) = .empty;
    defer actual_ids.deinit(std.testing.allocator);
    var reference_ids: std.ArrayList(u32) = .empty;
    defer reference_ids.deinit(std.testing.allocator);
    for ([_][]const u8{
        "a",
        "\x7f",
        "ascii fixture text\n",
        "\u{00E9}",
        "e\u{0301}",
        "left<x>right",
    }) |text| {
        model.ignore_merges = false;
        actual_ids.clearRetainingCapacity();
        try encodeAppend(&worker, text, &actual_ids, false);
        model.ignore_merges = true;
        reference_ids.clearRetainingCapacity();
        try encodeAppend(&worker, text, &reference_ids, false);
        try std.testing.expectEqualSlices(u32, reference_ids.items, actual_ids.items);
    }
}

test "certification rejects unreachable whole pieces and honors merge order" {
    // Both models contain abc and all merge results. Moving b-c ahead of a-b
    // makes abc unreachable because no a+bc merge exists; reversing that order
    // certifies the same vocabulary entry without changing its bytes or id.
    const pieces = [_][]const u8{ "ab", "abc", "bc" };
    const unreachable_merges = [_]test_model_module.Merge{
        .{ .left_id = 'b', .right_id = 'c', .result_id = 258 },
        .{ .left_id = 'a', .right_id = 'b', .result_id = 256 },
        .{ .left_id = 256, .right_id = 'c', .result_id = 257 },
    };
    const unreachable_model = try createPiecesTestModel(
        std.testing.allocator,
        &pieces,
        &unreachable_merges,
    );
    defer unreachable_model.deinit();
    try std.testing.expect(unreachable_model.certified.contains(256));
    try std.testing.expect(!unreachable_model.certified.contains(257));
    try std.testing.expect(unreachable_model.certified.contains(258));

    var unreachable_worker = try test_worker_module.Worker.init(
        unreachable_model,
        .{ .cache_bytes = 0 },
    );
    defer unreachable_worker.deinit();
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(std.testing.allocator);
    try expectPreTokenMatchesBaseline(&unreachable_worker, "abc", &expected);
    try std.testing.expectEqualSlices(u32, &.{ 'a', 258 }, expected.items);

    const reachable_merges = [_]test_model_module.Merge{
        .{ .left_id = 'a', .right_id = 'b', .result_id = 256 },
        .{ .left_id = 256, .right_id = 'c', .result_id = 257 },
    };
    const reachable_model = try createPiecesTestModel(
        std.testing.allocator,
        &pieces,
        &reachable_merges,
    );
    defer reachable_model.deinit();
    try std.testing.expect(reachable_model.certified.contains(257));
    var reachable_worker = try test_worker_module.Worker.init(
        reachable_model,
        .{ .cache_bytes = 0 },
    );
    defer reachable_worker.deinit();
    try expectPreTokenMatchesBaseline(&reachable_worker, "abc", &expected);
    try std.testing.expectEqualSlices(u32, &.{257}, expected.items);
}

test "certified shortcut handles arbitrary bytes and matches baseline BPE" {
    // Leading spaces, embedded NULs, non-ASCII bytes, certified entries, and
    // vocabulary members without a proving merge all exercise the same direct
    // pretoken path. Exhaustive short strings add non-vocabulary fallbacks.
    const pieces = [_][]const u8{
        "ab",
        "abc",
        "bc",
        " ab",
        "a\x00",
        "a\x00b",
        "\xc3\xa9",
        "unreachable",
        "abcdefghijklmnopq",
    };
    const merges = [_]test_model_module.Merge{
        .{ .left_id = 'a', .right_id = 'b', .result_id = 256 },
        .{ .left_id = 256, .right_id = 'c', .result_id = 257 },
        .{ .left_id = 'b', .right_id = 'c', .result_id = 258 },
        .{ .left_id = ' ', .right_id = 256, .result_id = 259 },
        .{ .left_id = 'a', .right_id = 0, .result_id = 260 },
        .{ .left_id = 260, .right_id = 'b', .result_id = 261 },
        .{ .left_id = 0xc3, .right_id = 0xa9, .result_id = 262 },
    };
    const model = try createPiecesTestModel(std.testing.allocator, &pieces, &merges);
    defer model.deinit();
    for (256..263) |piece_id| {
        try std.testing.expect(model.certified.contains(@intCast(piece_id)));
    }
    try std.testing.expect(!model.certified.contains(263));
    try std.testing.expect(!model.certified.contains(264));

    var worker = try test_worker_module.Worker.init(model, .{ .cache_bytes = 0 });
    defer worker.deinit();
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(std.testing.allocator);
    for (pieces) |piece| try expectPreTokenMatchesBaseline(&worker, piece, &expected);

    const alphabet = [_]u8{ 'a', 'b', 'c', ' ', 0, 0xc3, 0xa9, 0xff };
    for (alphabet) |first| {
        try expectPreTokenMatchesBaseline(&worker, &.{first}, &expected);
        for (alphabet) |second| {
            try expectPreTokenMatchesBaseline(&worker, &.{ first, second }, &expected);
            for (alphabet) |third| {
                try expectPreTokenMatchesBaseline(
                    &worker,
                    &.{ first, second, third },
                    &expected,
                );
            }
        }
    }
}

test "reserved pretoken blocks match generic emission across block boundaries" {
    // More than 1,200 mixed pretokens cross several reserve blocks. Independent
    // workers keep the actual cache cold, so both cached and uncached runs also
    // exercise reserved BPE emission rather than replaying reference cache hits.
    const pieces = [_][]const u8{
        "ab",
        "abc",
        "bc",
        "a\x00",
        "a\x00b",
        "\xc3\xa9",
        "unreachable",
    };
    const merges = [_]test_model_module.Merge{
        .{ .left_id = 'a', .right_id = 'b', .result_id = 256 },
        .{ .left_id = 256, .right_id = 'c', .result_id = 257 },
        .{ .left_id = 'b', .right_id = 'c', .result_id = 258 },
        .{ .left_id = 'a', .right_id = 0, .result_id = 259 },
        .{ .left_id = 259, .right_id = 'b', .result_id = 260 },
        .{ .left_id = 0xc3, .right_id = 0xa9, .result_id = 261 },
    };
    const model = try createPiecesTestModel(std.testing.allocator, &pieces, &merges);
    defer model.deinit();
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(std.testing.allocator);
    for (0..200) |_| {
        try text.appendSlice(
            std.testing.allocator,
            "ab abc unreachable a\x00b \xc3\xa9 ",
        );
    }
    try expectReservedBlocksMatchGeneric(model, text.items, false);
    try expectReservedBlocksMatchGeneric(model, text.items, true);
}

test "certification observes the initial length ceiling" {
    // A merge chain proves every prefix through seventeen bytes. Only lengths
    // 2-16 are eligible in the initial table; the seventeen-byte entry retains
    // generic BPE despite having an exactly matching whole-piece result.
    const pieces = [_][]const u8{
        "ab",
        "abc",
        "abcd",
        "abcde",
        "abcdef",
        "abcdefg",
        "abcdefgh",
        "abcdefghi",
        "abcdefghij",
        "abcdefghijk",
        "abcdefghijkl",
        "abcdefghijklm",
        "abcdefghijklmn",
        "abcdefghijklmno",
        "abcdefghijklmnop",
        "abcdefghijklmnopq",
    };
    var merges: [pieces.len]test_model_module.Merge = undefined;
    merges[0] = .{ .left_id = 'a', .right_id = 'b', .result_id = 256 };
    for (1..pieces.len) |piece_index| {
        merges[piece_index] = .{
            .left_id = @intCast(255 + piece_index),
            .right_id = @intCast('a' + piece_index + 1),
            .result_id = @intCast(256 + piece_index),
        };
    }
    const model = try createPiecesTestModel(std.testing.allocator, &pieces, &merges);
    defer model.deinit();
    for (0..15) |piece_index| {
        try std.testing.expect(model.certified.contains(@intCast(256 + piece_index)));
        try std.testing.expectEqual(
            @as(u32, 1),
            model.certified.certified_by_length[piece_index + 2],
        );
    }
    try std.testing.expect(!model.certified.contains(271));
    try std.testing.expectEqual(@as(u32, 15), model.certified.certified_count);

    var worker = try test_worker_module.Worker.init(model, .{ .cache_bytes = 0 });
    defer worker.deinit();
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(std.testing.allocator);
    try expectPreTokenMatchesBaseline(&worker, pieces[pieces.len - 1], &expected);
    try std.testing.expectEqualSlices(u32, &.{271}, expected.items);
}

test "duplicate vocabulary representations cannot be certified" {
    // BytesToId is exact and unique, so ambiguous duplicate representations are
    // rejected before model construction rather than resolved by certification.
    const pieces = [_][]const u8{ "ab", "ab" };
    var owned = try createPiecesTestData(std.testing.allocator, &pieces, &.{});
    defer owned.deinit(std.testing.allocator);
    try std.testing.expectError(
        error.DuplicateEntry,
        test_model_module.Model.createOwned(std.testing.allocator, owned),
    );
}

test "added and ignore_merges entries stay outside certification" {
    // An added id overlapping the ordinary vocabulary is not eligible. The
    // independent ignore_merges path retains its historical whole-index lookup
    // even when no BPE merge could certify the entry.
    const pieces = [_][]const u8{"ab"};
    const merges = [_]test_model_module.Merge{
        .{ .left_id = 'a', .right_id = 'b', .result_id = 256 },
    };
    var added_owned = try createPiecesTestData(std.testing.allocator, &pieces, &merges);
    errdefer added_owned.deinit(std.testing.allocator);
    const content = try std.testing.allocator.dupe(u8, "ab");
    errdefer std.testing.allocator.free(content);
    const owned_added = try std.testing.allocator.alloc(test_model_module.AddedToken, 1);
    errdefer std.testing.allocator.free(owned_added);
    owned_added[0] = .{ .id = 256, .content = content, .special = true };
    std.testing.allocator.free(added_owned.added);
    added_owned.added = owned_added;
    const added_model = try test_model_module.Model.createOwned(
        std.testing.allocator,
        added_owned,
    );
    defer added_model.deinit();
    try std.testing.expectEqual(@as(u32, 0), added_model.certified.eligible_count);
    try std.testing.expect(!added_model.certified.contains(256));

    var ignore_owned = try createPiecesTestData(std.testing.allocator, &pieces, &.{});
    errdefer ignore_owned.deinit(std.testing.allocator);
    ignore_owned.ignore_merges = true;
    const ignore_model = try test_model_module.Model.createOwned(
        std.testing.allocator,
        ignore_owned,
    );
    defer ignore_model.deinit();
    try std.testing.expectEqual(@as(u32, 0), ignore_model.certified.certified_count);
    var ignore_worker = try test_worker_module.Worker.init(
        ignore_model,
        .{ .cache_bytes = 0 },
    );
    defer ignore_worker.deinit();
    ignore_worker.ids_scratch.clearRetainingCapacity();
    try encodePreToken(&ignore_worker, "ab", .none, undefined);
    try std.testing.expectEqualSlices(u32, &.{256}, ignore_worker.ids_scratch.items);
}

test "NFC identity and no-op normalizers borrow input gaps" {
    // Identity NFC, .none, and .identity must all leave the sentinel untouched.
    // The direct NFC call additionally proves that the returned slice aliases
    // its input rather than merely having equal contents.
    const model = try createAsciiProofTestModel(std.testing.allocator);
    defer model.deinit();
    var worker = try test_worker_module.Worker.init(model, .{ .cache_bytes = 0 });
    defer worker.deinit();
    const text = "already NFC \u{00E9} \u{4E16}\u{754C}";
    const sentinel = "stale borrowed normalization scratch";
    var expected_ids: std.ArrayList(u32) = .empty;
    defer expected_ids.deinit(std.testing.allocator);
    for (text) |byte| try expected_ids.append(std.testing.allocator, byte);
    var actual_ids: std.ArrayList(u32) = .empty;
    defer actual_ids.deinit(std.testing.allocator);

    for ([_]test_model_module.Normalizer{ .nfc, .none, .identity }) |normalizer| {
        model.normalizer = normalizer;
        try primeAsciiProofNormalizationScratch(&worker, sentinel);
        actual_ids.clearRetainingCapacity();
        try encodeAppend(&worker, text, &actual_ids, false);
        try std.testing.expectEqualSlices(u32, expected_ids.items, actual_ids.items);
        try std.testing.expectEqualStrings(sentinel, worker.normalized.items);
        if (normalizer == .nfc) {
            const borrowed = try normalizeNfc(&worker, text, .none, undefined);
            try std.testing.expect(borrowed.ptr == text.ptr);
            try std.testing.expectEqualStrings(text, borrowed);
        }
    }
}

test "NFC borrowing matches full normalization reference" {
    // Full NFC supplies both normalized-byte and encode-id references. Cases
    // cover identity, composition, canonical reordering, islands, and Hangul.
    const model = try createAsciiProofTestModel(std.testing.allocator);
    defer model.deinit();
    var worker = try test_worker_module.Worker.init(model, .{ .cache_bytes = 0 });
    defer worker.deinit();
    var reference_normalized: std.ArrayList(u8) = .empty;
    defer reference_normalized.deinit(std.testing.allocator);
    var reference_ids: std.ArrayList(u32) = .empty;
    defer reference_ids.deinit(std.testing.allocator);
    var actual_ids: std.ArrayList(u32) = .empty;
    defer actual_ids.deinit(std.testing.allocator);

    for ([_][]const u8{
        "plain \u{00E9} and \u{4E16}\u{754C}",
        "e\u{0301}",
        "A\u{030A}\u{0301}",
        "\u{1E0B}\u{0323}",
        "prefix \u{00E9}\u{0323} middle e\u{0301} suffix",
        "\u{1100}\u{1161}",
    }) |text| {
        reference_normalized.clearRetainingCapacity();
        try nfc.nfc(std.testing.allocator, text, &reference_normalized);
        reference_ids.clearRetainingCapacity();
        try encodeAppend(
            &worker,
            reference_normalized.items,
            &reference_ids,
            false,
        );
        actual_ids.clearRetainingCapacity();
        try encodeAppend(&worker, text, &actual_ids, false);
        try std.testing.expectEqualSlices(u32, reference_ids.items, actual_ids.items);
        const actual_normalized = try normalizeNfc(&worker, text, .none, undefined);
        try std.testing.expectEqualStrings(
            reference_normalized.items,
            actual_normalized,
        );
    }
}
