//! Experimental N3a/N3b normalization and Qwen scanner fusion.
//!
//! N3a has only a unit-start checkpoint: the first true attention point drops
//! all uncommitted raw splits and replays exact staged NFC once. N3b retains a
//! raw split skeleton, normalizes disjoint safe-cut segments, and rescans only
//! changed scanner windows plus one sacrificial join split. A failed window
//! certificate selects one full scanner fallback; no partial output is published.

const std = @import("std");
const scanner = @import("../encode/scanner.zig");
const scanner_simd = @import("../encode/scanner_simd.zig");
const nfc = @import("nfc.zig");
const nfc_segment = @import("nfc_segment.zig");
const test_truth = @import("nfc_test_truth.zig");

pub const Mode = enum {
    n3a,
    n3b,
};

pub const Options = struct {
    use_simd: bool = true,
    /// The production encoder validates before added-token extraction. Byte-
    /// accepting test callers leave this false to preserve InvalidUtf8 parity.
    input_validated: bool = false,
};

pub const Stats = struct {
    normalization_units: u64 = 0,
    masks_generated: u64 = 0,
    masks_reused: u64 = 0,
    candidate_confirmations: u64 = 0,
    n2_lookups_avoided: u64 = 0,
    scalar_decodes_avoided: u64 = 0,
    true_attention_points: u64 = 0,
    staged_switches: u64 = 0,
    blocks_replayed: u64 = 0,
    replayed_bytes: u64 = 0,
    bytes_reclassified: u64 = 0,
    normalized_output_bytes_written: u64 = 0,
    exact_nfc_calls: u64 = 0,
    repair_interval_count: u64 = 0,
    repair_interval_bytes: u64 = 0,
    changed_interval_count: u64 = 0,
    changed_interval_bytes: u64 = 0,
    repair_window_count: u64 = 0,
    scanner_fallbacks: u64 = 0,
    dense_fallbacks: u64 = 0,
    raw_scanner_splits: u64 = 0,
    output_splits: u64 = 0,
    clear_blocks_advanced: u64 = 0,
    candidate_blocks_examined: u64 = 0,
    candidate_bytes_skipped: u64 = 0,
    backward_scalar_inspections: u64 = 0,
    candidate_scalar_decodes: u64 = 0,

    pub fn add(self: *Stats, other: Stats) void {
        inline for (@typeInfo(Stats).@"struct".field_names) |field_name| {
            @field(self, field_name) += @field(other, field_name);
        }
    }
};

pub const Result = struct {
    bytes: []const u8,
    splits: []const scanner.Split,
    stats: Stats,
    borrowed_input: bool,
};

/// A raw position in an unchanged interval has an exact normalized position. A
/// changed interval exposes only its real endpoints; interior positions are not
/// guessed with a constant delta.
pub fn mapPosition(
    segments: []const nfc_segment.Segment,
    raw_position: usize,
    raw_len: usize,
) ?usize {
    std.debug.assert(raw_position <= raw_len);
    if (segments.len == 0) {
        std.debug.assert(raw_len == 0);
        return 0;
    }
    if (raw_position == raw_len) return segments[segments.len - 1].normalized_end;
    var low: usize = 0;
    var high: usize = segments.len;
    while (low < high) {
        const middle = low + (high - low) / 2;
        const segment = segments[middle];
        if (raw_position < segment.raw_begin) {
            high = middle;
        } else if (raw_position >= segment.raw_end) {
            low = middle + 1;
        } else {
            if (segment.changed and raw_position != segment.raw_begin) return null;
            return segment.normalized_begin + raw_position - segment.raw_begin;
        }
    }
    return null;
}

pub fn mapSpan(
    segments: []const nfc_segment.Segment,
    raw_begin: usize,
    raw_end: usize,
    raw_len: usize,
) ?struct { begin: usize, end: usize } {
    std.debug.assert(raw_begin <= raw_end);
    std.debug.assert(raw_end <= raw_len);
    const begin = mapPosition(segments, raw_begin, raw_len) orelse return null;
    const end = mapPosition(segments, raw_end, raw_len) orelse return null;
    return .{ .begin = begin, .end = end };
}

fn unchangedSpan(
    segments: []const nfc_segment.Segment,
    raw_begin: usize,
    raw_end: usize,
) bool {
    std.debug.assert(raw_begin < raw_end);
    var low: usize = 0;
    var high: usize = segments.len;
    while (low < high) {
        const middle = low + (high - low) / 2;
        const segment = segments[middle];
        if (raw_begin < segment.raw_begin) {
            high = middle;
        } else if (raw_begin >= segment.raw_end) {
            low = middle + 1;
        } else {
            return !segment.changed and raw_end <= segment.raw_end;
        }
    }
    return false;
}

const ValidDecoded = struct {
    code_point: u21,
    len: u8,
};

fn decodeValid(text: []const u8, index: usize) error{InvalidUtf8}!ValidDecoded {
    std.debug.assert(index < text.len);
    const length = std.unicode.utf8ByteSequenceLength(text[index]) catch {
        return error.InvalidUtf8;
    };
    const len: usize = length;
    if (len > text.len - index) return error.InvalidUtf8;
    const code_point = std.unicode.utf8Decode(text[index..][0..len]) catch {
        return error.InvalidUtf8;
    };
    return .{
        .code_point = code_point,
        .len = length,
    };
}

/// Return the complete-scalar prefix of a clear sixteen-byte block. At most
/// three backward inspections are needed for a scalar straddling the block end.
fn completeScalarPrefixEnd(text: []const u8, block_start: usize, block_end: usize) usize {
    std.debug.assert(block_end - block_start == 16);
    if (block_end == text.len) return block_end;
    if ((text[block_end] & 0xC0) != 0x80) return block_end;
    var index = block_end;
    var inspections: usize = 0;
    while (index > block_start and inspections < 4) : (inspections += 1) {
        index -= 1;
        if ((text[index] & 0xC0) == 0x80) continue;
        const length = std.unicode.utf8ByteSequenceLength(text[index]) catch unreachable;
        if (index + length > block_end) return index;
        return block_end;
    }
    return block_start;
}

fn previousScalarStart(text: []const u8, offset: usize, lower_bound: usize) usize {
    std.debug.assert(offset > lower_bound);
    var index = offset - 1;
    var inspections: usize = 0;
    while (index > lower_bound and inspections < 3) : (inspections += 1) {
        if ((text[index] & 0xC0) != 0x80) break;
        index -= 1;
    }
    return index;
}

pub fn Workspace(comptime Candidate: type, comptime Attention: type) type {
    return struct {
        candidate: *const Candidate,
        attention: *const Attention,
        normalized: std.ArrayList(u8) = .empty,
        segments: std.ArrayList(nfc_segment.Segment) = .empty,
        raw_splits: std.ArrayList(scanner.Split) = .empty,
        output_splits: std.ArrayList(scanner.Split) = .empty,
        windows: std.ArrayList(Window) = .empty,
        window_splits: std.ArrayList(scanner.Split) = .empty,
        stats: Stats = .{},

        const Self = @This();
        const CandidateMask = scanner_simd.CandidateBlock(Candidate);

        const Observer = struct {
            text: []const u8,
            mask: CandidateMask,
            attention: *const Attention,
            first_attention: ?usize = null,
            true_attention_count: u64 = 0,
            decoded_count: u64 = 0,

            pub fn decoded(self: *@This(), byte_offset: usize, code_point: u21) void {
                self.decoded_count += 1;
                if (!self.mask.attention(
                    self.text,
                    byte_offset,
                    code_point,
                    self.attention,
                )) return;
                self.true_attention_count += 1;
                if (self.first_attention == null or
                    byte_offset < self.first_attention.?)
                {
                    self.first_attention = byte_offset;
                }
            }

            pub fn hasAttention(self: *const @This()) bool {
                return self.first_attention != null;
            }
        };

        const Window = struct {
            start_split: usize,
            /// Sacrificial unchanged split, or raw_splits.len at the true end.
            sync_split: usize,
        };

        pub fn init(candidate: *const Candidate, attention: *const Attention) Self {
            return .{ .candidate = candidate, .attention = attention };
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.window_splits.deinit(allocator);
            self.windows.deinit(allocator);
            self.output_splits.deinit(allocator);
            self.raw_splits.deinit(allocator);
            self.segments.deinit(allocator);
            self.normalized.deinit(allocator);
            self.* = undefined;
        }

        /// Clear every per-unit cursor and mask. Retained allocation capacity is
        /// worker-local; no pending byte, classification, or output crosses units.
        pub fn reset(self: *Self) void {
            self.normalized.clearRetainingCapacity();
            self.segments.clearRetainingCapacity();
            self.raw_splits.clearRetainingCapacity();
            self.output_splits.clearRetainingCapacity();
            self.windows.clearRetainingCapacity();
            self.window_splits.clearRetainingCapacity();
            self.stats = .{};
        }

        pub fn split(
            self: *Self,
            allocator: std.mem.Allocator,
            text: []const u8,
            mode: Mode,
            options: Options,
        ) !Result {
            self.reset();
            self.stats.normalization_units = 1;
            errdefer {
                self.output_splits.clearRetainingCapacity();
                self.raw_splits.clearRetainingCapacity();
            }
            if (!options.input_validated) try scanner.validateUtf8(text);
            if (text.len == 0) {
                return .{
                    .bytes = text,
                    .splits = self.raw_splits.items,
                    .stats = self.stats,
                    .borrowed_input = true,
                };
            }

            var observer: Observer = .{
                .text = text,
                .mask = CandidateMask.init(self.candidate),
                .attention = self.attention,
            };
            const completed = try scanner.splitQwenFused(
                allocator,
                text,
                0,
                &self.raw_splits,
                &observer,
                .{
                    .use_simd = options.use_simd,
                    .stop_on_attention = mode == .n3a,
                },
            );
            self.captureObserver(observer);
            self.stats.raw_scanner_splits = self.raw_splits.items.len;
            if (completed and observer.first_attention == null) {
                self.stats.output_splits = self.raw_splits.items.len;
                return .{
                    .bytes = text,
                    .splits = self.raw_splits.items,
                    .stats = self.stats,
                    .borrowed_input = true,
                };
            }

            switch (mode) {
                .n3a => return self.replayExact(allocator, text, options),
                .n3b => return self.repairLocalized(allocator, text, options),
            }
        }

        fn captureObserver(self: *Self, observer: Observer) void {
            self.stats.masks_generated = observer.mask.masks_generated;
            self.stats.masks_reused = observer.mask.masks_reused;
            self.stats.candidate_confirmations = observer.mask.candidate_confirmations;
            self.stats.n2_lookups_avoided = observer.mask.n2_lookups_avoided;
            self.stats.scalar_decodes_avoided = observer.decoded_count;
            self.stats.true_attention_points = observer.true_attention_count;
        }

        fn replayExact(
            self: *Self,
            allocator: std.mem.Allocator,
            text: []const u8,
            options: Options,
        ) !Result {
            // No later joint checkpoint is claimed. The whole uncommitted unit is
            // discarded and replayed once, so replayed_bytes never exceeds its length.
            self.raw_splits.clearRetainingCapacity();
            try self.normalized.ensureTotalCapacity(allocator, text.len);
            try self.output_splits.ensureTotalCapacity(allocator, self.raw_splits.capacity);
            self.stats.staged_switches += 1;
            self.stats.blocks_replayed += (text.len + 15) / 16;
            self.stats.replayed_bytes += text.len;
            try nfc.nfc(allocator, text, &self.normalized);
            self.stats.normalized_output_bytes_written = self.normalized.items.len;
            self.stats.bytes_reclassified += self.normalized.items.len;
            try scanner.splitWithGrammarOptions(
                allocator,
                self.normalized.items,
                .qwen,
                &self.output_splits,
                .{ .use_simd = options.use_simd },
            );
            self.stats.output_splits = self.output_splits.items.len;
            return .{
                .bytes = self.normalized.items,
                .splits = self.output_splits.items,
                .stats = self.stats,
                .borrowed_input = false,
            };
        }

        /// Advance clean whole blocks with N1, retaining a straddling scalar for
        /// the next block. Only dirty runs and flagged leads require scalar N2.
        fn normalizeCandidate(
            self: *Self,
            allocator: std.mem.Allocator,
            text: []const u8,
        ) !nfc_segment.Stats {
            var segment_stats: nfc_segment.Stats = .{};
            var pending_begin: usize = 0;
            var pending_dirty = false;
            var cursor: usize = 0;
            while (cursor < text.len) {
                if (!pending_dirty) {
                    var advanced = true;
                    while (advanced and text.len - cursor >= 16) {
                        advanced = false;
                        const block: *const [16]u8 = text[cursor..][0..16];
                        self.stats.candidate_blocks_examined += 1;
                        if (self.candidate.anyCandidate(block)) break;
                        const block_end = cursor + 16;
                        const complete_end = completeScalarPrefixEnd(text, cursor, block_end);
                        std.debug.assert(complete_end > cursor);
                        self.stats.clear_blocks_advanced += 1;
                        self.stats.candidate_bytes_skipped += complete_end - cursor;
                        cursor = complete_end;
                        advanced = true;
                    }
                    if (cursor == text.len) break;
                    const hit = self.candidate.nextCandidate(text, cursor) orelse {
                        self.stats.candidate_bytes_skipped += text.len - cursor;
                        cursor = text.len;
                        break;
                    };
                    self.stats.candidate_bytes_skipped += hit - cursor;
                    cursor = hit;
                    const decoded = try decodeValid(text, cursor);
                    segment_stats.scalar_decode_count += 1;
                    self.stats.candidate_scalar_decodes += 1;
                    if (!self.attention.contains(decoded.code_point)) {
                        cursor += decoded.len;
                        continue;
                    }

                    // The latest uncommitted certified cut is before the preceding
                    // complete scalar, not at the flagged byte. Leading marks keep
                    // the entire pending interval unresolved.
                    var repair_begin = pending_begin;
                    if (cursor > pending_begin) {
                        repair_begin = previousScalarStart(text, cursor, pending_begin);
                        self.stats.backward_scalar_inspections += cursor - repair_begin;
                    }
                    if (repair_begin > pending_begin) {
                        try self.finalizeCandidateSegment(
                            allocator,
                            text,
                            pending_begin,
                            repair_begin,
                            false,
                            &segment_stats,
                        );
                    }
                    pending_begin = repair_begin;
                    pending_dirty = true;
                    cursor += decoded.len;
                    continue;
                }

                const decoded = try decodeValid(text, cursor);
                segment_stats.scalar_decode_count += 1;
                self.stats.candidate_scalar_decodes += 1;
                if (self.attention.safeBefore(decoded.code_point)) {
                    try self.finalizeCandidateSegment(
                        allocator,
                        text,
                        pending_begin,
                        cursor,
                        true,
                        &segment_stats,
                    );
                    pending_begin = cursor;
                    pending_dirty = false;
                }
                cursor += decoded.len;
            }
            if (pending_begin < text.len) {
                try self.finalizeCandidateSegment(
                    allocator,
                    text,
                    pending_begin,
                    text.len,
                    pending_dirty,
                    &segment_stats,
                );
            }
            std.debug.assert(segment_stats.exact_nfc_input_bytes <= text.len);
            return segment_stats;
        }

        fn finalizeCandidateSegment(
            self: *Self,
            allocator: std.mem.Allocator,
            text: []const u8,
            begin: usize,
            end: usize,
            dirty: bool,
            stats: *nfc_segment.Stats,
        ) !void {
            std.debug.assert(begin < end);
            const raw = text[begin..end];
            const normalized_begin = self.normalized.items.len;
            if (dirty) {
                stats.exact_nfc_calls += 1;
                stats.exact_nfc_input_bytes += raw.len;
                stats.dirty_segment_count += 1;
                try nfc.nfc(allocator, raw, &self.normalized);
            } else {
                stats.borrowed_bytes += raw.len;
                try self.normalized.appendSlice(allocator, raw);
            }
            const normalized_end = self.normalized.items.len;
            const changed = dirty and
                !std.mem.eql(u8, raw, self.normalized.items[normalized_begin..normalized_end]);
            if (changed) stats.changed_segment_count += 1;
            stats.segment_count += 1;
            stats.normalized_output_bytes += normalized_end - normalized_begin;
            try self.segments.append(allocator, .{
                .raw_begin = begin,
                .raw_end = end,
                .normalized_begin = normalized_begin,
                .normalized_end = normalized_end,
                .dirty = dirty,
                .changed = changed,
            });
        }

        fn repairLocalized(
            self: *Self,
            allocator: std.mem.Allocator,
            text: []const u8,
            options: Options,
        ) !Result {
            // Dense attention is handed to the exact path once, with output and
            // split storage reserved before normalization. Sparse edits retain the
            // localized safe-cut path below.
            if (self.stats.true_attention_points > 32 and
                self.stats.true_attention_points * 16 > text.len)
            {
                return self.repairDense(allocator, text, options);
            }
            const segment_stats = try self.normalizeCandidate(allocator, text);
            self.stats.normalized_output_bytes_written = self.normalized.items.len;
            self.stats.exact_nfc_calls = segment_stats.exact_nfc_calls;
            self.stats.repair_interval_count = segment_stats.dirty_segment_count;
            self.stats.repair_interval_bytes = segment_stats.exact_nfc_input_bytes;
            self.stats.changed_interval_count = segment_stats.changed_segment_count;
            for (self.segments.items) |segment| {
                if (segment.changed) {
                    self.stats.changed_interval_bytes += segment.raw_end - segment.raw_begin;
                }
            }
            std.debug.assert(self.stats.repair_interval_bytes <= text.len);

            if (std.mem.eql(u8, text, self.normalized.items)) {
                // Attention can be a no-op. Every raw mask and split remains valid.
                self.stats.output_splits = self.raw_splits.items.len;
                return .{
                    .bytes = text,
                    .splits = self.raw_splits.items,
                    .stats = self.stats,
                    .borrowed_input = true,
                };
            }

            const repaired = try self.repairSplitWindows(allocator, text, options);
            if (!repaired) {
                self.stats.scanner_fallbacks += 1;
                self.stats.bytes_reclassified += self.normalized.items.len;
                self.output_splits.clearRetainingCapacity();
                try scanner.splitWithGrammarOptions(
                    allocator,
                    self.normalized.items,
                    .qwen,
                    &self.output_splits,
                    .{ .use_simd = options.use_simd },
                );
            }
            self.stats.output_splits = self.output_splits.items.len;
            return .{
                .bytes = self.normalized.items,
                .splits = self.output_splits.items,
                .stats = self.stats,
                .borrowed_input = false,
            };
        }

        fn repairDense(
            self: *Self,
            allocator: std.mem.Allocator,
            text: []const u8,
            options: Options,
        ) !Result {
            try self.normalized.ensureTotalCapacity(allocator, text.len);
            try self.output_splits.ensureTotalCapacity(allocator, self.raw_splits.items.len);
            self.stats.dense_fallbacks += 1;
            self.stats.exact_nfc_calls = 1;
            self.stats.repair_interval_count = 1;
            self.stats.repair_interval_bytes = text.len;
            try nfc.nfc(allocator, text, &self.normalized);
            self.stats.normalized_output_bytes_written = self.normalized.items.len;
            if (!std.mem.eql(u8, text, self.normalized.items)) {
                self.stats.changed_interval_count = 1;
                self.stats.changed_interval_bytes = text.len;
            }
            self.stats.bytes_reclassified += self.normalized.items.len;
            try scanner.splitWithGrammarOptions(
                allocator,
                self.normalized.items,
                .qwen,
                &self.output_splits,
                .{ .use_simd = options.use_simd },
            );
            self.stats.output_splits = self.output_splits.items.len;
            return .{
                .bytes = self.normalized.items,
                .splits = self.output_splits.items,
                .stats = self.stats,
                .borrowed_input = false,
            };
        }

        fn repairSplitWindows(
            self: *Self,
            allocator: std.mem.Allocator,
            text: []const u8,
            options: Options,
        ) !bool {
            self.windows.clearRetainingCapacity();
            try self.buildWindows(allocator, text);
            self.stats.repair_window_count = self.windows.items.len;
            var split_cursor: usize = 0;
            for (self.windows.items) |window| {
                if (window.start_split < split_cursor) return false;
                if (!try self.copyUnchangedSplits(
                    allocator,
                    text,
                    split_cursor,
                    window.start_split,
                )) {
                    return false;
                }
                const raw_start = self.raw_splits.items[window.start_split].start;
                const normalized_start = mapPosition(
                    self.segments.items,
                    raw_start,
                    text.len,
                ) orelse return false;

                if (window.sync_split == self.raw_splits.items.len) {
                    self.stats.bytes_reclassified += self.normalized.items.len - normalized_start;
                    self.window_splits.clearRetainingCapacity();
                    try scanner.splitWithGrammarOptions(
                        allocator,
                        self.normalized.items[normalized_start..],
                        .qwen,
                        &self.window_splits,
                        .{ .use_simd = options.use_simd },
                    );
                    for (self.window_splits.items) |range| {
                        try self.output_splits.append(allocator, .{
                            .start = @intCast(normalized_start + range.start),
                            .end = @intCast(normalized_start + range.end),
                        });
                    }
                    split_cursor = window.sync_split;
                    continue;
                }

                const sync_raw = self.raw_splits.items[window.sync_split];
                const sync_normalized = mapPosition(
                    self.segments.items,
                    sync_raw.start,
                    text.len,
                ) orelse return false;
                const normalized_end = mapPosition(
                    self.segments.items,
                    sync_raw.end,
                    text.len,
                ) orelse return false;
                self.window_splits.clearRetainingCapacity();
                self.stats.bytes_reclassified += normalized_end - normalized_start;
                try scanner.splitWithGrammarOptions(
                    allocator,
                    self.normalized.items[normalized_start..normalized_end],
                    .qwen,
                    &self.window_splits,
                    .{ .use_simd = options.use_simd },
                );

                var covered = normalized_start;
                for (self.window_splits.items) |range| {
                    const absolute_start = normalized_start + range.start;
                    const absolute_end = normalized_start + range.end;
                    if (absolute_start != covered) return false;
                    if (absolute_start >= sync_normalized) break;
                    if (absolute_end > sync_normalized) return false;
                    try self.output_splits.append(allocator, .{
                        .start = @intCast(absolute_start),
                        .end = @intCast(absolute_end),
                    });
                    covered = absolute_end;
                }
                if (covered != sync_normalized) return false;
                split_cursor = window.sync_split;
            }
            if (!try self.copyUnchangedSplits(
                allocator,
                text,
                split_cursor,
                self.raw_splits.items.len,
            )) return false;
            if (self.output_splits.items.len == 0) return false;
            const last = self.output_splits.items[self.output_splits.items.len - 1];
            return last.end == self.normalized.items.len;
        }

        fn copyUnchangedSplits(
            self: *Self,
            allocator: std.mem.Allocator,
            text: []const u8,
            begin: usize,
            end: usize,
        ) !bool {
            for (self.raw_splits.items[begin..end]) |range| {
                const mapped = mapSpan(
                    self.segments.items,
                    range.start,
                    range.end,
                    text.len,
                ) orelse return false;
                if (self.output_splits.items.len != 0) {
                    const previous = self.output_splits.items[self.output_splits.items.len - 1];
                    if (previous.end != mapped.begin) return false;
                } else if (mapped.begin != 0) return false;
                try self.output_splits.append(allocator, .{
                    .start = @intCast(mapped.begin),
                    .end = @intCast(mapped.end),
                });
            }
            return true;
        }

        fn buildWindows(
            self: *Self,
            allocator: std.mem.Allocator,
            text: []const u8,
        ) !void {
            const splits = self.raw_splits.items;
            std.debug.assert(splits.len != 0);
            var containing_hint: usize = 0;
            for (self.segments.items) |segment| {
                if (!segment.changed) continue;
                while (containing_hint < splits.len and
                    splits[containing_hint].end <= segment.raw_begin)
                {
                    containing_hint += 1;
                }
                std.debug.assert(containing_hint < splits.len);
                var start_split = containing_hint;
                if (start_split > 0) start_split -= 1;
                while (mapPosition(
                    self.segments.items,
                    splits[start_split].start,
                    text.len,
                ) == null) {
                    std.debug.assert(start_split > 0);
                    start_split -= 1;
                }

                var sync_split = containing_hint;
                while (sync_split < splits.len and
                    splits[sync_split].start < segment.raw_end)
                {
                    sync_split += 1;
                }
                while (sync_split < splits.len) {
                    const sync = splits[sync_split];
                    if (unchangedSpan(self.segments.items, sync.start, sync.end) and
                        mapPosition(self.segments.items, sync.start, text.len) != null and
                        mapPosition(self.segments.items, sync.end, text.len) != null)
                    {
                        break;
                    }
                    sync_split += 1;
                }

                if (self.windows.items.len != 0) {
                    const previous = &self.windows.items[self.windows.items.len - 1];
                    if (start_split <= previous.sync_split) {
                        previous.start_split = @min(previous.start_split, start_split);
                        previous.sync_split = @max(previous.sync_split, sync_split);
                        continue;
                    }
                }
                try self.windows.append(allocator, .{
                    .start_split = start_split,
                    .sync_split = sync_split,
                });
            }
        }
    };
}

test "N3a and N3b match full NFC and exact Qwen splits on regression joins" {
    const allocator = std.testing.allocator;
    var truth = try test_truth.Truth.init(allocator);
    defer truth.deinit(allocator);
    const candidate = test_truth.Candidate.init(&truth);
    var workspace = Workspace(test_truth.Candidate, test_truth.Truth).init(&candidate, &truth);
    defer workspace.deinit(allocator);
    const inputs = [_][]const u8{
        "plain ASCII and spaces",
        "e\u{0301}",
        "prefix e\u{0301} suffix",
        "x\u{0315}\u{0300}",
        "A\u{030A}\u{0301}",
        "\u{1100}\u{1161}\u{11A8}",
        "one e\u{0301} two x\u{0315}\u{0300} three \u{212B} four",
        "don't e\u{0301}'re 12345 \\alpha+\u{0344}",
        "\u{4E2D}\u{6587}\u{2713}\u{1F600}",
        "e\u{0301}e\u{0301}e\u{0301}e\u{0301}",
    };
    for (inputs) |input| {
        for ([_]Mode{ .n3a, .n3b }) |mode| {
            for ([_]bool{ false, true }) |use_simd| {
                var expected_bytes: std.ArrayList(u8) = .empty;
                defer expected_bytes.deinit(allocator);
                try nfc.nfc(allocator, input, &expected_bytes);
                var expected_splits: std.ArrayList(scanner.Split) = .empty;
                defer expected_splits.deinit(allocator);
                try scanner.splitWithGrammarOptions(
                    allocator,
                    expected_bytes.items,
                    .qwen,
                    &expected_splits,
                    .{ .use_simd = use_simd },
                );
                const actual = try workspace.split(allocator, input, mode, .{
                    .use_simd = use_simd,
                });
                try std.testing.expectEqualStrings(expected_bytes.items, actual.bytes);
                try std.testing.expectEqualSlices(
                    scanner.Split,
                    expected_splits.items,
                    actual.splits,
                );
                try std.testing.expect(actual.stats.replayed_bytes <= input.len);
                try std.testing.expect(actual.stats.repair_interval_bytes <= input.len);
            }
        }
    }
}

test "N3 lane, split-scalar, and tail sweep matches staged NFC" {
    const allocator = std.testing.allocator;
    var truth = try test_truth.Truth.init(allocator);
    defer truth.deinit(allocator);
    const candidate = test_truth.Candidate.init(&truth);
    var workspace = Workspace(test_truth.Candidate, test_truth.Truth).init(&candidate, &truth);
    defer workspace.deinit(allocator);
    const examples = [_][]const u8{
        "e\u{0301}",
        "x\u{0315}\u{0300}",
        "\u{1100}\u{1161}",
        "\u{2713}",
        "\u{1F600}",
    };
    const lengths = [_]usize{ 0, 1, 2, 3, 7, 15, 16, 17, 31, 63, 64, 65, 127, 128, 129, 255, 256, 257, 4095, 4096, 4097 };
    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(allocator);
    var expected: std.ArrayList(u8) = .empty;
    defer expected.deinit(allocator);
    var expected_splits: std.ArrayList(scanner.Split) = .empty;
    defer expected_splits.deinit(allocator);
    for (examples) |example| {
        for (0..64) |prefix_len| {
            for (lengths) |suffix_len| {
                input.clearRetainingCapacity();
                for (0..prefix_len) |_| try input.append(allocator, 'a');
                try input.appendSlice(allocator, example);
                for (0..suffix_len) |_| try input.append(allocator, 'b');
                expected.clearRetainingCapacity();
                try nfc.nfc(allocator, input.items, &expected);
                expected_splits.clearRetainingCapacity();
                try scanner.splitWithGrammar(allocator, expected.items, .qwen, &expected_splits);
                for ([_]Mode{ .n3a, .n3b }) |mode| {
                    const actual = try workspace.split(allocator, input.items, mode, .{});
                    try std.testing.expectEqualStrings(expected.items, actual.bytes);
                    try std.testing.expectEqualSlices(scanner.Split, expected_splits.items, actual.splits);
                }
            }
        }
    }
}

test "N3a replays once while N3b preserves unchanged no-op masks" {
    const allocator = std.testing.allocator;
    var truth = try test_truth.Truth.init(allocator);
    defer truth.deinit(allocator);
    const candidate = test_truth.Candidate.init(&truth);
    var workspace = Workspace(test_truth.Candidate, test_truth.Truth).init(&candidate, &truth);
    defer workspace.deinit(allocator);
    const changed = try workspace.split(allocator, "late prefix e\u{0301}", .n3a, .{});
    try std.testing.expectEqual(@as(u64, 1), changed.stats.staged_switches);
    try std.testing.expectEqual(@as(u64, "late prefix e\u{0301}".len), changed.stats.replayed_bytes);

    const unchanged = try workspace.split(allocator, "A\u{0305}\u{030A}", .n3b, .{});
    try std.testing.expect(unchanged.borrowed_input);
    try std.testing.expectEqual(@as(u64, 0), unchanged.stats.bytes_reclassified);
    try std.testing.expect(unchanged.stats.exact_nfc_calls != 0);
}

test "N3 byte APIs reject malformed UTF-8 without replacement or partial splits" {
    const allocator = std.testing.allocator;
    var truth = try test_truth.Truth.init(allocator);
    defer truth.deinit(allocator);
    const candidate = test_truth.Candidate.init(&truth);
    var workspace = Workspace(test_truth.Candidate, test_truth.Truth).init(&candidate, &truth);
    defer workspace.deinit(allocator);
    const invalid = [_][]const u8{
        "\x80",
        "\xC0\x80",
        "\xE2\x82",
        "\xED\xA0\x80",
        "\xF4\x90\x80\x80",
    };
    for (invalid) |input| {
        for ([_]Mode{ .n3a, .n3b }) |mode| {
            try std.testing.expectError(
                error.InvalidUtf8,
                workspace.split(allocator, input, mode, .{}),
            );
            try std.testing.expectEqual(@as(usize, 0), workspace.raw_splits.items.len);
            try std.testing.expectEqual(@as(usize, 0), workspace.output_splits.items.len);
        }
    }
    const recovered = try workspace.split(allocator, "e\u{0301}", .n3b, .{});
    try std.testing.expectEqualStrings("\u{00E9}", recovered.bytes);
}

test "N3 variants match every official NFC column and exact pre-token spans" {
    const allocator = std.testing.allocator;
    var truth = try test_truth.Truth.init(allocator);
    defer truth.deinit(allocator);
    const candidate = test_truth.Candidate.init(&truth);
    var workspace = Workspace(test_truth.Candidate, test_truth.Truth).init(&candidate, &truth);
    defer workspace.deinit(allocator);
    var forms: [5]std.ArrayList(u8) = @splat(.empty);
    defer for (&forms) |*form| form.deinit(allocator);
    var expected_splits: std.ArrayList(scanner.Split) = .empty;
    defer expected_splits.deinit(allocator);
    var row_count: usize = 0;
    var lines = std.mem.splitScalar(u8, truth.normalization_test_data, '\n');
    while (lines.next()) |raw_line| {
        const line = if (std.mem.indexOfScalar(u8, raw_line, '#')) |comment|
            raw_line[0..comment]
        else
            raw_line;
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (trimmed.len == 0 or trimmed[0] == '@') continue;
        for (&forms) |*form| form.clearRetainingCapacity();
        var columns = std.mem.splitScalar(u8, line, ';');
        for (&forms) |*form| {
            const field = columns.next() orelse return error.InvalidNormalizationTest;
            try test_truth.appendCodePointField(allocator, field, form);
        }
        row_count += 1;
        for (&forms, 0..) |*input, column_index| {
            const expected = if (column_index < 3) forms[1].items else forms[3].items;
            expected_splits.clearRetainingCapacity();
            try scanner.splitWithGrammar(allocator, expected, .qwen, &expected_splits);
            for ([_]Mode{ .n3a, .n3b }) |mode| {
                const actual = workspace.split(allocator, input.items, mode, .{}) catch |err| {
                    std.debug.print(
                        "N3 {s} failed at row {d}, column c{d}.\n",
                        .{ @tagName(mode), row_count, column_index + 1 },
                    );
                    return err;
                };
                std.testing.expectEqualStrings(expected, actual.bytes) catch |err| {
                    std.debug.print(
                        "N3 bytes failed at row {d}, column c{d}, mode {s}.\n",
                        .{ row_count, column_index + 1, @tagName(mode) },
                    );
                    return err;
                };
                std.testing.expectEqualSlices(
                    scanner.Split,
                    expected_splits.items,
                    actual.splits,
                ) catch |err| {
                    std.debug.print(
                        "N3 splits failed at row {d}, column c{d}, mode {s}.\n",
                        .{ row_count, column_index + 1, @tagName(mode) },
                    );
                    return err;
                };
                try std.testing.expect(actual.stats.replayed_bytes <= input.items.len);
                try std.testing.expect(actual.stats.repair_interval_bytes <= input.items.len);
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 20034), row_count);
}

test "seeded N3 differential mixes collisions, attention, joins, and real edits" {
    const allocator = std.testing.allocator;
    var truth = try test_truth.Truth.init(allocator);
    defer truth.deinit(allocator);
    const candidate = test_truth.Candidate.init(&truth);
    var workspace = Workspace(test_truth.Candidate, test_truth.Truth).init(&candidate, &truth);
    defer workspace.deinit(allocator);
    const atoms = [_][]const u8{
        "a",        "e",        " ",         "'",        "123",          "\\alpha",   "\n",       "\u{0301}",
        "\u{0305}", "\u{030A}", "\u{0315}",  "\u{0300}", "\u{0344}",     "\u{212B}",  "\u{1100}", "\u{1161}",
        "\u{11A8}", "\u{2713}", "\u{1F600}", "\u{4E2D}", "<|im_start|>", "<|im_star",
    };
    var random: std.Random.DefaultPrng = .init(20261214);
    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(allocator);
    var expected: std.ArrayList(u8) = .empty;
    defer expected.deinit(allocator);
    var expected_splits: std.ArrayList(scanner.Split) = .empty;
    defer expected_splits.deinit(allocator);
    for (0..100_000) |case_index| {
        input.clearRetainingCapacity();
        const atom_count = random.random().uintLessThan(usize, 32);
        for (0..atom_count) |_| {
            const atom = atoms[random.random().uintLessThan(usize, atoms.len)];
            try input.appendSlice(allocator, atom);
        }
        expected.clearRetainingCapacity();
        try nfc.nfc(allocator, input.items, &expected);
        expected_splits.clearRetainingCapacity();
        try scanner.splitWithGrammar(allocator, expected.items, .qwen, &expected_splits);
        for ([_]Mode{ .n3a, .n3b }) |mode| {
            const actual = workspace.split(allocator, input.items, mode, .{}) catch |err| {
                std.debug.print("N3 random error case {d}, seed 20261214.\n", .{case_index});
                return err;
            };
            std.testing.expectEqualStrings(expected.items, actual.bytes) catch |err| {
                std.debug.print("N3 random bytes case {d}, mode {s}.\n", .{ case_index, @tagName(mode) });
                return err;
            };
            std.testing.expectEqualSlices(scanner.Split, expected_splits.items, actual.splits) catch |err| {
                std.debug.print("N3 random splits case {d}, mode {s}.\n", .{ case_index, @tagName(mode) });
                return err;
            };
        }
    }
}

test "adversarial replay and repair volumes stay linear under doubling" {
    const allocator = std.testing.allocator;
    var truth = try test_truth.Truth.init(allocator);
    defer truth.deinit(allocator);
    const candidate = test_truth.Candidate.init(&truth);
    var workspace = Workspace(test_truth.Candidate, test_truth.Truth).init(&candidate, &truth);
    defer workspace.deinit(allocator);
    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(allocator);
    var previous_replay: u64 = 0;
    for (0..11) |exponent| {
        const target_bytes = @as(usize, 1024) << @intCast(exponent);
        input.clearRetainingCapacity();
        var chunk_scalars: usize = 2;
        while (input.items.len + chunk_scalars + 8 < target_bytes) : (chunk_scalars *= 2) {
            for (0..chunk_scalars - 1) |_| try input.append(allocator, 'a');
            try input.appendSlice(allocator, " \u{0305}");
        }
        while (input.items.len + 5 < target_bytes) try input.append(allocator, 'z');
        try input.appendSlice(allocator, " e\u{0301}");
        const replay = try workspace.split(allocator, input.items, .n3a, .{});
        try std.testing.expectEqual(@as(u64, input.items.len), replay.stats.replayed_bytes);
        try std.testing.expectEqual(@as(u64, 1), replay.stats.staged_switches);
        if (previous_replay != 0) {
            try std.testing.expect(replay.stats.replayed_bytes <= previous_replay * 2 + 16);
        }
        previous_replay = replay.stats.replayed_bytes;

        const repaired = try workspace.split(allocator, input.items, .n3b, .{});
        try std.testing.expect(repaired.stats.repair_interval_bytes <= input.items.len);
        try std.testing.expect(repaired.stats.bytes_reclassified <= repaired.bytes.len);
        try std.testing.expectEqual(@as(u64, 0), repaired.stats.replayed_bytes);
        try std.testing.expectEqual(@as(u64, 1), repaired.stats.changed_interval_count);
        std.debug.print(
            "nfc3-volume raw_bytes={d} n3a_replayed_bytes={d} " ++
                "n3b_reclassified_bytes={d} n3b_repair_bytes={d} " ++
                "n3b_normalized_bytes={d}\n",
            .{
                input.items.len,
                replay.stats.replayed_bytes,
                repaired.stats.bytes_reclassified,
                repaired.stats.repair_interval_bytes,
                repaired.bytes.len,
            },
        );
    }
}

test "long combining sequences use one disjoint exact interval without CGJ insertion" {
    const allocator = std.testing.allocator;
    var truth = try test_truth.Truth.init(allocator);
    defer truth.deinit(allocator);
    const candidate = test_truth.Candidate.init(&truth);
    var workspace = Workspace(test_truth.Candidate, test_truth.Truth).init(&candidate, &truth);
    defer workspace.deinit(allocator);
    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(allocator);
    for ([_]usize{ 32, 256, 4096, 65536 }) |mark_count| {
        input.clearRetainingCapacity();
        try input.append(allocator, 'e');
        for (0..mark_count) |_| try input.appendSlice(allocator, "\u{0301}");
        const actual = try workspace.split(allocator, input.items, .n3b, .{});
        try std.testing.expectEqual(@as(u64, 1), actual.stats.exact_nfc_calls);
        try std.testing.expectEqual(@as(u64, input.items.len), actual.stats.repair_interval_bytes);
        try std.testing.expect(std.mem.indexOf(u8, actual.bytes, "\u{034F}") == null);
    }
}

test "workspace reuse and concurrent workspaces leak no pending classifications" {
    const allocator = std.testing.allocator;
    var truth = try test_truth.Truth.init(allocator);
    defer truth.deinit(allocator);
    const candidate = test_truth.Candidate.init(&truth);
    var first = Workspace(test_truth.Candidate, test_truth.Truth).init(&candidate, &truth);
    defer first.deinit(allocator);
    var second = Workspace(test_truth.Candidate, test_truth.Truth).init(&candidate, &truth);
    defer second.deinit(allocator);
    const inputs = [_][]const u8{
        "short clean",
        "e\u{0301}",
        "a much longer clean run with \u{2713} and \u{1F600}",
        "x\u{0315}\u{0300}",
        "",
        "\u{1100}\u{1161}",
    };
    for (inputs, 0..) |input, index| {
        const workspace = if (index % 2 == 0) &first else &second;
        const actual = try workspace.split(allocator, input, .n3b, .{});
        var expected: std.ArrayList(u8) = .empty;
        defer expected.deinit(allocator);
        try nfc.nfc(allocator, input, &expected);
        try std.testing.expectEqualStrings(expected.items, actual.bytes);
        const repeated = try workspace.split(allocator, input, .n3b, .{});
        try std.testing.expectEqualStrings(actual.bytes, repeated.bytes);
        try std.testing.expectEqualSlices(scanner.Split, actual.splits, repeated.splits);
    }
}

test "alignment uses actual segment mappings and never a constant delta" {
    const allocator = std.testing.allocator;
    var truth = try test_truth.Truth.init(allocator);
    defer truth.deinit(allocator);
    const candidate = test_truth.Candidate.init(&truth);
    var workspace = Workspace(test_truth.Candidate, test_truth.Truth).init(&candidate, &truth);
    defer workspace.deinit(allocator);
    const input = "a e\u{0301} z \u{0344} q";
    const actual = try workspace.split(allocator, input, .n3b, .{});
    try std.testing.expectEqualStrings("a \u{00E9} z \u{0308}\u{0301} q", actual.bytes);
    const composed = std.mem.indexOf(u8, input, "e\u{0301}").?;
    try std.testing.expect(mapPosition(workspace.segments.items, composed + 1, input.len) == null);
    const unchanged = std.mem.indexOfScalar(u8, input, 'q').?;
    const expected_q = std.mem.indexOfScalar(u8, actual.bytes, 'q').?;
    try std.testing.expectEqual(
        expected_q,
        mapPosition(workspace.segments.items, unchanged, input.len).?,
    );
    const expansion = std.mem.indexOf(u8, input, "\u{0344}").?;
    try std.testing.expect(mapPosition(workspace.segments.items, expansion + 1, input.len) == null);
}
