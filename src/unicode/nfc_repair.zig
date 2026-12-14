//! Experimental N3a/N3b normalization and Qwen scanner fusion.
//!
//! N3a has only a unit-start checkpoint: the first true attention point drops
//! all uncommitted raw splits and replays exact staged NFC once. N3b retains a
//! raw split skeleton, normalizes disjoint safe-cut segments, and rescans only
//! changed scanner windows plus one sacrificial join split. A failed window
//! certificate selects one full scanner fallback; no partial output is published.

const std = @import("std");
const builtin = @import("builtin");
const scanner = @import("../encode/scanner.zig");
const scanner_simd = @import("../encode/scanner_simd.zig");
const nfc = @import("nfc.zig");
const nfc_segment = @import("nfc_segment.zig");
const nfc_scan = @import("nfc_scan.zig");
const nfc_pages = @import("nfc_pages.zig");
const test_truth = @import("nfc_test_truth.zig");

/// Resolved-once production N1 adapter. The experimental scanner still consumes
/// sixteen-byte transient masks; wider native kernels are used by nextCandidate.
pub const FusedCandidate = struct {
    kernel: nfc_scan.Kernel,

    pub fn init(backend: nfc_scan.Backend) !FusedCandidate {
        return .{ .kernel = try nfc_scan.kernelForBackend(backend) };
    }

    pub fn auto() FusedCandidate {
        return .{ .kernel = nfc_scan.autoKernel() };
    }

    pub fn anyCandidate(self: *const FusedCandidate, block: *const [16]u8) bool {
        return self.kernel.anyCandidate(block);
    }

    pub fn candidateMask(self: *const FusedCandidate, block: *const [16]u8) u16 {
        return @truncate(self.kernel.candidateMask(block).words[0]);
    }

    pub fn nextCandidate(
        self: *const FusedCandidate,
        input: []const u8,
        from: usize,
    ) ?usize {
        var iterator = nfc_scan.Iterator.initKernel(input, from, self.kernel);
        return iterator.next();
    }
};

/// Production N2 layout plus the generated safe-before certificate.
pub const FusedAttention = struct {
    layout: nfc_pages.Layout = .{ .page256 = nfc_pages.table_256 },

    pub fn contains(self: *const FusedAttention, scalar: u21) bool {
        return self.layout.contains(scalar);
    }

    pub fn safeBefore(self: *const FusedAttention, scalar: u21) bool {
        return nfc_pages.safeBefore(self.layout, scalar);
    }

    pub fn validate(self: *const FusedAttention) !void {
        try self.layout.validate();
    }
};

pub const Mode = enum {
    n3a,
    n3b,
};

pub const Options = struct {
    use_simd: bool = true,
    /// Test-only join fault injection. Null preserves the production experiment.
    join_failure_after: ?usize = null,
    /// Matched-control switches. Production experiment defaults enable the probe
    /// and neither forced mode; replay_only is valid only for N3a.
    probe_enabled: bool = true,
    force_replay: bool = false,
    replay_only: bool = false,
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
    rescan_attempts: u64 = 0,
    rescan_failures: u64 = 0,
    rescan_attempted_bytes: u64 = 0,
    rescan_failed_bytes: u64 = 0,
    left_restart_attempts: u64 = 0,
    left_restart_failures: u64 = 0,
    right_join_attempts: u64 = 0,
    right_join_failures: u64 = 0,
    fallback_traversals: u64 = 0,
    fallback_traversal_bytes: u64 = 0,
    arena_bytes_high_water: u64 = 0,
    scratch_bytes_high_water: u64 = 0,

    pub fn add(self: *Stats, other: Stats) void {
        inline for (@typeInfo(Stats).@"struct".field_names) |field_name| {
            if (comptime std.mem.eql(u8, field_name, "arena_bytes_high_water") or
                std.mem.eql(u8, field_name, "scratch_bytes_high_water"))
            {
                @field(self, field_name) = @max(
                    @field(self, field_name),
                    @field(other, field_name),
                );
            } else {
                @field(self, field_name) += @field(other, field_name);
            }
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
        exact_arena: ?std.heap.ArenaAllocator = null,
        exact_output: std.ArrayList(u8) = .empty,
        chunked_input: std.ArrayList(u8) = .empty,
        chunked_result: ?Result = null,
        chunked_finished: bool = false,
        chunked_failed: bool = false,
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

            probe_enabled: bool,

            pub fn decoded(self: *@This(), byte_offset: usize, code_point: u21) void {
                self.decoded_count += 1;
                if (!self.probe_enabled) return;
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
            if (self.exact_arena) |*arena| {
                self.exact_output.deinit(arena.allocator());
                arena.deinit();
            }
            self.chunked_input.deinit(allocator);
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
            self.chunked_result = null;
            self.chunked_finished = false;
            self.normalized.clearRetainingCapacity();
            self.exact_output = .empty;
            self.segments.clearRetainingCapacity();
            self.raw_splits.clearRetainingCapacity();
            self.output_splits.clearRetainingCapacity();
            self.windows.clearRetainingCapacity();
            self.window_splits.clearRetainingCapacity();
            self.stats = .{};
        }

        fn prepareExactArena(self: *Self, allocator: std.mem.Allocator) void {
            if (self.exact_arena == null) {
                self.exact_arena = std.heap.ArenaAllocator.init(allocator);
                return;
            }
            const arena = &self.exact_arena.?;
            if (arena.child_allocator.ptr != allocator.ptr or
                arena.child_allocator.vtable != allocator.vtable)
            {
                _ = arena.reset(.free_all);
                arena.child_allocator = allocator;
                return;
            }
            if (!arena.reset(.retain_capacity)) {
                const released = arena.reset(.free_all);
                std.debug.assert(released);
            }
        }

        fn appendExactNfc(
            self: *Self,
            allocator: std.mem.Allocator,
            raw: []const u8,
        ) !void {
            self.exact_output.clearRetainingCapacity();
            try nfc.nfc(self.exact_arena.?.allocator(), raw, &self.exact_output);
            try self.normalized.appendSlice(allocator, self.exact_output.items);
            self.updateScratchHighWater();
        }

        fn updateScratchHighWater(self: *Self) void {
            const arena_bytes = if (self.exact_arena) |arena|
                arena.queryCapacity()
            else
                0;
            self.stats.arena_bytes_high_water = @max(
                self.stats.arena_bytes_high_water,
                arena_bytes,
            );
            const structural_bytes = self.normalized.capacity +
                self.segments.capacity * @sizeOf(nfc_segment.Segment) +
                self.raw_splits.capacity * @sizeOf(scanner.Split) +
                self.output_splits.capacity * @sizeOf(scanner.Split) +
                self.windows.capacity * @sizeOf(Window) +
                self.window_splits.capacity * @sizeOf(scanner.Split) +
                self.chunked_input.capacity;
            self.stats.scratch_bytes_high_water = @max(
                self.stats.scratch_bytes_high_water,
                structural_bytes + arena_bytes,
            );
        }

        pub fn resetChunks(self: *Self) void {
            self.chunked_input.clearRetainingCapacity();
            self.chunked_result = null;
            self.chunked_finished = false;
            self.chunked_failed = false;
        }

        /// Internal test driver for arbitrary byte partitions. Provisional valid
        /// prefixes are scanned and discarded to exercise speculative lookahead,
        /// mask invalidation, and reset on buffer changes. No provisional bytes or
        /// IDs are published. Only the real unit end returns a consumer result.
        pub fn feedChunkForTest(
            self: *Self,
            allocator: std.mem.Allocator,
            chunk: []const u8,
            true_end: bool,
            mode: Mode,
            options: Options,
        ) !?Result {
            if (self.chunked_failed) return error.ResetRequired;
            if (self.chunked_finished) {
                if (chunk.len == 0 and true_end) return self.chunked_result;
                return error.InputAfterFinal;
            }
            errdefer self.chunked_failed = true;
            try self.chunked_input.appendSlice(allocator, chunk);
            if (!true_end) {
                var provisional_options = options;
                provisional_options.input_validated = true;
                if (scanner.validateUtf8(self.chunked_input.items)) |_| {
                    _ = try self.split(
                        allocator,
                        self.chunked_input.items,
                        mode,
                        provisional_options,
                    );
                } else |_| {
                    // An incomplete scalar or malformed prefix stays unresolved
                    // until the real unit end; the final call preserves the exact
                    // public invalid-input error and publishes no partial output.
                }
                return null;
            }
            var final_options = options;
            final_options.input_validated = false;
            const result = try self.split(
                allocator,
                self.chunked_input.items,
                mode,
                final_options,
            );
            self.chunked_result = result;
            self.chunked_finished = true;
            return result;
        }

        pub fn split(
            self: *Self,
            allocator: std.mem.Allocator,
            text: []const u8,
            mode: Mode,
            options: Options,
        ) !Result {
            self.reset();
            self.prepareExactArena(allocator);
            self.stats.normalization_units = 1;
            defer self.updateScratchHighWater();
            errdefer {
                self.output_splits.clearRetainingCapacity();
                self.raw_splits.clearRetainingCapacity();
            }
            if (!options.input_validated) try scanner.validateUtf8(text);
            if (options.replay_only) {
                if (mode != .n3a) return error.Unsupported;
                return self.replayExact(allocator, text, options);
            }
            if (text.len == 0) {
                self.updateScratchHighWater();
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
                .probe_enabled = options.probe_enabled,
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
            if (options.force_replay) {
                if (mode != .n3a) return error.Unsupported;
                return self.replayExact(allocator, text, options);
            }
            if (completed and observer.first_attention == null) {
                self.stats.output_splits = self.raw_splits.items.len;
                self.updateScratchHighWater();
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
            try self.appendExactNfc(allocator, text);
            self.stats.normalized_output_bytes_written = self.normalized.items.len;
            self.stats.bytes_reclassified += self.normalized.items.len;
            self.stats.fallback_traversals += 1;
            self.stats.fallback_traversal_bytes += self.normalized.items.len;
            try scanner.splitWithGrammarOptions(
                allocator,
                self.normalized.items,
                .qwen,
                &self.output_splits,
                .{ .use_simd = options.use_simd },
            );
            self.stats.output_splits = self.output_splits.items.len;
            self.updateScratchHighWater();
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
                try self.appendExactNfc(allocator, raw);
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
                self.updateScratchHighWater();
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
                self.stats.fallback_traversals += 1;
                self.stats.fallback_traversal_bytes += self.normalized.items.len;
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
            self.updateScratchHighWater();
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
            try self.appendExactNfc(allocator, text);
            self.stats.normalized_output_bytes_written = self.normalized.items.len;
            if (!std.mem.eql(u8, text, self.normalized.items)) {
                self.stats.changed_interval_count = 1;
                self.stats.changed_interval_bytes = text.len;
            }
            self.stats.bytes_reclassified += self.normalized.items.len;
            self.stats.fallback_traversals += 1;
            self.stats.fallback_traversal_bytes += self.normalized.items.len;
            try scanner.splitWithGrammarOptions(
                allocator,
                self.normalized.items,
                .qwen,
                &self.output_splits,
                .{ .use_simd = options.use_simd },
            );
            self.stats.output_splits = self.output_splits.items.len;
            self.updateScratchHighWater();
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
                self.stats.left_restart_attempts += 1;
                if (window.start_split < split_cursor) {
                    self.stats.left_restart_failures += 1;
                    return false;
                }
                if (!try self.copyUnchangedSplits(
                    allocator,
                    text,
                    split_cursor,
                    window.start_split,
                )) {
                    self.stats.left_restart_failures += 1;
                    return false;
                }
                const raw_start = self.raw_splits.items[window.start_split].start;
                const normalized_start = mapPosition(
                    self.segments.items,
                    raw_start,
                    text.len,
                ) orelse {
                    self.stats.left_restart_failures += 1;
                    return false;
                };
                if (self.output_splits.items.len == 0) {
                    if (normalized_start != 0) {
                        self.stats.left_restart_failures += 1;
                        return false;
                    }
                } else {
                    const previous = self.output_splits.items[self.output_splits.items.len - 1];
                    if (previous.end != normalized_start) {
                        self.stats.left_restart_failures += 1;
                        return false;
                    }
                }

                if (window.sync_split == self.raw_splits.items.len) {
                    if (!try self.scanWindow(
                        allocator,
                        text,
                        normalized_start,
                        self.normalized.items.len,
                        null,
                        options,
                    )) return false;
                    split_cursor = window.sync_split;
                    continue;
                }

                self.stats.right_join_attempts += 1;
                const sync_raw = self.raw_splits.items[window.sync_split];
                const sync_normalized = mapPosition(
                    self.segments.items,
                    sync_raw.start,
                    text.len,
                ) orelse {
                    self.stats.right_join_failures += 1;
                    return false;
                };
                const sync_normalized_end = mapPosition(
                    self.segments.items,
                    sync_raw.end,
                    text.len,
                ) orelse {
                    self.stats.right_join_failures += 1;
                    return false;
                };
                const lookahead_raw_end = if (window.sync_split + 1 < self.raw_splits.items.len)
                    self.raw_splits.items[window.sync_split + 1].end
                else
                    sync_raw.end;
                const normalized_end = mapPosition(
                    self.segments.items,
                    lookahead_raw_end,
                    text.len,
                ) orelse {
                    self.stats.right_join_failures += 1;
                    return false;
                };
                const join: Join = .{
                    .raw_start = sync_raw.start,
                    .raw_end = sync_raw.end,
                    .start = sync_normalized,
                    .end = sync_normalized_end,
                };
                if (join.end > normalized_end) {
                    self.stats.right_join_failures += 1;
                    return false;
                }
                if (!try self.scanWindow(
                    allocator,
                    text,
                    normalized_start,
                    normalized_end,
                    join,
                    options,
                )) return false;
                split_cursor = window.sync_split;
            }
            if (!try self.copyUnchangedSplits(
                allocator,
                text,
                split_cursor,
                self.raw_splits.items.len,
            )) {
                self.stats.left_restart_failures += 1;
                return false;
            }
            if (self.output_splits.items.len == 0) return false;
            const last = self.output_splits.items[self.output_splits.items.len - 1];
            return last.end == self.normalized.items.len;
        }

        const Join = struct {
            raw_start: usize,
            raw_end: usize,
            start: usize,
            end: usize,
        };

        /// Rescan one normalized window and certify both scanner contexts. The
        /// left restart is a mapped original split boundary. The right join must
        /// also reproduce the unchanged synchronization split exactly; matching
        /// only its bytes is not sufficient. Qwen's forward-only matcher then has
        /// the same preceding boundary, following bytes, and true/false end state.
        fn scanWindow(
            self: *Self,
            allocator: std.mem.Allocator,
            raw_text: []const u8,
            normalized_start: usize,
            normalized_end: usize,
            join: ?Join,
            options: Options,
        ) !bool {
            std.debug.assert(normalized_start < normalized_end);
            std.debug.assert(normalized_end <= self.normalized.items.len);
            const window_bytes = normalized_end - normalized_start;
            self.stats.rescan_attempts += 1;
            self.stats.rescan_attempted_bytes += window_bytes;
            self.stats.bytes_reclassified += window_bytes;
            errdefer self.noteRescanFailure(window_bytes, join != null);
            self.window_splits.clearRetainingCapacity();
            try scanner.splitWithGrammarOptions(
                allocator,
                self.normalized.items[normalized_start..normalized_end],
                .qwen,
                &self.window_splits,
                .{ .use_simd = options.use_simd },
            );

            var covered = normalized_start;
            var join_certified = join == null;
            for (self.window_splits.items) |range| {
                const absolute_start = normalized_start + range.start;
                const absolute_end = normalized_start + range.end;
                if (absolute_start != covered) {
                    self.noteRescanFailure(window_bytes, join != null);
                    return false;
                }
                if (join) |expected| {
                    if (absolute_start == expected.start) {
                        if (absolute_end != expected.end) {
                            self.noteRescanFailure(window_bytes, true);
                            return false;
                        }
                        join_certified = true;
                        covered = absolute_end;
                        break;
                    }
                    if (absolute_end > expected.start) {
                        self.noteRescanFailure(window_bytes, true);
                        return false;
                    }
                }
                try self.output_splits.append(allocator, .{
                    .start = @intCast(absolute_start),
                    .end = @intCast(absolute_end),
                });
                covered = absolute_end;
            }

            if (join) |expected| {
                if (!join_certified or covered != expected.end) {
                    self.noteRescanFailure(window_bytes, true);
                    return false;
                }
                if (!unchangedSpan(self.segments.items, expected.raw_start, expected.raw_end) or
                    !std.mem.eql(
                        u8,
                        raw_text[expected.raw_start..expected.raw_end],
                        self.normalized.items[expected.start..expected.end],
                    ))
                {
                    self.noteRescanFailure(window_bytes, true);
                    return false;
                }
                if (options.join_failure_after) |successful_limit| {
                    const successful_joins = self.stats.right_join_attempts -
                        self.stats.right_join_failures;
                    if (successful_joins > successful_limit) {
                        self.noteRescanFailure(window_bytes, true);
                        return false;
                    }
                }
                if (self.output_splits.items.len == 0) {
                    self.noteRescanFailure(window_bytes, true);
                    return false;
                }
                const previous = self.output_splits.items[self.output_splits.items.len - 1];
                if (previous.end != expected.start) {
                    self.noteRescanFailure(window_bytes, true);
                    return false;
                }
            } else if (covered != normalized_end) {
                self.noteRescanFailure(window_bytes, false);
                return false;
            }
            return true;
        }

        fn noteRescanFailure(self: *Self, window_bytes: usize, right_join: bool) void {
            self.stats.rescan_failures += 1;
            self.stats.rescan_failed_bytes += window_bytes;
            if (right_join) self.stats.right_join_failures += 1;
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

        fn stableSyncContext(
            self: *Self,
            splits: []const scanner.Split,
            sync_split: usize,
            raw_len: usize,
        ) bool {
            const sync = splits[sync_split];
            if (!unchangedSpan(self.segments.items, sync.start, sync.end)) return false;
            if (mapPosition(self.segments.items, sync.start, raw_len) == null) return false;
            if (mapPosition(self.segments.items, sync.end, raw_len) == null) return false;
            if (sync_split + 1 == splits.len) return true;
            const lookahead = splits[sync_split + 1];
            if (!unchangedSpan(self.segments.items, lookahead.start, lookahead.end)) return false;
            if (mapPosition(self.segments.items, lookahead.start, raw_len) == null) return false;
            return mapPosition(self.segments.items, lookahead.end, raw_len) != null;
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
                    if (self.stableSyncContext(splits, sync_split, text.len)) break;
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

test "production N1 N2 match independent Unicode truth for every scalar" {
    const allocator = std.testing.allocator;
    var truth = try test_truth.Truth.init(allocator);
    defer truth.deinit(allocator);
    const candidate = FusedCandidate.auto();
    const attention: FusedAttention = .{};
    try attention.validate();
    var checked: usize = 0;
    for (0..test_truth.scalar_count) |scalar_usize| {
        const scalar: u21 = @intCast(scalar_usize);
        if (scalar >= 0xD800 and scalar <= 0xDFFF) continue;
        checked += 1;
        if (truth.contains(scalar) != attention.contains(scalar)) {
            std.debug.print("N2 truth mismatch U+{X}.\n", .{scalar});
            return error.N2TruthMismatch;
        }
        if (truth.safeBefore(scalar) != attention.safeBefore(scalar)) {
            std.debug.print("Safe-before truth mismatch U+{X}.\n", .{scalar});
            return error.SafeBeforeTruthMismatch;
        }
        var encoded: [4]u8 = undefined;
        _ = try std.unicode.utf8Encode(scalar, &encoded);
        var block: [16]u8 = @splat(0);
        block[0] = encoded[0];
        if (truth.contains(scalar) and (candidate.candidateMask(&block) & 1) == 0) {
            std.debug.print("N1 missed attention lead U+{X}, byte {X}.\n", .{ scalar, encoded[0] });
            return error.N1TruthMismatch;
        }
    }
    try std.testing.expectEqual(@as(usize, 1112064), checked);
}

test "forced production backends preserve fused output and invalid-input parity" {
    const allocator = std.testing.allocator;
    const backends = [_]nfc_scan.Backend{
        .scalar_nibble,
        .scalar_lookup,
        .neon,
        .sve2,
        .avx2,
        .avx512,
    };
    const inputs = [_][]const u8{
        "e\u{0301} x\u{0315}\u{0300} \u{1100}\u{1161}",
        "clear \u{2713}\u{1F600} and A\u{0305}\u{030A}",
        "adjacent e\u{0301}e\u{0301} \u{0344}\u{212B}",
    };
    const invalid = [_][]const u8{ "\x80", "\xC0\x80", "\xED\xA0\x80", "\xF4\x90\x80\x80" };
    var expected: std.ArrayList(u8) = .empty;
    defer expected.deinit(allocator);
    var expected_splits: std.ArrayList(scanner.Split) = .empty;
    defer expected_splits.deinit(allocator);
    for (backends) |backend| {
        if (!nfc_scan.backendSupported(backend)) continue;
        const candidate = try FusedCandidate.init(backend);
        const attention: FusedAttention = .{};
        try attention.validate();
        var workspace = Workspace(FusedCandidate, FusedAttention).init(&candidate, &attention);
        defer workspace.deinit(allocator);
        for (inputs) |input| {
            expected.clearRetainingCapacity();
            expected_splits.clearRetainingCapacity();
            try nfc.nfc(allocator, input, &expected);
            try scanner.splitWithGrammar(allocator, expected.items, .qwen, &expected_splits);
            for ([_]Mode{ .n3a, .n3b }) |mode| {
                const actual = try workspace.split(allocator, input, mode, .{});
                try std.testing.expectEqualStrings(expected.items, actual.bytes);
                try std.testing.expectEqualSlices(scanner.Split, expected_splits.items, actual.splits);
                for (invalid) |malformed| {
                    try std.testing.expectError(
                        error.InvalidUtf8,
                        workspace.split(allocator, malformed, mode, .{}),
                    );
                }
            }
        }
    }
}

test "N3 fused guard-page tails never read protected bytes" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const page_size = std.heap.page_size_min;
    const mapping = try std.posix.mmap(
        null,
        page_size * 2,
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    defer std.posix.munmap(mapping);
    @memset(mapping, 'A');
    @memset(mapping[page_size..], 0xCC);
    try std.process.protectMemory(mapping[page_size..], .{});
    const examples = [_][]const u8{ "\u{0301}", "A\u{2713}", "AA\u{1D165}", "e\u{0301}", "\u{1F600}" };
    const backends = [_]nfc_scan.Backend{ .scalar_nibble, .neon, .sve2 };
    var expected: std.ArrayList(u8) = .empty;
    defer expected.deinit(allocator);
    var expected_splits: std.ArrayList(scanner.Split) = .empty;
    defer expected_splits.deinit(allocator);
    for (backends) |backend| {
        if (!nfc_scan.backendSupported(backend)) continue;
        const candidate = try FusedCandidate.init(backend);
        const attention: FusedAttention = .{};
        try attention.validate();
        var workspace = Workspace(FusedCandidate, FusedAttention).init(&candidate, &attention);
        defer workspace.deinit(allocator);
        for (examples) |example| {
            for (0..130) |len| {
                if (len < example.len) continue;
                const start = page_size - len;
                @memset(mapping[start..page_size], 'A');
                @memcpy(mapping[page_size - example.len .. page_size], example);
                const input = mapping[start..page_size];
                expected.clearRetainingCapacity();
                expected_splits.clearRetainingCapacity();
                try nfc.nfc(allocator, input, &expected);
                try scanner.splitWithGrammar(allocator, expected.items, .qwen, &expected_splits);
                for ([_]Mode{ .n3a, .n3b }) |mode| {
                    const actual = try workspace.split(allocator, input, mode, .{});
                    try std.testing.expectEqualStrings(expected.items, actual.bytes);
                    try std.testing.expectEqualSlices(scanner.Split, expected_splits.items, actual.splits);
                }
            }
        }
    }
}

test "N3a and N3b match full NFC and exact Qwen splits on regression joins" {
    const allocator = std.testing.allocator;
    var truth = try test_truth.Truth.init(allocator);
    defer truth.deinit(allocator);
    const candidate = FusedCandidate.auto();
    const attention: FusedAttention = .{};
    try attention.validate();
    var workspace = Workspace(FusedCandidate, FusedAttention).init(&candidate, &attention);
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
    const candidate = FusedCandidate.auto();
    const attention: FusedAttention = .{};
    try attention.validate();
    var workspace = Workspace(FusedCandidate, FusedAttention).init(&candidate, &attention);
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

test "adjacent edits and overlapping joins certify restart and scanner context" {
    const allocator = std.testing.allocator;
    const candidate = FusedCandidate.auto();
    const attention: FusedAttention = .{};
    try attention.validate();
    var workspace = Workspace(FusedCandidate, FusedAttention).init(&candidate, &attention);
    defer workspace.deinit(allocator);
    const inputs = [_][]const u8{
        "a e\u{0301}e\u{0301} z",
        "start x\u{0315}\u{0300} middle A\u{0305}\u{030A} end \u{0344} tail",
        "e\u{0301} ' x\u{0315}\u{0300} ' A\u{030A} \u{212B} done",
        "a  e\u{0301}  x\u{0315}\u{0300}  z",
        "don't e\u{0301}'re and x\u{0315}\u{0300}'ll finish",
    };
    var expected: std.ArrayList(u8) = .empty;
    defer expected.deinit(allocator);
    var expected_splits: std.ArrayList(scanner.Split) = .empty;
    defer expected_splits.deinit(allocator);
    for (inputs) |input| {
        expected.clearRetainingCapacity();
        expected_splits.clearRetainingCapacity();
        try nfc.nfc(allocator, input, &expected);
        try scanner.splitWithGrammar(allocator, expected.items, .qwen, &expected_splits);
        const actual = try workspace.split(allocator, input, .n3b, .{});
        try std.testing.expectEqualStrings(expected.items, actual.bytes);
        try std.testing.expectEqualSlices(scanner.Split, expected_splits.items, actual.splits);
        try std.testing.expect(actual.stats.repair_window_count > 0);
        try std.testing.expectEqual(@as(u64, 0), actual.stats.left_restart_failures);
        try std.testing.expectEqual(@as(u64, 0), actual.stats.right_join_failures);
        try std.testing.expectEqual(@as(u64, 0), actual.stats.rescan_failures);
        var covered: usize = 0;
        for (actual.splits) |range| {
            try std.testing.expectEqual(covered, range.start);
            covered = range.end;
        }
        try std.testing.expectEqual(actual.bytes.len, covered);
    }
}

test "failed joins after successful repairs roll back before one full fallback" {
    const allocator = std.testing.allocator;
    const candidate = FusedCandidate.auto();
    const attention: FusedAttention = .{};
    try attention.validate();
    var workspace = Workspace(FusedCandidate, FusedAttention).init(&candidate, &attention);
    defer workspace.deinit(allocator);
    const input = "e\u{0301} + 12345 + abc + x\u{0315}\u{0300} + 67890 + def + " ++
        "\u{0344} + 24680 + ghi + \u{212B} + 13579 + jkl + A\u{030A} done";
    var expected: std.ArrayList(u8) = .empty;
    defer expected.deinit(allocator);
    try nfc.nfc(allocator, input, &expected);
    var expected_splits: std.ArrayList(scanner.Split) = .empty;
    defer expected_splits.deinit(allocator);
    try scanner.splitWithGrammar(allocator, expected.items, .qwen, &expected_splits);

    const actual = try workspace.split(allocator, input, .n3b, .{
        .join_failure_after = 1,
    });
    try std.testing.expectEqualStrings(expected.items, actual.bytes);
    try std.testing.expectEqualSlices(scanner.Split, expected_splits.items, actual.splits);
    try std.testing.expect(actual.stats.rescan_attempts >= 2);
    try std.testing.expect(actual.stats.rescan_failures >= 1);
    try std.testing.expect(actual.stats.rescan_failed_bytes > 0);
    try std.testing.expect(actual.stats.right_join_attempts >= 2);
    try std.testing.expect(actual.stats.right_join_failures >= 1);
    try std.testing.expectEqual(@as(u64, 1), actual.stats.scanner_fallbacks);
    try std.testing.expectEqual(@as(u64, 1), actual.stats.fallback_traversals);
    try std.testing.expectEqual(@as(u64, actual.bytes.len), actual.stats.fallback_traversal_bytes);
    var covered: usize = 0;
    for (actual.splits) |range| {
        try std.testing.expectEqual(covered, range.start);
        covered = range.end;
    }
    try std.testing.expectEqual(actual.bytes.len, covered);
}

test "chunked invalid input and mid-progress exhaustion leave no partial result" {
    const allocator = std.testing.allocator;
    const candidate = FusedCandidate.auto();
    const attention: FusedAttention = .{};
    try attention.validate();
    var workspace = Workspace(FusedCandidate, FusedAttention).init(&candidate, &attention);
    defer workspace.deinit(allocator);
    for ([_]Mode{ .n3a, .n3b }) |mode| {
        workspace.resetChunks();
        try std.testing.expect((try workspace.feedChunkForTest(
            allocator,
            "valid prefix e\u{0301}",
            false,
            mode,
            .{},
        )) == null);
        try std.testing.expectError(
            error.InvalidUtf8,
            workspace.feedChunkForTest(allocator, "\xED\xA0\x80", true, mode, .{}),
        );
        try std.testing.expect(workspace.chunked_result == null);
        try std.testing.expectEqual(@as(usize, 0), workspace.raw_splits.items.len);
        try std.testing.expectEqual(@as(usize, 0), workspace.output_splits.items.len);
        try std.testing.expectError(
            error.ResetRequired,
            workspace.feedChunkForTest(allocator, "x", true, mode, .{}),
        );
        workspace.resetChunks();
        const recovered = (try workspace.feedChunkForTest(
            allocator,
            "e\u{0301}",
            true,
            mode,
            .{},
        )).?;
        try std.testing.expectEqualStrings("\u{00E9}", recovered.bytes);
    }

    var exhausted_workspace = Workspace(FusedCandidate, FusedAttention).init(&candidate, &attention);
    defer exhausted_workspace.deinit(allocator);
    var failing = std.testing.FailingAllocator.init(allocator, .{ .fail_index = 1 });
    try std.testing.expectError(
        error.OutOfMemory,
        exhausted_workspace.split(
            failing.allocator(),
            "a long optimistic prefix before e\u{0301} and \u{0344}",
            .n3a,
            .{},
        ),
    );
    try std.testing.expect(failing.has_induced_failure);
    try std.testing.expectEqual(@as(usize, 0), exhausted_workspace.raw_splits.items.len);
    try std.testing.expectEqual(@as(usize, 0), exhausted_workspace.output_splits.items.len);
    const recovered = try exhausted_workspace.split(allocator, "e\u{0301}", .n3a, .{});
    try std.testing.expectEqualStrings("\u{00E9}", recovered.bytes);
}

test "exact expansion scratch is high-water retained with zero steady-state allocations" {
    const allocator = std.testing.allocator;
    const candidate = FusedCandidate.auto();
    const attention: FusedAttention = .{};
    try attention.validate();
    var workspace = Workspace(FusedCandidate, FusedAttention).init(&candidate, &attention);
    defer workspace.deinit(allocator);
    const inputs = [_][]const u8{
        "\u{0344}\u{0344}\u{0344}\u{0344}",
        "e\u{0301} \u{0344} x\u{0315}\u{0300}",
        "plain clean \u{2713}\u{1F600}",
    };
    var failing = std.testing.FailingAllocator.init(allocator, .{
        .fail_index = std.math.maxInt(usize),
    });
    for ([_]Mode{ .n3a, .n3b }) |mode| {
        for (inputs) |input| {
            _ = try workspace.split(failing.allocator(), input, mode, .{});
        }
    }
    try std.testing.expect(workspace.stats.arena_bytes_high_water > 0);
    try std.testing.expect(
        workspace.stats.scratch_bytes_high_water >= workspace.stats.arena_bytes_high_water,
    );
    const reserved_allocations = failing.alloc_index;
    failing.fail_index = reserved_allocations;
    for ([_]Mode{ .n3a, .n3b }) |mode| {
        for (inputs) |input| {
            _ = try workspace.split(failing.allocator(), input, mode, .{});
        }
    }
    try std.testing.expect(!failing.has_induced_failure);
    try std.testing.expectEqual(reserved_allocations, failing.alloc_index);
    std.debug.print(
        "nfc3-resource arena_bytes_high_water={d} scratch_bytes_high_water={d} " ++
            "steady_state_allocations={d}\n",
        .{
            workspace.stats.arena_bytes_high_water,
            workspace.stats.scratch_bytes_high_water,
            failing.alloc_index - reserved_allocations,
        },
    );
}

test "N3a replays once while N3b preserves unchanged no-op masks" {
    const allocator = std.testing.allocator;
    var truth = try test_truth.Truth.init(allocator);
    defer truth.deinit(allocator);
    const candidate = FusedCandidate.auto();
    const attention: FusedAttention = .{};
    try attention.validate();
    var workspace = Workspace(FusedCandidate, FusedAttention).init(&candidate, &attention);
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
    const candidate = FusedCandidate.auto();
    const attention: FusedAttention = .{};
    try attention.validate();
    var workspace = Workspace(FusedCandidate, FusedAttention).init(&candidate, &attention);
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
    const candidate = FusedCandidate.auto();
    const attention: FusedAttention = .{};
    try attention.validate();
    var workspace = Workspace(FusedCandidate, FusedAttention).init(&candidate, &attention);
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

test "N3 fused variants match every official byte partition" {
    // Unlike the scalar segmenter gate, this test drives each fused variant
    // through provisional prefix scans and the real final scan at every byte cut.
    const allocator = std.testing.allocator;
    var truth = try test_truth.Truth.init(allocator);
    defer truth.deinit(allocator);
    const candidate = FusedCandidate.auto();
    const attention: FusedAttention = .{};
    try attention.validate();
    var workspace = Workspace(FusedCandidate, FusedAttention).init(&candidate, &attention);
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
                for (0..input.items.len + 1) |cut| {
                    workspace.resetChunks();
                    try std.testing.expect((try workspace.feedChunkForTest(
                        allocator,
                        "",
                        false,
                        mode,
                        .{},
                    )) == null);
                    try std.testing.expect((try workspace.feedChunkForTest(
                        allocator,
                        input.items[0..cut],
                        false,
                        mode,
                        .{},
                    )) == null);
                    try std.testing.expect((try workspace.feedChunkForTest(
                        allocator,
                        "",
                        false,
                        mode,
                        .{},
                    )) == null);
                    const actual = (try workspace.feedChunkForTest(
                        allocator,
                        input.items[cut..],
                        true,
                        mode,
                        .{},
                    )).?;
                    std.testing.expectEqualStrings(expected, actual.bytes) catch |err| {
                        std.debug.print(
                            "Fused partition bytes row {d}, c{d}, cut {d}, mode {s}.\n",
                            .{ row_count, column_index + 1, cut, @tagName(mode) },
                        );
                        return err;
                    };
                    std.testing.expectEqualSlices(
                        scanner.Split,
                        expected_splits.items,
                        actual.splits,
                    ) catch |err| {
                        std.debug.print(
                            "Fused partition splits row {d}, c{d}, cut {d}, mode {s}.\n",
                            .{ row_count, column_index + 1, cut, @tagName(mode) },
                        );
                        return err;
                    };
                    const flushed = (try workspace.feedChunkForTest(
                        allocator,
                        "",
                        true,
                        mode,
                        .{},
                    )).?;
                    try std.testing.expectEqualStrings(actual.bytes, flushed.bytes);
                    try std.testing.expectEqualSlices(scanner.Split, actual.splits, flushed.splits);
                }
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 20034), row_count);
}

test "N3 fused one-byte and random multi-cut partitions preserve final output" {
    const allocator = std.testing.allocator;
    const candidate = FusedCandidate.auto();
    const attention: FusedAttention = .{};
    try attention.validate();
    var workspace = Workspace(FusedCandidate, FusedAttention).init(&candidate, &attention);
    defer workspace.deinit(allocator);
    const inputs = [_][]const u8{
        "clear block prefix e\u{0301} and x\u{0315}\u{0300} then \u{1100}\u{1161}",
        "don't <|im_start|> A\u{030A}\u{0301} \u{0344}",
        "\u{0301}e\u{1F600}\u{2713}",
    };
    var expected: std.ArrayList(u8) = .empty;
    defer expected.deinit(allocator);
    var expected_splits: std.ArrayList(scanner.Split) = .empty;
    defer expected_splits.deinit(allocator);
    var random: std.Random.DefaultPrng = .init(20261214);
    for (inputs) |input| {
        expected.clearRetainingCapacity();
        expected_splits.clearRetainingCapacity();
        try nfc.nfc(allocator, input, &expected);
        try scanner.splitWithGrammar(allocator, expected.items, .qwen, &expected_splits);
        for ([_]Mode{ .n3a, .n3b }) |mode| {
            workspace.resetChunks();
            for (input) |byte| {
                const one = [1]u8{byte};
                try std.testing.expect((try workspace.feedChunkForTest(
                    allocator,
                    &one,
                    false,
                    mode,
                    .{},
                )) == null);
            }
            const actual = (try workspace.feedChunkForTest(allocator, "", true, mode, .{})).?;
            try std.testing.expectEqualStrings(expected.items, actual.bytes);
            try std.testing.expectEqualSlices(scanner.Split, expected_splits.items, actual.splits);

            for (0..64) |_| {
                workspace.resetChunks();
                var cursor: usize = 0;
                while (cursor < input.len) {
                    const count = @min(
                        input.len - cursor,
                        1 + random.random().uintLessThan(usize, 8),
                    );
                    try std.testing.expect((try workspace.feedChunkForTest(
                        allocator,
                        input[cursor .. cursor + count],
                        false,
                        mode,
                        .{},
                    )) == null);
                    cursor += count;
                }
                const partitioned = (try workspace.feedChunkForTest(
                    allocator,
                    "",
                    true,
                    mode,
                    .{},
                )).?;
                try std.testing.expectEqualStrings(expected.items, partitioned.bytes);
                try std.testing.expectEqualSlices(
                    scanner.Split,
                    expected_splits.items,
                    partitioned.splits,
                );
            }
        }
    }
}

test "seeded N3 differential mixes collisions, attention, joins, and real edits" {
    const allocator = std.testing.allocator;
    var truth = try test_truth.Truth.init(allocator);
    defer truth.deinit(allocator);
    const candidate = FusedCandidate.auto();
    const attention: FusedAttention = .{};
    try attention.validate();
    var workspace = Workspace(FusedCandidate, FusedAttention).init(&candidate, &attention);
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
    const candidate = FusedCandidate.auto();
    const attention: FusedAttention = .{};
    try attention.validate();
    var workspace = Workspace(FusedCandidate, FusedAttention).init(&candidate, &attention);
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
    const candidate = FusedCandidate.auto();
    const attention: FusedAttention = .{};
    try attention.validate();
    var workspace = Workspace(FusedCandidate, FusedAttention).init(&candidate, &attention);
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
    const candidate = FusedCandidate.auto();
    const attention: FusedAttention = .{};
    try attention.validate();
    var first = Workspace(FusedCandidate, FusedAttention).init(&candidate, &attention);
    defer first.deinit(allocator);
    var second = Workspace(FusedCandidate, FusedAttention).init(&candidate, &attention);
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
    const candidate = FusedCandidate.auto();
    const attention: FusedAttention = .{};
    try attention.validate();
    var workspace = Workspace(FusedCandidate, FusedAttention).init(&candidate, &attention);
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
