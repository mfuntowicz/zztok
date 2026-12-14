const std = @import("std");
const builtin = @import("builtin");
const model_module = @import("model.zig");
const nfd = @import("nfd.zig");
const nfd_tables = @import("nfd_tables.zig");
const normalizer = @import("normalizer.zig");
const pretokenizer = @import("pretokenizer.zig");
const unicode_tables = @import("unicode_tables.zig");
const utf8 = @import("utf8.zig");

pub const word_scalar_limit: usize = model_module.max_input_chars_per_word;
pub const word_buffer_bytes_max: usize = word_scalar_limit * 4;

comptime {
    std.debug.assert(word_scalar_limit == 100);
    std.debug.assert(word_buffer_bytes_max == 400);
}

pub const SubsystemAllocationStats = struct {
    alloc_calls: u64 = 0,
    resize_calls: u64 = 0,
    remap_calls: u64 = 0,
    free_calls: u64 = 0,
    allocated_bytes: u64 = 0,
    live_bytes: u64 = 0,
    peak_live_bytes: u64 = 0,
    peak_retained_capacity_bytes: u64 = 0,
};

pub const AllocationStats = struct {
    normalizer: SubsystemAllocationStats = .{},
    nfd: SubsystemAllocationStats = .{},
    pretokenizer: SubsystemAllocationStats = .{},
    matcher: SubsystemAllocationStats = .{},
    output: SubsystemAllocationStats = .{},
    other: SubsystemAllocationStats = .{},
};

/// Test-only structural and traffic measurements. The production encoder stores
/// a void stats parameter, so none of these counters has a production cost.
pub const Stats = struct {
    raw_utf8_scalars_decoded: u64 = 0,
    utf8_validation_bytes: u64 = 0,
    decomposed_scalars_generated: u64 = 0,
    mn_scalars_removed: u64 = 0,
    lowercase_expansion_scalars: u64 = 0,
    normalized_scalars_generated: u64 = 0,
    normalized_scalars_redecoded_by_split: u64 = 0,
    normalized_scalars_redecoded_by_word_limit: u64 = 0,
    normalized_gap_bytes_materialized: u64 = 0,
    split_ranges_materialized: u64 = 0,
    word_bytes_staged: u64 = 0,
    word_buffer_peak_bytes: u64 = 0,
    pending_nonstarter_peak: u64 = 0,
    pending_reorder_events: u64 = 0,
    over_limit_words: u64 = 0,
    matched_words: u64 = 0,
    allocations: AllocationStats = .{},
};

const StatsParameter = if (builtin.is_test) ?*Stats else void;

fn noStats() StatsParameter {
    return if (builtin.is_test) null else {};
}

const WordState = struct {
    bytes: [word_buffer_bytes_max]u8 = undefined,
    byte_len: usize = 0,
    scalar_count: usize = 0,
    over_limit: bool = false,
};

/// The stronger pinned-table property makes every deferred scalar contribute
/// exactly one identity-lowercased, non-splitting scalar to the current word.
/// Any exception takes the materialized generic path instead of enabling the
/// bounded-queue optimization without proof.
fn retainedNonstarterCanBeDeferred(code_point: u21) bool {
    const mapping = unicode_tables.lowercase(code_point);
    if (mapping.len != 1) return false;
    if (mapping.values[0] != code_point) return false;
    if (unicode_tables.isWhitespace(code_point)) return false;
    return !pretokenizer.isBertPunctuation(code_point);
}

/// Creates a streaming front end around a sink with emitWord(bytes,
/// scalar_count) and emitOverLimit() methods. All storage is resident in this
/// value; only the sink can allocate while emitting ids or test events.
pub fn Encoder(comptime WordSink: type) type {
    return struct {
        sink: *WordSink,
        word: WordState = .{},
        pending_code_points: [word_scalar_limit]u21 = undefined,
        pending_classes: [word_scalar_limit]u8 = undefined,
        pending_len: usize = 0,
        pending_ordered: bool = true,
        stats: StatsParameter = noStats(),

        const Self = @This();

        /// Processes one added-token-delimited gap and leaves no normalization
        /// state behind. A following gap therefore cannot reorder across an
        /// added-token boundary.
        pub fn encodeGap(self: *Self, gap: []const u8) !void {
            return self.encodeGapImpl(gap, true, true);
        }

        /// Only for scalar-aligned slices of the validated WordPiece input.
        pub fn encodeValidatedGap(self: *Self, gap: []const u8) !void {
            return self.encodeGapImpl(gap, true, false);
        }

        /// Test-only V3 selector. This is comptime dispatched and adds no mode
        /// field or runtime branch to the production encoder.
        pub fn encodeGapGenericForTest(self: *Self, gap: []const u8) !void {
            return self.encodeGapImpl(gap, false, true);
        }

        fn encodeGapImpl(
            self: *Self,
            gap: []const u8,
            comptime ascii_specialized: bool,
            comptime validate_gap: bool,
        ) !void {
            std.debug.assert(self.pending_len == 0);
            std.debug.assert(self.word.byte_len == 0);
            std.debug.assert(self.word.scalar_count == 0);
            std.debug.assert(!self.word.over_limit);

            if (comptime !validate_gap) {
                try normalizer.streamValidated(self, gap);
            } else if (comptime ascii_specialized) {
                try normalizer.stream(self, gap);
            } else {
                try normalizer.streamGenericForTest(self, gap);
            }
            try self.flushPending();
            try self.finishWord();

            std.debug.assert(self.pending_len == 0);
            std.debug.assert(self.word.byte_len == 0);
            std.debug.assert(self.word.scalar_count == 0);
            std.debug.assert(!self.word.over_limit);
        }

        /// Receives the wholly-ASCII combined normalization and split action.
        pub fn onAsciiStreamAction(
            self: *Self,
            action: normalizer.AsciiStreamAction,
        ) !void {
            self.observeRawScalar();
            switch (action) {
                .drop => {},
                .whitespace => {
                    self.observeNormalizedScalar();
                    try self.flushPending();
                    try self.finishWord();
                },
                .word_byte => |byte| {
                    self.observeNormalizedScalar();
                    try self.flushPending();
                    self.pushWordByte(byte);
                },
                .punctuation_byte => |byte| {
                    self.observeNormalizedScalar();
                    try self.flushPending();
                    try self.finishWord();
                    self.pushWordByte(byte);
                    try self.finishWord();
                },
            }
        }

        /// Appends one homogeneous identity or case-mapped ASCII word run. The
        /// first scalar is CCC zero, so draining once before the run is exact;
        /// later ASCII scalars cannot create pending ordering work.
        pub fn onAsciiWordRun(
            self: *Self,
            run: []const u8,
            comptime mapped: bool,
        ) !void {
            std.debug.assert(run.len > 0);
            try self.flushPending();
            self.observeRawScalars(run.len);
            self.observeNormalizedScalars(run.len);

            if (self.word.over_limit) return;
            std.debug.assert(self.word.scalar_count <= word_scalar_limit);
            const remaining = word_scalar_limit - self.word.scalar_count;
            if (run.len > remaining) {
                // This only arms the saturating state. The raw dispatcher keeps
                // consuming until normalization reveals the real word boundary.
                self.markOverLimit();
                return;
            }

            // ASCII contributes one byte and one scalar per input byte. Check
            // the independent byte invariant before exposing the destination.
            std.debug.assert(run.len <= word_buffer_bytes_max - self.word.byte_len);
            const destination = self.word.bytes[self.word.byte_len..][0..run.len];
            if (comptime mapped) {
                for (destination, run) |*target, source| {
                    target.* = normalizer.normalizedAsciiWordByte(source);
                }
            } else {
                @memcpy(destination, run);
            }
            self.word.byte_len += run.len;
            self.word.scalar_count += run.len;
            self.observeWordGrowth(run.len);
        }

        /// Receives recursive canonical-decomposition leaves before ordering.
        pub fn onDecomposedScalar(self: *Self, code_point: u21) !void {
            self.observeDecomposedScalar();
            const combining_class = nfd_tables.combiningClass(code_point);
            if (combining_class == 0) {
                // The ordering barrier precedes Mn removal. In particular, CGJ
                // prevents reordering across itself even though it is stripped.
                try self.flushPending();
                if (unicode_tables.isMarkNonspacing(code_point)) {
                    self.observeMnRemoval();
                    return;
                }

                const mapping = unicode_tables.lowercase(code_point);
                std.debug.assert(mapping.len > 0);
                std.debug.assert(mapping.len <= mapping.values.len);
                self.observeLowercaseMapping(mapping.len);
                var mapping_index: usize = 0;
                while (mapping_index < mapping.len) : (mapping_index += 1) {
                    try self.onNormalizedScalar(mapping.values[mapping_index]);
                }
                return;
            }

            // Stable deletion of nonzero-CCC Mn scalars cannot change the
            // relative canonical order of any surviving nonstarter.
            if (unicode_tables.isMarkNonspacing(code_point)) {
                self.observeMnRemoval();
                return;
            }
            if (!retainedNonstarterCanBeDeferred(code_point)) {
                return error.UnsupportedFusion;
            }
            if (self.word.over_limit) return;

            const occupied = self.word.scalar_count + self.pending_len;
            std.debug.assert(occupied <= word_scalar_limit);
            if (occupied == word_scalar_limit) {
                self.markOverLimit();
                return;
            }

            if (self.pending_len > 0) {
                const previous_class = self.pending_classes[self.pending_len - 1];
                if (previous_class > combining_class) {
                    self.pending_ordered = false;
                    self.observePendingReorder();
                }
            }
            self.pending_code_points[self.pending_len] = code_point;
            self.pending_classes[self.pending_len] = combining_class;
            self.pending_len += 1;
            self.observePendingGrowth();
        }

        pub fn observeRawScalar(self: *Self) void {
            self.observeRawScalars(1);
        }

        fn observeRawScalars(self: *Self, scalar_count: usize) void {
            if (comptime builtin.is_test) {
                if (self.stats) |stats| {
                    stats.raw_utf8_scalars_decoded += @intCast(scalar_count);
                }
            }
        }

        pub fn observeUtf8Validation(self: *Self, byte_count: usize) void {
            if (comptime builtin.is_test) {
                if (self.stats) |stats| stats.utf8_validation_bytes += @intCast(byte_count);
            }
        }

        fn observeDecomposedScalar(self: *Self) void {
            if (comptime builtin.is_test) {
                if (self.stats) |stats| stats.decomposed_scalars_generated += 1;
            }
        }

        fn observeMnRemoval(self: *Self) void {
            if (comptime builtin.is_test) {
                if (self.stats) |stats| stats.mn_scalars_removed += 1;
            }
        }

        fn observeLowercaseMapping(self: *Self, mapping_len: usize) void {
            if (comptime builtin.is_test) {
                if (mapping_len > 1) {
                    if (self.stats) |stats| {
                        stats.lowercase_expansion_scalars += @intCast(mapping_len);
                    }
                }
            }
        }

        fn observeNormalizedScalar(self: *Self) void {
            self.observeNormalizedScalars(1);
        }

        fn observeNormalizedScalars(self: *Self, scalar_count: usize) void {
            if (comptime builtin.is_test) {
                if (self.stats) |stats| {
                    stats.normalized_scalars_generated += @intCast(scalar_count);
                }
            }
        }

        fn observePendingGrowth(self: *Self) void {
            if (comptime builtin.is_test) {
                if (self.stats) |stats| {
                    stats.pending_nonstarter_peak = @max(
                        stats.pending_nonstarter_peak,
                        @as(u64, @intCast(self.pending_len)),
                    );
                }
            }
        }

        fn observePendingReorder(self: *Self) void {
            if (comptime builtin.is_test) {
                if (self.stats) |stats| stats.pending_reorder_events += 1;
            }
        }

        fn observeWordGrowth(self: *Self, encoded_len: usize) void {
            if (comptime builtin.is_test) {
                if (self.stats) |stats| {
                    stats.word_bytes_staged += @intCast(encoded_len);
                    stats.word_buffer_peak_bytes = @max(
                        stats.word_buffer_peak_bytes,
                        @as(u64, @intCast(self.word.byte_len)),
                    );
                }
            }
        }

        fn flushPending(self: *Self) !void {
            if (self.pending_len == 0) return;
            std.debug.assert(!self.word.over_limit);

            const pending_count = self.pending_len;
            if (!self.pending_ordered) {
                // Stable insertion ordering handles the rare CCC inversion;
                // equal classes retain their original decomposition order.
                var index: usize = 1;
                while (index < pending_count) : (index += 1) {
                    const code_point = self.pending_code_points[index];
                    const combining_class = self.pending_classes[index];
                    var target = index;
                    while (target > 0) {
                        const previous_class = self.pending_classes[target - 1];
                        if (previous_class <= combining_class) break;
                        self.pending_code_points[target] =
                            self.pending_code_points[target - 1];
                        self.pending_classes[target] = previous_class;
                        target -= 1;
                    }
                    self.pending_code_points[target] = code_point;
                    self.pending_classes[target] = combining_class;
                }
            }

            // Transfer the reserved scalar budget from P to N before emission.
            self.pending_len = 0;
            self.pending_ordered = true;
            for (0..pending_count) |index| {
                const code_point = self.pending_code_points[index];
                std.debug.assert(retainedNonstarterCanBeDeferred(code_point));
                try self.onNormalizedScalar(code_point);
            }
        }

        fn onNormalizedScalar(self: *Self, code_point: u21) !void {
            self.observeNormalizedScalar();
            if (unicode_tables.isWhitespace(code_point)) {
                try self.finishWord();
                return;
            }
            if (pretokenizer.isBertPunctuation(code_point)) {
                try self.finishWord();
                self.pushWordScalar(code_point);
                try self.finishWord();
                return;
            }
            self.pushWordScalar(code_point);
        }

        fn pushWordScalar(self: *Self, code_point: u21) void {
            if (code_point < 0x80) {
                self.pushWordByte(@intCast(code_point));
                return;
            }
            if (self.word.over_limit) return;
            if (self.word.scalar_count == word_scalar_limit) {
                self.markOverLimit();
                return;
            }

            std.debug.assert(self.word.scalar_count < word_scalar_limit);
            std.debug.assert(self.word.byte_len <= word_buffer_bytes_max - 4);
            const destination: *[4]u8 =
                self.word.bytes[self.word.byte_len..][0..4];
            const encoded_len = std.unicode.utf8Encode(code_point, destination) catch {
                unreachable;
            };
            self.word.byte_len += @intCast(encoded_len);
            self.word.scalar_count += 1;
            self.observeWordGrowth(encoded_len);
        }

        fn pushWordByte(self: *Self, byte: u8) void {
            std.debug.assert(byte < 0x80);
            if (self.word.over_limit) return;
            if (self.word.scalar_count == word_scalar_limit) {
                self.markOverLimit();
                return;
            }
            std.debug.assert(self.word.byte_len < word_buffer_bytes_max);
            self.word.bytes[self.word.byte_len] = byte;
            self.word.byte_len += 1;
            self.word.scalar_count += 1;
            self.observeWordGrowth(1);
        }

        fn markOverLimit(self: *Self) void {
            std.debug.assert(!self.word.over_limit);
            self.word.byte_len = 0;
            self.word.scalar_count = word_scalar_limit;
            self.word.over_limit = true;
            self.pending_len = 0;
            self.pending_ordered = true;
        }

        fn finishWord(self: *Self) !void {
            if (self.word.over_limit) {
                try self.sink.emitOverLimit();
                if (comptime builtin.is_test) {
                    if (self.stats) |stats| stats.over_limit_words += 1;
                }
            } else if (self.word.scalar_count != 0) {
                std.debug.assert(self.word.scalar_count <= word_scalar_limit);
                std.debug.assert(self.word.byte_len <= word_buffer_bytes_max);
                try self.sink.emitWord(
                    self.word.bytes[0..self.word.byte_len],
                    self.word.scalar_count,
                );
                if (comptime builtin.is_test) {
                    if (self.stats) |stats| stats.matched_words += 1;
                }
            }
            self.resetWord();
        }

        fn resetWord(self: *Self) void {
            // The bytes and pending arrays retain undefined old contents. Only
            // their lengths and flags need resetting at a word boundary.
            self.word.byte_len = 0;
            self.word.scalar_count = 0;
            self.word.over_limit = false;
            self.pending_len = 0;
            self.pending_ordered = true;
        }
    };
}

const WordEvent = union(enum) {
    word: EventWord,
    over_limit,
};

const EventWord = struct {
    bytes: []u8,
    scalar_count: usize,
};

const EventBuffer = struct {
    events: std.ArrayList(WordEvent) = .empty,

    fn deinit(self: *EventBuffer, allocator: std.mem.Allocator) void {
        for (self.events.items) |event| {
            switch (event) {
                .word => |word| allocator.free(word.bytes),
                .over_limit => {},
            }
        }
        self.events.deinit(allocator);
    }

    fn appendWord(
        self: *EventBuffer,
        allocator: std.mem.Allocator,
        bytes: []const u8,
        scalar_count: usize,
    ) !void {
        const owned_bytes = try allocator.dupe(u8, bytes);
        errdefer allocator.free(owned_bytes);
        try self.events.append(allocator, .{
            .word = .{ .bytes = owned_bytes, .scalar_count = scalar_count },
        });
    }

    fn appendOverLimit(self: *EventBuffer, allocator: std.mem.Allocator) !void {
        try self.events.append(allocator, .over_limit);
    }
};

const EventSink = struct {
    allocator: std.mem.Allocator,
    events: *EventBuffer,

    fn emitWord(self: *EventSink, bytes: []const u8, scalar_count: usize) !void {
        try self.events.appendWord(self.allocator, bytes, scalar_count);
    }

    fn emitOverLimit(self: *EventSink) !void {
        try self.events.appendOverLimit(self.allocator);
    }
};

/// Produces the authoritative WordEvent stream using the unchanged allocating
/// normalizer, materialized split ranges, and an independent scalar count.
fn collectReferenceEvents(
    allocator: std.mem.Allocator,
    gap: []const u8,
    events: *EventBuffer,
) !void {
    var normalized: std.ArrayList(u8) = .empty;
    defer normalized.deinit(allocator);
    var splits: std.ArrayList(pretokenizer.Range) = .empty;
    defer splits.deinit(allocator);
    try normalizer.normalize(allocator, gap, &normalized);
    try pretokenizer.split(allocator, normalized.items, &splits);

    for (splits.items) |range| {
        const word = normalized.items[range.start..range.end];
        var scalar_count: usize = 0;
        var offset: usize = 0;
        var over_limit = false;
        while (offset < word.len) {
            const decoded = try utf8.decodeAt(word, offset);
            offset += decoded.len;
            scalar_count += 1;
            if (scalar_count > word_scalar_limit) {
                over_limit = true;
                break;
            }
        }
        if (over_limit) {
            try events.appendOverLimit(allocator);
        } else {
            try events.appendWord(allocator, word, scalar_count);
        }
    }
}

fn collectFusedEvents(
    allocator: std.mem.Allocator,
    gap: []const u8,
    events: *EventBuffer,
    stats: ?*Stats,
) !void {
    var sink = EventSink{ .allocator = allocator, .events = events };
    var encoder: Encoder(EventSink) = .{ .sink = &sink, .stats = stats };
    try encoder.encodeGap(gap);
}

fn collectGenericFusedEvents(
    allocator: std.mem.Allocator,
    gap: []const u8,
    events: *EventBuffer,
) !void {
    var sink = EventSink{ .allocator = allocator, .events = events };
    var encoder: Encoder(EventSink) = .{ .sink = &sink };
    try encoder.encodeGapGenericForTest(gap);
}

fn expectEventBuffersEqual(expected: *const EventBuffer, actual: *const EventBuffer) !void {
    try std.testing.expectEqual(expected.events.items.len, actual.events.items.len);
    for (expected.events.items, actual.events.items) |expected_event, actual_event| {
        switch (expected_event) {
            .over_limit => switch (actual_event) {
                .over_limit => {},
                .word => return error.TestExpectedEqual,
            },
            .word => |expected_word| switch (actual_event) {
                .over_limit => return error.TestExpectedEqual,
                .word => |actual_word| {
                    try std.testing.expectEqual(
                        expected_word.scalar_count,
                        actual_word.scalar_count,
                    );
                    try std.testing.expectEqualStrings(
                        expected_word.bytes,
                        actual_word.bytes,
                    );
                },
            },
        }
    }
}

fn expectEventsMatch(gap: []const u8) !void {
    const allocator = std.testing.allocator;
    var expected: EventBuffer = .{};
    defer expected.deinit(allocator);
    var generic: EventBuffer = .{};
    defer generic.deinit(allocator);
    var actual: EventBuffer = .{};
    defer actual.deinit(allocator);

    const expected_result: anyerror!void = collectReferenceEvents(
        allocator,
        gap,
        &expected,
    );
    const generic_result: anyerror!void = collectGenericFusedEvents(
        allocator,
        gap,
        &generic,
    );
    const actual_result: anyerror!void = collectFusedEvents(
        allocator,
        gap,
        &actual,
        null,
    );
    if (expected_result) |_| {
        try generic_result;
        try actual_result;
    } else |expected_error| {
        try std.testing.expectError(expected_error, generic_result);
        try std.testing.expectError(expected_error, actual_result);
        return;
    }

    // V2 materialized == V3 generic scalar fusion == V4 ASCII specialization.
    try expectEventBuffersEqual(&expected, &generic);
    try expectEventBuffersEqual(&expected, &actual);
}

fn expectSingleWordEvent(gap: []const u8, expected_bytes: []const u8) !void {
    try expectEventsMatch(gap);
    const allocator = std.testing.allocator;
    var actual: EventBuffer = .{};
    defer actual.deinit(allocator);
    try collectFusedEvents(allocator, gap, &actual, null);
    try std.testing.expectEqual(@as(usize, 1), actual.events.items.len);
    switch (actual.events.items[0]) {
        .over_limit => return error.TestExpectedEqual,
        .word => |word| try std.testing.expectEqualStrings(expected_bytes, word.bytes),
    }
}

const InvariantChecker = struct {
    violation_count: u64 = 0,

    pub fn onDecomposedScalar(self: *InvariantChecker, code_point: u21) !void {
        if (nfd_tables.combiningClass(code_point) == 0) return;
        if (unicode_tables.isMarkNonspacing(code_point)) return;
        if (retainedNonstarterCanBeDeferred(code_point)) return;

        self.violation_count += 1;
        if (self.violation_count <= 16) {
            std.debug.print(
                "retained-nonstarter invariant violation: U+{X}\n",
                .{code_point},
            );
        }
    }
};

test "pinned UCD retained-nonstarter invariant covers every decomposed scalar" {
    // Exhaustive decomposition includes unchanged scalars, recursive mappings,
    // and Hangul leaves. Any violation is printed and rejected; production also
    // has a materialized fallback for such scalars instead of assuming the
    // property based on a different Unicode library.
    var checker: InvariantChecker = .{};
    var raw_code_point: u32 = 0;
    while (raw_code_point <= 0x10FFFF) : (raw_code_point += 1) {
        if (raw_code_point >= 0xD800 and raw_code_point <= 0xDFFF) continue;
        try nfd.decomposeScalar(&checker, @intCast(raw_code_point));
    }
    if (checker.violation_count != 0) {
        std.debug.print(
            "retained-nonstarter invariant violations: {d}\n",
            .{checker.violation_count},
        );
    }
    try std.testing.expectEqual(@as(u64, 0), checker.violation_count);
}

test "ASCII stream actions match the materialized pipeline for every byte" {
    // Every ASCII byte is checked in isolation, at each word edge, in the
    // interior, and in one mixed-action run. Every case is a three-way compare.
    for (0..128) |index| {
        const byte: u8 = @intCast(index);
        const input = [1]u8{byte};
        try expectEventsMatch(&input);
        const leading = [3]u8{ byte, 'a', 'z' };
        try expectEventsMatch(&leading);
        const interior = [3]u8{ 'a', byte, 'z' };
        try expectEventsMatch(&interior);
        const trailing = [3]u8{ 'a', 'z', byte };
        try expectEventsMatch(&trailing);
    }
    var all_bytes: [128]u8 = undefined;
    for (&all_bytes, 0..) |*byte, index| byte.* = @intCast(index);
    try expectEventsMatch(&all_bytes);
}

test "ASCII identity and case-mapped runs preserve exact WordEvents" {
    for ([_][]const u8{
        "lowercase",
        "UPPERCASE",
        "digits0123456789",
        "aBCdEFg",
        "AbCdEfGh",
        "ABCdefGHIjkl",
        "a1B2c3D4",
    }) |input| try expectEventsMatch(input);

    // Entry, exit, and inter-run retained marks all exercise the run barrier.
    try expectEventsMatch("a\u{302E}BC");
    try expectEventsMatch("aBC\u{302E}\u{1B44}");
    try expectEventsMatch("aBC\u{302E}DEF\u{1B44}G");
    try expectEventsMatch("a\u{302F}BC\u{302E}D");
    try expectEventsMatch("a\u{302E}BC\u{302F}D");
}

test "ASCII runs implement the three adversarial ordering distinctions" {
    // H=U+302E has CCC 224 and L=U+1B44 has CCC 9. These exact byte streams
    // catch a missing run-entry drain even when final ids would conceal it.
    try expectSingleWordEvent(
        "a\u{302E}\x01\u{1B44}BC",
        "a\u{1B44}\u{302E}bc",
    );
    try expectSingleWordEvent(
        "a\u{302E}\u{034F}\u{1B44}BC",
        "a\u{302E}\u{1B44}bc",
    );
    try expectSingleWordEvent(
        "a\u{302E}BC\u{1B44}d",
        "a\u{302E}bc\u{1B44}d",
    );
}

test "ASCII run limits include mapped runs Unicode prefixes and pending drains" {
    var uppercase: [101]u8 = undefined;
    @memset(&uppercase, 'A');
    try expectEventsMatch(uppercase[0..99]);
    try expectEventsMatch(uppercase[0..100]);
    try expectEventsMatch(uppercase[0..101]);

    const allocator = std.testing.allocator;
    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(allocator);

    // Draining H into a 99-scalar word reaches L before B is considered.
    for (0..99) |_| try input.append(allocator, 'a');
    try utf8.append(allocator, 0x302E, &input);
    try input.append(allocator, 'B');
    try expectEventsMatch(input.items);

    input.clearRetainingCapacity();
    for (0..98) |_| try input.append(allocator, 'a');
    try utf8.append(allocator, 0x302E, &input);
    try input.append(allocator, 'B');
    try expectEventsMatch(input.items);

    input.clearRetainingCapacity();
    for (0..98) |_| try utf8.append(allocator, 0x1F916, &input);
    try input.appendSlice(allocator, "BC");
    try expectEventsMatch(input.items);

    input.clearRetainingCapacity();
    for (0..99) |_| try utf8.append(allocator, 0x1F916, &input);
    try input.append(allocator, 'B');
    try expectEventsMatch(input.items);
    try input.append(allocator, 'C');
    try expectEventsMatch(input.items);
}

test "over-limit ASCII runs recover at every normalized boundary kind" {
    const allocator = std.testing.allocator;
    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(allocator);
    const suffixes = [_][]const u8{
        "",
        " valid",
        "!valid",
        "\u{00A0}valid",
        "\u{4E2D}valid",
        "\u{2260}valid",
    };
    for (suffixes) |suffix| {
        input.clearRetainingCapacity();
        for (0..1001) |_| try input.append(allocator, 'A');
        try input.appendSlice(allocator, suffix);
        try expectEventsMatch(input.items);
    }
}

test "WordEvent differential checks exact scalar-limit boundaries" {
    // These cases distinguish scalar accounting from byte accounting and prove
    // that decomposed output, rather than raw input length, controls overflow.
    var ascii: [101]u8 = undefined;
    @memset(&ascii, 'a');
    try expectEventsMatch(ascii[0..99]);
    try expectEventsMatch(ascii[0..100]);
    try expectEventsMatch(ascii[0..101]);

    const allocator = std.testing.allocator;
    var multibyte: std.ArrayList(u8) = .empty;
    defer multibyte.deinit(allocator);
    for (0..101) |_| try utf8.append(allocator, 0x1F916, &multibyte);
    try expectEventsMatch(multibyte.items[0 .. 99 * 4]);
    try expectEventsMatch(multibyte.items[0 .. 100 * 4]);
    try expectEventsMatch(multibyte.items[0 .. 101 * 4]);

    var hangul: std.ArrayList(u8) = .empty;
    defer hangul.deinit(allocator);
    for (0..51) |_| try utf8.append(allocator, 0xAC00, &hangul);
    try expectEventsMatch(hangul.items[0 .. 50 * 3]);
    try expectEventsMatch(hangul.items);

    var stripped: std.ArrayList(u8) = .empty;
    defer stripped.deinit(allocator);
    try stripped.append(allocator, 'a');
    for (0..150) |_| try utf8.append(allocator, 0x0301, &stripped);
    try expectEventsMatch(stripped.items);
}

test "WordEvent differential proves bounded canonical ordering" {
    // Retained Mc nonstarters exercise descending and equal CCCs. CGJ is a
    // stripped CCC-zero barrier, while a cleaned control is not a barrier.
    try expectEventsMatch("a\u{302E}\u{1B44}");
    try expectEventsMatch("a\u{302F}\u{302E}");
    try expectEventsMatch("a\u{302E}\u{034F}\u{1B44}");
    try expectEventsMatch("a\u{302E}\x01\u{1B44}");
    try expectEventsMatch("\u{302E}\u{1B44}");
    try expectEventsMatch("\u{302E}\u{1B44}a");
    try expectEventsMatch("a\u{302E}\u{1B44}");

    const allocator = std.testing.allocator;
    var accents: std.ArrayList(u8) = .empty;
    defer accents.deinit(allocator);
    try accents.append(allocator, 'a');
    for (0..4096) |_| try utf8.append(allocator, 0x0301, &accents);
    try expectEventsMatch(accents.items);

    var retained: std.ArrayList(u8) = .empty;
    defer retained.deinit(allocator);
    for (0..101) |_| try utf8.append(allocator, 0x1B44, &retained);
    try expectEventsMatch(retained.items[0 .. 100 * 3]);
    try expectEventsMatch(retained.items);
}

test "WordEvent differential covers spacing punctuation recovery and errors" {
    // Classification follows normalization, including the NOT EQUAL TO NFD
    // regression. Fullwidth forms deliberately do not use compatibility folds.
    try expectEventsMatch("a\u{4E2D}\u{6587}b");
    try expectEventsMatch("a\u{00A0}b\u{3000}c");
    try expectEventsMatch("a\u{2260}b");
    try expectEventsMatch("\u{FF21}\u{2260}");
    try expectEventsMatch("\u{01FA}a\u{0315}\u{0300}");

    var overlong: [1003]u8 = undefined;
    @memset(overlong[0..1000], 'x');
    overlong[1000] = '!';
    overlong[1001] = 'a';
    overlong[1002] = '!';
    try expectEventsMatch(&overlong);

    try expectEventsMatch("\xff");
    try expectEventsMatch("valid\xc3");
    try expectEventsMatch("\xed\xa0\x80");
}

test "randomized WordEvent differential stresses normalization and thresholds" {
    // The alphabet is deliberately biased toward recursive decomposition,
    // retained and stripped marks, CCC barriers, punctuation, CJK, and spaces.
    const alphabet = [_]u21{
        'a',    'A',    'b',    ' ',    '!',     '=',    0x0001, 0x0000,
        0x00C9, 0x01FA, 0x0130, 0x0301, 0x0315,  0x0300, 0x034F, 0x093E,
        0x302E, 0x302F, 0x1B44, 0x1B45, 0x2260,  0xFF21, 0x4E2D, 0xAC00,
        0xAC01, 0x00A0, 0x3000, 0x2014, 0x1F916, 0xFFFD, 0x0915, 0x200D,
    };
    const allocator = std.testing.allocator;
    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(allocator);
    var prng = std.Random.DefaultPrng.init(0xf054_2026_12_13);
    const random = prng.random();
    for (0..384) |case_index| {
        input.clearRetainingCapacity();
        const scalar_count = switch (case_index % 4) {
            0 => 99,
            1 => 100,
            2 => 101,
            else => random.uintLessThan(usize, 132),
        };
        for (0..scalar_count) |_| {
            const code_point = alphabet[random.uintLessThan(usize, alphabet.len)];
            try utf8.append(allocator, code_point, &input);
        }
        try expectEventsMatch(input.items);
    }
}

test "fusion counters prove fixed storage and eliminate repeated decoding" {
    const allocator = std.testing.allocator;
    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(allocator);
    for (0..100) |_| try utf8.append(allocator, 0x1F916, &input);

    var events: EventBuffer = .{};
    defer events.deinit(allocator);
    var stats: Stats = .{};
    try collectFusedEvents(allocator, input.items, &events, &stats);
    try std.testing.expectEqual(@as(u64, 400), stats.word_buffer_peak_bytes);
    try std.testing.expectEqual(@as(u64, 0), stats.normalized_gap_bytes_materialized);
    try std.testing.expectEqual(@as(u64, 0), stats.split_ranges_materialized);
    try std.testing.expectEqual(@as(u64, 0), stats.normalized_scalars_redecoded_by_split);
    try std.testing.expectEqual(
        @as(u64, 0),
        stats.normalized_scalars_redecoded_by_word_limit,
    );
    try std.testing.expect(stats.pending_nonstarter_peak <= @as(u64, word_scalar_limit));
    try std.testing.expect(stats.word_buffer_peak_bytes <= @as(u64, word_buffer_bytes_max));
    try std.testing.expectEqual(@as(u64, 0), stats.allocations.normalizer.alloc_calls);
    try std.testing.expectEqual(@as(u64, 0), stats.allocations.nfd.alloc_calls);
    try std.testing.expectEqual(@as(u64, 0), stats.allocations.pretokenizer.alloc_calls);
    try std.testing.expectEqual(@as(u64, 0), stats.allocations.matcher.alloc_calls);

    try utf8.append(allocator, 0x1F916, &input);
    var overflow_stats: Stats = .{};
    try collectFusedEvents(allocator, input.items, &events, &overflow_stats);
    try std.testing.expectEqual(@as(u64, 1), overflow_stats.over_limit_words);
    try std.testing.expectEqual(@as(u64, 0), overflow_stats.matched_words);
    try std.testing.expectEqual(@as(u64, 400), overflow_stats.word_buffer_peak_bytes);

    input.clearRetainingCapacity();
    for (0..100) |_| try utf8.append(allocator, 0x1B44, &input);
    var retained_stats: Stats = .{};
    try collectFusedEvents(allocator, input.items, &events, &retained_stats);
    try std.testing.expectEqual(@as(u64, 100), retained_stats.pending_nonstarter_peak);

    var ordering_stats: Stats = .{};
    try collectFusedEvents(
        allocator,
        "a\u{302E}\u{1B44}",
        &events,
        &ordering_stats,
    );
    try std.testing.expectEqual(@as(u64, 1), ordering_stats.pending_reorder_events);
}

const MatchSink = struct {
    model: *const model_module.Model,
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u32),

    fn emitWord(self: *MatchSink, bytes: []const u8, scalar_count: usize) !void {
        std.debug.assert(scalar_count <= word_scalar_limit);
        _ = try self.model.automaton.encode(
            self.allocator,
            bytes,
            self.model.unk_id,
            self.out,
        );
    }

    fn emitOverLimit(self: *MatchSink) !void {
        try self.out.append(self.allocator, self.model.unk_id);
    }
};

const counting_vocab = [_][]const u8{ "[UNK]", "hello", "world", "a", "!" };

test "fused front end and matcher succeed with a failing allocator" {
    // Capacity is provisioned before installing the failing allocator. Any
    // dynamic allocation in normalization, NFD, splitting, matching, or output
    // growth therefore fails the encode instead of passing unnoticed.
    var model = try model_module.initFromVocab(
        std.testing.allocator,
        &counting_vocab,
        0,
    );
    defer model.deinit();
    var ids = try std.ArrayList(u32).initCapacity(std.testing.allocator, 32);
    defer ids.deinit(std.testing.allocator);
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{
        .fail_index = 0,
    });
    var sink = MatchSink{
        .model = &model,
        .allocator = failing.allocator(),
        .out = &ids,
    };
    var stats: Stats = .{};
    var encoder: Encoder(MatchSink) = .{ .sink = &sink, .stats = &stats };
    try encoder.encodeGap("Hello, world! a\u{302E}\u{1B44}");
    try std.testing.expect(!failing.has_induced_failure);
    try std.testing.expectEqual(@as(usize, 0), failing.alloc_index);
    try std.testing.expectEqual(@as(u64, 0), stats.normalized_gap_bytes_materialized);
    try std.testing.expectEqual(@as(u64, 0), stats.split_ranges_materialized);
}

const TestAllocationCounter = struct {
    parent: std.mem.Allocator,
    stats: *SubsystemAllocationStats,

    const vtable: std.mem.Allocator.VTable = .{
        .alloc = alloc,
        .resize = resize,
        .remap = remap,
        .free = free,
    };

    fn allocator(self: *TestAllocationCounter) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &vtable };
    }

    fn fromPointer(context: *anyopaque) *TestAllocationCounter {
        return @ptrCast(@alignCast(context));
    }

    fn observeGrowth(
        self: *TestAllocationCounter,
        old_len: usize,
        new_len: usize,
    ) void {
        if (new_len > old_len) {
            self.stats.allocated_bytes += @intCast(new_len - old_len);
            self.stats.live_bytes += @intCast(new_len - old_len);
        } else {
            self.stats.live_bytes -= @intCast(old_len - new_len);
        }
        self.stats.peak_live_bytes = @max(self.stats.peak_live_bytes, self.stats.live_bytes);
        self.stats.peak_retained_capacity_bytes = @max(
            self.stats.peak_retained_capacity_bytes,
            @as(u64, @intCast(new_len)),
        );
    }

    fn alloc(
        context: *anyopaque,
        len: usize,
        alignment: std.mem.Alignment,
        return_address: usize,
    ) ?[*]u8 {
        const self = fromPointer(context);
        const result = self.parent.rawAlloc(len, alignment, return_address);
        if (result != null) {
            self.stats.alloc_calls += 1;
            self.observeGrowth(0, len);
        }
        return result;
    }

    fn resize(
        context: *anyopaque,
        memory: []u8,
        alignment: std.mem.Alignment,
        new_len: usize,
        return_address: usize,
    ) bool {
        const self = fromPointer(context);
        const resized = self.parent.rawResize(memory, alignment, new_len, return_address);
        if (resized) {
            self.stats.resize_calls += 1;
            self.observeGrowth(memory.len, new_len);
        }
        return resized;
    }

    fn remap(
        context: *anyopaque,
        memory: []u8,
        alignment: std.mem.Alignment,
        new_len: usize,
        return_address: usize,
    ) ?[*]u8 {
        const self = fromPointer(context);
        const result = self.parent.rawRemap(memory, alignment, new_len, return_address);
        if (result != null) {
            self.stats.remap_calls += 1;
            self.observeGrowth(memory.len, new_len);
        }
        return result;
    }

    fn free(
        context: *anyopaque,
        memory: []u8,
        alignment: std.mem.Alignment,
        return_address: usize,
    ) void {
        const self = fromPointer(context);
        self.stats.free_calls += 1;
        self.stats.live_bytes -= @intCast(memory.len);
        self.parent.rawFree(memory, alignment, return_address);
    }
};

test "allocation counters isolate output growth from the fused front end" {
    var model = try model_module.initFromVocab(
        std.testing.allocator,
        &counting_vocab,
        0,
    );
    defer model.deinit();
    var stats: Stats = .{};
    var counter = TestAllocationCounter{
        .parent = std.testing.allocator,
        .stats = &stats.allocations.output,
    };
    const output_allocator = counter.allocator();
    var ids: std.ArrayList(u32) = .empty;
    var sink = MatchSink{
        .model = &model,
        .allocator = output_allocator,
        .out = &ids,
    };
    var encoder: Encoder(MatchSink) = .{ .sink = &sink, .stats = &stats };
    try encoder.encodeGap("hello hello hello hello world");
    ids.deinit(output_allocator);

    try std.testing.expect(stats.allocations.output.alloc_calls > 0);
    try std.testing.expect(stats.allocations.output.free_calls > 0);
    try std.testing.expect(stats.allocations.output.allocated_bytes > 0);
    try std.testing.expect(stats.allocations.output.peak_live_bytes > 0);
    try std.testing.expect(stats.allocations.output.peak_retained_capacity_bytes > 0);
    try std.testing.expectEqual(@as(u64, 0), stats.allocations.output.live_bytes);
    try std.testing.expectEqual(@as(u64, 0), stats.allocations.normalizer.alloc_calls);
    try std.testing.expectEqual(@as(u64, 0), stats.allocations.nfd.alloc_calls);
    try std.testing.expectEqual(@as(u64, 0), stats.allocations.pretokenizer.alloc_calls);
    try std.testing.expectEqual(@as(u64, 0), stats.allocations.matcher.alloc_calls);
}
