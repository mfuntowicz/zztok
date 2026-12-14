//! Deliberately simple scalar safe-cut segmentation for NFC.
//!
//! The streaming driver is the executable §4.3 specification. It retains the
//! current independently normalizable segment and an incomplete UTF-8 suffix;
//! a clear scalar's certified safe-before property finalizes only the preceding
//! segment. Dirty segments always use the existing exact NFC implementation.

const std = @import("std");
const nfc = @import("nfc.zig");
const test_truth = @import("nfc_test_truth.zig");

pub const Segment = struct {
    raw_begin: usize,
    raw_end: usize,
    normalized_begin: usize,
    normalized_end: usize,
    dirty: bool,
    changed: bool,
};

pub const Stats = struct {
    segment_count: u64 = 0,
    dirty_segment_count: u64 = 0,
    changed_segment_count: u64 = 0,
    borrowed_bytes: u64 = 0,
    exact_nfc_calls: u64 = 0,
    exact_nfc_input_bytes: u64 = 0,
    normalized_output_bytes: u64 = 0,
    pending_bytes_max: u64 = 0,
    scalar_decode_count: u64 = 0,
};

const Decode = union(enum) {
    scalar: struct {
        code_point: u21,
        len: u8,
    },
    incomplete,
};

pub fn StreamingDriver(comptime Oracle: type) type {
    return struct {
        oracle: *const Oracle,
        pending: std.ArrayList(u8) = .empty,
        pending_begin: usize = 0,
        processed: usize = 0,
        segment_begin: usize = 0,
        pending_has_attention: bool = false,
        total_input_bytes: usize = 0,
        finished: bool = false,
        failed: bool = false,

        const Self = @This();

        pub fn init(oracle: *const Oracle) Self {
            return .{ .oracle = oracle };
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.pending.deinit(allocator);
            self.* = undefined;
        }

        /// Reset all normalization-unit state after an error or between units.
        /// Output and diagnostic segments belong to the caller and are not reset.
        pub fn reset(self: *Self) void {
            self.pending.clearRetainingCapacity();
            self.pending_begin = 0;
            self.processed = 0;
            self.segment_begin = 0;
            self.pending_has_attention = false;
            self.total_input_bytes = 0;
            self.finished = false;
            self.failed = false;
        }

        pub fn pendingBytes(self: *const Self) []const u8 {
            return self.pending.items[self.segment_begin..];
        }

        /// Feed one arbitrary byte chunk. Only true_end permits an incomplete
        /// scalar to be diagnosed as invalid; a temporary chunk end retains it.
        /// On error, published bytes and segment records are rolled back and the
        /// driver must be reset before reuse.
        pub fn feed(
            self: *Self,
            allocator: std.mem.Allocator,
            chunk: []const u8,
            true_end: bool,
            out: *std.ArrayList(u8),
            segments: *std.ArrayList(Segment),
            stats: *Stats,
        ) !void {
            if (self.failed) return error.ResetRequired;
            if (self.finished) {
                if (chunk.len == 0 and true_end) return;
                return error.InputAfterFinal;
            }

            const out_checkpoint = out.items.len;
            const segment_checkpoint = segments.items.len;
            const stats_checkpoint = stats.*;
            errdefer {
                out.items.len = out_checkpoint;
                segments.items.len = segment_checkpoint;
                stats.* = stats_checkpoint;
                self.failed = true;
            }

            try self.pending.appendSlice(allocator, chunk);
            self.total_input_bytes += chunk.len;
            stats.pending_bytes_max = @max(stats.pending_bytes_max, self.pending.items.len);

            while (self.processed < self.pending.items.len) {
                const decoded = decodePartial(
                    self.pending.items,
                    self.processed,
                ) catch |err| {
                    return err;
                };
                if (decoded == .incomplete) {
                    if (true_end) return error.InvalidUtf8;
                    break;
                }
                const scalar = decoded.scalar;
                const scalar_end = self.processed + scalar.len;
                if (self.oracle.safeBefore(scalar.code_point) and
                    self.processed > self.segment_begin)
                {
                    try self.finalizeSegment(
                        allocator,
                        self.segment_begin,
                        self.processed,
                        out,
                        segments,
                        stats,
                    );
                    self.segment_begin = self.processed;
                    self.pending_has_attention = false;
                }
                if (self.oracle.contains(scalar.code_point)) {
                    self.pending_has_attention = true;
                }
                self.processed = scalar_end;
                stats.scalar_decode_count += 1;
            }

            if (true_end) {
                if (self.processed != self.pending.items.len) return error.InvalidUtf8;
                if (self.segment_begin < self.pending.items.len) {
                    try self.finalizeSegment(
                        allocator,
                        self.segment_begin,
                        self.pending.items.len,
                        out,
                        segments,
                        stats,
                    );
                }
                self.segment_begin = self.pending.items.len;
                self.finished = true;
            }

            // Discard only finalized bytes. The last clean scalar remains pending
            // until a following certified scalar or the real unit end proves it.
            if (self.segment_begin != 0) {
                const finalized = self.segment_begin;
                std.mem.copyForwards(
                    u8,
                    self.pending.items[0 .. self.pending.items.len - finalized],
                    self.pending.items[finalized..],
                );
                self.pending.items.len -= finalized;
                self.pending_begin += finalized;
                self.processed -= finalized;
                self.segment_begin = 0;
            }
            if (self.finished) {
                std.debug.assert(self.pending.items.len == 0);
                std.debug.assert(self.processed == 0);
                std.debug.assert(stats.exact_nfc_input_bytes <= self.total_input_bytes);
            }
        }

        fn finalizeSegment(
            self: *Self,
            allocator: std.mem.Allocator,
            begin: usize,
            end: usize,
            out: *std.ArrayList(u8),
            segments: *std.ArrayList(Segment),
            stats: *Stats,
        ) !void {
            std.debug.assert(begin < end);
            std.debug.assert(end <= self.pending.items.len);
            const raw = self.pending.items[begin..end];
            const raw_begin = self.pending_begin + begin;
            const raw_end = self.pending_begin + end;
            const normalized_begin = out.items.len;
            if (self.pending_has_attention) {
                stats.exact_nfc_calls += 1;
                stats.exact_nfc_input_bytes += raw.len;
                stats.dirty_segment_count += 1;
                try nfc.nfc(allocator, raw, out);
            } else {
                stats.borrowed_bytes += raw.len;
                try out.appendSlice(allocator, raw);
            }
            const normalized_end = out.items.len;
            const changed = self.pending_has_attention and
                !std.mem.eql(u8, raw, out.items[normalized_begin..normalized_end]);
            if (changed) stats.changed_segment_count += 1;
            stats.segment_count += 1;
            stats.normalized_output_bytes += normalized_end - normalized_begin;
            try segments.append(allocator, .{
                .raw_begin = raw_begin,
                .raw_end = raw_end,
                .normalized_begin = normalized_begin,
                .normalized_end = normalized_end,
                .dirty = self.pending_has_attention,
                .changed = changed,
            });
        }
    };
}

/// Normalize one complete unit through the scalar specification and compare its
/// exact bytes with callers' independent full-NFC control.
pub fn normalizeComplete(
    allocator: std.mem.Allocator,
    text: []const u8,
    oracle: anytype,
    out: *std.ArrayList(u8),
    segments: *std.ArrayList(Segment),
    stats: *Stats,
) !void {
    const Oracle = @TypeOf(oracle.*);
    var driver = StreamingDriver(Oracle).init(oracle);
    defer driver.deinit(allocator);
    try driver.feed(allocator, text, true, out, segments, stats);
}

fn decodePartial(text: []const u8, index: usize) error{InvalidUtf8}!Decode {
    std.debug.assert(index < text.len);
    const first = text[index];
    if (first < 0x80) return .{ .scalar = .{ .code_point = first, .len = 1 } };
    const sequence_length = std.unicode.utf8ByteSequenceLength(first) catch {
        return error.InvalidUtf8;
    };
    const length: usize = sequence_length;
    const available = text.len - index;
    const check_len = @min(length, available);
    var continuation_index: usize = 1;
    while (continuation_index < check_len) : (continuation_index += 1) {
        if ((text[index + continuation_index] & 0xC0) != 0x80) {
            return error.InvalidUtf8;
        }
    }
    if (available < length) return .incomplete;
    const code_point = std.unicode.utf8Decode(text[index..][0..length]) catch {
        return error.InvalidUtf8;
    };
    return .{ .scalar = .{ .code_point = code_point, .len = @intCast(length) } };
}

fn expectLocalized(
    allocator: std.mem.Allocator,
    truth: *const test_truth.Truth,
    input: []const u8,
    expected: []const u8,
) !Stats {
    var actual: std.ArrayList(u8) = .empty;
    defer actual.deinit(allocator);
    var full: std.ArrayList(u8) = .empty;
    defer full.deinit(allocator);
    var segments: std.ArrayList(Segment) = .empty;
    defer segments.deinit(allocator);
    var stats: Stats = .{};
    try normalizeComplete(allocator, input, truth, &actual, &segments, &stats);
    try nfc.nfc(allocator, input, &full);
    try std.testing.expectEqualStrings(expected, full.items);
    try std.testing.expectEqualStrings(full.items, actual.items);
    try std.testing.expect(stats.exact_nfc_input_bytes <= input.len);
    var previous_raw_end: usize = 0;
    var previous_normalized_end: usize = 0;
    for (segments.items) |segment| {
        try std.testing.expectEqual(previous_raw_end, segment.raw_begin);
        try std.testing.expectEqual(previous_normalized_end, segment.normalized_begin);
        try std.testing.expect(segment.raw_end > segment.raw_begin);
        try std.testing.expect(segment.normalized_end >= segment.normalized_begin);
        previous_raw_end = segment.raw_end;
        previous_normalized_end = segment.normalized_end;
    }
    try std.testing.expectEqual(input.len, previous_raw_end);
    try std.testing.expectEqual(full.items.len, previous_normalized_end);
    return stats;
}

fn expectEveryCut(
    allocator: std.mem.Allocator,
    truth: *const test_truth.Truth,
    input: []const u8,
    expected: []const u8,
) !void {
    const Driver = StreamingDriver(test_truth.Truth);
    var driver = Driver.init(truth);
    defer driver.deinit(allocator);
    var actual: std.ArrayList(u8) = .empty;
    defer actual.deinit(allocator);
    var segments: std.ArrayList(Segment) = .empty;
    defer segments.deinit(allocator);

    for (0..input.len + 1) |cut| {
        driver.reset();
        actual.clearRetainingCapacity();
        segments.clearRetainingCapacity();
        var stats: Stats = .{};
        try driver.feed(allocator, "", false, &actual, &segments, &stats);
        try driver.feed(allocator, input[0..cut], false, &actual, &segments, &stats);
        try driver.feed(allocator, "", false, &actual, &segments, &stats);
        try driver.feed(allocator, input[cut..], true, &actual, &segments, &stats);
        try driver.feed(allocator, "", true, &actual, &segments, &stats);
        try std.testing.expectEqualStrings(expected, actual.items);
        try std.testing.expect(stats.exact_nfc_input_bytes <= input.len);
    }

    driver.reset();
    actual.clearRetainingCapacity();
    segments.clearRetainingCapacity();
    var byte_stats: Stats = .{};
    for (input) |byte| {
        const one = [1]u8{byte};
        try driver.feed(allocator, &one, false, &actual, &segments, &byte_stats);
    }
    try driver.feed(allocator, "", true, &actual, &segments, &byte_stats);
    try std.testing.expectEqualStrings(expected, actual.items);
    try std.testing.expect(byte_stats.exact_nfc_input_bytes <= input.len);
}

test "scalar segmentation matches full NFC on all regression vectors" {
    // Explicit escapes prevent editors from normalizing the witnesses. The set
    // includes composition, blocking, reordering, Hangul, exclusions, collisions,
    // non-BMP marks, emoji, compatibility-stable characters, and embedded NUL.
    const allocator = std.testing.allocator;
    var truth = try test_truth.Truth.init(allocator);
    defer truth.deinit(allocator);
    const Vector = struct {
        input: []const u8,
        expected: []const u8,
    };
    const vectors = [_]Vector{
        .{ .input = "", .expected = "" },
        .{ .input = "\x00", .expected = "\x00" },
        .{ .input = "ASCII\r\n\t", .expected = "ASCII\r\n\t" },
        .{ .input = "e\u{0301}", .expected = "\u{00E9}" },
        .{ .input = "\u{00E9}", .expected = "\u{00E9}" },
        .{ .input = "A\u{030A}\u{0301}", .expected = "\u{01FA}" },
        .{ .input = "x\u{0315}\u{0300}", .expected = "x\u{0300}\u{0315}" },
        .{ .input = "A\u{0305}\u{030A}", .expected = "A\u{0305}\u{030A}" },
        .{ .input = "\u{0301}e", .expected = "\u{0301}e" },
        .{ .input = "\u{0344}", .expected = "\u{0308}\u{0301}" },
        .{ .input = "\u{212B}", .expected = "\u{00C5}" },
        .{ .input = "\u{1100}\u{1161}\u{11A8}", .expected = "\u{AC01}" },
        .{ .input = "\u{AC00}\u{11A8}", .expected = "\u{AC01}" },
        .{ .input = "\u{304B}\u{3099}", .expected = "\u{304C}" },
        .{ .input = "\u{4E2D}\u{6587}", .expected = "\u{4E2D}\u{6587}" },
        .{ .input = "\u{2713}\u{1F600}", .expected = "\u{2713}\u{1F600}" },
        .{ .input = "\u{FB01}", .expected = "\u{FB01}" },
        .{
            .input = "\u{1D158}\u{1D165}\u{1D16E}",
            .expected = "\u{1D158}\u{1D165}\u{1D16E}",
        },
        .{ .input = "\u{1F469}\u{200D}\u{1F4BB}", .expected = "\u{1F469}\u{200D}\u{1F4BB}" },
        .{ .input = "\u{1F1FA}\u{1F1F8}", .expected = "\u{1F1FA}\u{1F1F8}" },
        .{ .input = "\u{0915}\u{093C}", .expected = "\u{0915}\u{093C}" },
        .{ .input = "\u{05D0}\u{05B0}", .expected = "\u{05D0}\u{05B0}" },
        .{ .input = "\u{0627}\u{0651}", .expected = "\u{0627}\u{0651}" },
    };
    for (vectors) |vector| {
        _ = try expectLocalized(allocator, &truth, vector.input, vector.expected);
        try expectEveryCut(allocator, &truth, vector.input, vector.expected);
    }
}

test "every NormalizationTest row and every byte cut matches exact NFC bytes" {
    // All five input columns are independent normalization units. Expected bytes
    // are c2 for c1-c3 and c4 for c4-c5; no token-ID comparison can hide a miss.
    const allocator = std.testing.allocator;
    var truth = try test_truth.Truth.init(allocator);
    defer truth.deinit(allocator);
    var forms: [5]std.ArrayList(u8) = @splat(.empty);
    defer for (&forms) |*form| form.deinit(allocator);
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
            _ = expectLocalized(allocator, &truth, input.items, expected) catch |err| {
                std.debug.print(
                    "N3 segmentation failed at row {d}, column c{d}.\n",
                    .{ row_count, column_index + 1 },
                );
                return err;
            };
            expectEveryCut(allocator, &truth, input.items, expected) catch |err| {
                std.debug.print(
                    "N3 cut failed at row {d}, column c{d}.\n",
                    .{ row_count, column_index + 1 },
                );
                return err;
            };
        }
    }
    try std.testing.expectEqual(@as(usize, 20034), row_count);
}

test "random partitions and a late change after a clear block preserve output" {
    const allocator = std.testing.allocator;
    var truth = try test_truth.Truth.init(allocator);
    defer truth.deinit(allocator);
    const input = "clear block prefix e\u{0301} and x\u{0315}\u{0300} then \u{1100}\u{1161}";
    var expected: std.ArrayList(u8) = .empty;
    defer expected.deinit(allocator);
    try nfc.nfc(allocator, input, &expected);
    var driver = StreamingDriver(test_truth.Truth).init(&truth);
    defer driver.deinit(allocator);
    var actual: std.ArrayList(u8) = .empty;
    defer actual.deinit(allocator);
    var segments: std.ArrayList(Segment) = .empty;
    defer segments.deinit(allocator);
    var random: std.Random.DefaultPrng = .init(20261214);
    for (0..256) |_| {
        driver.reset();
        actual.clearRetainingCapacity();
        segments.clearRetainingCapacity();
        var stats: Stats = .{};
        var cursor: usize = 0;
        while (cursor < input.len) {
            const remaining = input.len - cursor;
            const count = @min(remaining, random.random().uintLessThan(usize, 11));
            try driver.feed(
                allocator,
                input[cursor .. cursor + count],
                false,
                &actual,
                &segments,
                &stats,
            );
            cursor += count;
            try driver.feed(allocator, "", false, &actual, &segments, &stats);
        }
        try driver.feed(allocator, "", true, &actual, &segments, &stats);
        try std.testing.expectEqualStrings(expected.items, actual.items);
        try std.testing.expect(stats.exact_nfc_input_bytes <= input.len);
    }
}

test "committed normalized output stays a prefix under every append" {
    // The internal non-streaming chunk driver publishes only certified segments.
    // Every intermediate buffer must therefore be a prefix of the final full NFC,
    // including appends that split a UTF-8 scalar or change an earlier starter.
    const allocator = std.testing.allocator;
    var truth = try test_truth.Truth.init(allocator);
    defer truth.deinit(allocator);
    const inputs = [_][]const u8{
        "abc e\u{0301} tail",
        "x\u{0315}\u{0300} \u{1100}\u{1161}\u{11A8}",
        "\u{0301}e\u{0344}z",
        "clear \u{2713}\u{1F600} then A\u{030A}\u{0301}",
    };
    var driver = StreamingDriver(test_truth.Truth).init(&truth);
    defer driver.deinit(allocator);
    var committed: std.ArrayList(u8) = .empty;
    defer committed.deinit(allocator);
    var reference: std.ArrayList(u8) = .empty;
    defer reference.deinit(allocator);
    var segments: std.ArrayList(Segment) = .empty;
    defer segments.deinit(allocator);
    for (inputs) |input| {
        driver.reset();
        committed.clearRetainingCapacity();
        reference.clearRetainingCapacity();
        segments.clearRetainingCapacity();
        try nfc.nfc(allocator, input, &reference);
        var stats: Stats = .{};
        for (input) |byte| {
            const one = [1]u8{byte};
            try driver.feed(allocator, &one, false, &committed, &segments, &stats);
            try std.testing.expect(std.mem.startsWith(u8, reference.items, committed.items));
        }
        try driver.feed(allocator, "", true, &committed, &segments, &stats);
        try std.testing.expectEqualStrings(reference.items, committed.items);
    }
}

test "invalid UTF-8 rolls back output and reset permits deterministic reuse" {
    const allocator = std.testing.allocator;
    var truth = try test_truth.Truth.init(allocator);
    defer truth.deinit(allocator);
    const invalid = [_][]const u8{
        "\x80",
        "\xC0\x80",
        "\xE0\x80\x80",
        "\xF0\x80\x80\x80",
        "\xED\xA0\x80",
        "\xF4\x90\x80\x80",
        "\xE2\x82",
        "valid\xF5\x80\x80\x80",
    };
    var driver = StreamingDriver(test_truth.Truth).init(&truth);
    defer driver.deinit(allocator);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    var segments: std.ArrayList(Segment) = .empty;
    defer segments.deinit(allocator);
    for (invalid) |input| {
        driver.reset();
        out.clearRetainingCapacity();
        segments.clearRetainingCapacity();
        try out.appendSlice(allocator, "prefix");
        var stats: Stats = .{};
        try std.testing.expectError(
            error.InvalidUtf8,
            driver.feed(allocator, input, true, &out, &segments, &stats),
        );
        try std.testing.expectEqualStrings("prefix", out.items);
        try std.testing.expectEqual(@as(usize, 0), segments.items.len);
        try std.testing.expectError(
            error.ResetRequired,
            driver.feed(allocator, "x", true, &out, &segments, &stats),
        );
        driver.reset();
        out.clearRetainingCapacity();
        try driver.feed(allocator, "e\u{0301}", true, &out, &segments, &stats);
        try std.testing.expectEqualStrings("\u{00E9}", out.items);
    }
}
