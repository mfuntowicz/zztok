//! Byte-level NFC conformance for the independent full, scalar, N1, and N2 paths.

const std = @import("std");
const nfc = @import("nfc.zig");
const scan = @import("nfc_scan.zig");
const pages = @import("nfc_pages.zig");
const vectors = @import("vectors.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;

pub const Filter = enum { scalar, n1, n2 };

pub const BypassClass = enum { n1, n2, attention };

pub fn classify(input: []const u8) !BypassClass {
    if (!scan.anyCandidate(input)) return .n1;
    var iterator = pages.CandidateIterator.init(input, 0, .{ .page256 = pages.table_256 });
    while (try iterator.next()) |candidate| {
        if (candidate.attention) return .attention;
    }
    return .n2;
}

/// F is the existing independent NFC implementation. Clear N1/N2 spans are
/// borrowed unchanged; attention spans delegate once to that exact routine.
pub fn normalizeFiltered(
    allocator: Allocator,
    input: []const u8,
    filter: Filter,
    out: *ArrayList(u8),
) !void {
    switch (filter) {
        .n1 => {
            if (!scan.anyCandidate(input)) return out.appendSlice(allocator, input);
        },
        .scalar => {
            var offset: usize = 0;
            var attention = false;
            while (offset < input.len) {
                const length = std.unicode.utf8ByteSequenceLength(input[offset]) catch {
                    return error.InvalidUtf8;
                };
                if (length > input.len - offset) return error.InvalidUtf8;
                const scalar = std.unicode.utf8Decode(input[offset..][0..length]) catch {
                    return error.InvalidUtf8;
                };
                if (pages.direct_table.contains(scalar)) attention = true;
                offset += length;
            }
            if (!attention) return out.appendSlice(allocator, input);
        },
        .n2 => {
            if (try classify(input) != .attention) return out.appendSlice(allocator, input);
        },
    }
    return nfc.nfc(allocator, input, out);
}

fn expectNormalized(input: []const u8, expected: []const u8) !void {
    const allocator = std.testing.allocator;
    var actual: ArrayList(u8) = .empty;
    defer actual.deinit(allocator);
    var second: ArrayList(u8) = .empty;
    defer second.deinit(allocator);

    inline for (.{ Filter.scalar, Filter.n1, Filter.n2 }) |filter| {
        actual.clearRetainingCapacity();
        try normalizeFiltered(allocator, input, filter, &actual);
        std.testing.expectEqualStrings(expected, actual.items) catch |err| {
            std.debug.print("NFC {s} regression failed for input {X}.\n", .{
                @tagName(filter), input,
            });
            return err;
        };
        second.clearRetainingCapacity();
        try nfc.nfc(allocator, actual.items, &second);
        try std.testing.expectEqualStrings(actual.items, second.items);
    }
}

const Regression = struct {
    name: []const u8,
    input: []const u8,
    expected: []const u8,
};

const regressions = [_]Regression{
    .{ .name = "empty", .input = "", .expected = "" },
    .{ .name = "nul", .input = "\x00", .expected = "\x00" },
    .{ .name = "ascii", .input = "ASCII 0123", .expected = "ASCII 0123" },
    .{ .name = "crlf_tab", .input = "a\r\n\tb", .expected = "a\r\n\tb" },
    .{ .name = "compose_acute", .input = "\u{0065}\u{0301}", .expected = "\u{00E9}" },
    .{ .name = "precomposed", .input = "\u{00E9}", .expected = "\u{00E9}" },
    .{
        .name = "chained_composition",
        .input = "\u{0041}\u{030A}\u{0301}",
        .expected = "\u{01FA}",
    },
    .{
        .name = "canonical_reorder",
        .input = "\u{0078}\u{0315}\u{0300}",
        .expected = "\u{0078}\u{0300}\u{0315}",
    },
    .{
        .name = "equal_ccc_blocks",
        .input = "\u{0041}\u{0305}\u{030A}",
        .expected = "\u{0041}\u{0305}\u{030A}",
    },
    .{
        .name = "leading_mark",
        .input = "\u{0301}\u{0065}",
        .expected = "\u{0301}\u{0065}",
    },
    .{
        .name = "excluded_expansion",
        .input = "\u{0344}",
        .expected = "\u{0308}\u{0301}",
    },
    .{ .name = "singleton", .input = "\u{212B}", .expected = "\u{00C5}" },
    .{
        .name = "hangul_lvt",
        .input = "\u{1100}\u{1161}\u{11A8}",
        .expected = "\u{AC01}",
    },
    .{
        .name = "hangul_lv_t",
        .input = "\u{AC00}\u{11A8}",
        .expected = "\u{AC01}",
    },
    .{
        .name = "dakuten",
        .input = "\u{304B}\u{3099}",
        .expected = "\u{304C}",
    },
    .{
        .name = "cjk_clear",
        .input = "\u{4E2D}\u{6587}",
        .expected = "\u{4E2D}\u{6587}",
    },
    .{ .name = "check_collision", .input = "\u{2713}", .expected = "\u{2713}" },
    .{ .name = "emoji_collision", .input = "\u{1F600}", .expected = "\u{1F600}" },
    .{ .name = "compatibility_ligature", .input = "\u{FB01}", .expected = "\u{FB01}" },
    .{
        .name = "non_bmp_mark",
        .input = "\u{1D165}",
        .expected = "\u{1D165}",
    },
    .{
        .name = "compatibility_ideograph",
        .input = "\u{2F800}",
        .expected = "\u{4E3D}",
    },
    .{
        .name = "variation_selector",
        .input = "\u{2764}\u{FE0F}",
        .expected = "\u{2764}\u{FE0F}",
    },
    .{
        .name = "emoji_zwj",
        .input = "\u{1F469}\u{200D}\u{1F680}",
        .expected = "\u{1F469}\u{200D}\u{1F680}",
    },
    .{
        .name = "regional_indicators",
        .input = "\u{1F1FA}\u{1F1F8}",
        .expected = "\u{1F1FA}\u{1F1F8}",
    },
    .{
        .name = "indic_zero_ccc_composition",
        .input = "\u{09C7}\u{09BE}",
        .expected = "\u{09CB}",
    },
    .{
        .name = "hebrew_marks",
        .input = "\u{05D0}\u{05B8}",
        .expected = "\u{05D0}\u{05B8}",
    },
    .{
        .name = "arabic_madda",
        .input = "\u{0627}\u{0653}",
        .expected = "\u{0622}",
    },
    .{
        .name = "ascending_classes",
        .input = "\u{0078}\u{0323}\u{0300}",
        .expected = "\u{0078}\u{0323}\u{0300}",
    },
    .{
        .name = "descending_classes",
        .input = "\u{0078}\u{0300}\u{0323}",
        .expected = "\u{0078}\u{0323}\u{0300}",
    },
    .{
        .name = "equal_classes",
        .input = "\u{0078}\u{0300}\u{0301}",
        .expected = "\u{0078}\u{0300}\u{0301}",
    },
};

test "nfc_regression_vectors" {
    // Literal Unicode escapes keep decomposed inputs stable in editors and serializers.
    for (regressions) |regression| try expectNormalized(regression.input, regression.expected);
}

test "nfc_idempotence" {
    const allocator = std.testing.allocator;
    var first: ArrayList(u8) = .empty;
    defer first.deinit(allocator);
    var second: ArrayList(u8) = .empty;
    defer second.deinit(allocator);
    for (regressions) |regression| {
        first.clearRetainingCapacity();
        try nfc.nfc(allocator, regression.input, &first);
        second.clearRetainingCapacity();
        try nfc.nfc(allocator, first.items, &second);
        try std.testing.expectEqualStrings(first.items, second.items);
    }
}

fn expectMarkRun(mark_count: usize) !void {
    const allocator = std.testing.allocator;
    var input: ArrayList(u8) = .empty;
    defer input.deinit(allocator);
    var expected: ArrayList(u8) = .empty;
    defer expected.deinit(allocator);
    try input.append(allocator, 'e');
    for (0..mark_count) |_| try input.appendSlice(allocator, "\u{0301}");
    try expected.appendSlice(allocator, "\u{00E9}");
    for (1..mark_count) |_| try expected.appendSlice(allocator, "\u{0301}");
    try expectNormalized(input.items, expected.items);
}

test "nfc_starter_mark_runs_32_256_4096" {
    // Equal-class tails must remain ordered after the first successful composition.
    try expectMarkRun(32);
    try expectMarkRun(256);
    try expectMarkRun(4096);
}

test "nfc_long_mark_stress_65536" {
    // The largest stress case guards against fixed mark-count caps and quadratic replay.
    try expectMarkRun(65536);
}

fn appendCodePointField(allocator: Allocator, field: []const u8, out: *ArrayList(u8)) !void {
    var code_points = std.mem.tokenizeScalar(u8, field, ' ');
    while (code_points.next()) |text| {
        const scalar = try std.fmt.parseInt(u21, text, 16);
        var encoded: [4]u8 = undefined;
        const length = try std.unicode.utf8Encode(scalar, &encoded);
        try out.appendSlice(allocator, encoded[0..length]);
    }
}

const OfficialCounts = struct {
    rows: usize = 0,
    inputs: usize = 0,
    n1_bypass: usize = 0,
    n2_additional_bypass: usize = 0,
    attention: usize = 0,
    attention_unchanged: usize = 0,
    changed: usize = 0,
    changed_bypassed: usize = 0,
    n1_bypass_bytes: usize = 0,
    n2_additional_bypass_bytes: usize = 0,
    attention_bytes: usize = 0,
    attention_unchanged_bytes: usize = 0,
    changed_bytes: usize = 0,
};

test "nfc_ucd_five_columns" {
    // Every official column is checked as bytes through F, S, N1, and N2, then
    // normalized a second time. Bypass classes are mutually exclusive per input.
    const allocator = std.testing.allocator;
    var forms: [5]ArrayList(u8) = @splat(.empty);
    defer for (&forms) |*form| form.deinit(allocator);
    var actual: ArrayList(u8) = .empty;
    defer actual.deinit(allocator);
    var second: ArrayList(u8) = .empty;
    defer second.deinit(allocator);
    var counts: OfficialCounts = .{};

    var lines = std.mem.splitScalar(u8, vectors.normalization_test_data, '\n');
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        counts.rows += 1;
        for (&forms) |*form| form.clearRetainingCapacity();
        var columns = std.mem.splitScalar(u8, line, ';');
        for (&forms) |*form| {
            const field = columns.next() orelse return error.InvalidNormalizationTest;
            try appendCodePointField(allocator, field, form);
        }

        for (&forms, 0..) |*input, column_index| {
            const expected = if (column_index < 3) forms[1].items else forms[3].items;
            counts.inputs += 1;
            const bypass = try classify(input.items);
            switch (bypass) {
                .n1 => {
                    counts.n1_bypass += 1;
                    counts.n1_bypass_bytes += input.items.len;
                },
                .n2 => {
                    counts.n2_additional_bypass += 1;
                    counts.n2_additional_bypass_bytes += input.items.len;
                },
                .attention => {
                    counts.attention += 1;
                    counts.attention_bytes += input.items.len;
                },
            }
            const changed = !std.mem.eql(u8, input.items, expected);
            if (changed) {
                counts.changed += 1;
                counts.changed_bytes += input.items.len;
                if (bypass != .attention) counts.changed_bypassed += 1;
            } else if (bypass == .attention) {
                counts.attention_unchanged += 1;
                counts.attention_unchanged_bytes += input.items.len;
            }

            inline for (.{ Filter.scalar, Filter.n1, Filter.n2 }) |filter| {
                actual.clearRetainingCapacity();
                try normalizeFiltered(allocator, input.items, filter, &actual);
                std.testing.expectEqualStrings(expected, actual.items) catch |err| {
                    std.debug.print(
                        "Official NFC {s} failed row={d} column={d} input={X}.\n",
                        .{ @tagName(filter), counts.rows, column_index + 1, input.items },
                    );
                    return err;
                };
            }
            actual.clearRetainingCapacity();
            try nfc.nfc(allocator, input.items, &actual);
            try std.testing.expectEqualStrings(expected, actual.items);
            second.clearRetainingCapacity();
            try nfc.nfc(allocator, actual.items, &second);
            try std.testing.expectEqualStrings(actual.items, second.items);
        }
    }
    try std.testing.expectEqual(vectors.normalization_test_case_count, counts.rows);
    try std.testing.expectEqual(@as(usize, 100170), counts.inputs);
    try std.testing.expectEqual(@as(usize, 0), counts.changed_bypassed);
    std.debug.print(
        "NFC17 five columns: rows={d} inputs={d} N1={d} N2-extra={d} " ++
            "attention={d} unchanged-attention={d} changed={d} changed-bypassed={d} " ++
            "bytes: N1={d} N2-extra={d} attention={d} unchanged-attention={d} changed={d}.\n",
        .{
            counts.rows,
            counts.inputs,
            counts.n1_bypass,
            counts.n2_additional_bypass,
            counts.attention,
            counts.attention_unchanged,
            counts.changed,
            counts.changed_bypassed,
            counts.n1_bypass_bytes,
            counts.n2_additional_bypass_bytes,
            counts.attention_bytes,
            counts.attention_unchanged_bytes,
            counts.changed_bytes,
        },
    );
}
