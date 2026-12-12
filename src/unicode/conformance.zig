const std = @import("std");
const nfc = @import("nfc.zig");
const tables = @import("nfc_tables.zig");
const vectors = @import("vectors.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;

const CodePointRange = struct {
    start_cp: u21,
    end_cp: u21,
};

fn appendCodePoint(allocator: Allocator, code_point: u21, out: *ArrayList(u8)) !void {
    var encoded: [4]u8 = undefined;
    const length = try std.unicode.utf8Encode(code_point, &encoded);
    try out.appendSlice(allocator, encoded[0..length]);
}

fn appendCodePointField(
    allocator: Allocator,
    field: []const u8,
    out: *ArrayList(u8),
) !void {
    var code_points = std.mem.tokenizeScalar(u8, field, ' ');
    while (code_points.next()) |text| {
        const code_point = try std.fmt.parseInt(u21, text, 16);
        try appendCodePoint(allocator, code_point, out);
    }
}

fn expectForms(input: []const u8, expected_nfc: []const u8, expected_nfd: []const u8) !void {
    const allocator = std.testing.allocator;
    var actual: ArrayList(u8) = .empty;
    defer actual.deinit(allocator);

    try nfc.nfc(allocator, input, &actual);
    try std.testing.expectEqualStrings(expected_nfc, actual.items);
    actual.clearRetainingCapacity();
    try nfc.nfd(allocator, input, &actual);
    try std.testing.expectEqualStrings(expected_nfd, actual.items);
}

/// Forces the slow path with a separated decomposable suffix. The starter boundary
/// keeps the suffix from affecting the input, so identity here is an independent
/// check of the full algorithm rather than the quick path copying its input.
fn expectAcceptedQuickCheckSound(allocator: Allocator, input: []const u8) !void {
    std.debug.assert(nfc.isNfcQuickCheck(input));
    var forced_input: ArrayList(u8) = .empty;
    defer forced_input.deinit(allocator);
    try forced_input.appendSlice(allocator, input);
    try forced_input.appendSlice(allocator, "|\u{00C5}");
    std.debug.assert(!nfc.isNfcQuickCheck(forced_input.items));

    var actual: ArrayList(u8) = .empty;
    defer actual.deinit(allocator);
    try nfc.nfc(allocator, forced_input.items, &actual);
    try std.testing.expectEqualStrings(forced_input.items, actual.items);
}

fn checkQuickCheckSound(allocator: Allocator, input: []const u8) !bool {
    if (!nfc.isNfcQuickCheck(input)) return false;
    try expectAcceptedQuickCheckSound(allocator, input);
    return true;
}

fn parseCodePointRange(text: []const u8) !CodePointRange {
    if (std.mem.indexOf(u8, text, "..")) |separator| {
        return .{
            .start_cp = try std.fmt.parseInt(u21, text[0..separator], 16),
            .end_cp = try std.fmt.parseInt(u21, text[separator + 2 ..], 16),
        };
    }
    const code_point = try std.fmt.parseInt(u21, text, 16);
    return .{ .start_cp = code_point, .end_cp = code_point };
}

test "Unicode 17 NormalizationTest.txt NFC and NFD conformance" {
    // Every column of every official row is normalized in both canonical forms.
    // Accepted quick checks are also sent through the independent forced slow path.
    const allocator = std.testing.allocator;
    var forms: [5]ArrayList(u8) = @splat(.empty);
    defer {
        for (&forms) |*form| form.deinit(allocator);
    }
    var actual: ArrayList(u8) = .empty;
    defer actual.deinit(allocator);

    var case_count: usize = 0;
    var quick_accept_count: usize = 0;
    var lines = std.mem.splitScalar(u8, vectors.normalization_test_data, '\n');
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        case_count += 1;
        for (&forms) |*form| form.clearRetainingCapacity();

        var columns = std.mem.splitScalar(u8, line, ';');
        for (&forms) |*form| {
            const field = columns.next() orelse return error.InvalidNormalizationTest;
            try appendCodePointField(allocator, field, form);
        }

        for (&forms, 0..) |*input, column_index| {
            const expected_nfc = if (column_index < 3)
                forms[1].items
            else
                forms[3].items;
            const expected_nfd = if (column_index < 3)
                forms[2].items
            else
                forms[4].items;

            actual.clearRetainingCapacity();
            try nfc.nfc(allocator, input.items, &actual);
            std.testing.expectEqualStrings(expected_nfc, actual.items) catch |err| {
                std.debug.print(
                    "NormalizationTest NFC failed at row {d}, column c{d}.\n",
                    .{ case_count, column_index + 1 },
                );
                return err;
            };

            actual.clearRetainingCapacity();
            try nfc.nfd(allocator, input.items, &actual);
            std.testing.expectEqualStrings(expected_nfd, actual.items) catch |err| {
                std.debug.print(
                    "NormalizationTest NFD failed at row {d}, column c{d}.\n",
                    .{ case_count, column_index + 1 },
                );
                return err;
            };

            if (nfc.isNfcQuickCheck(input.items)) {
                quick_accept_count += 1;
                std.testing.expectEqualStrings(expected_nfc, input.items) catch |err| {
                    std.debug.print(
                        "Quick check accepted changed row {d}, column c{d}.\n",
                        .{ case_count, column_index + 1 },
                    );
                    return err;
                };
                try expectAcceptedQuickCheckSound(allocator, input.items);
            }
        }
    }

    try std.testing.expectEqual(@as(usize, 20034), vectors.normalization_test_case_count);
    try std.testing.expectEqual(vectors.normalization_test_case_count, case_count);
    std.debug.print(
        "NormalizationTest: {d} rows, {d} NFC/NFD checks, " ++
            "quick check accepted {d}/{d} columns.\n",
        .{ case_count, case_count * 10, quick_accept_count, case_count * 5 },
    );
}

test "review audit table and stream constraints" {
    // These cases target successful chains, blocking, exclusions, initial marks,
    // CGJ boundaries, algorithmic Hangul, and recursive singleton decomposition.
    try expectForms("A\u{030A}\u{0301}", "\u{01FA}", "A\u{030A}\u{0301}");
    try expectForms("A\u{0305}\u{0301}", "A\u{0305}\u{0301}", "A\u{0305}\u{0301}");
    try expectForms("\u{0958}", "\u{0915}\u{093C}", "\u{0915}\u{093C}");
    try expectForms("\u{0344}", "\u{0308}\u{0301}", "\u{0308}\u{0301}");
    try expectForms("\u{0301}\u{0323}x", "\u{0323}\u{0301}x", "\u{0323}\u{0301}x");
    try expectForms(
        "e\u{034F}\u{0301}",
        "e\u{034F}\u{0301}",
        "e\u{034F}\u{0301}",
    );
    try expectForms(
        "\u{AC00}\u{11A8}",
        "\u{AC01}",
        "\u{1100}\u{1161}\u{11A8}",
    );
    try expectForms("\u{212B}", "\u{00C5}", "A\u{030A}");
    try expectForms("\u{09C7}\u{09BE}", "\u{09CB}", "\u{09C7}\u{09BE}");
    try std.testing.expect(!nfc.isNfcQuickCheck("\u{1100}\u{1161}"));
    try std.testing.expect(!nfc.isNfcQuickCheck("\u{09C7}\u{09BE}"));

    const allocator = std.testing.allocator;
    var expanded: ArrayList(u8) = .empty;
    defer expanded.deinit(allocator);
    try nfc.nfc(allocator, "\u{0344}", &expanded);
    try std.testing.expect(expanded.items.len > "\u{0344}".len);
    try std.testing.expectEqualStrings("\u{0308}\u{0301}", expanded.items);

    // Sixty-four equal-class marks exceed the obsolete thirty-mark limit. Their
    // order must remain stable, and normalization must not manufacture CGJ.
    var long_input: ArrayList(u8) = .empty;
    defer long_input.deinit(allocator);
    try long_input.append(allocator, 'a');
    for (0..64) |_| try long_input.appendSlice(allocator, "\u{0301}");

    var expected: ArrayList(u8) = .empty;
    defer expected.deinit(allocator);
    try expected.appendSlice(allocator, "\u{00E1}");
    for (0..63) |_| try expected.appendSlice(allocator, "\u{0301}");

    var actual: ArrayList(u8) = .empty;
    defer actual.deinit(allocator);
    try nfc.nfd(allocator, long_input.items, &actual);
    try std.testing.expectEqualStrings(long_input.items, actual.items);
    actual.clearRetainingCapacity();
    try nfc.nfc(allocator, long_input.items, &actual);
    try std.testing.expectEqualStrings(expected.items, actual.items);
    try std.testing.expect(std.mem.indexOf(u8, actual.items, "\u{034F}") == null);
}

test "official NFC_QC No property always rejects" {
    // Every No code point is checked alone and on both sides of an ASCII starter.
    // Maybe code points are checked for identity whenever the fast path accepts them.
    const allocator = std.testing.allocator;
    var input: ArrayList(u8) = .empty;
    defer input.deinit(allocator);

    var no_count: usize = 0;
    var maybe_count: usize = 0;
    var lines = std.mem.splitScalar(u8, vectors.nfc_qc_data, '\n');
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        var fields = std.mem.splitScalar(u8, line, ';');
        const range_text = std.mem.trim(
            u8,
            fields.next() orelse return error.InvalidNormalizationProperties,
            " \t",
        );
        const property = std.mem.trim(
            u8,
            fields.next() orelse return error.InvalidNormalizationProperties,
            " \t",
        );
        const value = std.mem.trim(
            u8,
            fields.next() orelse return error.InvalidNormalizationProperties,
            " \t",
        );
        if (!std.mem.eql(u8, property, "NFC_QC")) {
            return error.InvalidNormalizationProperties;
        }
        const range = try parseCodePointRange(range_text);
        var code_point: u32 = range.start_cp;
        const end_cp: u32 = range.end_cp;
        while (code_point <= end_cp) : (code_point += 1) {
            input.clearRetainingCapacity();
            try appendCodePoint(allocator, @intCast(code_point), &input);
            if (std.mem.eql(u8, value, "N")) {
                std.testing.expect(!nfc.isNfcQuickCheck(input.items)) catch |err| {
                    std.debug.print("NFC_QC=No accepted U+{X} alone.\n", .{code_point});
                    return err;
                };

                input.clearRetainingCapacity();
                try input.append(allocator, 'A');
                try appendCodePoint(allocator, @intCast(code_point), &input);
                std.testing.expect(!nfc.isNfcQuickCheck(input.items)) catch |err| {
                    std.debug.print("NFC_QC=No accepted A + U+{X}.\n", .{code_point});
                    return err;
                };

                input.clearRetainingCapacity();
                try appendCodePoint(allocator, @intCast(code_point), &input);
                try input.append(allocator, 'A');
                std.testing.expect(!nfc.isNfcQuickCheck(input.items)) catch |err| {
                    std.debug.print("NFC_QC=No accepted U+{X} + A.\n", .{code_point});
                    return err;
                };
                no_count += 1;
            } else if (std.mem.eql(u8, value, "M")) {
                _ = try checkQuickCheckSound(allocator, input.items);
                maybe_count += 1;
            } else {
                return error.InvalidNormalizationProperties;
            }
        }
    }

    try std.testing.expect(no_count > 0);
    try std.testing.expect(maybe_count > 0);
    std.debug.print(
        "NFC_QC: {d} No code points rejected in three contexts; " ++
            "{d} Maybe code points checked.\n",
        .{ no_count, maybe_count },
    );
}

test "quick-check stress covers Hangul, composition pairs, and mark runs" {
    // Exhaustive Jamo pairs and triples cover every algorithmic composition. The
    // generated pair table adds all canonical adjacent pairs, including Indic
    // class-zero matras, while mark permutations exercise ordering and CGJ.
    const allocator = std.testing.allocator;
    var input: ArrayList(u8) = .empty;
    defer input.deinit(allocator);
    var decomposed: ArrayList(u8) = .empty;
    defer decomposed.deinit(allocator);
    var expected: ArrayList(u8) = .empty;
    defer expected.deinit(allocator);

    var hangul_case_count: usize = 0;
    for (0..tables.L_COUNT) |l_index| {
        for (0..tables.V_COUNT) |v_index| {
            decomposed.clearRetainingCapacity();
            try appendCodePoint(allocator, @intCast(tables.L_BASE + l_index), &decomposed);
            try appendCodePoint(allocator, @intCast(tables.V_BASE + v_index), &decomposed);
            const pair_length = decomposed.items.len;
            const s_index = (l_index * tables.V_COUNT + v_index) * tables.T_COUNT;

            expected.clearRetainingCapacity();
            try appendCodePoint(allocator, @intCast(tables.S_BASE + s_index), &expected);
            try expectForms(decomposed.items, expected.items, decomposed.items);
            try std.testing.expect(!nfc.isNfcQuickCheck(decomposed.items));
            hangul_case_count += 1;

            for (1..tables.T_COUNT) |t_index| {
                decomposed.items.len = pair_length;
                try appendCodePoint(
                    allocator,
                    @intCast(tables.T_BASE + t_index),
                    &decomposed,
                );
                expected.clearRetainingCapacity();
                try appendCodePoint(
                    allocator,
                    @intCast(tables.S_BASE + s_index + t_index),
                    &expected,
                );
                try expectForms(decomposed.items, expected.items, decomposed.items);
                try std.testing.expect(!nfc.isNfcQuickCheck(decomposed.items));

                input.clearRetainingCapacity();
                try appendCodePoint(allocator, @intCast(tables.S_BASE + s_index), &input);
                try appendCodePoint(
                    allocator,
                    @intCast(tables.T_BASE + t_index),
                    &input,
                );
                try expectForms(input.items, expected.items, decomposed.items);
                try std.testing.expect(!nfc.isNfcQuickCheck(input.items));
                hangul_case_count += 2;
            }
        }
    }

    var pair_count: usize = 0;
    var indic_pair_count: usize = 0;
    for (tables.compositions) |composition| {
        const first: u21 = @intCast(composition.pair >> 32);
        const second: u21 = @intCast(composition.pair & 0xFFFFFFFF);
        input.clearRetainingCapacity();
        try appendCodePoint(allocator, first, &input);
        try appendCodePoint(allocator, second, &input);
        expected.clearRetainingCapacity();
        try appendCodePoint(allocator, composition.composite, &expected);

        if (tables.combiningClass(first) == 0) {
            decomposed.clearRetainingCapacity();
            try nfc.nfc(allocator, input.items, &decomposed);
            try std.testing.expectEqualStrings(expected.items, decomposed.items);
            try std.testing.expect(!nfc.isNfcQuickCheck(input.items));
            if (first >= 0x0900 and first <= 0x0DFF) {
                if (second >= 0x0900 and second <= 0x0DFF) {
                    if (tables.combiningClass(second) == 0) indic_pair_count += 1;
                }
            }
        }
        _ = try checkQuickCheckSound(allocator, input.items);
        pair_count += 1;
    }

    const marks = [_]u21{ 0x0301, 0x0300, 0x0323, 0x0315, 0x0305, 0x034F };
    var mark_run_count: usize = 0;
    for (0..3) |prefix_index| {
        for (marks) |first| {
            for (marks) |second| {
                for (marks) |third| {
                    input.clearRetainingCapacity();
                    if (prefix_index == 1) try input.append(allocator, 'A');
                    if (prefix_index == 2) try input.append(allocator, 'e');
                    try appendCodePoint(allocator, first, &input);
                    try appendCodePoint(allocator, second, &input);
                    try appendCodePoint(allocator, third, &input);
                    _ = try checkQuickCheckSound(allocator, input.items);
                    mark_run_count += 1;
                }
            }
        }
    }

    try std.testing.expectEqual(@as(usize, 21945), hangul_case_count);
    try std.testing.expectEqual(tables.compositions.len, pair_count);
    try std.testing.expect(indic_pair_count > 0);
    std.debug.print(
        "Stress: {d} Hangul forms, {d} composition pairs " ++
            "({d} Indic class-zero), {d} mark runs.\n",
        .{ hangul_case_count, pair_count, indic_pair_count, mark_run_count },
    );
}
