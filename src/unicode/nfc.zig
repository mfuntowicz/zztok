const std = @import("std");
const tables = @import("nfc_tables.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;

const HangulDecomposition = struct {
    values: [3]u21,
    length: u8,
};

/// Appends the canonical decomposition of text, ordered by combining class.
pub fn nfd(allocator: Allocator, text: []const u8, out: *ArrayList(u8)) !void {
    if (isAscii(text)) {
        try out.appendSlice(allocator, text);
        return;
    }

    var decomposed: ArrayList(u21) = .empty;
    defer decomposed.deinit(allocator);
    try decompose(allocator, text, &decomposed);
    try appendUtf8(allocator, decomposed.items, out);
}

/// Appends NFC text using canonical decomposition followed by UAX #15 composition.
pub fn nfc(allocator: Allocator, text: []const u8, out: *ArrayList(u8)) !void {
    if (isNfcQuickCheck(text)) {
        try out.appendSlice(allocator, text);
        return;
    }

    var decomposed: ArrayList(u21) = .empty;
    defer decomposed.deinit(allocator);
    try decompose(allocator, text, &decomposed);

    var composed: ArrayList(u21) = .empty;
    defer composed.deinit(allocator);
    try compose(allocator, decomposed.items, &composed);
    try appendUtf8(allocator, composed.items, out);
}

/// Returns true only when the input is provably unchanged by NFC.
///
/// Besides rejecting decomposable characters and nonzero combining classes, this
/// checks composition pairs whose second character has class zero (notably Hangul
/// and several Indic vowel signs). Omitting that pair check would be unsound.
pub fn isNfcQuickCheck(text: []const u8) bool {
    if (isAscii(text)) return true;

    var byte_offset: usize = 0;
    var previous: ?u21 = null;
    while (byte_offset < text.len) {
        const code_point = nextCodePoint(text, &byte_offset) catch return false;
        if (code_point < 0x80) {
            // Keep an ASCII starter for a following mark, but skip probes whose
            // results are known: ASCII cannot compose as the second code point.
            previous = code_point;
            continue;
        }
        if (tables.canonicalDecomposition(code_point) != null) return false;
        if (isHangulSyllable(code_point)) return false;
        if (tables.combiningClass(code_point) != 0) return false;
        if (previous) |first| {
            if (composePair(first, code_point) != null) return false;
        }
        previous = code_point;
    }
    return true;
}

comptime {
    // Canonical composition pairs may have an ASCII starter, but never an ASCII
    // second code point. Hangul's algorithmic pairs are likewise all non-ASCII.
    @setEvalBranchQuota(4000);
    for (tables.compositions) |composition| {
        std.debug.assert(composition.pair & 0xFFFFFFFF >= 0x80);
    }
}

fn decompose(allocator: Allocator, text: []const u8, out: *ArrayList(u21)) !void {
    var byte_offset: usize = 0;
    while (byte_offset < text.len) {
        const code_point = try nextCodePoint(text, &byte_offset);
        try appendDecomposed(allocator, code_point, out, 0);
    }
}

fn appendDecomposed(
    allocator: Allocator,
    code_point: u21,
    out: *ArrayList(u21),
    depth: u8,
) Allocator.Error!void {
    if (decomposeHangul(code_point)) |hangul| {
        var index: usize = 0;
        while (index < hangul.length) : (index += 1) {
            try appendOrdered(allocator, hangul.values[index], out);
        }
        return;
    }

    if (tables.canonicalDecomposition(code_point)) |mapping| {
        // The generator computes this bound from the complete recursive mappings.
        std.debug.assert(depth < tables.max_canonical_decomposition_depth);
        for (mapping) |child| {
            try appendDecomposed(allocator, child, out, depth + 1);
        }
        return;
    }

    try appendOrdered(allocator, code_point, out);
}

/// Inserts a non-starter after earlier greater classes, preserving equal-class order.
fn appendOrdered(allocator: Allocator, code_point: u21, out: *ArrayList(u21)) !void {
    const combining_class = tables.combiningClass(code_point);
    try out.append(allocator, code_point);
    if (combining_class == 0) return;

    var target_index = out.items.len - 1;
    while (target_index > 0) {
        const previous_class = tables.combiningClass(out.items[target_index - 1]);
        if (previous_class <= combining_class) break;
        out.items[target_index] = out.items[target_index - 1];
        target_index -= 1;
    }
    out.items[target_index] = code_point;
}

fn compose(allocator: Allocator, input: []const u21, out: *ArrayList(u21)) !void {
    var has_starter = false;
    var starter_index: usize = 0;
    var starter: u21 = 0;
    var last_class: u8 = 0;

    for (input) |code_point| {
        const combining_class = tables.combiningClass(code_point);
        if (has_starter) {
            if (compositionAllowed(last_class, combining_class)) {
                if (composePair(starter, code_point)) |composite| {
                    out.items[starter_index] = composite;
                    starter = composite;
                    // A consumed character does not become the next blocking character.
                    continue;
                }
            }
        }

        try out.append(allocator, code_point);
        if (combining_class == 0) {
            has_starter = true;
            starter_index = out.items.len - 1;
            starter = code_point;
        }
        last_class = combining_class;
    }
}

fn compositionAllowed(last_class: u8, combining_class: u8) bool {
    if (last_class == 0) return true;
    return last_class < combining_class;
}

fn composePair(first: u21, second: u21) ?u21 {
    if (first >= tables.L_BASE) {
        if (first < tables.L_BASE + tables.L_COUNT) {
            if (second >= tables.V_BASE) {
                if (second < tables.V_BASE + tables.V_COUNT) {
                    const l_index = @as(u32, first) - tables.L_BASE;
                    const v_index = @as(u32, second) - tables.V_BASE;
                    const s_index = (l_index * tables.V_COUNT + v_index) * tables.T_COUNT;
                    return @intCast(tables.S_BASE + s_index);
                }
            }
        }
    }

    if (isHangulSyllable(first)) {
        if (second > tables.T_BASE) {
            if (second < tables.T_BASE + tables.T_COUNT) {
                const s_index = @as(u32, first) - tables.S_BASE;
                if (s_index % tables.T_COUNT == 0) {
                    const t_index = @as(u32, second) - tables.T_BASE;
                    return @intCast(@as(u32, first) + t_index);
                }
            }
        }
    }

    return tables.composeCanonical(first, second);
}

fn decomposeHangul(code_point: u21) ?HangulDecomposition {
    if (!isHangulSyllable(code_point)) return null;

    const s_index = @as(u32, code_point) - tables.S_BASE;
    const t_index = s_index % tables.T_COUNT;
    var result: HangulDecomposition = .{
        .values = undefined,
        .length = if (t_index == 0) 2 else 3,
    };
    result.values[0] = @intCast(tables.L_BASE + s_index / tables.N_COUNT);
    result.values[1] = @intCast(tables.V_BASE + (s_index % tables.N_COUNT) / tables.T_COUNT);
    if (t_index != 0) {
        result.values[2] = @intCast(tables.T_BASE + t_index);
    }
    return result;
}

fn isHangulSyllable(code_point: u21) bool {
    if (code_point < tables.S_BASE) return false;
    return code_point < tables.S_BASE + tables.S_COUNT;
}

fn nextCodePoint(text: []const u8, byte_offset: *usize) !u21 {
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

fn appendUtf8(allocator: Allocator, input: []const u21, out: *ArrayList(u8)) !void {
    for (input) |code_point| {
        var encoded: [4]u8 = undefined;
        const length = try std.unicode.utf8Encode(code_point, &encoded);
        try out.appendSlice(allocator, encoded[0..length]);
    }
}

fn isAscii(text: []const u8) bool {
    for (text) |byte| {
        if (byte >= 0x80) return false;
    }
    return true;
}

fn expectForms(input: []const u8, expected_nfc: []const u8, expected_nfd: []const u8) !void {
    const allocator = std.testing.allocator;
    var actual_nfd: ArrayList(u8) = .empty;
    defer actual_nfd.deinit(allocator);
    try nfd(allocator, input, &actual_nfd);
    try std.testing.expectEqualStrings(expected_nfd, actual_nfd.items);

    var actual_nfc: ArrayList(u8) = .empty;
    defer actual_nfc.deinit(allocator);
    try nfc(allocator, input, &actual_nfc);
    try std.testing.expectEqualStrings(expected_nfc, actual_nfc.items);
}

test "ASCII and empty input are identity operations" {
    // The byte fast path must retain empty input, control bytes, and existing output.
    const allocator = std.testing.allocator;
    var output: ArrayList(u8) = .empty;
    defer output.deinit(allocator);
    try output.appendSlice(allocator, "prefix:");
    try nfd(allocator, "ASCII\n", &output);
    try nfc(allocator, "", &output);
    try std.testing.expectEqualStrings("prefix:ASCII\n", output.items);
    try std.testing.expect(isNfcQuickCheck(""));
    try std.testing.expect(isNfcQuickCheck("ASCII\n"));
}

test "recursive canonical decomposition and recomposition" {
    // U+01FA exercises two table expansions followed by two composition steps.
    try expectForms("A\u{30A}", "\u{00C5}", "A\u{30A}");
    try expectForms("\u{00C5}", "\u{00C5}", "A\u{30A}");
    try expectForms("\u{01FA}", "\u{01FA}", "A\u{30A}\u{0301}");
    try expectForms("A\u{30A}\u{0301}", "\u{01FA}", "A\u{30A}\u{0301}");
}

test "canonical ordering is stable and composition respects blocking" {
    // Equal classes retain input order; a greater class is reordered before composition.
    try expectForms("a\u{0315}\u{0300}", "\u{00E0}\u{0315}", "a\u{0300}\u{0315}");
    try expectForms("a\u{0301}\u{0300}", "\u{00E1}\u{0300}", "a\u{0301}\u{0300}");
    try expectForms("a\u{0305}\u{0301}", "a\u{0305}\u{0301}", "a\u{0305}\u{0301}");
}

test "composition exclusions and singleton mappings cannot recompose" {
    // These characters decompose even though their decompositions must remain in NFC.
    try expectForms("\u{0344}", "\u{0308}\u{0301}", "\u{0308}\u{0301}");
    try expectForms("\u{0958}", "\u{0915}\u{093C}", "\u{0915}\u{093C}");
    try expectForms("\u{2126}", "\u{03A9}", "\u{03A9}");
    try expectForms("\u{212B}", "\u{00C5}", "A\u{30A}");
}

test "Hangul uses algorithmic LV and LVT normalization" {
    // Exercise Jamo composition, LV plus T composition, and decomposition in both forms.
    try expectForms("\u{1100}\u{1161}", "\u{AC00}", "\u{1100}\u{1161}");
    try expectForms(
        "\u{1100}\u{1161}\u{11A8}",
        "\u{AC01}",
        "\u{1100}\u{1161}\u{11A8}",
    );
    try expectForms("\u{AC00}\u{11A8}", "\u{AC01}", "\u{1100}\u{1161}\u{11A8}");
    try expectForms("\u{AC01}", "\u{AC01}", "\u{1100}\u{1161}\u{11A8}");
}

test "quick check rejects every route to a changed NFC result" {
    // Pair-only composition with class zero is the subtle case beyond marks and tables.
    try std.testing.expect(!isNfcQuickCheck("\u{00C5}"));
    try std.testing.expect(!isNfcQuickCheck("A\u{30A}"));
    try std.testing.expect(!isNfcQuickCheck("\u{1100}\u{1161}"));
    try std.testing.expect(!isNfcQuickCheck("\u{0B47}\u{0B3E}"));
    try std.testing.expect(isNfcQuickCheck("\u{4E2D}\u{6587}"));
    try std.testing.expect(isNfcQuickCheck("\u{1F469}\u{200D}\u{1F4BB}"));
}

test "review witnesses: reordering, blocking, and recompose beyond the official sample" {
    // Review #2 named six witnesses; the official NormalizationTest corpus
    // (embedded, 200,340 checks) samples A+ring and Hangul L+V+T but not the
    // other four. Expected forms below were verified against Python 3.15's
    // unicodedata — an independent implementation over the same Unicode
    // 17.0.0 database the pinned tables are generated from. Every witness
    // must take the slow path (quick check rejects) and produce the exact
    // canonical forms.
    const witnesses = [_]struct {
        input: []const u8,
        nfc: []const u8,
        nfd: []const u8,
    }{
        // Compose with the last ASCII starter (also in the official sample).
        .{ .input = "A\u{030A}", .nfc = "\u{00C5}", .nfd = "A\u{030A}" },
        // Decompose, reorder (dot 220 before ring 230), recompose to
        // A-with-dot-below (U+1EA0) + ring.
        .{
            .input = "\u{00C5}\u{0323}",
            .nfc = "\u{1EA0}\u{030A}",
            .nfd = "\u{0041}\u{0323}\u{030A}",
        },
        // Canonical reordering (U+0315 class 232 sorts after ring 230)
        // followed by composition to U+00C5.
        .{
            .input = "A\u{0315}\u{030A}",
            .nfc = "\u{00C5}\u{0315}",
            .nfd = "\u{0041}\u{030A}\u{0315}",
        },
        // Equal-class blocking: U+0305 and U+030A are both class 230, so
        // stable order keeps the input unchanged.
        .{
            .input = "A\u{0305}\u{030A}",
            .nfc = "A\u{0305}\u{030A}",
            .nfd = "A\u{0305}\u{030A}",
        },
        // Hangul L+V+T composition across CCC-zero characters (also in the
        // official sample).
        .{
            .input = "\u{1100}\u{1161}\u{11A8}",
            .nfc = "\u{AC01}",
            .nfd = "\u{1100}\u{1161}\u{11A8}",
        },
        // Leading nonstarter reordering: U+0300 (230) before U+0315 (232).
        .{ .input = "\u{0315}\u{0300}", .nfc = "\u{0300}\u{0315}", .nfd = "\u{0300}\u{0315}" },
    };
    for (witnesses) |witness| {
        try std.testing.expect(!isNfcQuickCheck(witness.input));
        try expectForms(witness.input, witness.nfc, witness.nfd);
        // NFC is idempotent on every witness.
        var once: ArrayList(u8) = .empty;
        defer once.deinit(std.testing.allocator);
        var twice: ArrayList(u8) = .empty;
        defer twice.deinit(std.testing.allocator);
        try nfc(std.testing.allocator, witness.input, &once);
        try nfc(std.testing.allocator, once.items, &twice);
        try std.testing.expectEqualSlices(u8, once.items, twice.items);
    }
}

test "invalid UTF-8 fails closed" {
    // Truncated, overlong, and stray continuation inputs never reach table lookups.
    const allocator = std.testing.allocator;
    const inputs = [_][]const u8{ "\xF0\x9F\x92", "\xC0\x80", "\x80" };
    for (inputs) |input| {
        var output: ArrayList(u8) = .empty;
        defer output.deinit(allocator);
        try std.testing.expectError(error.InvalidUtf8, nfd(allocator, input, &output));
        try std.testing.expectError(error.InvalidUtf8, nfc(allocator, input, &output));
        try std.testing.expect(!isNfcQuickCheck(input));
    }
}
