const std = @import("std");
const nfd = @import("nfd.zig");
const tables = @import("unicode_tables.zig");
const utf8 = @import("utf8.zig");

/// Applies the pinned BertNormalizer stages in their oracle order. Accent
/// stripping is always enabled because the serialized null inherits lowercase.
pub fn normalize(
    allocator: std.mem.Allocator,
    text: []const u8,
    out: *std.ArrayList(u8),
) !void {
    try utf8.validate(text);
    if (isAscii(text)) {
        try normalizeAscii(allocator, text, out);
        return;
    }
    try normalizeGeneric(allocator, text, out);
}

/// ASCII needs only control removal, whitespace canonicalization, and lowercase
/// mapping. NFD, accent stripping, Chinese spacing, and UTF-8 transcoding are
/// all identities on the bytes that survive those stages.
fn normalizeAscii(
    allocator: std.mem.Allocator,
    text: []const u8,
    out: *std.ArrayList(u8),
) !void {
    try out.ensureUnusedCapacity(allocator, text.len);
    for (text) |byte| {
        if (byte < 0x20) {
            switch (byte) {
                '\t', '\n', '\r' => out.appendAssumeCapacity(' '),
                else => {},
            }
            continue;
        }
        if (byte == 0x7f) continue;
        out.appendAssumeCapacity(std.ascii.toLower(byte));
    }
}

fn normalizeGeneric(
    allocator: std.mem.Allocator,
    text: []const u8,
    out: *std.ArrayList(u8),
) !void {
    var cleaned: std.ArrayList(u8) = .empty;
    defer cleaned.deinit(allocator);
    try cleanAndSpaceChinese(allocator, text, &cleaned);

    var decomposed: std.ArrayList(u8) = .empty;
    defer decomposed.deinit(allocator);
    try nfd.nfd(allocator, cleaned.items, &decomposed);
    try stripAccentsAndLowercase(allocator, decomposed.items, out);
}

fn isAscii(text: []const u8) bool {
    for (text) |byte| {
        if (byte >= 0x80) return false;
    }
    return true;
}

fn cleanAndSpaceChinese(
    allocator: std.mem.Allocator,
    text: []const u8,
    out: *std.ArrayList(u8),
) !void {
    var index: usize = 0;
    while (index < text.len) {
        const decoded = try utf8.decodeAt(text, index);
        index += decoded.len;
        const code_point = decoded.code_point;

        if (code_point == 0) continue;
        if (code_point == 0xFFFD) continue;
        if (isRemovedControl(code_point)) continue;

        if (tables.isWhitespace(code_point)) {
            try out.append(allocator, ' ');
            continue;
        }

        if (isChinese(code_point)) {
            // The two sides are inserted independently, so adjacent ideographs
            // retain two spaces until the pre-tokenizer removes whitespace.
            try out.append(allocator, ' ');
            try utf8.append(allocator, code_point, out);
            try out.append(allocator, ' ');
        } else {
            try utf8.append(allocator, code_point, out);
        }
    }
}

fn stripAccentsAndLowercase(
    allocator: std.mem.Allocator,
    text: []const u8,
    out: *std.ArrayList(u8),
) !void {
    var index: usize = 0;
    while (index < text.len) {
        const decoded = try utf8.decodeAt(text, index);
        index += decoded.len;
        if (tables.isMarkNonspacing(decoded.code_point)) continue;

        const mapping = tables.lowercase(decoded.code_point);
        std.debug.assert(mapping.len > 0);
        std.debug.assert(mapping.len <= mapping.values.len);
        var mapping_index: usize = 0;
        while (mapping_index < mapping.len) : (mapping_index += 1) {
            try utf8.append(allocator, mapping.values[mapping_index], out);
        }
    }
}

fn isRemovedControl(code_point: u21) bool {
    if (code_point == '\t') return false;
    if (code_point == '\n') return false;
    if (code_point == '\r') return false;
    return tables.isOther(code_point);
}

fn isChinese(code_point: u21) bool {
    return switch (code_point) {
        0x4E00...0x9FFF,
        0x3400...0x4DBF,
        0x20000...0x2A6DF,
        0x2A700...0x2B73F,
        0x2B740...0x2B81F,
        0x2B920...0x2CEAF,
        0xF900...0xFAFF,
        0x2F800...0x2FA1F,
        => true,
        else => false,
    };
}

fn expectNormalized(input: []const u8, expected: []const u8) !void {
    const allocator = std.testing.allocator;
    var actual: std.ArrayList(u8) = .empty;
    defer actual.deinit(allocator);
    try normalize(allocator, input, &actual);
    try std.testing.expectEqualStrings(expected, actual.items);
}

test "normalizer lowercases and strips precomposed or decomposed accents" {
    // Equivalent accent spellings must converge before WordPiece lookup.
    try expectNormalized("Hello WORLD", "hello world");
    try expectNormalized("CAF\u{00C9} \u{00C9}COLE", "cafe ecole");
    try expectNormalized("cafe\u{0301} re\u{0301}sume\u{0301}", "cafe resume");
    try expectNormalized("\u{0130}", "i");
    try expectNormalized("\u{041F}\u{0420}\u{0418}", "\u{043F}\u{0440}\u{0438}");
}

test "normalizer removes only nonspacing marks after NFD" {
    // The oracle uses is_mark_nonspacing, not the broader Mark category: the
    // spacing vowel sign U+093E must survive while U+0301 disappears.
    try expectNormalized("e\u{0301}", "e");
    try expectNormalized("\u{0915}\u{093E}", "\u{0915}\u{093E}");
    // U+105C9 has a post-Unicode-9 decomposition and must remain unchanged.
    try expectNormalized("\u{105C9}", "\u{105C9}");
}

test "normalizer spaces every specified CJK ideograph independently" {
    // Kana and Hangul receive no inserted spaces; Hangul still undergoes NFD.
    try expectNormalized("abc\u{4E2D}\u{6587}xyz", "abc \u{4E2D}  \u{6587} xyz");
    try expectNormalized("\u{306E}\u{AC00}", "\u{306E}\u{1100}\u{1161}");
    try expectNormalized("\u{20000}", " \u{20000} ");
}

test "ASCII normalization bypass matches the generic pipeline exhaustively" {
    // Every one- and two-byte ASCII input covers all controls, whitespace,
    // uppercase mappings, DEL, and their interactions without Unicode tables.
    const allocator = std.testing.allocator;
    var expected: std.ArrayList(u8) = .empty;
    defer expected.deinit(allocator);
    var actual: std.ArrayList(u8) = .empty;
    defer actual.deinit(allocator);

    var input: [2]u8 = undefined;
    for (0..128) |first| {
        input[0] = @intCast(first);
        expected.clearRetainingCapacity();
        actual.clearRetainingCapacity();
        try normalizeGeneric(allocator, input[0..1], &expected);
        try normalize(allocator, input[0..1], &actual);
        try std.testing.expectEqualStrings(expected.items, actual.items);

        for (0..128) |second| {
            input[1] = @intCast(second);
            expected.clearRetainingCapacity();
            actual.clearRetainingCapacity();
            try normalizeGeneric(allocator, &input, &expected);
            try normalize(allocator, &input, &actual);
            try std.testing.expectEqualStrings(expected.items, actual.items);
        }
    }
}

test "normalizer cleans controls before canonicalizing whitespace" {
    // VT and FF are removed rather than converted to spaces; TAB/LF/CR and
    // Unicode whitespace become ASCII spaces. U+0378 is unassigned, not Cc/Cf/Co.
    try expectNormalized("a\x00b\x01\x0Bc\u{FFFD}d", "abcd");
    try expectNormalized("a\u{200D}b\u{E000}c", "abc");
    try expectNormalized("\t\n\r\u{00A0}\u{3000}", "     ");
    try expectNormalized("\u{0378}", "\u{0378}");
}
