const std = @import("std");
const nfd = @import("nfd.zig");
const pretokenizer = @import("pretokenizer.zig");
const tables = @import("unicode_tables.zig");
const utf8 = @import("utf8.zig");

const AsciiAction = struct {
    action: enum { copy, replace, drop, slow },
    replacement: u8,
};

const ascii_clean_actions = makeAsciiActions(false);
const ascii_normalized_actions = makeAsciiActions(true);

/// Combines ASCII cleaning, lowercasing, and splitting into one table lookup.
/// The raw-byte dispatcher reads only the ASCII half of this table.
pub const AsciiStreamAction = union(enum) {
    drop,
    whitespace,
    word_byte: u8,
    punctuation_byte: u8,
};

const ascii_stream_actions = makeAsciiStreamActions();

fn makeAsciiStreamActions() [256]AsciiStreamAction {
    var actions: [256]AsciiStreamAction = @splat(.drop);
    for (0..128) |index| {
        const byte: u8 = @intCast(index);
        const normalized = ascii_normalized_actions[index];
        if (normalized.action == .drop) {
            actions[index] = .drop;
            continue;
        }
        const code_point: u21 = switch (normalized.action) {
            .copy => byte,
            .replace => normalized.replacement,
            .drop, .slow => unreachable,
        };
        if (tables.isWhitespace(code_point)) {
            actions[index] = .whitespace;
        } else if (pretokenizer.isBertPunctuation(code_point)) {
            actions[index] = .{ .punctuation_byte = @intCast(code_point) };
        } else {
            actions[index] = .{ .word_byte = @intCast(code_point) };
        }
    }
    return actions;
}

/// Returns the mapping already used by materialized normalization. The fused
/// mapped-run path uses this helper rather than defining ASCII casing again.
pub fn normalizedAsciiWordByte(byte: u8) u8 {
    std.debug.assert(byte < 0x80);
    const action = ascii_normalized_actions[byte];
    return switch (action.action) {
        .copy => byte,
        .replace => action.replacement,
        .drop, .slow => unreachable,
    };
}

/// Builds the complete ASCII behavior for the pinned lowercase, accent-stripping
/// configuration. Non-ASCII bytes stay in the original Unicode pipeline.
fn makeAsciiActions(comptime lowercase: bool) [256]AsciiAction {
    var actions: [256]AsciiAction = @splat(.{
        .action = .slow,
        .replacement = 0,
    });
    for (0..128) |index| {
        const byte: u8 = @intCast(index);
        actions[index] = switch (byte) {
            0 => .{ .action = .drop, .replacement = 0 },
            '\t', '\n', '\r' => .{ .action = .replace, .replacement = ' ' },
            0x01...0x08,
            0x0B,
            0x0C,
            0x0E...0x1F,
            0x7F,
            => .{ .action = .drop, .replacement = 0 },
            'A'...'Z' => if (lowercase)
                .{ .action = .replace, .replacement = byte + 0x20 }
            else
                .{ .action = .copy, .replacement = byte },
            else => .{ .action = .copy, .replacement = byte },
        };
    }
    return actions;
}

/// Appends an ASCII-only run without UTF-8 decoding or Unicode table lookups.
/// Reserving the input length once also bounds every output write: ASCII
/// cleaning and lowercasing either preserve or reduce the byte length.
fn appendAscii(
    allocator: std.mem.Allocator,
    text: []const u8,
    out: *std.ArrayList(u8),
    comptime actions: [256]AsciiAction,
) !void {
    try out.ensureUnusedCapacity(allocator, text.len);
    const output_start = out.items.len;
    out.items.len += text.len;
    var output_index = output_start;
    var input_index: usize = 0;
    while (input_index < text.len) {
        if (actions[text[input_index]].action == .copy) {
            const run_start = input_index;
            input_index += 1;
            while (input_index < text.len) {
                if (actions[text[input_index]].action != .copy) break;
                input_index += 1;
            }
            const run_length = input_index - run_start;
            @memcpy(
                out.items[output_index..][0..run_length],
                text[run_start..input_index],
            );
            output_index += run_length;
            continue;
        }

        const action = actions[text[input_index]];
        switch (action.action) {
            .copy => unreachable,
            .replace => {
                out.items[output_index] = action.replacement;
                output_index += 1;
            },
            .drop => {},
            .slow => unreachable,
        }
        input_index += 1;
    }
    std.debug.assert(output_index <= out.items.len);
    out.items.len = output_index;
}

/// Applies the pinned BertNormalizer stages in their oracle order. Accent
/// stripping is always enabled because the serialized null inherits lowercase.
pub fn normalize(
    allocator: std.mem.Allocator,
    text: []const u8,
    out: *std.ArrayList(u8),
) !void {
    if (isAscii(text)) {
        try appendAscii(allocator, text, out, ascii_normalized_actions);
        return;
    }
    try utf8.validate(text);

    var cleaned: std.ArrayList(u8) = .empty;
    defer cleaned.deinit(allocator);
    try cleanAndSpaceChinese(allocator, text, &cleaned);

    var decomposed: std.ArrayList(u8) = .empty;
    defer decomposed.deinit(allocator);
    try nfd.nfd(allocator, cleaned.items, &decomposed);
    try stripAccentsAndLowercase(allocator, decomposed.items, out);
}

/// Streams the same pinned stages as normalize without constructing cleaned,
/// decomposed, or normalized gap buffers. The receiver accepts decomposed
/// scalars from nfd.decomposeScalar and owns canonical ordering, Mn removal,
/// lowercasing, splitting, and bounded word accumulation.
pub fn stream(context: anytype, text: []const u8) !void {
    return streamImpl(context, text, true, true);
}

/// Precondition: gap boundaries are scalar-aligned in validated input.
pub fn streamValidated(context: anytype, text: []const u8) !void {
    return streamImpl(context, text, true, false);
}

/// Test-only selector for the V3 scalar path used by three-way differentials.
pub fn streamGenericForTest(context: anytype, text: []const u8) !void {
    return streamImpl(context, text, false, true);
}

fn streamImpl(
    context: anytype,
    text: []const u8,
    comptime ascii_specialized: bool,
    comptime validate_gap: bool,
) !void {
    // Preserve whole-gap error semantics without an ASCII-only preflight. Raw
    // ASCII runs below never enter UTF-8 scalar decoding or Unicode callbacks.
    if (comptime validate_gap) {
        try utf8.validate(text);
        context.observeUtf8Validation(text.len);
    }

    var index: usize = 0;
    while (index < text.len) {
        if (comptime ascii_specialized) {
            const byte = text[index];
            if (byte < 0x80) {
                const action = ascii_stream_actions[byte];
                switch (action) {
                    .word_byte => |mapped| {
                        const identity = mapped == byte;
                        const run_start = index;
                        index += 1;
                        while (index < text.len) {
                            const next = text[index];
                            if (next >= 0x80) break;
                            switch (ascii_stream_actions[next]) {
                                .word_byte => |next_mapped| {
                                    const next_identity = next_mapped == next;
                                    if (next_identity != identity) break;
                                    index += 1;
                                },
                                else => break,
                            }
                        }

                        const run = text[run_start..index];
                        if (identity) {
                            try context.onAsciiWordRun(run, false);
                        } else {
                            try context.onAsciiWordRun(run, true);
                        }
                    },
                    else => {
                        try context.onAsciiStreamAction(action);
                        index += 1;
                    },
                }
                continue;
            }
        }

        const decoded = try utf8.decodeAt(text, index);
        index += decoded.len;
        const code_point = decoded.code_point;
        context.observeRawScalar();

        // Cleaning removals precede NFD and therefore cannot act as canonical
        // ordering barriers, even when the removed scalar has CCC zero.
        if (code_point == 0) continue;
        if (code_point == 0xFFFD) continue;
        if (isRemovedControl(code_point)) continue;

        if (tables.isWhitespace(code_point)) {
            try nfd.decomposeScalar(context, ' ');
            continue;
        }

        if (isChinese(code_point)) {
            // Spacing is an event sequence, not stored padding. Adjacent CJK
            // scalars intentionally produce two empty finishWord boundaries.
            try nfd.decomposeScalar(context, ' ');
            try nfd.decomposeScalar(context, code_point);
            try nfd.decomposeScalar(context, ' ');
        } else {
            try nfd.decomposeScalar(context, code_point);
        }
    }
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
        if (text[index] < 0x80) {
            const run_start = index;
            index += 1;
            while (index < text.len) {
                if (text[index] >= 0x80) break;
                index += 1;
            }
            try appendAscii(
                allocator,
                text[run_start..index],
                out,
                ascii_clean_actions,
            );
            continue;
        }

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
        if (text[index] < 0x80) {
            const run_start = index;
            index += 1;
            while (index < text.len) {
                if (text[index] >= 0x80) break;
                index += 1;
            }
            try appendAscii(
                allocator,
                text[run_start..index],
                out,
                ascii_normalized_actions,
            );
            continue;
        }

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

test "normalizer cleans controls before canonicalizing whitespace" {
    // VT and FF are removed rather than converted to spaces; TAB/LF/CR and
    // Unicode whitespace become ASCII spaces. U+0378 is unassigned, not Cc/Cf/Co.
    try expectNormalized("a\x00b\x01\x0Bc\u{FFFD}d", "abcd");
    try expectNormalized("a\u{200D}b\u{E000}c", "abc");
    try expectNormalized("\t\n\r\u{00A0}\u{3000}", "     ");
    try expectNormalized("\u{0378}", "\u{0378}");
}
