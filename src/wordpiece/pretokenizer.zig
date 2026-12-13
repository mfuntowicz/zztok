const std = @import("std");
const tables = @import("unicode_tables.zig");
const utf8 = @import("utf8.zig");

pub const Range = struct {
    start: u32,
    end: u32,
};

/// Splits with whitespace removed and each ASCII or Unicode punctuation scalar
/// isolated. The ranges reference the input and never include a delimiter.
pub fn split(
    allocator: std.mem.Allocator,
    text: []const u8,
    out: *std.ArrayList(Range),
) !void {
    if (text.len > std.math.maxInt(u32)) return error.Unsupported;
    try utf8.validate(text);

    var index: usize = 0;
    while (index < text.len) {
        const decoded = try utf8.decodeAt(text, index);
        if (tables.isWhitespace(decoded.code_point)) {
            index += decoded.len;
            continue;
        }
        if (isBertPunctuation(decoded.code_point)) {
            try appendRange(allocator, out, index, index + decoded.len);
            index += decoded.len;
            continue;
        }

        const word_start = index;
        while (index < text.len) {
            const word_decoded = try utf8.decodeAt(text, index);
            if (tables.isWhitespace(word_decoded.code_point)) break;
            if (isBertPunctuation(word_decoded.code_point)) break;
            index += word_decoded.len;
        }
        std.debug.assert(index > word_start);
        try appendRange(allocator, out, word_start, index);
    }
}

fn appendRange(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(Range),
    start: usize,
    end: usize,
) !void {
    std.debug.assert(start < end);
    std.debug.assert(end <= std.math.maxInt(u32));
    try out.append(allocator, .{ .start = @intCast(start), .end = @intCast(end) });
}

pub fn isBertPunctuation(code_point: u21) bool {
    if (code_point < 0x80) {
        return std.ascii.isPunctuation(@intCast(code_point));
    }
    return tables.isPunctuation(code_point);
}

fn expectSplits(text: []const u8, expected: []const []const u8) !void {
    const allocator = std.testing.allocator;
    var ranges: std.ArrayList(Range) = .empty;
    defer ranges.deinit(allocator);
    try split(allocator, text, &ranges);
    try std.testing.expectEqual(expected.len, ranges.items.len);
    for (expected, ranges.items) |expected_word, range| {
        try std.testing.expectEqualStrings(expected_word, text[range.start..range.end]);
    }
}

test "pre-tokenizer removes whitespace and isolates punctuation runs" {
    // Every punctuation scalar is its own word; no regex-style contraction or
    // punctuation-run grouping is permitted.
    const expected = [_][]const u8{
        "Hey", "friend", "!", "How", "are", "you", "?", "!", "?",
    };
    try expectSplits("Hey friend!     How are you?!?", &expected);
    try expectSplits("##ing", &.{ "#", "#", "ing" });
}

test "pre-tokenizer handles Unicode punctuation and whitespace" {
    // Emoji are symbols rather than punctuation and stay inside their word.
    try expectSplits(
        "a\u{2014}b\u{3002}c\u{00A0}d\u{1F916}e",
        &.{ "a", "\u{2014}", "b", "\u{3002}", "c", "d\u{1F916}e" },
    );
    try expectSplits(" \t\r\n\u{2003}", &.{});
}
