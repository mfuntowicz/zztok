const std = @import("std");
const tables = @import("grapheme_tables.zig");

const Context = struct {
    regional_count: usize = 0,
    emoji_prefix: bool = false,
    zwj_emoji: bool = false,
    incb_linker: bool = false,

    fn update(self: *Context, code_point: u21, next: tables.Category) void {
        const had_emoji_prefix = self.emoji_prefix;
        const had_incb_linker = self.incb_linker;

        self.zwj_emoji = false;
        if (next == .zwj) {
            self.zwj_emoji = had_emoji_prefix;
        }

        if (next == .extended_pictographic) {
            self.emoji_prefix = true;
        } else if (next == .extend) {
            self.emoji_prefix = had_emoji_prefix;
        } else {
            self.emoji_prefix = false;
        }

        if (tables.isIncbLinker(code_point)) {
            self.incb_linker = true;
        } else if (isIncbExtend(code_point, next)) {
            self.incb_linker = had_incb_linker;
        } else {
            self.incb_linker = false;
        }

        if (next == .regional_indicator) {
            self.regional_count += 1;
        } else {
            self.regional_count = 0;
        }
    }
};

fn isControl(category: tables.Category) bool {
    return switch (category) {
        .control, .cr, .lf => true,
        else => false,
    };
}

fn isIncbExtend(code_point: u21, category: tables.Category) bool {
    if (code_point == 0x200c) return false;
    if (tables.isIncbLinker(code_point)) return false;
    return category == .extend or category == .zwj;
}

fn joinsHangul(previous: tables.Category, next: tables.Category) bool {
    switch (previous) {
        .l => {
            return switch (next) {
                .l, .v, .lv, .lvt => true,
                else => false,
            };
        },
        .lv, .v => {
            return next == .v or next == .t;
        },
        .lvt, .t => {
            return next == .t;
        },
        else => return false,
    }
}

fn shouldBreak(
    previous: tables.Category,
    next: tables.Category,
    context: *const Context,
) bool {
    // Rule order is normative: controls preempt the later joining rules.
    if (previous == .cr) {
        if (next == .lf) return false;
    }
    if (isControl(previous)) return true;
    if (isControl(next)) return true;
    if (joinsHangul(previous, next)) return false;
    if (next == .extend) return false;
    if (next == .zwj) return false;
    if (next == .spacing_mark) return false;
    if (previous == .prepend) return false;
    if (next == .incb_consonant) {
        return !context.incb_linker;
    }
    if (previous == .zwj) {
        if (next == .extended_pictographic) {
            return !context.zwj_emoji;
        }
    }
    if (previous == .regional_indicator) {
        if (next == .regional_indicator) {
            return context.regional_count % 2 == 0;
        }
    }
    return true;
}

fn decodeAt(text: []const u8, index: usize) !struct { code_point: u21, len: usize } {
    const len = std.unicode.utf8ByteSequenceLength(text[index]) catch {
        return error.InvalidUtf8;
    };
    if (len > text.len - index) return error.InvalidUtf8;
    const code_point = std.unicode.utf8Decode(text[index..][0..len]) catch {
        return error.InvalidUtf8;
    };
    return .{ .code_point = code_point, .len = len };
}

/// Returns the first extended-grapheme boundary strictly after `start`.
/// Full-string forward traversal keeps all GB9c/GB11/RI context local and
/// avoids the lookahead-copying API exposed by a general cursor segmenter.
pub fn nextEnd(text: []const u8, start: usize) !usize {
    std.debug.assert(start < text.len);
    const first = try decodeAt(text, start);
    var previous = tables.category(first.code_point);
    var context: Context = .{};
    context.update(first.code_point, previous);

    var index = start + first.len;
    while (index < text.len) {
        const decoded = try decodeAt(text, index);
        const next = tables.category(decoded.code_point);
        if (shouldBreak(previous, next, &context)) return index;
        context.update(decoded.code_point, next);
        previous = next;
        index += decoded.len;
    }
    return text.len;
}

test "extended graphemes cover composition, Hangul, flags, and emoji" {
    // Each probe compares the complete first cluster, catching both missing
    // joins and context that incorrectly crosses a required boundary.
    try std.testing.expectEqual(@as(usize, 1), try nextEnd("ab", 0));
    try std.testing.expectEqual(@as(usize, 2), try nextEnd("\r\nx", 0));
    try std.testing.expectEqual(@as(usize, 3), try nextEnd("e\u{0301}x", 0));
    try std.testing.expectEqual(@as(usize, 9), try nextEnd("\u{1100}\u{1161}\u{11a8}x", 0));
    try std.testing.expectEqual(@as(usize, 8), try nextEnd("🇷🇸🇮🇴", 0));
    try std.testing.expectEqual(@as(usize, 11), try nextEnd("👩\u{200d}🚀x", 0));
}

test "Indic linker context and control boundaries follow UAX 29" {
    // Devanagari KA + VIRAMA + KA is one GB9c cluster; ZWNJ is not an
    // InCB extend and therefore cannot carry linker context.
    try std.testing.expectEqual(@as(usize, 9), try nextEnd("क्कx", 0));
    try std.testing.expectEqual(@as(usize, 3), try nextEnd("a\u{0301}", 0));
    try std.testing.expectEqual(@as(usize, 1), try nextEnd("a\u{0001}", 0));
}
