const std = @import("std");

/// Rust char::is_whitespace is the Unicode White_Space property, not a C
/// locale classification. Keeping the 25-code-point set explicit avoids
/// accidentally splitting on U+200B or other format characters.
pub fn isWhitespace(code_point: u21) bool {
    if (code_point >= 0x09) {
        if (code_point <= 0x0d) return true;
    }
    if (code_point >= 0x2000) {
        if (code_point <= 0x200a) return true;
    }
    return switch (code_point) {
        0x20,
        0x85,
        0xa0,
        0x1680,
        0x2028,
        0x2029,
        0x202f,
        0x205f,
        0x3000,
        => true,
        else => false,
    };
}

pub const Iterator = struct {
    text: []const u8,
    index: usize = 0,

    fn decode(self: *const Iterator) !struct { code_point: u21, len: usize } {
        std.debug.assert(self.index < self.text.len);
        const len = std.unicode.utf8ByteSequenceLength(self.text[self.index]) catch {
            return error.InvalidUtf8;
        };
        if (len > self.text.len - self.index) return error.InvalidUtf8;
        const code_point = std.unicode.utf8Decode(self.text[self.index..][0..len]) catch {
            return error.InvalidUtf8;
        };
        return .{ .code_point = code_point, .len = len };
    }

    pub fn next(self: *Iterator) !?[]const u8 {
        while (self.index < self.text.len) {
            const decoded = try self.decode();
            if (!isWhitespace(decoded.code_point)) break;
            self.index += decoded.len;
        }
        if (self.index == self.text.len) return null;

        const word_start = self.index;
        while (self.index < self.text.len) {
            const decoded = try self.decode();
            if (isWhitespace(decoded.code_point)) break;
            self.index += decoded.len;
        }
        std.debug.assert(self.index > word_start);
        return self.text[word_start..self.index];
    }
};

pub fn iterator(text: []const u8) !Iterator {
    if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;
    return .{ .text = text };
}

test "WhitespaceSplit removes leading trailing and repeated Unicode separators" {
    // The iterator must return only the two nonempty words, independently of
    // separator kind or run length; no empty pretokens leak into Metaspace.
    var words = try iterator(" \t\r\nhello\u{00a0}\u{3000}world\u{2029} ");
    try std.testing.expectEqualStrings("hello", (try words.next()).?);
    try std.testing.expectEqualStrings("world", (try words.next()).?);
    try std.testing.expect((try words.next()) == null);

    var empty = try iterator(" \t\r\n");
    try std.testing.expect((try empty.next()) == null);
    var zero_width = try iterator("a\u{200b}b");
    try std.testing.expectEqualStrings("a\u{200b}b", (try zero_width.next()).?);
    try std.testing.expect((try zero_width.next()) == null);
}
