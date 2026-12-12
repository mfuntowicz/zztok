const std = @import("std");

pub const Decoded = struct {
    code_point: u21,
    len: u8,
};

pub fn decodeAt(text: []const u8, index: usize) error{InvalidUtf8}!Decoded {
    std.debug.assert(index < text.len);
    const first = text[index];
    if (first < 0x80) {
        return .{ .code_point = first, .len = 1 };
    }

    const sequence_length = std.unicode.utf8ByteSequenceLength(first) catch {
        return error.InvalidUtf8;
    };
    const len: usize = sequence_length;
    if (len > text.len - index) return error.InvalidUtf8;
    const code_point = std.unicode.utf8Decode(text[index..][0..len]) catch {
        return error.InvalidUtf8;
    };
    return .{ .code_point = code_point, .len = @intCast(len) };
}

pub fn validate(text: []const u8) error{InvalidUtf8}!void {
    var index: usize = 0;
    while (index < text.len) {
        const decoded = try decodeAt(text, index);
        index += decoded.len;
    }
}

pub fn append(
    allocator: std.mem.Allocator,
    code_point: u21,
    out: *std.ArrayList(u8),
) !void {
    std.debug.assert(code_point <= 0x10FFFF);
    if (code_point >= 0xD800) std.debug.assert(code_point > 0xDFFF);
    var encoded: [4]u8 = undefined;
    // Every caller supplies a decoded scalar or a validated table mapping.
    const len = std.unicode.utf8Encode(code_point, &encoded) catch unreachable;
    try out.appendSlice(allocator, encoded[0..len]);
}

test "UTF-8 validation rejects truncation, surrogates, and overlong encodings" {
    // These malformed byte strings cannot cross the oracle's Rust &str API,
    // so native rejection is tested independently of the golden fixtures.
    try std.testing.expectError(error.InvalidUtf8, validate("\xf0\x9f\xa4"));
    try std.testing.expectError(error.InvalidUtf8, validate("\xed\xa0\x80"));
    try std.testing.expectError(error.InvalidUtf8, validate("\xc0\x80"));
    try validate("hello \u{1F916} \u{4E2D}");
}
