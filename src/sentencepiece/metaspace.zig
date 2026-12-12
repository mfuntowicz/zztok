const std = @import("std");

pub const marker = "▁";
pub const marker_bytes: usize = marker.len;

comptime {
    std.debug.assert(marker_bytes == 3);
}

/// Applies the pinned Always prepend scheme and ASCII-space replacement to
/// one nonempty WhitespaceSplit word. Existing leading markers are not doubled.
pub fn appendWord(
    allocator: std.mem.Allocator,
    word: []const u8,
    out: *std.ArrayList(u8),
) !void {
    std.debug.assert(word.len > 0);
    if (!std.mem.startsWith(u8, word, marker)) {
        try out.appendSlice(allocator, marker);
    }
    for (word) |byte| {
        if (byte == ' ') {
            try out.appendSlice(allocator, marker);
        } else {
            try out.append(allocator, byte);
        }
    }
}

/// Returns successive MergedWithNext splits. A marker belongs to the token it
/// introduces, never to the preceding token or a standalone delimiter gap.
pub fn nextSplit(text: []const u8, index: *usize) ?[]const u8 {
    std.debug.assert(index.* < text.len);
    std.debug.assert(std.mem.startsWith(u8, text[index.*..], marker));
    const start = index.*;
    const search_start = start + marker_bytes;
    if (std.mem.indexOfPos(u8, text, search_start, marker)) |next_marker| {
        index.* = next_marker;
    } else {
        index.* = text.len;
    }
    return text[start..index.*];
}

pub fn appendDecoded(
    allocator: std.mem.Allocator,
    token: []const u8,
    first_token: bool,
    out: *std.ArrayList(u8),
) !void {
    var start: usize = 0;
    while (std.mem.indexOfPos(u8, token, start, marker)) |marker_start| {
        try out.appendSlice(allocator, token[start..marker_start]);
        if (!first_token) try out.append(allocator, ' ');
        start = marker_start + marker_bytes;
    }
    try out.appendSlice(allocator, token[start..]);
}

test "Metaspace prepends once and splits markers with the following word" {
    // Transforming a word with an internal ASCII space exercises the generic
    // Metaspace behavior even though WhitespaceSplit normally prevents it.
    var transformed: std.ArrayList(u8) = .empty;
    defer transformed.deinit(std.testing.allocator);
    try appendWord(std.testing.allocator, "a b", &transformed);
    try std.testing.expectEqualStrings("▁a▁b", transformed.items);

    var index: usize = 0;
    try std.testing.expectEqualStrings("▁a", nextSplit(transformed.items, &index).?);
    try std.testing.expectEqualStrings("▁b", nextSplit(transformed.items, &index).?);
    try std.testing.expectEqual(transformed.items.len, index);

    transformed.clearRetainingCapacity();
    try appendWord(std.testing.allocator, "▁already", &transformed);
    try std.testing.expectEqualStrings("▁already", transformed.items);
}

test "Metaspace decode drops initial markers and spaces later markers" {
    // Token position, not token content alone, controls the marker rule.
    var decoded: std.ArrayList(u8) = .empty;
    defer decoded.deinit(std.testing.allocator);
    try appendDecoded(std.testing.allocator, "▁hello", true, &decoded);
    try appendDecoded(std.testing.allocator, "▁world", false, &decoded);
    try std.testing.expectEqualStrings("hello world", decoded.items);

    decoded.clearRetainingCapacity();
    try appendDecoded(std.testing.allocator, "▁", true, &decoded);
    try appendDecoded(std.testing.allocator, "▁hello", false, &decoded);
    try std.testing.expectEqualStrings(" hello", decoded.items);

    decoded.clearRetainingCapacity();
    try appendDecoded(std.testing.allocator, "▁a▁b", true, &decoded);
    try std.testing.expectEqualStrings("ab", decoded.items);
}
