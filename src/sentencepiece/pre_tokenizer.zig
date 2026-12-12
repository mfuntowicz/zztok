const std = @import("std");
const whitespace = @import("whitespace_split.zig");
const metaspace = @import("metaspace.zig");

pub const Range = struct {
    start: u32,
    end: u32,
};

/// Runs Sequence[WhitespaceSplit, Metaspace] into one byte buffer. Offset
/// ranges remain valid across buffer growth, unlike slices into an ArrayList.
pub fn split(
    allocator: std.mem.Allocator,
    text: []const u8,
    buffer: *std.ArrayList(u8),
    ranges: *std.ArrayList(Range),
) !void {
    var words = try whitespace.iterator(text);
    while (try words.next()) |word| {
        if (buffer.items.len > std.math.maxInt(u32)) return error.InputTooLong;
        const word_start = buffer.items.len;
        try metaspace.appendWord(allocator, word, buffer);

        var split_index = word_start;
        while (split_index < buffer.items.len) {
            const piece = metaspace.nextSplit(buffer.items, &split_index).?;
            std.debug.assert(piece.len > 0);
            if (split_index > std.math.maxInt(u32)) return error.InputTooLong;
            const piece_start = split_index - piece.len;
            try ranges.append(allocator, .{
                .start = @intCast(piece_start),
                .end = @intCast(split_index),
            });
        }
    }
}

test "WhitespaceSplit plus Metaspace synthesizes one prefix per word" {
    // Leading, trailing, and repeated separators disappear before exactly one
    // U+2581 prefix is synthesized for each surviving word.
    var buffer: std.ArrayList(u8) = .empty;
    defer buffer.deinit(std.testing.allocator);
    var ranges: std.ArrayList(Range) = .empty;
    defer ranges.deinit(std.testing.allocator);
    try split(
        std.testing.allocator,
        "  hello \t world  ",
        &buffer,
        &ranges,
    );
    try std.testing.expectEqualStrings("▁hello▁world", buffer.items);
    try std.testing.expectEqual(@as(usize, 2), ranges.items.len);
    for (ranges.items, 0..) |range, range_index| {
        const expected = if (range_index == 0) "▁hello" else "▁world";
        try std.testing.expectEqualStrings(expected, buffer.items[range.start..range.end]);
    }
}

test "empty and whitespace-only inputs produce no pretokens" {
    // Empty ranges are the reason add_special_tokens=false emits no EOS or
    // prefix-only id for these inputs.
    var buffer: std.ArrayList(u8) = .empty;
    defer buffer.deinit(std.testing.allocator);
    var ranges: std.ArrayList(Range) = .empty;
    defer ranges.deinit(std.testing.allocator);
    try split(std.testing.allocator, " \t\r\n ", &buffer, &ranges);
    try std.testing.expectEqual(@as(usize, 0), buffer.items.len);
    try std.testing.expectEqual(@as(usize, 0), ranges.items.len);
}
