const std = @import("std");
const model = @import("../model/model.zig");

pub const Event = struct {
    start: u32,
    end: u32,
    id: u32,
};

/// Scan raw bytes from left to right. The model's length-descending table is
/// the complete matching policy: the first literal match at a position wins,
/// and advancing by its length makes matches non-overlapping.
pub fn scan(
    allocator: std.mem.Allocator,
    tokens: []const model.AddedToken,
    text: []const u8,
    out: *std.ArrayList(Event),
) !void {
    if (text.len > std.math.maxInt(u32)) return error.Unsupported;
    for (tokens, 0..) |token, token_index| {
        std.debug.assert(token.content.len > 0);
        if (token_index > 0) {
            std.debug.assert(tokens[token_index - 1].content.len >= token.content.len);
        }
    }

    var index: usize = 0;
    while (index < text.len) {
        if (matchAt(tokens, text, index)) |event| {
            try out.append(allocator, event);
            index = event.end;
        } else {
            index += 1;
        }
    }
}

/// Isolate H1 in one function so an oracle-driven policy correction touches
/// only candidate selection, not span emission or pipeline orchestration.
fn matchAt(
    tokens: []const model.AddedToken,
    text: []const u8,
    index: usize,
) ?Event {
    std.debug.assert(index < text.len);
    for (tokens) |token| {
        const content = token.content;
        if (content.len > text.len - index) continue;
        if (std.mem.eql(u8, content, text[index..][0..content.len])) {
            return .{
                .start = @intCast(index),
                .end = @intCast(index + content.len),
                .id = token.id,
            };
        }
    }
    return null;
}

test "added matcher is literal, longest-first, and non-overlapping" {
    // Toy contents exercise policy independently of the pinned model while
    // retaining the model table's sorted-order invariant.
    const tokens = [_]model.AddedToken{
        .{ .id = 100, .content = "<|im_start|>", .special = true },
        .{ .id = 101, .content = "<tool_call>", .special = false },
        .{ .id = 102, .content = "<|im_end|>", .special = true },
        .{ .id = 103, .content = "<abc>", .special = false },
        .{ .id = 104, .content = "<ab>", .special = false },
    };

    var events: std.ArrayList(Event) = .empty;
    defer events.deinit(std.testing.allocator);
    const text = "x<tool_call><|im_start|><|im_end|><abc><ab><TOOL_CALL>";
    try scan(std.testing.allocator, &tokens, text, &events);
    try std.testing.expectEqual(@as(usize, 5), events.items.len);
    try std.testing.expectEqual(@as(u32, 101), events.items[0].id);
    try std.testing.expectEqual(@as(u32, 100), events.items[1].id);
    try std.testing.expectEqual(@as(u32, 102), events.items[2].id);
    try std.testing.expectEqual(@as(u32, 103), events.items[3].id);
    try std.testing.expectEqual(@as(u32, 104), events.items[4].id);
    for (events.items) |event| {
        try std.testing.expect(event.start < event.end);
        try std.testing.expectEqualStrings(
            switch (event.id) {
                100 => "<|im_start|>",
                101 => "<tool_call>",
                102 => "<|im_end|>",
                103 => "<abc>",
                104 => "<ab>",
                else => unreachable,
            },
            text[event.start..event.end],
        );
    }
}

test "added matcher chooses the longest literal at one position" {
    const tokens = [_]model.AddedToken{
        .{ .id = 150, .content = "abc", .special = false },
        .{ .id = 151, .content = "ab", .special = false },
    };
    var events: std.ArrayList(Event) = .empty;
    defer events.deinit(std.testing.allocator);
    try scan(std.testing.allocator, &tokens, "abcab", &events);
    try std.testing.expectEqual(@as(usize, 2), events.items.len);
    try std.testing.expectEqual(@as(u32, 150), events.items[0].id);
    try std.testing.expectEqual(@as(u32, 0), events.items[0].start);
    try std.testing.expectEqual(@as(u32, 3), events.items[0].end);
    try std.testing.expectEqual(@as(u32, 151), events.items[1].id);
    try std.testing.expectEqual(@as(u32, 3), events.items[1].start);
    try std.testing.expectEqual(@as(u32, 5), events.items[1].end);
}

test "added matcher resumes after each match and handles overlaps" {
    const tokens = [_]model.AddedToken{
        .{ .id = 200, .content = "<|im_start|>", .special = true },
        .{ .id = 201, .content = "<think>", .special = false },
    };
    var events: std.ArrayList(Event) = .empty;
    defer events.deinit(std.testing.allocator);
    const text = "<|im_start|<|im_start|><think></think>";
    try scan(std.testing.allocator, &tokens, text, &events);
    try std.testing.expectEqual(@as(usize, 2), events.items.len);
    try std.testing.expectEqual(@as(u32, 200), events.items[0].id);
    try std.testing.expectEqual(@as(u32, 201), events.items[1].id);
    try std.testing.expectEqual(@as(u32, 11), events.items[0].start);
    try std.testing.expectEqual(@as(u32, 23), events.items[1].start);
}
