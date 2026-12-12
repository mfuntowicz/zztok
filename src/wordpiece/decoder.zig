const std = @import("std");
const model_module = @import("model.zig");

const Model = model_module.Model;

const CleanupRule = struct {
    from: []const u8,
    to: []const u8,
};

const cleanup_rules = [_]CleanupRule{
    .{ .from = " .", .to = "." },
    .{ .from = " ?", .to = "?" },
    .{ .from = " !", .to = "!" },
    .{ .from = " ,", .to = "," },
    .{ .from = " ' ", .to = "'" },
    .{ .from = " n't", .to = "n't" },
    .{ .from = " 'm", .to = "'m" },
    .{ .from = " do not", .to = " don't" },
    .{ .from = " 's", .to = "'s" },
    .{ .from = " 've", .to = "'ve" },
    .{ .from = " 're", .to = "'re" },
};

/// Decodes with skip_special_tokens=false. Invalid ids deliberately diverge
/// from the oracle's silent omission and fail before any caller output changes.
pub fn decode(model: *const Model, ids: []const u32, out: *std.ArrayList(u8)) !void {
    for (ids) |id| {
        if (id >= model.vocab_len) return error.InvalidId;
    }

    for (ids, 0..) |id, index| {
        try appendDecodedToken(model, model.vocabString(id), index, out);
    }
}

fn appendDecodedToken(
    model: *const Model,
    token: []const u8,
    index: usize,
    out: *std.ArrayList(u8),
) !void {
    const allocator = model.allocator;
    var left: std.ArrayList(u8) = .empty;
    defer left.deinit(allocator);
    var right: std.ArrayList(u8) = .empty;
    defer right.deinit(allocator);

    if (index == 0) {
        try left.appendSlice(allocator, token);
    } else if (std.mem.startsWith(u8, token, "##")) {
        try left.appendSlice(allocator, token[2..]);
    } else {
        try left.append(allocator, ' ');
        try left.appendSlice(allocator, token);
    }

    // The oracle runs the ordered replacement chain separately on each token,
    // not over the joined output. This distinction affects multi-token phrases.
    var source = &left;
    var target = &right;
    for (cleanup_rules) |rule| {
        target.clearRetainingCapacity();
        try appendReplaced(allocator, source.items, rule, target);
        const temporary = source;
        source = target;
        target = temporary;
    }
    try out.appendSlice(allocator, source.items);
}

fn appendReplaced(
    allocator: std.mem.Allocator,
    input: []const u8,
    rule: CleanupRule,
    out: *std.ArrayList(u8),
) !void {
    std.debug.assert(rule.from.len > 0);
    try out.ensureUnusedCapacity(allocator, input.len);
    var index: usize = 0;
    while (index < input.len) {
        if (std.mem.startsWith(u8, input[index..], rule.from)) {
            try out.appendSlice(allocator, rule.to);
            index += rule.from.len;
        } else {
            try out.append(allocator, input[index]);
            index += 1;
        }
    }
}

const toy_vocab = [_][]const u8{
    "[UNK]", // 0
    "play", // 1
    "##ing", // 2
    "hello", // 3
    "world", // 4
    ",", // 5
    "!", // 6
    "can", // 7
    "'", // 8
    "t", // 9
};

fn initToy() !Model {
    return model_module.initFromVocab(std.testing.allocator, &toy_vocab, 0);
}

fn expectDecode(model: *const Model, ids: []const u32, expected: []const u8) !void {
    var actual: std.ArrayList(u8) = .empty;
    defer actual.deinit(std.testing.allocator);
    try decode(model, ids, &actual);
    try std.testing.expectEqualStrings(expected, actual.items);
}

test "decode removes continuation prefixes and adds word spaces" {
    // Index zero is special: its continuation prefix is retained verbatim.
    var model = try initToy();
    defer model.deinit();
    try expectDecode(&model, &.{ 1, 2 }, "playing");
    try expectDecode(&model, &.{2}, "##ing");
    try expectDecode(&model, &.{ 3, 4 }, "hello world");
}

test "decode applies cleanup independently to each token" {
    // Comma and exclamation cleanup match their leading spaces. The apostrophe
    // remains spaced because cleanup cannot combine the separate can/'/t tokens.
    var model = try initToy();
    defer model.deinit();
    try expectDecode(&model, &.{ 3, 5, 4, 6 }, "hello, world!");
    try expectDecode(&model, &.{ 7, 8, 9 }, "can ' t");
}

test "decode rejects an invalid id before changing output" {
    // An invalid middle id exercises validation rather than partial decoding.
    var model = try initToy();
    defer model.deinit();
    var actual: std.ArrayList(u8) = .empty;
    defer actual.deinit(std.testing.allocator);
    try actual.appendSlice(std.testing.allocator, "keep");
    try std.testing.expectError(
        error.InvalidId,
        decode(&model, &.{ 3, toy_vocab.len, 4 }, &actual),
    );
    try std.testing.expectEqualStrings("keep", actual.items);
}
