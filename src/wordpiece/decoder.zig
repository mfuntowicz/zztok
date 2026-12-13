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

/// Tokens up to this length are cleaned in fixed stack buffers: the decode
/// path must stay allocation-free per token (the page allocator turns every
/// deinit into a munmap, which dominated bert decode at ~50 us/token).
const stack_token_cap = 512;

fn appendDecodedToken(
    model: *const Model,
    token: []const u8,
    index: usize,
    out: *std.ArrayList(u8),
) !void {
    if (token.len + 1 <= stack_token_cap) {
        try appendDecodedTokenStack(model, token, index, out);
        return;
    }
    try appendDecodedTokenHeap(model, token, index, out);
}

fn appendDecodedTokenStack(
    model: *const Model,
    token: []const u8,
    index: usize,
    out: *std.ArrayList(u8),
) !void {
    var left_buf: [stack_token_cap]u8 = undefined;
    var right_buf: [stack_token_cap]u8 = undefined;

    var left: []u8 = left_buf[0..];
    var left_len: usize = 0;
    if (index == 0) {
        @memcpy(left[0..token.len], token);
        left_len = token.len;
    } else if (std.mem.startsWith(u8, token, "##")) {
        @memcpy(left[0 .. token.len - 2], token[2..]);
        left_len = token.len - 2;
    } else {
        left[0] = ' ';
        @memcpy(left[1 .. token.len + 1], token);
        left_len = token.len + 1;
    }

    // The oracle runs the ordered replacement chain separately on each token,
    // not over the joined output. This distinction affects multi-token phrases.
    // Every rule maps to.len <= from.len, so a buffer of source length always
    // suffices for the replacement output.
    var source: []u8 = left[0..left_len];
    var target: []u8 = right_buf[0..];
    var source_len = left_len;
    for (cleanup_rules) |rule| {
        const written = applyRuleToBuffer(source[0..source_len], rule, target);
        const previous = source;
        source = target;
        target = previous;
        source_len = written;
    }
    try out.appendSlice(model.allocator, source[0..source_len]);
}

fn applyRuleToBuffer(input: []const u8, rule: CleanupRule, out: []u8) usize {
    std.debug.assert(rule.from.len > 0);
    std.debug.assert(rule.to.len <= rule.from.len);
    var index: usize = 0;
    var written: usize = 0;
    while (index < input.len) {
        if (std.mem.startsWith(u8, input[index..], rule.from)) {
            @memcpy(out[written..][0..rule.to.len], rule.to);
            written += rule.to.len;
            index += rule.from.len;
        } else {
            out[written] = input[index];
            written += 1;
            index += 1;
        }
    }
    std.debug.assert(written <= input.len);
    return written;
}

fn appendDecodedTokenHeap(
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

test "oversized token uses the heap fallback with identical output" {
    var long_buf: [600]u8 = undefined;
    @memset(&long_buf, 'x');
    const long_token: []const u8 = &long_buf;
    const vocab = &[_][]const u8{ "[UNK]", long_token, "##y" };
    var model = try model_module.initFromVocab(std.testing.allocator, vocab, 0);
    defer model.deinit();
    var expect_buf: [604]u8 = undefined;
    @memcpy(expect_buf[0..4], "##y ");
    @memcpy(expect_buf[4..604], long_token);
    try expectDecode(&model, &.{1}, long_token);
    try expectDecode(&model, &.{ 2, 1 }, &expect_buf);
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
