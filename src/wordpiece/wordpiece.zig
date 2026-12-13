const std = @import("std");
const model_module = @import("model.zig");
const normalizer = @import("normalizer.zig");
const pretokenizer = @import("pretokenizer.zig");
const utf8 = @import("utf8.zig");

const Model = model_module.Model;
const AddedToken = model_module.AddedToken;

pub const max_input_chars_per_word: u32 = 100;

/// Encodes with add_special_tokens=false: literal added tokens in the input are
/// still recognized, but TemplateProcessing never inserts CLS or SEP.
pub fn encode(model: *const Model, text: []const u8, out: *std.ArrayList(u32)) !void {
    try utf8.validate(text);
    const allocator = model.allocator;
    var normalized: std.ArrayList(u8) = .empty;
    defer normalized.deinit(allocator);
    var splits: std.ArrayList(pretokenizer.Range) = .empty;
    defer splits.deinit(allocator);

    var gap_start: usize = 0;
    var index: usize = 0;
    while (index < text.len) {
        if (matchAddedAt(model, text, index)) |added_token| {
            if (index > gap_start) {
                try encodeGap(
                    model,
                    text[gap_start..index],
                    &normalized,
                    &splits,
                    out,
                );
            }
            try out.append(allocator, added_token.id);
            index += added_token.content.len;
            gap_start = index;
        } else {
            index += 1;
        }
    }
    if (gap_start < text.len) {
        try encodeGap(model, text[gap_start..], &normalized, &splits, out);
    }
}

fn encodeGap(
    model: *const Model,
    gap: []const u8,
    normalized: *std.ArrayList(u8),
    splits: *std.ArrayList(pretokenizer.Range),
    out: *std.ArrayList(u32),
) !void {
    std.debug.assert(gap.len > 0);
    const allocator = model.allocator;
    normalized.clearRetainingCapacity();
    splits.clearRetainingCapacity();
    // Each raw gap is normalized independently, so NFD and lowercase mappings
    // never cross a literal added-token boundary.
    try normalizer.normalize(allocator, gap, normalized);
    try pretokenizer.split(allocator, normalized.items, splits);
    for (splits.items) |range| {
        std.debug.assert(range.start < range.end);
        std.debug.assert(range.end <= normalized.items.len);
        try encodeWord(model, normalized.items[range.start..range.end], out);
    }
}

fn matchAddedAt(model: *const Model, text: []const u8, index: usize) ?AddedToken {
    std.debug.assert(index < text.len);
    // Every pinned added token starts with '['. Avoid five failed equality
    // calls at each ordinary input byte; exact bytes still authorize a match.
    if (text[index] != '[') return null;
    for (model.added) |added_token| {
        const content = added_token.content;
        if (content.len > text.len - index) continue;
        if (std.mem.eql(u8, content, text[index..][0..content.len])) {
            return added_token;
        }
    }
    return null;
}

fn encodeWord(model: *const Model, word: []const u8, out: *std.ArrayList(u32)) !void {
    std.debug.assert(word.len > 0);
    const allocator = model.allocator;

    var scalar_count: u32 = 0;
    var count_offset: usize = 0;
    while (count_offset < word.len) {
        const decoded = try utf8.decodeAt(word, count_offset);
        count_offset += decoded.len;
        scalar_count += 1;
        if (scalar_count > max_input_chars_per_word) {
            try out.append(allocator, model.unk_id);
            return;
        }
    }

    const first_new_id = out.items.len;
    var start: usize = 0;
    var piece_count: u32 = 0;
    while (start < word.len) {
        std.debug.assert(piece_count < max_input_chars_per_word);
        var end: usize = word.len;
        var attempts: u32 = 0;
        var matched_id: ?u32 = null;

        while (end > start) {
            std.debug.assert(attempts < max_input_chars_per_word);
            const candidate = word[start..end];
            const candidate_id = if (start == 0)
                model.lookupBase(candidate)
            else
                model.lookupContinuation(candidate);
            if (candidate_id) |id| {
                matched_id = id;
                break;
            }
            end = previousScalarStart(word, start, end);
            attempts += 1;
        }

        if (matched_id) |id| {
            try out.append(allocator, id);
            start = end;
            piece_count += 1;
        } else {
            // Roll back every tentative piece from this word. OOV is atomic,
            // even when a valid prefix had already produced ids.
            out.items.len = first_new_id;
            try out.append(allocator, model.unk_id);
            return;
        }
    }
    std.debug.assert(piece_count <= scalar_count);
}

fn previousScalarStart(text: []const u8, start: usize, end: usize) usize {
    std.debug.assert(start < end);
    std.debug.assert(end <= text.len);
    var previous = end - 1;
    var steps: u8 = 0;
    while (previous > start and (text[previous] & 0xC0) == 0x80) {
        previous -= 1;
        steps += 1;
        std.debug.assert(steps < 4);
    }
    std.debug.assert((text[previous] & 0xC0) != 0x80);
    return previous;
}

const toy_vocab = [_][]const u8{
    "[UNK]", // 0
    "play", // 1
    "##ing", // 2
    "playing", // 3
    "hello", // 4
    "world", // 5
    "aaa", // 6
    "##aa", // 7
    "##a", // 8
    "x", // 9
    "##y", // 10
    "##z", // 11
    "é", // 12
    "##é", // 13
};

fn initToy() !Model {
    return model_module.initFromVocab(std.testing.allocator, &toy_vocab, 0);
}

fn expectEncode(model: *const Model, text: []const u8, expected: []const u32) !void {
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    try encode(model, text, &actual);
    try std.testing.expectEqualSlices(u32, expected, actual.items);
}

test "WordPiece uses longest match and continuation chains" {
    // A complete base token wins over a shorter base-plus-continuation path.
    var model = try initToy();
    defer model.deinit();
    try expectEncode(&model, "playing", &.{3});
    try expectEncode(&model, "play", &.{1});
    try expectEncode(&model, "xyz", &.{ 9, 10, 11 });
    try expectEncode(&model, "hello world", &.{ 4, 5 });

    const pieces_vocab = [_][]const u8{ "[UNK]", "play", "##ing" };
    var pieces_model = try model_module.initFromVocab(
        std.testing.allocator,
        &pieces_vocab,
        0,
    );
    defer pieces_model.deinit();
    try expectEncode(&pieces_model, "playing", &.{ 1, 2 });
}

test "WordPiece enforces the 100-scalar boundary before matching" {
    // The 99/100/101 cases distinguish the overflow rule from UTF-8 byte length.
    var model = try initToy();
    defer model.deinit();
    var input: [101]u8 = undefined;
    @memset(&input, 'a');

    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(std.testing.allocator);
    try expected.append(std.testing.allocator, 6);
    for (0..48) |_| try expected.append(std.testing.allocator, 7);
    try expectEncode(&model, input[0..99], expected.items);

    try expected.append(std.testing.allocator, 8);
    try expectEncode(&model, input[0..100], expected.items);
    try expectEncode(&model, input[0..101], &.{0});
}

test "WordPiece counts scalars rather than UTF-8 bytes" {
    // One hundred two-byte scalars are accepted; the 101st triggers overflow.
    var model = try initToy();
    defer model.deinit();
    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(std.testing.allocator);
    for (0..101) |_| try input.appendSlice(std.testing.allocator, "é");

    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    try encodeWord(&model, input.items[0..200], &actual);
    try std.testing.expectEqual(@as(usize, 100), actual.items.len);
    try std.testing.expectEqual(@as(u32, 12), actual.items[0]);
    for (actual.items[1..]) |id| try std.testing.expectEqual(@as(u32, 13), id);

    actual.clearRetainingCapacity();
    try encodeWord(&model, input.items[0..202], &actual);
    try std.testing.expectEqualSlices(u32, &.{0}, actual.items);
}

test "WordPiece OOV rolls back every tentative piece" {
    // The known hello prefix must not survive an unknown scalar later in the word.
    var model = try initToy();
    defer model.deinit();
    try expectEncode(&model, "hello\u{1F916}world", &.{0});
    try expectEncode(&model, "\u{1F916}", &.{0});
    try expectEncode(&model, "hello \u{1F916}", &.{ 4, 0 });

    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    try actual.append(std.testing.allocator, 777);
    try encode(&model, "\u{1F916}", &actual);
    try std.testing.expectEqualSlices(u32, &.{ 777, 0 }, actual.items);
}

test "encode rejects invalid UTF-8 without appending ids" {
    // Invalid bytes are outside the oracle's input domain and fail closed natively.
    var model = try initToy();
    defer model.deinit();
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    try actual.append(std.testing.allocator, 777);
    try std.testing.expectError(error.InvalidUtf8, encode(&model, "\xff", &actual));
    try std.testing.expectEqualSlices(u32, &.{777}, actual.items);
}
