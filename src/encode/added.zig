const std = @import("std");
const model = @import("../model/model.zig");
const added_filter = @import("added_filter.zig");

pub const Event = added_filter.Event;
pub const Matcher = added_filter.Matcher(model.AddedToken);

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

test "added matcher candidate filter handles arbitrary initial bytes" {
    // Two ASCII starts and a multibyte UTF-8 start exercise the general table,
    // while prefix and overlap cases pin the unchanged matching policy.
    const tokens = [_]model.AddedToken{
        .{ .id = 2, .content = "｜DSML｜", .special = false },
        .{ .id = 1, .content = "<abcdef>", .special = true },
        .{ .id = 3, .content = "[MASK]", .special = true },
        .{ .id = 4, .content = "<abc>", .special = false },
        .{ .id = 5, .content = "[PAD]", .special = true },
    };
    const text = "x<abcdef><abc>｜DSML｜[MASK][PAD]｜DSML<none>";
    var expected: std.ArrayList(Event) = .empty;
    defer expected.deinit(std.testing.allocator);
    var actual: std.ArrayList(Event) = .empty;
    defer actual.deinit(std.testing.allocator);
    try scan(std.testing.allocator, &tokens, text, &expected);
    var matcher = try Matcher.init(std.testing.allocator, &tokens);
    defer matcher.deinit(std.testing.allocator);
    try matcher.scan(std.testing.allocator, text, &actual);
    try std.testing.expectEqualSlices(Event, expected.items, actual.items);
    try std.testing.expectEqual(@as(usize, 5), actual.items.len);
}

const test_compiler = @import("../compiler/compile.zig");
const test_unigram = @import("../unigram/root.zig");
const test_wordpiece = @import("../wordpiece/root.zig");

const TestGoldenRecord = struct {
    input_hex: []const u8,
};

fn testHexNibble(byte: u8) !u8 {
    if (byte >= '0' and byte <= '9') return byte - '0';
    if (byte >= 'a' and byte <= 'f') return byte - 'a' + 10;
    if (byte >= 'A' and byte <= 'F') return byte - 'A' + 10;
    return error.InvalidFixture;
}

fn testAppendHexDecoded(
    allocator: std.mem.Allocator,
    encoded: []const u8,
    out: *std.ArrayList(u8),
) !void {
    if (encoded.len % 2 != 0) return error.InvalidFixture;
    var index: usize = 0;
    while (index < encoded.len) : (index += 2) {
        const high = try testHexNibble(encoded[index]);
        const low = try testHexNibble(encoded[index + 1]);
        try out.append(allocator, (high << 4) | low);
    }
}

fn testReadSource(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        path,
        allocator,
        .limited(32 * 1024 * 1024),
    );
}

fn testGoldenMatcher(
    tokens: []const model.AddedToken,
    fixture_path: []const u8,
    expected_records: usize,
) !void {
    const allocator = std.testing.allocator;
    const contents = try testReadSource(allocator, fixture_path);
    defer allocator.free(contents);
    var matcher = try Matcher.init(allocator, tokens);
    defer matcher.deinit(allocator);
    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(allocator);
    var expected: std.ArrayList(Event) = .empty;
    defer expected.deinit(allocator);
    var actual: std.ArrayList(Event) = .empty;
    defer actual.deinit(allocator);

    var record_count: usize = 0;
    var lines = std.mem.splitScalar(u8, contents, '\n');
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        var parsed = try std.json.parseFromSlice(
            TestGoldenRecord,
            allocator,
            line,
            .{ .ignore_unknown_fields = true },
        );
        defer parsed.deinit();
        input.clearRetainingCapacity();
        expected.clearRetainingCapacity();
        actual.clearRetainingCapacity();
        try testAppendHexDecoded(allocator, parsed.value.input_hex, &input);
        try scan(allocator, tokens, input.items, &expected);
        try matcher.scan(allocator, input.items, &actual);
        try std.testing.expectEqualSlices(Event, expected.items, actual.items);
        record_count += 1;
    }
    try std.testing.expectEqual(expected_records, record_count);
}

fn testBpeGoldenMatcher(
    model_path: []const u8,
    fixture_path: []const u8,
    expected_records: usize,
) !void {
    const allocator = std.testing.allocator;
    const source = try testReadSource(allocator, model_path);
    defer allocator.free(source);
    const compiled = try test_compiler.compileFromJson(allocator, source);
    defer compiled.deinit();
    try testGoldenMatcher(compiled.added, fixture_path, expected_records);
}

fn testMatcherTokenLessThan(_: void, left: model.AddedToken, right: model.AddedToken) bool {
    if (left.content.len != right.content.len) {
        return left.content.len > right.content.len;
    }
    const order = std.mem.order(u8, left.content, right.content);
    if (order != .eq) return order == .lt;
    return left.id < right.id;
}

test "added matcher differential covers all six golden added-token fixtures" {
    // Both implementations see every oracle input, including all literals,
    // embedded/adjacent/partial forms, and every ordered T5 adjacent pair.
    const allocator = std.testing.allocator;
    try testBpeGoldenMatcher(
        "models/qwen35-4b/tokenizer.json",
        "tests/fixtures/golden/added_tokens.jsonl",
        897,
    );
    try testBpeGoldenMatcher(
        "vendor/tokbench/data/models/gpt2/tokenizer.json",
        "tests/fixtures/golden-gpt2/added_tokens.jsonl",
        201,
    );
    try testBpeGoldenMatcher(
        "vendor/tokbench/data/models/llama-3/tokenizer.json",
        "tests/fixtures/golden-llama-3/added_tokens.jsonl",
        456,
    );
    try testBpeGoldenMatcher(
        "vendor/tokbench/data/models/deepseek-v4/tokenizer.json",
        "tests/fixtures/golden-deepseek-v4/added_tokens.jsonl",
        1483,
    );

    const bert_source = try testReadSource(
        allocator,
        "vendor/tokbench/data/models/bert-base-uncased/tokenizer.json",
    );
    defer allocator.free(bert_source);
    var bert = try test_wordpiece.compileFromJson(allocator, bert_source);
    defer bert.deinit();
    var bert_tokens: [5]model.AddedToken = undefined;
    for (bert.added, 0..) |token, index| {
        bert_tokens[index] = .{
            .id = token.id,
            .content = token.content,
            .special = true,
        };
    }
    try testGoldenMatcher(
        &bert_tokens,
        "tests/fixtures/golden-bert-base-uncased/added_tokens.jsonl",
        80,
    );

    const t5_source = try testReadSource(
        allocator,
        "vendor/tokbench/data/models/t5-base/tokenizer.json",
    );
    defer allocator.free(t5_source);
    var t5 = try test_unigram.compileFromJson(allocator, t5_source);
    defer t5.deinit();
    var t5_tokens: [103]model.AddedToken = undefined;
    for (0..3) |id| {
        t5_tokens[id] = .{
            .id = @intCast(id),
            .content = t5.vocabulary.string(@intCast(id)),
            .special = true,
        };
    }
    for (0..100) |index| {
        const id: u32 = @intCast(32000 + index);
        t5_tokens[index + 3] = .{
            .id = id,
            .content = t5.vocabulary.string(id),
            .special = true,
        };
    }
    std.sort.pdq(model.AddedToken, &t5_tokens, {}, testMatcherTokenLessThan);
    try testGoldenMatcher(
        &t5_tokens,
        "tests/fixtures/golden-t5-base/added_tokens.jsonl",
        11742,
    );
}
