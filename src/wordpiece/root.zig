const std = @import("std");
const model_module = @import("model.zig");
const wordpiece = @import("wordpiece.zig");
const decoder = @import("decoder.zig");
const normalizer = @import("normalizer.zig");
const nfd = @import("nfd.zig");
const nfd_tables = @import("nfd_tables.zig");
const pretokenizer = @import("pretokenizer.zig");
const pipeline = @import("pipeline.zig");
const unicode_tables = @import("unicode_tables.zig");
const utf8 = @import("utf8.zig");

pub const Model = model_module.Model;
pub const AddedToken = model_module.AddedToken;
pub const CompileError = model_module.CompileError;

pub fn compileFromJson(
    allocator: std.mem.Allocator,
    json: []const u8,
) CompileError!Model {
    return model_module.compileFromJson(allocator, json);
}

pub fn deinit(model: *Model) void {
    model.deinit();
}

/// Adds ids with tokbench's add_special_tokens=false policy.
pub fn encode(model: *const Model, text: []const u8, out: *std.ArrayList(u32)) !void {
    return wordpiece.encode(model, text, out);
}

/// Adds raw decoded bytes with tokbench's skip_special_tokens=false policy.
pub fn decode(model: *const Model, ids: []const u32, out: *std.ArrayList(u8)) !void {
    return decoder.decode(model, ids, out);
}

const tokenizer_path = "vendor/tokbench/data/models/bert-base-uncased/tokenizer.json";

fn compileFixture(allocator: std.mem.Allocator) !Model {
    // Fixture tests assume the process cwd is the repository root.
    const source = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        tokenizer_path,
        allocator,
        .limited(2 * 1024 * 1024),
    );
    defer allocator.free(source);
    return compileFromJson(allocator, source);
}

test "pinned tokenizer compiles with dense aliases and no legacy model type" {
    // The actual fixture proves the legacy untagged WordPiece shape is accepted,
    // while exact key-set validation keeps every other pipeline fail-closed.
    var model = try compileFixture(std.testing.allocator);
    defer model.deinit();
    try std.testing.expectEqual(@as(u32, 30522), model.vocab_len);
    try std.testing.expectEqual(@as(u32, 100), model.unk_id);
    try std.testing.expectEqualStrings("[PAD]", model.vocabString(0));
    try std.testing.expectEqualStrings("[UNK]", model.vocabString(100));
    try std.testing.expectEqualStrings("[CLS]", model.vocabString(101));
    try std.testing.expectEqualStrings("[SEP]", model.vocabString(102));
    try std.testing.expectEqualStrings("[MASK]", model.vocabString(103));
    try std.testing.expectEqual(@as(usize, 5), model.added.len);
}

fn expectFixtureMutationRejected(
    needle: []const u8,
    replacement: []const u8,
) !void {
    const allocator = std.testing.allocator;
    const source = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        tokenizer_path,
        allocator,
        .limited(2 * 1024 * 1024),
    );
    defer allocator.free(source);
    if (needle.len != replacement.len) return error.InvalidTestMutation;
    const position = std.mem.indexOf(u8, source, needle) orelse {
        return error.InvalidTestMutation;
    };
    const mutated = try allocator.dupe(u8, source);
    defer allocator.free(mutated);
    @memcpy(mutated[position..][0..replacement.len], replacement);
    try std.testing.expectError(
        error.UnsupportedPipeline,
        compileFromJson(allocator, mutated),
    );
}

test "compile rejects mutations in every pinned pipeline stage" {
    // Same-length mutations preserve every unrelated byte of the pinned JSON.
    try expectFixtureMutationRejected(
        "\"type\":\"BertNormalizer\"",
        "\"type\":\"XertNormalizer\"",
    );
    try expectFixtureMutationRejected("\"clean_text\":true", "\"clean_text\":null");
    try expectFixtureMutationRejected(
        "\"strip_accents\":null",
        "\"strip_accents\":true",
    );
    try expectFixtureMutationRejected("\"content\":\"[PAD]\"", "\"content\":\"[pad]\"");
    try expectFixtureMutationRejected(
        "\"max_input_chars_per_word\":100",
        "\"max_input_chars_per_word\":101",
    );
    try expectFixtureMutationRejected(
        "\"type\":\"TemplateProcessing\"",
        "\"type\":\"XemplateProcessing\"",
    );
    try expectFixtureMutationRejected("\"cleanup\":true", "\"cleanup\":null");
}

test "compile distinguishes malformed JSON from an unsupported pipeline" {
    try std.testing.expectError(
        error.InvalidJson,
        compileFromJson(std.testing.allocator, "{"),
    );
    try std.testing.expectError(
        error.UnsupportedPipeline,
        compileFromJson(std.testing.allocator, "{}"),
    );
}

test "encode suppresses the template but decode includes literal specials" {
    // Tokbench disables automatic template insertion, not raw added-token matching.
    var model = try compileFixture(std.testing.allocator);
    defer model.deinit();
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(std.testing.allocator);
    try encode(&model, "[CLS]hello[SEP]", &ids);
    try std.testing.expectEqualSlices(u32, &.{ 101, 7592, 102 }, ids.items);

    var decoded: std.ArrayList(u8) = .empty;
    defer decoded.deinit(std.testing.allocator);
    try decode(&model, &.{ 0, 100, 101, 102, 103 }, &decoded);
    try std.testing.expectEqualStrings(
        "[PAD] [UNK] [CLS] [SEP] [MASK]",
        decoded.items,
    );

    decoded.clearRetainingCapacity();
    try decoded.appendSlice(std.testing.allocator, "keep");
    try std.testing.expectError(error.InvalidId, decode(&model, &.{30522}, &decoded));
    try std.testing.expectEqualStrings("keep", decoded.items);
}

const GoldenRecord = struct {
    input_hex: []const u8,
    ids: []const u32,
    decoded_hex: []const u8,
};

fn appendHexDecoded(
    allocator: std.mem.Allocator,
    hex: []const u8,
    out: *std.ArrayList(u8),
) !void {
    if (hex.len % 2 != 0) return error.InvalidFixture;
    try out.ensureUnusedCapacity(allocator, hex.len / 2);
    var index: usize = 0;
    while (index < hex.len) : (index += 2) {
        const high = try hexNibble(hex[index]);
        const low = try hexNibble(hex[index + 1]);
        out.appendAssumeCapacity((high << 4) | low);
    }
}

fn hexNibble(byte: u8) !u8 {
    if (byte >= '0') {
        if (byte <= '9') return byte - '0';
    }
    if (byte >= 'a') {
        if (byte <= 'f') return byte - 'a' + 10;
    }
    if (byte >= 'A') {
        if (byte <= 'F') return byte - 'A' + 10;
    }
    return error.InvalidFixture;
}

test "all golden categories match encode ids and decoded bytes exactly" {
    // Every category is named with its authoritative count: missing files and
    // truncated files fail loudly. Decode is checked for every record, which is
    // stronger than the required decoded_hex sample round-trip.
    var model = try compileFixture(std.testing.allocator);
    defer model.deinit();
    const categories = [_]struct {
        path: []const u8,
        records: usize,
    }{
        .{
            .path = "tests/fixtures/golden-bert-base-uncased/core_grammar.jsonl",
            .records = 1344,
        },
        .{
            .path = "tests/fixtures/golden-bert-base-uncased/added_tokens.jsonl",
            .records = 80,
        },
        .{
            .path = "tests/fixtures/golden-bert-base-uncased/pathological.jsonl",
            .records = 20,
        },
        .{
            .path = "tests/fixtures/golden-bert-base-uncased/vocab_sample.jsonl",
            .records = 600,
        },
        .{
            .path = "tests/fixtures/golden-bert-base-uncased/corpus_sample.jsonl",
            .records = 40,
        },
    };

    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(std.testing.allocator);
    var expected_decoded: std.ArrayList(u8) = .empty;
    defer expected_decoded.deinit(std.testing.allocator);
    var actual_ids: std.ArrayList(u32) = .empty;
    defer actual_ids.deinit(std.testing.allocator);
    var actual_decoded: std.ArrayList(u8) = .empty;
    defer actual_decoded.deinit(std.testing.allocator);

    for (categories) |category| {
        const contents = try std.Io.Dir.cwd().readFileAlloc(
            std.testing.io,
            category.path,
            std.testing.allocator,
            .limited(4 * 1024 * 1024),
        );
        defer std.testing.allocator.free(contents);
        var record_count: usize = 0;
        var lines = std.mem.splitScalar(u8, contents, '\n');
        while (lines.next()) |line| {
            if (line.len == 0) continue;
            var parsed = try std.json.parseFromSlice(
                GoldenRecord,
                std.testing.allocator,
                line,
                .{ .ignore_unknown_fields = true },
            );
            defer parsed.deinit();

            input.clearRetainingCapacity();
            expected_decoded.clearRetainingCapacity();
            actual_ids.clearRetainingCapacity();
            actual_decoded.clearRetainingCapacity();
            try appendHexDecoded(std.testing.allocator, parsed.value.input_hex, &input);
            try appendHexDecoded(
                std.testing.allocator,
                parsed.value.decoded_hex,
                &expected_decoded,
            );
            try encode(&model, input.items, &actual_ids);
            try std.testing.expectEqualSlices(u32, parsed.value.ids, actual_ids.items);
            try decode(&model, actual_ids.items, &actual_decoded);
            try std.testing.expectEqualSlices(u8, expected_decoded.items, actual_decoded.items);
            record_count += 1;
        }
        try std.testing.expectEqual(category.records, record_count);
    }
}

test {
    _ = &model_module;
    _ = &wordpiece;
    _ = &decoder;
    _ = &normalizer;
    _ = &nfd;
    _ = &nfd_tables;
    _ = &pretokenizer;
    _ = &pipeline;
    _ = &unicode_tables;
    _ = &utf8;
}
