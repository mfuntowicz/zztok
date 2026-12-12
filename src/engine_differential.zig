const std = @import("std");
const engine_module = @import("engine.zig");
const image_module = @import("model/image.zig");
const model_module = @import("model/model.zig");

const GoldenRecord = struct {
    input_hex: []const u8,
    ids: []const u32,
    decoded_hex: []const u8,
};

const Category = struct {
    name: []const u8,
    records: usize,
};

const Spec = struct {
    name: []const u8,
    model_path: []const u8,
    golden_directory: []const u8,
    kind: engine_module.Kind,
    grammar: ?model_module.Grammar = null,
    normalizer: ?model_module.Normalizer = null,
    ignore_merges: ?bool = null,
    vocab_len: usize,
    added_len: usize,
    core_records: usize,
    added_records: usize,
    vocab_records: usize = 600,
    pathological_records: usize = 15,
    corpus_records: usize = 40,
    unicode_records: ?usize = null,
};

const qwen_spec = Spec{
    .name = "qwen35-4b",
    .model_path = "models/qwen35-4b/tokenizer.json",
    .golden_directory = "tests/fixtures/golden",
    .kind = .bpe_byte_level,
    .grammar = .gpt2_split_byte_level,
    .normalizer = .nfc,
    .ignore_merges = false,
    .vocab_len = 248044,
    .added_len = 26,
    .core_records = 1314,
    .added_records = 897,
    .vocab_records = 4000,
    .corpus_records = 168,
    .unicode_records = 39,
};

const gpt2_spec = Spec{
    .name = "gpt2",
    .model_path = "vendor/tokbench/data/models/gpt2/tokenizer.json",
    .golden_directory = "tests/fixtures/golden-gpt2",
    .kind = .bpe_byte_level,
    .grammar = .gpt2_plain_byte_level,
    .normalizer = .none,
    .ignore_merges = false,
    .vocab_len = 50257,
    .added_len = 1,
    .core_records = 1336,
    .added_records = 201,
};

const llama_spec = Spec{
    .name = "llama-3",
    .model_path = "vendor/tokbench/data/models/llama-3/tokenizer.json",
    .golden_directory = "tests/fixtures/golden-llama-3",
    .kind = .bpe_byte_level,
    .grammar = .llama3_split_byte_level,
    .normalizer = .none,
    .ignore_merges = true,
    .vocab_len = 128000,
    .added_len = 256,
    .core_records = 1337,
    .added_records = 456,
};

const deepseek_spec = Spec{
    .name = "deepseek-v4",
    .model_path = "vendor/tokbench/data/models/deepseek-v4/tokenizer.json",
    .golden_directory = "tests/fixtures/golden-deepseek-v4",
    .kind = .bpe_byte_level,
    .grammar = .deepseek_v4_triple_split,
    .normalizer = .identity,
    .ignore_merges = false,
    .vocab_len = 128000,
    .added_len = 1283,
    .core_records = 1339,
    .added_records = 1483,
};

const bert_spec = Spec{
    .name = "bert-base-uncased",
    .model_path = "vendor/tokbench/data/models/bert-base-uncased/tokenizer.json",
    .golden_directory = "tests/fixtures/golden-bert-base-uncased",
    .kind = .wordpiece,
    .vocab_len = 30522,
    .added_len = 5,
    .core_records = 1344,
    .added_records = 80,
    .pathological_records = 20,
};

const t5_spec = Spec{
    .name = "t5-base",
    .model_path = "vendor/tokbench/data/models/t5-base/tokenizer.json",
    .golden_directory = "tests/fixtures/golden-t5-base",
    .kind = .unigram_sentencepiece,
    .vocab_len = 32100,
    .added_len = 103,
    .core_records = 1346,
    .added_records = 11742,
    .pathological_records = 20,
};

test "engine differential qwen35-4b" {
    try runGolden(qwen_spec);
}

test "engine differential gpt2" {
    try runGolden(gpt2_spec);
}

test "engine differential llama-3" {
    try runGolden(llama_spec);
}

test "engine differential deepseek-v4" {
    try runGolden(deepseek_spec);
}

test "engine differential bert-base-uncased" {
    try runGolden(bert_spec);
}

test "engine differential t5-base" {
    try runGolden(t5_spec);
}

/// Compiles once, then checks every oracle id and decoded byte through the
/// Engine rather than calling a family module directly. Exact category counts
/// make missing or truncated fixture files hard failures.
fn runGolden(spec: Spec) !void {
    const gpa = std.testing.allocator;
    const source = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        spec.model_path,
        gpa,
        .limited(32 * 1024 * 1024),
    );
    defer gpa.free(source);
    var engine = try engine_module.compile(gpa, source);
    defer engine_module.destroy(&engine);
    try std.testing.expectEqual(spec.kind, engine_module.kind(&engine));
    try std.testing.expectEqual(spec.vocab_len, engine_module.vocabLen(&engine));
    try std.testing.expectEqual(spec.added_len, engine_module.addedLen(&engine));
    switch (engine) {
        .bpe_byte_level => |bpe| {
            try std.testing.expectEqual(spec.grammar.?, bpe.model.grammar);
            try std.testing.expectEqual(spec.normalizer.?, bpe.model.normalizer);
            try std.testing.expectEqual(spec.ignore_merges.?, bpe.model.ignore_merges);
            try verifyIdSpace(bpe.model);
            try verifyImageRoundTrip(bpe.model);
        },
        .wordpiece, .unigram_sentencepiece => {},
    }

    const categories = [_]Category{
        .{ .name = "core_grammar", .records = spec.core_records },
        .{ .name = "added_tokens", .records = spec.added_records },
        .{ .name = "pathological", .records = spec.pathological_records },
        .{ .name = "vocab_sample", .records = spec.vocab_records },
        .{ .name = "corpus_sample", .records = spec.corpus_records },
    };
    for (categories) |category| {
        try runGoldenCategory(&engine, spec, category);
    }
    if (spec.unicode_records) |records| {
        try runGoldenCategory(&engine, spec, .{
            .name = "unicode",
            .records = records,
        });
    }
}

fn verifyIdSpace(model: *const model_module.Model) !void {
    switch (model.grammar) {
        .gpt2_plain_byte_level => {
            const added = model.addedById(50256) orelse return error.MissingAddedAlias;
            try std.testing.expectEqualStrings(model.vocabString(50256), added.content);
        },
        .deepseek_v4_triple_split => {
            for (0..3) |id| {
                const added = model.addedById(@intCast(id)) orelse {
                    return error.MissingAddedAlias;
                };
                try std.testing.expectEqualStrings(model.vocabString(@intCast(id)), added.content);
            }
            try std.testing.expect(model.addedById(128000) != null);
            try std.testing.expect(model.addedById(129279) != null);
            try std.testing.expect(model.addedById(129280) == null);
        },
        .gpt2_split_byte_level, .llama3_split_byte_level => {},
    }
}

fn verifyImageRoundTrip(model: *const model_module.Model) !void {
    const gpa = std.testing.allocator;
    const digest: [32]u8 = @splat(0);
    const bytes = try image_module.serialize(gpa, model, digest);
    defer gpa.free(bytes);
    const loaded = try image_module.loadFromSlice(gpa, bytes);
    defer loaded.deinit();
    try std.testing.expectEqual(model.grammar, loaded.grammar);
    try std.testing.expectEqual(model.normalizer, loaded.normalizer);
    try std.testing.expectEqual(model.ignore_merges, loaded.ignore_merges);
    try std.testing.expectEqual(model.added_len, loaded.added_len);
    const round_trip = try image_module.serialize(gpa, loaded, digest);
    defer gpa.free(round_trip);
    try std.testing.expectEqualSlices(u8, bytes, round_trip);
}

fn runGoldenCategory(
    engine: *engine_module.Engine,
    spec: Spec,
    category: Category,
) !void {
    const gpa = std.testing.allocator;
    const path = try gpa.print("{s}/{s}.jsonl", .{
        spec.golden_directory,
        category.name,
    });
    defer gpa.free(path);
    const contents = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        path,
        gpa,
        .limited(16 * 1024 * 1024),
    );
    defer gpa.free(contents);

    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(gpa);
    var expected_decoded: std.ArrayList(u8) = .empty;
    defer expected_decoded.deinit(gpa);
    var actual_ids: std.ArrayList(u32) = .empty;
    defer actual_ids.deinit(gpa);
    var actual_decoded: std.ArrayList(u8) = .empty;
    defer actual_decoded.deinit(gpa);

    var record_count: usize = 0;
    var lines = std.mem.splitScalar(u8, contents, '\n');
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        var parsed = try std.json.parseFromSlice(
            GoldenRecord,
            gpa,
            line,
            .{ .ignore_unknown_fields = true },
        );
        defer parsed.deinit();

        input.clearRetainingCapacity();
        expected_decoded.clearRetainingCapacity();
        actual_ids.clearRetainingCapacity();
        actual_decoded.clearRetainingCapacity();
        try appendHexDecoded(gpa, parsed.value.input_hex, &input);
        try appendHexDecoded(gpa, parsed.value.decoded_hex, &expected_decoded);
        engine_module.reset(engine);
        try engine_module.encode(engine, input.items, &actual_ids);
        if (!std.mem.eql(u32, parsed.value.ids, actual_ids.items)) {
            std.debug.print(
                "{s}/{s} encode mismatch at record {d}\nexpected={any}\nactual={any}\n",
                .{
                    spec.name,
                    category.name,
                    record_count + 1,
                    parsed.value.ids,
                    actual_ids.items,
                },
            );
            return error.GoldenMismatch;
        }
        const counted = try engine_module.count(engine, input.items);
        try std.testing.expectEqual(actual_ids.items.len, counted);
        try engine_module.decode(engine, actual_ids.items, &actual_decoded);
        if (!std.mem.eql(u8, expected_decoded.items, actual_decoded.items)) {
            std.debug.print("{s}/{s} decode mismatch at record {d}\n", .{
                spec.name,
                category.name,
                record_count + 1,
            });
            return error.GoldenMismatch;
        }
        record_count += 1;
    }
    try std.testing.expectEqual(category.records, record_count);
}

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
