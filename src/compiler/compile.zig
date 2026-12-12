const std = @import("std");

const json = @import("json.zig");
const model_module = @import("../model/model.zig");
const index = @import("../model/index.zig");

pub const Model = model_module.Model;
pub const default_unicode_version = model_module.default_unicode_version;

pub const CompileError = error{
    InvalidJson,
    UnsupportedPipeline,
    UnsupportedGrammar,
    DuplicateEntry,
    OutOfMemory,
    InvalidVocab,
    InvalidMerges,
    InvalidAdded,
};

const BuiltData = struct {
    data: model_module.OwnedData,
    bytes_index: *index.BytesToId,

    fn deinit(self: *BuiltData, allocator: std.mem.Allocator) void {
        self.bytes_index.deinit();
        self.data.deinit(allocator);
        self.* = undefined;
    }
};

/// Compiles with the NFC table version shared with the unicode module.
pub fn compileFromJson(
    allocator: std.mem.Allocator,
    source_json: []const u8,
) CompileError!*Model {
    return compile(allocator, source_json, default_unicode_version);
}

/// Parses, validates and constructs an immutable model. `unicode_version` is
/// metadata supplied by the caller so the table pin has one authoritative owner.
pub fn compile(
    allocator: std.mem.Allocator,
    source_json: []const u8,
    unicode_version: [4]u8,
) CompileError!*Model {
    const detection = try json.detect(allocator, source_json);
    return compileDetected(allocator, source_json, unicode_version, detection);
}

/// Uses an engine's prior family detection without rescanning pipeline metadata.
pub fn compileDetected(
    allocator: std.mem.Allocator,
    source_json: []const u8,
    unicode_version: [4]u8,
    detection: json.Detection,
) CompileError!*Model {
    if (detection.family != .bpe_byte_level) return error.UnsupportedPipeline;
    var parsed = try json.parse(allocator, source_json, detection);
    defer parsed.deinit(allocator);
    var built = try buildData(allocator, &parsed, unicode_version);
    errdefer built.deinit(allocator);
    return Model.createOwnedWithBytesIndex(
        allocator,
        built.data,
        built.bytes_index,
    ) catch |err| {
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.DuplicatePair => error.InvalidMerges,
        };
    };
}

fn buildData(
    allocator: std.mem.Allocator,
    parsed: *const json.Parsed,
    unicode_version: [4]u8,
) CompileError!BuiltData {
    if (parsed.vocab.len == 0) return error.InvalidVocab;
    if (parsed.vocab.len > std.math.maxInt(u32)) return error.InvalidVocab;
    if (parsed.merges.len >= index.NONE) return error.InvalidMerges;
    if (parsed.added.len > std.math.maxInt(u32)) return error.InvalidAdded;

    const vocab_count = parsed.vocab.len;
    const entry_indexes = try allocator.alloc(?usize, vocab_count);
    defer allocator.free(entry_indexes);
    @memset(entry_indexes, null);

    var pool_size: usize = 0;
    for (parsed.vocab, 0..) |entry, entry_index| {
        if (entry.id >= vocab_count) return error.InvalidVocab;
        if (entry_indexes[entry.id] != null) return error.DuplicateEntry;
        entry_indexes[entry.id] = entry_index;
        pool_size = std.math.add(usize, pool_size, entry.bytes.len) catch {
            return error.InvalidVocab;
        };
        if (pool_size > std.math.maxInt(u32)) return error.InvalidVocab;
    }

    const vocab_offsets = try allocator.alloc(u32, vocab_count + 1);
    errdefer allocator.free(vocab_offsets);
    const vocab_strings = try allocator.alloc(u8, pool_size);
    errdefer allocator.free(vocab_strings);
    const inline_vocab = try allocator.alloc(u64, vocab_count);
    errdefer allocator.free(inline_vocab);

    var pool_offset: usize = 0;
    for (0..vocab_count) |id| {
        const entry_index = entry_indexes[id] orelse return error.InvalidVocab;
        const bytes = parsed.vocab[entry_index].bytes;
        vocab_offsets[id] = @intCast(pool_offset);
        inline_vocab[id] = model_module.packInlineVocabEntry(bytes);
        @memcpy(vocab_strings[pool_offset..][0..bytes.len], bytes);
        pool_offset += bytes.len;
    }
    vocab_offsets[vocab_count] = @intCast(pool_offset);
    std.debug.assert(pool_offset == pool_size);

    var byte_to_id: [256]u32 = @splat(index.NONE);
    for (0..vocab_count) |id| {
        const bytes = vocabString(vocab_strings, vocab_offsets, @intCast(id));
        if (bytes.len == 1) {
            const byte = bytes[0];
            if (byte_to_id[byte] != index.NONE) return error.DuplicateEntry;
            byte_to_id[byte] = @intCast(id);
        }
    }
    for (0..256) |byte_index| {
        const id = byte_to_id[byte_index];
        if (id == index.NONE) return error.InvalidVocab;
        const bytes = vocabString(vocab_strings, vocab_offsets, id);
        if (bytes.len != 1) return error.InvalidVocab;
        if (bytes[0] != byte_index) return error.InvalidVocab;
        const codepoint = model_module.byte_to_unicode[byte_index];
        if (model_module.canonical_byte_inverse[codepoint] != byte_index) {
            return error.InvalidVocab;
        }
    }

    const bytes_index = index.BytesToId.build(
        allocator,
        vocab_strings,
        vocab_offsets,
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.DuplicateEntry => return error.DuplicateEntry,
    };
    errdefer bytes_index.deinit();

    const merges = try allocator.alloc(model_module.Merge, parsed.merges.len);
    errdefer allocator.free(merges);
    for (parsed.merges, 0..) |merge_text, rank| {
        if (merge_text.left.len == 0) return error.InvalidMerges;
        if (merge_text.right.len == 0) return error.InvalidMerges;
        const left_id = bytes_index.get(merge_text.left) orelse {
            return error.InvalidMerges;
        };
        const right_id = bytes_index.get(merge_text.right) orelse {
            return error.InvalidMerges;
        };
        const result_id = bytes_index.getConcat(merge_text.left, merge_text.right) orelse {
            return error.InvalidMerges;
        };
        const left = vocabString(vocab_strings, vocab_offsets, left_id);
        const right = vocabString(vocab_strings, vocab_offsets, right_id);
        const result = vocabString(vocab_strings, vocab_offsets, result_id);
        if (!index.eqlConcat(result, left, right)) return error.InvalidMerges;
        merges[rank] = .{
            .left_id = left_id,
            .right_id = right_id,
            .result_id = result_id,
        };
    }

    const added = try allocator.alloc(model_module.AddedToken, parsed.added.len);
    var added_initialized: usize = 0;
    errdefer {
        for (added[0..added_initialized]) |added_token| {
            allocator.free(added_token.content);
        }
        allocator.free(added);
    }
    for (parsed.added, 0..) |added_token, added_index| {
        if (added_token.content.len == 0) return error.InvalidAdded;
        if (added_token.id < vocab_count) {
            switch (parsed.grammar) {
                .gpt2_plain_byte_level => {
                    if (added_token.id + 1 != vocab_count) return error.InvalidAdded;
                },
                .deepseek_v4_triple_split => {
                    if (added_token.id >= 3) return error.InvalidAdded;
                },
                .gpt2_split_byte_level, .llama3_split_byte_level => {
                    return error.InvalidAdded;
                },
            }
            const vocabulary_bytes = vocabString(
                vocab_strings,
                vocab_offsets,
                added_token.id,
            );
            if (!std.mem.eql(u8, vocabulary_bytes, added_token.content)) {
                return error.InvalidAdded;
            }
        }
        const content = try allocator.dupe(u8, added_token.content);
        added[added_index] = .{
            .id = added_token.id,
            .content = content,
            .special = added_token.special,
        };
        added_initialized += 1;
    }
    std.sort.pdq(model_module.AddedToken, added, {}, addedIdLessThan);
    for (added, 0..) |added_token, added_index| {
        if (added_index > 0) {
            if (added[added_index - 1].id == added_token.id) {
                return error.InvalidAdded;
            }
        }
    }

    return .{
        .data = .{
            .vocab_strings = vocab_strings,
            .vocab_offsets = vocab_offsets,
            .merges = merges,
            .byte_to_id = byte_to_id,
            .added = added,
            .unicode_version = unicode_version,
            .inline_vocab = inline_vocab,
            .grammar = parsed.grammar,
            .normalizer = parsed.normalizer,
            .ignore_merges = parsed.ignore_merges,
        },
        .bytes_index = bytes_index,
    };
}

fn vocabString(vocab_strings: []const u8, vocab_offsets: []const u32, id: u32) []const u8 {
    std.debug.assert(id + 1 < vocab_offsets.len);
    const start = vocab_offsets[id];
    const end = vocab_offsets[id + 1];
    std.debug.assert(start <= end);
    std.debug.assert(end <= vocab_strings.len);
    return vocab_strings[start..end];
}

fn addedIdLessThan(_: void, left: model_module.AddedToken, right: model_module.AddedToken) bool {
    return left.id < right.id;
}

fn compileFixture(allocator: std.mem.Allocator) !*Model {
    // Fixture tests assume the process cwd is the repository root.
    const source = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "models/qwen35-4b/tokenizer.json",
        allocator,
        .limited(32 * 1024 * 1024),
    );
    defer allocator.free(source);
    return compileFromJson(allocator, source);
}

test "pinned fixture compiles with verified counts and index ground truth" {
    // Compiling the actual 12.8 MiB fixture checks dense ids, every merge
    // concatenation, all byte symbols and the inverse image in one pass.
    const model = try compileFixture(std.testing.allocator);
    defer model.deinit();
    try std.testing.expectEqual(@as(u32, 248044), model.vocab_len);
    try std.testing.expectEqual(@as(u32, 247587), model.merge_len);
    try std.testing.expectEqual(@as(u32, 26), model.added_len);
    try std.testing.expectEqual(@as(u32, 128), model.max_piece_len);
    try std.testing.expectEqual(default_unicode_version, model.unicode_version);
    try std.testing.expect(model.inline_vocab != null);
    const inline_vocab = model.inline_vocab.?;
    try std.testing.expectEqual(@as(usize, model.vocab_len), inline_vocab.len);
    for (inline_vocab, 0..) |word, id| {
        const expected = model_module.packInlineVocabEntry(
            model.vocabString(@intCast(id)),
        );
        try std.testing.expectEqual(expected, word);
    }

    try std.testing.expectEqual(@as(u32, 0), model.pair_rank.rank(220, 220));
    try std.testing.expectEqual(@as(u32, 1), model.pair_rank.rank(256, 256));
    try std.testing.expectEqual(@as(u32, 2), model.pair_rank.rank(72, 77));
    // Ground truth verified against the pinned fixture with jq: merge 7249 is
    // "n i" = (77, 72); the pair (248043, 248043) ("ĤĬ¾Ļ" x "ĤĬ¾Ļ") is absent
    // from the merge list. An earlier draft assumed (77, 72) absent — wrong.
    try std.testing.expectEqual(@as(u32, 7249), model.pair_rank.rank(77, 72));
    try std.testing.expectEqual(index.NONE, model.pair_rank.rank(248043, 248043));
    // DensePairRank is indexed by BYTE VALUES (contract §2.2): merge 0
    // "Ġ Ġ" is byte 32 + byte 32 (whose vocab ids are 220, 220); merge 2
    // "i n" is byte 105 + byte 110. An earlier draft indexed by vocab id —
    // wrong axis.
    try std.testing.expectEqual(@as(u32, 0), model.dense_pair_rank.ranks[32 * 256 + 32]);
    try std.testing.expectEqual(@as(u32, 2), model.dense_pair_rank.ranks[105 * 256 + 110]);
    try std.testing.expect(model.boundary_bitmap.mayMerge(' ', ' '));

    try std.testing.expectEqualStrings(" ", model.vocabString(220));
    try std.testing.expectEqualStrings("  ", model.vocabString(256));
    try std.testing.expectEqualStrings("in", model.vocabString(258));
    try std.testing.expectEqual(@as(u32, 256), model.merges[0].result_id);
    try std.testing.expectEqual(@as(u32, 257), model.merges[1].result_id);
    try std.testing.expectEqual(@as(u32, 258), model.merges[2].result_id);

    // Fixture compilation has already rejected every unmapped vocab character;
    // this exhaustive loop additionally proves the stored inverse is total for
    // every possible byte-level character and every single-byte fixture entry.
    for (0..256) |byte_index| {
        const codepoint = model_module.byte_to_unicode[byte_index];
        try std.testing.expectEqual(@as(u16, @intCast(byte_index)), model.byte_inverse[codepoint]);
        const id = model.byte_to_id[byte_index];
        const bytes = model.vocabString(id);
        try std.testing.expectEqual(@as(usize, 1), bytes.len);
        try std.testing.expectEqual(@as(u8, @intCast(byte_index)), bytes[0]);
    }
    try std.testing.expectEqual(@as(u32, 248044), model.added_by_id[0].id);
    try std.testing.expectEqual(@as(u32, 248069), model.added_by_id[25].id);
}
