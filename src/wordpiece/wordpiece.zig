const std = @import("std");
const fusion = @import("fusion.zig");
const linmaxmatch = @import("linmaxmatch.zig");
const model_module = @import("model.zig");
const normalizer = @import("normalizer.zig");
const pretokenizer = @import("pretokenizer.zig");
const resolved = @import("resolved.zig");
const utf8 = @import("utf8.zig");

const Model = model_module.Model;
const AddedToken = model_module.AddedToken;

pub const max_input_chars_per_word: u32 = model_module.max_input_chars_per_word;

// Every pinned added token shares this byte, making it a cheap candidate key.
const added_token_prefix: u8 = '[';

/// Encodes with add_special_tokens=false: literal added tokens in the input are
/// still recognized, but TemplateProcessing never inserts CLS or SEP.
pub fn encode(model: *const Model, text: []const u8, out: *std.ArrayList(u32)) !void {
    if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;
    const allocator = model.allocator;

    // Model.added is runtime data despite its pinned defaults. Retain the generic
    // scanner for non-bracket tokens instead of silently skipping their matches.
    if (!addedTokensSupportBracketScan(model)) {
        try encodeGenericAddedScan(model, text, out);
        return;
    }

    var gap_start: usize = 0;
    var search: usize = 0;
    while (std.mem.indexOfScalar(u8, text[search..], added_token_prefix)) |offset| {
        const index = search + offset;
        const added_token = matchAddedAt(model, text, index) orelse {
            // A failed candidate remains in the gap; only the search resumes after it.
            search = index + 1;
            continue;
        };
        std.debug.assert(gap_start <= index);
        std.debug.assert(added_token.content.len > 0);
        std.debug.assert(added_token.content[0] == added_token_prefix);
        if (index > gap_start) {
            try encodeGap(model, text[gap_start..index], out, true);
        }
        try out.append(allocator, added_token.id);
        search = index + added_token.content.len;
        // '[' begins at a scalar boundary. A custom matcher ending within
        // a scalar must still fail before consuming an ill-formed gap.
        if (search < text.len and text[search] & 0xc0 == 0x80) return error.InvalidUtf8;
        gap_start = search;
    }
    if (gap_start < text.len) {
        try encodeGap(model, text[gap_start..], out, true);
    }
}

fn addedTokensSupportBracketScan(model: *const Model) bool {
    for (model.added) |added_token| {
        if (added_token.content.len == 0) return false;
        if (added_token.content[0] != added_token_prefix) return false;
    }
    return true;
}

fn encodeGenericAddedScan(
    model: *const Model,
    text: []const u8,
    out: *std.ArrayList(u32),
) !void {
    const allocator = model.allocator;
    var gap_start: usize = 0;
    var index: usize = 0;
    while (index < text.len) {
        if (matchAddedAt(model, text, index)) |added_token| {
            if (index > gap_start) {
                try encodeGap(model, text[gap_start..index], out, false);
            }
            try out.append(allocator, added_token.id);
            index += added_token.content.len;
            gap_start = index;
        } else {
            index += 1;
        }
    }
    if (gap_start < text.len) {
        try encodeGap(model, text[gap_start..], out, false);
    }
}

const ProductionWordSink = struct {
    model: *const Model,
    out: *std.ArrayList(u32),

    pub fn emitWord(
        self: *ProductionWordSink,
        bytes: []const u8,
        scalar_count: usize,
    ) !void {
        std.debug.assert(scalar_count <= @as(usize, max_input_chars_per_word));
        const piece_count = try matchKnownWithinLimit(self.model, bytes, self.out);
        std.debug.assert(piece_count <= @as(u32, @intCast(scalar_count)));
    }

    pub fn emitOverLimit(self: *ProductionWordSink) !void {
        try self.out.append(self.model.allocator, self.model.unk_id);
    }
};

fn encodeGap(model: *const Model, gap: []const u8, out: *std.ArrayList(u32), comptime validated: bool) !void {
    std.debug.assert(gap.len > 0);
    const output_checkpoint = out.items.len;
    var sink = ProductionWordSink{ .model = model, .out = out };
    var encoder: fusion.Encoder(ProductionWordSink) = .{ .sink = &sink };
    const result = if (comptime validated) encoder.encodeValidatedGap(gap) else encoder.encodeGap(gap);
    result catch |err| {
        if (err != error.UnsupportedFusion) return err;

        // A future pinned-table exception uses the exact generic pipeline. Any
        // speculative ids from the fused attempt are rolled back first.
        out.items.len = output_checkpoint;
        const allocator = model.allocator;
        var normalized: std.ArrayList(u8) = .empty;
        defer normalized.deinit(allocator);
        var splits: std.ArrayList(pretokenizer.Range) = .empty;
        defer splits.deinit(allocator);
        try encodeGapMaterialized(model, gap, &normalized, &splits, out);
    };
}

/// Retains the materialized normalize/split/encodeWord pipeline as the generic
/// fallback and as the independent reference for normalized-word differentials.
fn encodeGapMaterialized(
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

    // Normalization and scalar-aligned pretoken ranges guarantee valid UTF-8.
    // Every scalar uses at least one byte, so a short byte string cannot exceed
    // the scalar limit and needs no decode pass. Longer strings still require
    // exact counting: 100 two-byte scalars are legal despite occupying 200 bytes.
    var scalar_count: u32 = max_input_chars_per_word;
    if (word.len <= max_input_chars_per_word) {
        scalar_count = @intCast(word.len);
    } else {
        scalar_count = 0;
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
    }

    const piece_count = try matchKnownWithinLimit(model, word, out);
    // For the B6 fast path scalar_count is the byte-length upper bound; on the
    // exact-count path it is the true scalar count. Both bound the id count.
    std.debug.assert(piece_count <= scalar_count);
}

/// Matches a word whose normalized scalar count is already known to be within
/// B6. The fused front end calls this directly and never re-decodes its bounded
/// multibyte word merely to reconstruct that count.
fn matchKnownWithinLimit(
    model: *const Model,
    word: []const u8,
    out: *std.ArrayList(u32),
) !u32 {
    std.debug.assert(word.len > 0);
    if (model.multibyte_table) |*table| {
        std.debug.assert(model.wp_stride > 1);
        std.debug.assert(model.wp_kernel != .reverse_ac);
        const resolved_table: ?*const resolved.Table = if (model.resolved_table) |*current|
            current
        else
            null;
        return table.encode(
            &model.automaton,
            resolved_table,
            model.allocator,
            word,
            model.unk_id,
            out,
            model.multibyte_policy,
            null,
        );
    }
    return switch (model.wp_kernel) {
        .current => model.automaton.encode(model.allocator, word, model.unk_id, out),
        .resolved => if (model.resolved_table) |*table|
            table.encode(
                &model.automaton,
                model.allocator,
                word,
                model.unk_id,
                out,
                null,
            )
        else
            unreachable,
        .reverse_ac => if (model.reverse_table) |*table|
            table.encode(
                model.allocator,
                word,
                model.unk_id,
                out,
                model.reverse_mode,
                model.reverse_scratch,
            )
        else
            unreachable,
    };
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

fn referencePreviousScalarStart(text: []const u8, start: usize, end: usize) usize {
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

fn encodeWordReference(
    model: *const Model,
    word: []const u8,
    out: *std.ArrayList(u32),
) !void {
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
            end = referencePreviousScalarStart(word, start, end);
            attempts += 1;
        }

        if (matched_id) |id| {
            try out.append(allocator, id);
            start = end;
            piece_count += 1;
        } else {
            out.items.len = first_new_id;
            try out.append(allocator, model.unk_id);
            return;
        }
    }
    std.debug.assert(piece_count <= scalar_count);
}

fn encodeGapReference(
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
    try normalizer.normalize(allocator, gap, normalized);
    try pretokenizer.split(allocator, normalized.items, splits);
    for (splits.items) |range| {
        try encodeWordReference(model, normalized.items[range.start..range.end], out);
    }
}

fn scanAddedTokensReference(
    model: *const Model,
    text: []const u8,
    out: *std.ArrayList(u32),
) !void {
    try utf8.validate(text);
    const allocator = model.allocator;
    var normalized: std.ArrayList(u8) = .empty;
    defer normalized.deinit(allocator);
    var splits: std.ArrayList(pretokenizer.Range) = .empty;
    defer splits.deinit(allocator);

    // Keep both the byte-at-a-time scanner and the suffix-probe encoder as an
    // independent reference for every optimized added-token differential.
    var gap_start: usize = 0;
    var index: usize = 0;
    while (index < text.len) {
        if (matchAddedAt(model, text, index)) |added_token| {
            if (index > gap_start) {
                try encodeGapReference(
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
        try encodeGapReference(model, text[gap_start..], &normalized, &splits, out);
    }
}

fn expectAddedScanMatchesReference(model: *const Model, text: []const u8) !void {
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(std.testing.allocator);

    const reference_result = scanAddedTokensReference(model, text, &expected);
    encode(model, text, &actual) catch |actual_error| {
        try std.testing.expectError(actual_error, reference_result);
        try std.testing.expectEqualSlices(u32, expected.items, actual.items);
        return;
    };
    try reference_result;
    try std.testing.expectEqualSlices(u32, expected.items, actual.items);
}

fn expectEncode(model: *const Model, text: []const u8, expected: []const u32) !void {
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    try encode(model, text, &actual);
    try std.testing.expectEqualSlices(u32, expected, actual.items);
}

fn expectWordMatchesReference(model: *const Model, word: []const u8) !void {
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(std.testing.allocator);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    try expected.append(std.testing.allocator, 777);
    try actual.append(std.testing.allocator, 777);
    try encodeWordReference(model, word, &expected);
    try encodeWord(model, word, &actual);
    try std.testing.expectEqualSlices(u32, expected.items, actual.items);
}

test "LinMaxMatch matches every sampled entry prefix and suffix" {
    // Scalar-boundary substrings cover all prefixes, all suffixes, and their
    // combinations without handing malformed UTF-8 to the trusted word kernel.
    var model = try initToy();
    defer model.deinit();
    const samples = [_][]const u8{ "play", "playing", "##ing", "hello", "é", "##é", "aaa" };
    for (samples) |sample| {
        var boundaries: [16]usize = undefined;
        var boundary_count: usize = 1;
        boundaries[0] = 0;
        var offset: usize = 0;
        while (offset < sample.len) {
            const decoded = try utf8.decodeAt(sample, offset);
            offset += decoded.len;
            boundaries[boundary_count] = offset;
            boundary_count += 1;
        }
        for (0..boundary_count - 1) |start_index| {
            for (start_index + 1..boundary_count) |end_index| {
                try expectWordMatchesReference(
                    &model,
                    sample[boundaries[start_index]..boundaries[end_index]],
                );
            }
        }
    }
    for (toy_vocab) |entry| try expectWordMatchesReference(&model, entry);
}

test "LinMaxMatch matches randomized multibyte Unicode words" {
    // The alphabet mixes known fragments, brackets, suffix markers, accents,
    // combining marks, CJK, and four-byte scalars to exercise atomic failure.
    var model = try initToy();
    defer model.deinit();
    const scalars = [_]u21{
        'a', 'b', 'c', 'd',    'x',    'y',    'z',    'p',     'l', 'i', 'n', 'g',
        '#', '[', ']', 0x00e9, 0x0301, 0x4f60, 0x597d, 0x1f916,
    };
    var word: std.ArrayList(u8) = .empty;
    defer word.deinit(std.testing.allocator);
    var prng = std.Random.DefaultPrng.init(0x11aa_2026_12_13);
    const random = prng.random();
    for (0..512) |_| {
        word.clearRetainingCapacity();
        const scalar_count = random.uintLessThan(usize, 24) + 1;
        for (0..scalar_count) |_| {
            const scalar = scalars[random.uintLessThan(usize, scalars.len)];
            try utf8.append(std.testing.allocator, scalar, &word);
        }
        try expectWordMatchesReference(&model, word.items);
    }
}

test "LinMaxMatch bare suffix marker preserves original greedy corner cases" {
    var model = try initToy();
    defer model.deinit();
    try expectWordMatchesReference(&model, "##");

    const literal_vocab = [_][]const u8{ "[UNK]", "##" };
    var literal_model = try model_module.initFromVocab(
        std.testing.allocator,
        &literal_vocab,
        0,
    );
    defer literal_model.deinit();
    try expectWordMatchesReference(&literal_model, "##");
    try expectWordMatchesReference(&literal_model, "#");
    try expectWordMatchesReference(&literal_model, "##x");
    // Direct encodeWord emits literal id 1. Full encode isolates each '#'
    // punctuation scalar first, so each one-scalar pretoken is independently UNK.
    try expectEncode(&literal_model, "##", &.{ 0, 0 });
    try expectAddedScanMatchesReference(&literal_model, "##");

    const split_vocab = [_][]const u8{ "[UNK]", "#", "###" };
    var split_model = try model_module.initFromVocab(
        std.testing.allocator,
        &split_vocab,
        0,
    );
    defer split_model.deinit();
    try expectWordMatchesReference(&split_model, "##");
    try expectWordMatchesReference(&split_model, "#");
    try expectWordMatchesReference(&split_model, "##x");
    // The direct greedy split is "#" + "###" (ids 1, 2). At pipeline level the
    // two isolated '#' pretokens instead use the same base entry independently.
    try expectEncode(&split_model, "##", &.{ 1, 1 });
    try expectAddedScanMatchesReference(&split_model, "##");

    const marker_vocab = [_][]const u8{ "[UNK]", "##", "##x", "a", "####" };
    var marker_model = try model_module.initFromVocab(
        std.testing.allocator,
        &marker_vocab,
        0,
    );
    defer marker_model.deinit();
    const marker_inputs = [_][]const u8{ "##", "#", "##x", "a##", "a##x" };
    for (marker_inputs) |input| try expectWordMatchesReference(&marker_model, input);

    // A valid prefix followed by an unmatchable literal marker must still roll
    // back the whole word rather than leaking that prefix into the output.
    try expectWordMatchesReference(&model, "play##");
}

test "LinMaxMatch scalar-limit differentials include multibyte byte overflow" {
    // Each case crosses the byte threshold before the scalar threshold. The old
    // loop is authoritative for 99/100/101 scalars and rollback after prefix ids.
    var model = try initToy();
    defer model.deinit();
    var ascii: [101]u8 = undefined;
    @memset(&ascii, 'a');
    try expectWordMatchesReference(&model, ascii[0..99]);
    try expectWordMatchesReference(&model, ascii[0..100]);
    try expectWordMatchesReference(&model, ascii[0..101]);

    var unicode: std.ArrayList(u8) = .empty;
    defer unicode.deinit(std.testing.allocator);
    for (0..101) |_| try unicode.appendSlice(std.testing.allocator, "é");
    try expectWordMatchesReference(&model, unicode.items[0..198]);
    try expectWordMatchesReference(&model, unicode.items[0..200]);
    try expectWordMatchesReference(&model, unicode.items[0..202]);

    try expectWordMatchesReference(&model, "play\u{1F916}ing");
    try expectWordMatchesReference(&model, "xy\u{1F916}z");
}

test "resolved kernel preserves Unicode scalar-limit boundaries" {
    var model = try initToy();
    defer model.deinit();
    const allocator = std.testing.allocator;
    var profile = try resolved.Profile.collectExhaustive(allocator, &model.automaton);
    defer profile.deinit(allocator);
    model.resolved_table = try resolved.Table.build(
        allocator,
        &model.automaton,
        &profile,
        .exceptions,
        1024 * 1024,
    );
    model.wp_kernel = .resolved;
    var unicode: std.ArrayList(u8) = .empty;
    defer unicode.deinit(allocator);
    for (0..101) |_| try unicode.appendSlice(allocator, "\u{1F916}");
    try expectWordMatchesReference(&model, unicode.items[0..396]);
    try expectWordMatchesReference(&model, unicode.items[0..400]);
    try expectWordMatchesReference(&model, unicode.items[0..404]);
}

test "LinMaxMatch failure-pop instrumentation covers vocabulary and English corpus" {
    // PopStats is explicit caller state, so this measurement never mutates the
    // immutable automaton and the production build compiles the observer away.
    const allocator = std.testing.allocator;
    const source = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "vendor/tokbench/data/models/bert-base-uncased/tokenizer.json",
        allocator,
        .limited(2 * 1024 * 1024),
    );
    defer allocator.free(source);
    var model = try model_module.compileFromJson(allocator, source);
    defer model.deinit();
    const english = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "fixtures/english.txt",
        allocator,
        .limited(8 * 1024 * 1024),
    );
    defer allocator.free(english);

    var vocabulary_stats: linmaxmatch.PopStats = .{};
    var corpus_stats: linmaxmatch.PopStats = .{};
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(allocator);
    for (0..model.vocab_len) |id| {
        ids.clearRetainingCapacity();
        _ = try model.automaton.encodeWithStats(
            allocator,
            model.vocabString(@intCast(id)),
            model.unk_id,
            &ids,
            &vocabulary_stats,
        );
    }

    var normalized: std.ArrayList(u8) = .empty;
    defer normalized.deinit(allocator);
    var splits: std.ArrayList(pretokenizer.Range) = .empty;
    defer splits.deinit(allocator);
    try normalizer.normalize(allocator, english, &normalized);
    try pretokenizer.split(allocator, normalized.items, &splits);
    for (splits.items) |range| {
        ids.clearRetainingCapacity();
        _ = try model.automaton.encodeWithStats(
            allocator,
            normalized.items[range.start..range.end],
            model.unk_id,
            &ids,
            &corpus_stats,
        );
    }
    vocabulary_stats.print("bert-base-uncased vocabulary");
    corpus_stats.print("fixtures/english.txt");
    try std.testing.expect(vocabulary_stats.transitions > 0);
    try std.testing.expect(corpus_stats.transitions > 0);
}

test "LinMaxMatch added-token bracket candidates match suffix-probe reference" {
    // False '[' candidates stay in normalized gaps, while literal added tokens
    // split those gaps; both paths must agree with the independent old encoder.
    var model = try initToy();
    defer model.deinit();
    const inputs = [_][]const u8{
        "[",
        "[[",
        "[CL",
        "[CLS",
        "[garbage",
        "x[CLS]y",
        "play[MASK]ing",
        "[SEP]xy[",
        "[UNK",
        "é[é",
    };
    for (inputs) |input| try expectAddedScanMatchesReference(&model, input);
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

test "WordPiece bracket scanner matches the per-byte reference on boundaries" {
    // Full id-stream comparison covers matches, false candidates, and raw gap edges.
    var model = try initToy();
    defer model.deinit();
    const inputs = [_][]const u8{
        "hello world",
        "[CLS]",
        "[CLS][SEP][MASK]",
        "foo[UNK]bar",
        "[[CLS]",
        "[garbage[MASK]",
        "hello [CL",
        "[",
        "[cls] [ClS]",
        "\u{4F60}\u{597D}[SEP]\u{4E16}\u{754C}",
        "[C\x00LS]",
    };
    for (inputs) |input| try expectAddedScanMatchesReference(&model, input);

    var brackets: [4096]u8 = undefined;
    @memset(&brackets, added_token_prefix);
    try expectAddedScanMatchesReference(&model, &brackets);

    const invalid_inputs = [_][]const u8{
        "\xff[CLS]",
        "[CLS]\xff",
        "\xc3[SEP]",
        "[MASK]\xed\xa0\x80",
    };
    for (invalid_inputs) |input| try expectAddedScanMatchesReference(&model, input);
}

test "WordPiece bracket scanner matches the reference on randomized candidates" {
    // Weighted token fragments create dense brackets and cross-fragment matches.
    var model = try initToy();
    defer model.deinit();
    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(std.testing.allocator);
    const candidate_fragments = [_][]const u8{
        "[",     "[[",       "]",     "[C", "[CL",    "[CLS", "[CLS]", "LS]",
        "[S",    "[SE",      "[SEP]", "[M", "[MASK]", "[U",   "[UNK]", "[P",
        "[PAD]", "[garbage", "[cls]",
    };
    const ordinary_fragments = [_][]const u8{
        "",    "a",   "play", "ing", " ", "\t",
        "é",
        "foo", "bar",
    };
    const random_case_count: usize = 256;
    const fragment_count_max: usize = 32;
    const candidate_probability_percent: u8 = 80;
    const percent_max: u8 = 100;
    var prng = std.Random.DefaultPrng.init(0xb5_2026_12_13);
    const random = prng.random();
    for (0..random_case_count) |_| {
        input.clearRetainingCapacity();
        const fragment_count = random.uintLessThan(usize, fragment_count_max);
        for (0..fragment_count) |_| {
            const is_candidate = random.uintLessThan(u8, percent_max) <
                candidate_probability_percent;
            const fragments: []const []const u8 = if (is_candidate)
                candidate_fragments[0..]
            else
                ordinary_fragments[0..];
            const fragment = fragments[random.uintLessThan(usize, fragments.len)];
            try input.appendSlice(std.testing.allocator, fragment);
        }
        try expectAddedScanMatchesReference(&model, input.items);
    }
}

test "WordPiece added-token scanning falls back for non-bracket content" {
    // Runtime-added tokens outside the pinned set must not become invisible.
    var model = try initToy();
    defer model.deinit();
    model.added[0] = .{ .id = 900, .content = "abc" };
    model.added[1] = .{ .id = 901, .content = "abcd" };
    const inputs = [_][]const u8{
        "abcd[CLS]abc",
        "xxabyyabc",
        "[MASK]abcd[SEP]",
    };
    for (inputs) |input| try expectAddedScanMatchesReference(&model, input);
}

test "WordPiece greedy OOV rollback preserves preexisting output" {
    // Greedy ab cannot fall back to the globally valid a+##bc segmentation.
    const vocab = [_][]const u8{ "[UNK]", "a", "ab", "##bc" };
    var model = try model_module.initFromVocab(std.testing.allocator, &vocab, 0);
    defer model.deinit();
    try expectEncode(&model, "abc", &.{0});

    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    try actual.append(std.testing.allocator, 42);
    try encode(&model, "abc", &actual);
    try std.testing.expectEqualSlices(u32, &.{ 42, 0 }, actual.items);
}

const combining_vocab = [_][]const u8{
    "[UNK]", // 0
    "a\u{1B44}\u{302E}", // 1: descending CCC canonical order
    "a\u{302E}\u{1B44}", // 2: CGJ prevents that reorder
    "a\u{302F}\u{302E}", // 3: equal CCC remains stable
    "a\u{302E}\u{302F}", // 4: reversed spelling is distinguishable
    "a\u{302E}", // 5: left side of an added-token boundary
    "\u{1B44}", // 6: right side of an added-token boundary
    "a", // 7
    "##\u{302E}", // 8
    "##\u{1B44}", // 9
    "a\u{302E}bc\u{1B44}d", // 10: run entry drains H before bc
    "a\u{1B44}\u{302E}bc", // 11: cleaned control is no barrier
    "a\u{302E}\u{1B44}bc", // 12: stripped CCC-zero Mn is a barrier
};

fn initCombiningModel() !Model {
    return model_module.initFromVocab(std.testing.allocator, &combining_vocab, 0);
}

test "fused canonical ordering remains visible in matcher ids" {
    // Unlike an ordinary BERT vocabulary, these synthetic entries distinguish
    // retained-mark orders directly instead of masking a normalization bug as
    // the same OOV result. Cleaning and Mn-stripping barriers are not conflated.
    var model = try initCombiningModel();
    defer model.deinit();
    try expectEncode(&model, "a\u{302E}\u{1B44}", &.{1});
    try expectEncode(&model, "a\u{302E}\x01\u{1B44}", &.{1});
    try expectEncode(&model, "a\u{302E}\u{034F}\u{1B44}", &.{2});
    try expectEncode(&model, "a\u{302F}\u{302E}", &.{3});
    try expectEncode(&model, "a\u{302E}\u{302F}", &.{4});
    for ([_][]const u8{
        "a\u{302E}\u{1B44}",
        "a\u{302E}\x01\u{1B44}",
        "a\u{302E}\u{034F}\u{1B44}",
        "a\u{302F}\u{302E}",
        "a\u{302E}\u{302F}",
    }) |input| try expectAddedScanMatchesReference(&model, input);
}

test "fused ASCII runs preserve adversarial ordering in matcher ids" {
    var model = try initCombiningModel();
    defer model.deinit();
    const inputs = [_][]const u8{
        "a\u{302E}\x01\u{1B44}BC",
        "a\u{302E}\u{034F}\u{1B44}BC",
        "a\u{302E}BC\u{1B44}d",
    };
    try expectEncode(&model, inputs[0], &.{11});
    try expectEncode(&model, inputs[1], &.{12});
    try expectEncode(&model, inputs[2], &.{10});
    for (inputs) |input| try expectAddedScanMatchesReference(&model, input);
}

test "fused ASCII runs respect added-token gap boundaries" {
    var model = try initToy();
    defer model.deinit();
    const input = "PLAY[CLS]Hello[SEP]WORLD[MASK]play";
    try expectEncode(&model, input, &.{ 1, 101, 4, 102, 5, 103, 1 });
    try expectAddedScanMatchesReference(&model, input);
}

test "fused normalization cannot cross an added-token boundary" {
    // The trailing retained nonstarter must flush before [CLS]. Reordering it
    // with U+1B44 on the right would incorrectly produce vocabulary id 1.
    var model = try initCombiningModel();
    defer model.deinit();
    const input = "a\u{302E}[CLS]\u{1B44}";
    try expectEncode(&model, input, &.{ 5, 101, 6 });
    try expectAddedScanMatchesReference(&model, input);
}

test "fused matching preserves atomic OOV and terminal failure-pop draining" {
    // ab ends on an unfinished abx trie path and must drain to a + ##b. A later
    // unmatched suffix instead rolls back the complete word transaction.
    const vocab = [_][]const u8{ "[UNK]", "a", "abx", "##b" };
    var model = try model_module.initFromVocab(std.testing.allocator, &vocab, 0);
    defer model.deinit();
    try expectEncode(&model, "ab", &.{ 1, 3 });
    try expectEncode(&model, "abx", &.{2});
    try expectEncode(&model, "aby", &.{0});
    try expectEncode(&model, "abz", &.{0});
    for ([_][]const u8{ "ab", "abx", "aby", "abz" }) |input| {
        try expectAddedScanMatchesReference(&model, input);
    }
}

test "fused over-limit state recovers at following punctuation" {
    // Overflow may discard word storage, but not the normalized boundary scan.
    // The two scalars after the arbitrarily long word must still be emitted.
    const vocab = [_][]const u8{ "[UNK]", "a", "!", "b" };
    var model = try model_module.initFromVocab(std.testing.allocator, &vocab, 0);
    defer model.deinit();
    var input: [1002]u8 = undefined;
    @memset(input[0..1000], 'a');
    input[1000] = '!';
    input[1001] = 'b';
    // Vocabulary ids are a=1, !=2, b=3. The independent materialized
    // normalize/split/hash-probe reference below checks the same stream.
    try expectEncode(&model, &input, &.{ 0, 2, 3 });
    try expectAddedScanMatchesReference(&model, &input);
}

test "fused randomized differential uses a retained-mark synthetic vocabulary" {
    // Normalized-word events are checked independently in fusion.zig. This
    // second differential compares final ids against the old hash-probe matcher
    // so canonical-order differences that survive normalization stay visible.
    var model = try initCombiningModel();
    defer model.deinit();
    const alphabet = [_]u21{
        'a',    'b',     'A',    ' ',    '!',    '=',    0x0001, 0x00C9,
        0x01FA, 0x0301,  0x0315, 0x0300, 0x034F, 0x093E, 0x302E, 0x302F,
        0x1B44, 0x1B45,  0x2260, 0xFF21, 0x4E2D, 0xAC00, 0x00A0, 0x3000,
        0x2014, 0x1F916, 0xFFFD, 0x0915, 0x200D, '[',    ']',    'C',
    };
    const allocator = std.testing.allocator;
    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(allocator);
    var prng = std.Random.DefaultPrng.init(0xf055_2026_12_13);
    const random = prng.random();
    for (0..256) |case_index| {
        input.clearRetainingCapacity();
        const scalar_count = switch (case_index % 4) {
            0 => 99,
            1 => 100,
            2 => 101,
            else => random.uintLessThan(usize, 132),
        };
        for (0..scalar_count) |scalar_index| {
            if (case_index % 17 == 0 and scalar_index == scalar_count / 2) {
                try input.appendSlice(allocator, "[CLS]");
            }
            const code_point = alphabet[random.uintLessThan(usize, alphabet.len)];
            try utf8.append(allocator, code_point, &input);
        }
        try expectAddedScanMatchesReference(&model, input.items);
    }
}

test {
    _ = &fusion;
}
