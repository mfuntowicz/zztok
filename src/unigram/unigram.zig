const std = @import("std");
const sentencepiece = @import("../sentencepiece/root.zig");
const added_filter = @import("../encode/added_filter.zig");
const viterbi = @import("viterbi.zig");

test {
    // Direct module tests also register the Viterbi and SentencePiece units.
    _ = &viterbi;
    _ = &sentencepiece;
}

const expected_vocab_len: usize = 32100;
const expected_added_len: usize = 103;
const first_extra_id: u32 = 32000;

pub const Model = struct {
    vocabulary: viterbi.Vocabulary,
    chars_map: sentencepiece.CharsMap,
    added_tokens: []added_filter.Token,
    added_matcher: added_filter.Matcher(added_filter.Token),
    use_added_first_byte_skip: bool,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *Model) void {
        self.added_matcher.deinit(self.allocator);
        self.allocator.free(self.added_tokens);
        self.chars_map.deinit();
        self.vocabulary.deinit();
        self.* = undefined;
    }

    pub fn vocabLen(self: *const Model) u32 {
        return self.vocabulary.len();
    }

    pub fn vocabString(self: *const Model, id: u32) ![]const u8 {
        if (id >= self.vocabulary.len()) return error.InvalidId;
        return self.vocabulary.string(id);
    }
};

fn asObject(value: std.json.Value) !std.json.ObjectMap {
    return switch (value) {
        .object => |object| object,
        else => error.UnsupportedPipeline,
    };
}

fn asArray(value: std.json.Value) ![]const std.json.Value {
    return switch (value) {
        .array => |array| array.items,
        else => error.UnsupportedPipeline,
    };
}

fn asString(value: std.json.Value) ![]const u8 {
    return switch (value) {
        .string => |string| string,
        else => error.UnsupportedPipeline,
    };
}

fn asBool(value: std.json.Value) !bool {
    return switch (value) {
        .bool => |boolean| boolean,
        else => error.UnsupportedPipeline,
    };
}

fn asU32(value: std.json.Value) !u32 {
    return switch (value) {
        .number_string => |bytes| std.fmt.parseInt(u32, bytes, 10) catch {
            return error.UnsupportedPipeline;
        },
        else => error.UnsupportedPipeline,
    };
}

/// serde_json's default float parser first rounds the decimal significand to
/// f64 and then divides by a power of ten. That is observably different from a
/// correctly-rounded decimal-to-f64 conversion for 8,334 scores in this model.
fn asScore(value: std.json.Value) !f64 {
    const bytes = switch (value) {
        .number_string => |bytes| bytes,
        else => return error.InvalidVocab,
    };
    if (bytes.len == 0) return error.InvalidVocab;

    var index: usize = 0;
    const positive = bytes[0] != '-';
    if (!positive) {
        index = 1;
        if (index == bytes.len) return error.InvalidVocab;
    }

    var significand: u64 = 0;
    var integer_digits: usize = 0;
    var fraction_digits: u32 = 0;
    var decimal = false;
    while (index < bytes.len) : (index += 1) {
        const byte = bytes[index];
        if (byte >= '0' and byte <= '9') {
            const digit: u64 = byte - '0';
            if (significand > (std.math.maxInt(u64) - digit) / 10) {
                return error.InvalidVocab;
            }
            significand = significand * 10 + digit;
            if (decimal) {
                fraction_digits += 1;
            } else {
                integer_digits += 1;
            }
        } else if (byte == '.' and !decimal) {
            decimal = true;
        } else {
            // The pinned vocabulary contains only ordinary decimal scores.
            return error.InvalidVocab;
        }
    }
    if (integer_digits == 0) return error.InvalidVocab;
    if (decimal and fraction_digits == 0) return error.InvalidVocab;

    const scale: f64 = switch (fraction_digits) {
        0 => 1e0,
        1 => 1e1,
        2 => 1e2,
        3 => 1e3,
        4 => 1e4,
        5 => 1e5,
        6 => 1e6,
        7 => 1e7,
        8 => 1e8,
        9 => 1e9,
        10 => 1e10,
        11 => 1e11,
        12 => 1e12,
        13 => 1e13,
        14 => 1e14,
        15 => 1e15,
        16 => 1e16,
        else => return error.InvalidVocab,
    };
    const magnitude = @as(f64, @floatFromInt(significand)) / scale;
    return if (positive) magnitude else -magnitude;
}

fn required(object: std.json.ObjectMap, key: []const u8) !std.json.Value {
    return object.get(key) orelse return error.UnsupportedPipeline;
}

fn exactKeys(object: std.json.ObjectMap, keys: []const []const u8) !void {
    if (object.count() != keys.len) return error.UnsupportedPipeline;
    for (keys) |key| {
        if (!object.contains(key)) return error.UnsupportedPipeline;
    }
}

fn expectString(value: std.json.Value, expected: []const u8) !void {
    if (!std.mem.eql(u8, try asString(value), expected)) {
        return error.UnsupportedPipeline;
    }
}

fn expectBool(value: std.json.Value, expected: bool) !void {
    const actual = try asBool(value);
    if (actual != expected) return error.UnsupportedPipeline;
}

fn expectU32(value: std.json.Value, expected: u32) !void {
    if (try asU32(value) != expected) return error.UnsupportedPipeline;
}

fn expectNull(value: std.json.Value) !void {
    switch (value) {
        .null => {},
        else => return error.UnsupportedPipeline,
    }
}

fn validateMetaspace(value: std.json.Value, expected_type: []const u8) !void {
    const object = try asObject(value);
    try exactKeys(object, &.{ "type", "replacement", "str_rep", "add_prefix_space" });
    try expectString(try required(object, "type"), expected_type);
    try expectString(try required(object, "replacement"), "▁");
    try expectString(try required(object, "str_rep"), "▁");
    try expectBool(try required(object, "add_prefix_space"), true);
}

fn validatePreTokenizer(value: std.json.Value) !void {
    const sequence = try asObject(value);
    try exactKeys(sequence, &.{ "type", "pretokenizers" });
    try expectString(try required(sequence, "type"), "Sequence");
    const parts = try asArray(try required(sequence, "pretokenizers"));
    if (parts.len != 2) return error.UnsupportedPipeline;

    const split = try asObject(parts[0]);
    try exactKeys(split, &.{"type"});
    try expectString(try required(split, "type"), "WhitespaceSplit");
    try validateMetaspace(parts[1], "Metaspace");
}

fn validateTemplateItem(value: std.json.Value, sequence_id: ?[]const u8) !void {
    const wrapper = try asObject(value);
    if (sequence_id) |expected_id| {
        try exactKeys(wrapper, &.{"Sequence"});
        const item = try asObject(try required(wrapper, "Sequence"));
        try exactKeys(item, &.{ "id", "type_id" });
        try expectString(try required(item, "id"), expected_id);
        try expectU32(try required(item, "type_id"), 0);
    } else {
        try exactKeys(wrapper, &.{"SpecialToken"});
        const item = try asObject(try required(wrapper, "SpecialToken"));
        try exactKeys(item, &.{ "id", "type_id" });
        try expectString(try required(item, "id"), "</s>");
        try expectU32(try required(item, "type_id"), 0);
    }
}

fn validatePostProcessor(value: std.json.Value) !void {
    const processor = try asObject(value);
    try exactKeys(processor, &.{ "type", "single", "pair", "special_tokens" });
    try expectString(try required(processor, "type"), "TemplateProcessing");

    const single = try asArray(try required(processor, "single"));
    if (single.len != 2) return error.UnsupportedPipeline;
    try validateTemplateItem(single[0], "A");
    try validateTemplateItem(single[1], null);
    const pair = try asArray(try required(processor, "pair"));
    if (pair.len != 4) return error.UnsupportedPipeline;
    try validateTemplateItem(pair[0], "A");
    try validateTemplateItem(pair[1], null);
    try validateTemplateItem(pair[2], "B");
    try validateTemplateItem(pair[3], null);

    const specials = try asObject(try required(processor, "special_tokens"));
    try exactKeys(specials, &.{"</s>"});
    const eos = try asObject(try required(specials, "</s>"));
    try exactKeys(eos, &.{ "id", "ids", "tokens" });
    try expectString(try required(eos, "id"), "</s>");
    const ids = try asArray(try required(eos, "ids"));
    if (ids.len != 1) return error.UnsupportedPipeline;
    try expectU32(ids[0], 1);
    const tokens = try asArray(try required(eos, "tokens"));
    if (tokens.len != 1) return error.UnsupportedPipeline;
    try expectString(tokens[0], "</s>");
}

fn validateAddedToken(
    value: std.json.Value,
    expected_id: u32,
    vocabulary: *const viterbi.Vocabulary,
) !void {
    const added = asObject(value) catch return error.InvalidAdded;
    exactKeys(added, &.{
        "id",
        "special",
        "content",
        "single_word",
        "lstrip",
        "rstrip",
        "normalized",
    }) catch return error.InvalidAdded;
    expectU32(added.get("id").?, expected_id) catch return error.InvalidAdded;
    expectBool(added.get("special").?, true) catch return error.InvalidAdded;
    expectBool(added.get("single_word").?, false) catch return error.InvalidAdded;
    expectBool(added.get("lstrip").?, false) catch return error.InvalidAdded;
    expectBool(added.get("rstrip").?, false) catch return error.InvalidAdded;
    expectBool(added.get("normalized").?, false) catch return error.InvalidAdded;
    const content = asString(added.get("content").?) catch return error.InvalidAdded;
    if (!std.mem.eql(u8, content, vocabulary.string(expected_id))) {
        return error.InvalidAdded;
    }

    if (expected_id < 3) {
        const expected = switch (expected_id) {
            0 => "<pad>",
            1 => "</s>",
            2 => "<unk>",
            else => unreachable,
        };
        if (!std.mem.eql(u8, content, expected)) return error.InvalidAdded;
    } else {
        if (expected_id < first_extra_id) return error.InvalidAdded;
        if (expected_id >= first_extra_id + 100) return error.InvalidAdded;
        const extra_index = 99 - (expected_id - first_extra_id);
        var expected_buffer: [32]u8 = undefined;
        const expected = std.fmt.bufPrint(
            &expected_buffer,
            "<extra_id_{d}>",
            .{extra_index},
        ) catch return error.InvalidAdded;
        if (!std.mem.eql(u8, content, expected)) return error.InvalidAdded;
    }
}

fn validateAdded(root: std.json.ObjectMap, vocabulary: *const viterbi.Vocabulary) !void {
    const values = asArray(try required(root, "added_tokens")) catch {
        return error.InvalidAdded;
    };
    if (values.len != expected_added_len) return error.InvalidAdded;
    for (values, 0..) |value, added_index| {
        const expected_id: u32 = if (added_index < 3)
            @intCast(added_index)
        else
            first_extra_id + @as(u32, @intCast(added_index - 3));
        try validateAddedToken(value, expected_id, vocabulary);
    }
}

/// Parses and validates the complete pinned T5 pipeline. The legacy model has
/// no `type` or `byte_fallback`; exact-key validation deliberately accepts that
/// representation while rejecting BPE/WordPiece and altered pipeline options.
pub fn compileFromJson(allocator: std.mem.Allocator, json: []const u8) !Model {
    var parsed = std.json.parseFromSlice(
        std.json.Value,
        allocator,
        json,
        .{ .parse_numbers = false },
    ) catch |err| {
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.InvalidJson,
        };
    };
    defer parsed.deinit();

    const root = try asObject(parsed.value);
    try exactKeys(root, &.{
        "version",
        "truncation",
        "padding",
        "added_tokens",
        "normalizer",
        "pre_tokenizer",
        "post_processor",
        "decoder",
        "model",
    });
    try expectString(try required(root, "version"), "1.0");
    try expectNull(try required(root, "truncation"));
    try expectNull(try required(root, "padding"));

    const normalizer = try asObject(try required(root, "normalizer"));
    try exactKeys(normalizer, &.{ "type", "precompiled_charsmap" });
    try expectString(try required(normalizer, "type"), "Precompiled");
    const encoded_map = try asString(try required(normalizer, "precompiled_charsmap"));
    try validatePreTokenizer(try required(root, "pre_tokenizer"));
    try validatePostProcessor(try required(root, "post_processor"));
    try validateMetaspace(try required(root, "decoder"), "Metaspace");

    const model_object = try asObject(try required(root, "model"));
    try exactKeys(model_object, &.{ "unk_id", "vocab" });
    const unk_id = asU32(try required(model_object, "unk_id")) catch {
        return error.InvalidVocab;
    };
    if (unk_id != 2) return error.InvalidVocab;
    const vocab_values = asArray(try required(model_object, "vocab")) catch {
        return error.InvalidVocab;
    };
    if (vocab_values.len != expected_vocab_len) return error.InvalidVocab;

    var chars_map = try sentencepiece.CharsMap.parse(allocator, encoded_map);
    errdefer chars_map.deinit();
    const entries = try allocator.alloc(viterbi.Entry, vocab_values.len);
    defer allocator.free(entries);
    for (vocab_values, 0..) |value, entry_index| {
        const pair = asArray(value) catch return error.InvalidVocab;
        if (pair.len != 2) return error.InvalidVocab;
        const bytes = asString(pair[0]) catch return error.InvalidVocab;
        entries[entry_index] = .{
            .bytes = bytes,
            .score = try asScore(pair[1]),
        };
    }
    var vocabulary = try viterbi.Vocabulary.init(allocator, entries, unk_id);
    errdefer vocabulary.deinit();
    try validateAdded(root, &vocabulary);

    const added_tokens = try allocator.alloc(
        added_filter.Token,
        expected_added_len,
    );
    errdefer allocator.free(added_tokens);
    for (added_tokens, 0..) |*token, added_index| {
        const id = addedIdAt(added_index);
        token.* = .{
            .id = id,
            .content = vocabulary.string(id),
        };
    }
    std.sort.pdq(added_filter.Token, added_tokens, {}, addedMatcherLessThan);
    var added_matcher = try added_filter.Matcher(added_filter.Token).init(
        allocator,
        added_tokens,
    );
    errdefer added_matcher.deinit(allocator);

    return .{
        .vocabulary = vocabulary,
        .chars_map = chars_map,
        .added_tokens = added_tokens,
        .added_matcher = added_matcher,
        .use_added_first_byte_skip = true,
        .allocator = allocator,
    };
}

fn addedMatcherLessThan(
    _: void,
    left: added_filter.Token,
    right: added_filter.Token,
) bool {
    if (left.content.len != right.content.len) {
        return left.content.len > right.content.len;
    }
    const order = std.mem.order(u8, left.content, right.content);
    if (order != .eq) return order == .lt;
    return left.id < right.id;
}

const AddedMatch = struct {
    id: u32,
    end: usize,
};

fn addedIdAt(index: usize) u32 {
    std.debug.assert(index < expected_added_len);
    if (index < 3) return @intCast(index);
    return first_extra_id + @as(u32, @intCast(index - 3));
}

fn matchAddedAt(model: *const Model, text: []const u8, index: usize) ?AddedMatch {
    std.debug.assert(index < text.len);
    if (text[index] != '<') return null;
    var best: ?AddedMatch = null;
    for (0..expected_added_len) |added_index| {
        const id = addedIdAt(added_index);
        const content = model.vocabulary.string(id);
        if (content.len > text.len - index) continue;
        if (!std.mem.eql(u8, content, text[index..][0..content.len])) continue;
        if (best) |current| {
            if (content.len + index <= current.end) continue;
        }
        best = .{ .id = id, .end = index + content.len };
    }
    return best;
}

fn encodeGap(model: *const Model, gap: []const u8, out: *std.ArrayList(u32)) !void {
    std.debug.assert(gap.len > 0);
    var normalized: std.ArrayList(u8) = .empty;
    defer normalized.deinit(model.allocator);
    try model.chars_map.normalize(model.allocator, gap, &normalized);

    var pretoken_bytes: std.ArrayList(u8) = .empty;
    defer pretoken_bytes.deinit(model.allocator);
    var pretokens: std.ArrayList(sentencepiece.pre_tokenizer.Range) = .empty;
    defer pretokens.deinit(model.allocator);
    try sentencepiece.pre_tokenizer.split(
        model.allocator,
        normalized.items,
        &pretoken_bytes,
        &pretokens,
    );
    for (pretokens.items) |range| {
        std.debug.assert(range.start < range.end);
        std.debug.assert(range.end <= pretoken_bytes.items.len);
        try model.vocabulary.encode(
            model.allocator,
            pretoken_bytes.items[range.start..range.end],
            out,
        );
    }
}

/// Encodes with add_special_tokens=false: raw added tokens remain active, but
/// TemplateProcessing inserts no automatic EOS. Ordinary gaps are independent
/// normalization boundaries around each raw added-token match.
pub fn encode(model: *const Model, text: []const u8, out: *std.ArrayList(u32)) !void {
    if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;
    if (model.use_added_first_byte_skip) {
        if (text.len <= std.math.maxInt(u32)) {
            return encodeFiltered(model, text, out);
        }
    }
    var gap_start: usize = 0;
    var index: usize = 0;
    while (index < text.len) {
        if (matchAddedAt(model, text, index)) |match| {
            if (index > gap_start) try encodeGap(model, text[gap_start..index], out);
            try out.append(model.allocator, match.id);
            index = match.end;
            gap_start = match.end;
        } else {
            index += 1;
        }
    }
    if (gap_start < text.len) try encodeGap(model, text[gap_start..], out);
}

fn encodeFiltered(model: *const Model, text: []const u8, out: *std.ArrayList(u32)) !void {
    var gap_start: usize = 0;
    var search_start: usize = 0;
    while (model.added_matcher.nextMatch(text, search_start)) |match| {
        if (match.start > gap_start) {
            try encodeGap(model, text[gap_start..match.start], out);
        }
        try out.append(model.allocator, match.id);
        search_start = match.end;
        gap_start = match.end;
    }
    if (gap_start < text.len) try encodeGap(model, text[gap_start..], out);
}

/// Decodes with skip_special_tokens=false. Validation is a separate first pass
/// so an invalid id cannot leave a partial byte suffix in the caller's output.
pub fn decode(model: *const Model, ids: []const u32, out: *std.ArrayList(u8)) !void {
    for (ids) |id| {
        if (id >= model.vocabulary.len()) return error.InvalidId;
    }
    for (ids, 0..) |id, id_index| {
        try sentencepiece.metaspace.appendDecoded(
            model.allocator,
            model.vocabulary.string(id),
            id_index == 0,
            out,
        );
    }
}

const GoldenRecord = struct {
    input_hex: []const u8,
    ids: []u32,
    decoded_hex: []const u8,
    note: []const u8,
};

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

fn appendHexDecoded(
    allocator: std.mem.Allocator,
    encoded: []const u8,
    out: *std.ArrayList(u8),
) !void {
    if (encoded.len % 2 != 0) return error.InvalidFixture;
    var index: usize = 0;
    while (index < encoded.len) : (index += 2) {
        const high = try hexNibble(encoded[index]);
        const low = try hexNibble(encoded[index + 1]);
        try out.append(allocator, (high << 4) | low);
    }
}

fn loadFixtureModel(allocator: std.mem.Allocator) !Model {
    const source = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "vendor/tokbench/data/models/t5-base/tokenizer.json",
        allocator,
        .limited(32 * 1024 * 1024),
    );
    defer allocator.free(source);
    return compileFromJson(allocator, source);
}

test "compileFromJson accepts the legacy fixture and rejects another pipeline" {
    // Loading the real 32K vocabulary verifies dense ids, scores, all 103
    // aliases, the chars map, and every serialized pipeline component.
    var model = try loadFixtureModel(std.testing.allocator);
    defer model.deinit();
    try std.testing.expectEqual(@as(u32, 32100), model.vocabLen());
    try std.testing.expectEqualStrings("<pad>", try model.vocabString(0));
    try std.testing.expectEqualStrings("▁", try model.vocabString(3));
    try std.testing.expectEqualStrings("<extra_id_0>", try model.vocabString(32099));

    const source = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "vendor/tokbench/data/models/t5-base/tokenizer.json",
        std.testing.allocator,
        .limited(32 * 1024 * 1024),
    );
    defer std.testing.allocator.free(source);
    const type_position = std.mem.indexOf(u8, source, "\"Precompiled\"").?;
    @memcpy(source[type_position + 1 ..][0.."Precompiled".len], "Unsupported");
    try std.testing.expectError(
        error.UnsupportedPipeline,
        compileFromJson(std.testing.allocator, source),
    );
    try std.testing.expectError(
        error.InvalidJson,
        compileFromJson(std.testing.allocator, "{"),
    );
}

test "T5 unit probes cover Viterbi unknowns whitespace specials and decode" {
    // These examples isolate semantics independently of the exhaustive golden
    // categories, including no-template EOS and fail-closed invalid ids.
    var model = try loadFixtureModel(std.testing.allocator);
    defer model.deinit();
    const probes = [_]struct { input: []const u8, ids: []const u32 }{
        .{ .input = "", .ids = &.{} },
        .{ .input = "hello", .ids = &.{21820} },
        .{ .input = "hello   world", .ids = &.{ 21820, 296 } },
        .{ .input = "tokenization", .ids = &.{ 14145, 1707 } },
        .{ .input = "internationalization", .ids = &.{ 1038, 1707 } },
        .{ .input = "🤖😀🚀", .ids = &.{ 3, 2 } },
        .{ .input = "a🤖b😀c", .ids = &.{ 3, 9, 2, 115, 2, 75 } },
        .{ .input = "hello▁world", .ids = &.{ 21820, 296 } },
        .{ .input = "before <pad> after", .ids = &.{ 274, 0, 227 } },
        .{ .input = "<pad></s><unk><extra_id_0>", .ids = &.{ 0, 1, 2, 32099 } },
        .{ .input = "ＡＢＣ １２３", .ids = &.{ 14213, 3, 14574 } },
        .{ .input = "cafe\u{0301} re\u{0301}sume\u{0301}", .ids = &.{ 11949, 1417, 4078, 154 } },
        .{ .input = "-------", .ids = &.{ 3, 14817, 14817, 18 } },
        .{ .input = "----------", .ids = &.{ 3, 14817, 14817, 18, 14817 } },
    };
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    for (probes) |probe| {
        actual.clearRetainingCapacity();
        try encode(&model, probe.input, &actual);
        try std.testing.expectEqualSlices(u32, probe.ids, actual.items);
    }
    try std.testing.expectError(error.InvalidUtf8, encode(&model, &.{0xff}, &actual));

    var decoded: std.ArrayList(u8) = .empty;
    defer decoded.deinit(std.testing.allocator);
    try decode(&model, &.{ 21820, 296, 1 }, &decoded);
    try std.testing.expectEqualStrings("hello world</s>", decoded.items);
    decoded.clearRetainingCapacity();
    try decode(&model, &.{ 3, 21820 }, &decoded);
    try std.testing.expectEqualStrings(" hello", decoded.items);
    decoded.clearRetainingCapacity();
    try decode(&model, &.{ 0, 1, 2, 32000, 32099 }, &decoded);
    try std.testing.expectEqualStrings(
        "<pad></s><unk><extra_id_99><extra_id_0>",
        decoded.items,
    );

    decoded.clearRetainingCapacity();
    try decoded.appendSlice(std.testing.allocator, "unchanged");
    try std.testing.expectError(error.InvalidId, decode(&model, &.{ 21820, 32100 }, &decoded));
    try std.testing.expectEqualStrings("unchanged", decoded.items);
}

test "all five T5 golden categories match encode ids and decode bytes" {
    // Paths are relative to the repository root. Every required category has
    // an exact nonzero record count, and every record also checks decode (a
    // stronger gate than the requested decoded_hex sample).
    var model = try loadFixtureModel(std.testing.allocator);
    defer model.deinit();
    const categories = [_]struct { path: []const u8, count: usize }{
        .{ .path = "tests/fixtures/golden-t5-base/core_grammar.jsonl", .count = 1346 },
        .{ .path = "tests/fixtures/golden-t5-base/added_tokens.jsonl", .count = 11742 },
        .{ .path = "tests/fixtures/golden-t5-base/pathological.jsonl", .count = 20 },
        .{ .path = "tests/fixtures/golden-t5-base/vocab_sample.jsonl", .count = 600 },
        .{ .path = "tests/fixtures/golden-t5-base/corpus_sample.jsonl", .count = 40 },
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
            .limited(64 * 1024 * 1024),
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
                .{},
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
        try std.testing.expectEqual(category.count, record_count);
    }
}
