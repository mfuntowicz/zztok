const std = @import("std");

pub const pinned_vocab_len: usize = 30522;

/// Accepts only the serialized bert-base-uncased pipeline. In particular, the
/// legacy WordPiece model has no `type` member and must not be required to have one.
pub fn validate(root: std.json.ObjectMap) error{UnsupportedPipeline}!void {
    try expectKeys(&root, &.{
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
    try expectString(try member(&root, "version"), "1.0");
    try expectNull(try member(&root, "truncation"));
    try expectNull(try member(&root, "padding"));
    try validateAdded(try member(&root, "added_tokens"));
    try validateNormalizer(try member(&root, "normalizer"));
    try validatePreTokenizer(try member(&root, "pre_tokenizer"));
    try validateTemplate(try member(&root, "post_processor"));
    try validateDecoder(try member(&root, "decoder"));
    try validateModel(try member(&root, "model"));
}

fn validateNormalizer(value: std.json.Value) error{UnsupportedPipeline}!void {
    const object = try asObject(value);
    try expectKeys(&object, &.{
        "type",
        "clean_text",
        "handle_chinese_chars",
        "strip_accents",
        "lowercase",
    });
    try expectString(try member(&object, "type"), "BertNormalizer");
    try expectBool(try member(&object, "clean_text"), true);
    try expectBool(try member(&object, "handle_chinese_chars"), true);
    try expectNull(try member(&object, "strip_accents"));
    try expectBool(try member(&object, "lowercase"), true);
}

fn validatePreTokenizer(value: std.json.Value) error{UnsupportedPipeline}!void {
    const object = try asObject(value);
    try expectKeys(&object, &.{"type"});
    try expectString(try member(&object, "type"), "BertPreTokenizer");
}

fn validateDecoder(value: std.json.Value) error{UnsupportedPipeline}!void {
    const object = try asObject(value);
    try expectKeys(&object, &.{ "type", "prefix", "cleanup" });
    try expectString(try member(&object, "type"), "WordPiece");
    try expectString(try member(&object, "prefix"), "##");
    try expectBool(try member(&object, "cleanup"), true);
}

fn validateModel(value: std.json.Value) error{UnsupportedPipeline}!void {
    const object = try asObject(value);
    try expectKeys(&object, &.{
        "continuing_subword_prefix",
        "max_input_chars_per_word",
        "unk_token",
        "vocab",
    });
    try expectString(try member(&object, "continuing_subword_prefix"), "##");
    try expectInteger(try member(&object, "max_input_chars_per_word"), 100);
    try expectString(try member(&object, "unk_token"), "[UNK]");
    const vocab = try asObject(try member(&object, "vocab"));
    if (vocab.count() != pinned_vocab_len) return error.UnsupportedPipeline;
}

const ExpectedAdded = struct {
    id: i64,
    content: []const u8,
};

const expected_added = [_]ExpectedAdded{
    .{ .id = 0, .content = "[PAD]" },
    .{ .id = 100, .content = "[UNK]" },
    .{ .id = 101, .content = "[CLS]" },
    .{ .id = 102, .content = "[SEP]" },
    .{ .id = 103, .content = "[MASK]" },
};

fn validateAdded(value: std.json.Value) error{UnsupportedPipeline}!void {
    const array = try asArray(value);
    if (array.items.len != expected_added.len) return error.UnsupportedPipeline;
    for (array.items, expected_added) |item, expected| {
        const object = try asObject(item);
        try expectKeys(&object, &.{
            "id",
            "special",
            "content",
            "single_word",
            "lstrip",
            "rstrip",
            "normalized",
        });
        try expectInteger(try member(&object, "id"), expected.id);
        try expectBool(try member(&object, "special"), true);
        try expectString(try member(&object, "content"), expected.content);
        try expectBool(try member(&object, "single_word"), false);
        try expectBool(try member(&object, "lstrip"), false);
        try expectBool(try member(&object, "rstrip"), false);
        try expectBool(try member(&object, "normalized"), false);
    }
}

const TemplatePiece = struct {
    special: bool,
    id: []const u8,
    type_id: i64,
};

const single_template = [_]TemplatePiece{
    .{ .special = true, .id = "[CLS]", .type_id = 0 },
    .{ .special = false, .id = "A", .type_id = 0 },
    .{ .special = true, .id = "[SEP]", .type_id = 0 },
};

const pair_template = [_]TemplatePiece{
    .{ .special = true, .id = "[CLS]", .type_id = 0 },
    .{ .special = false, .id = "A", .type_id = 0 },
    .{ .special = true, .id = "[SEP]", .type_id = 0 },
    .{ .special = false, .id = "B", .type_id = 1 },
    .{ .special = true, .id = "[SEP]", .type_id = 1 },
};

fn validateTemplate(value: std.json.Value) error{UnsupportedPipeline}!void {
    const object = try asObject(value);
    try expectKeys(&object, &.{ "type", "single", "pair", "special_tokens" });
    try expectString(try member(&object, "type"), "TemplateProcessing");
    try validateTemplateSequence(try member(&object, "single"), &single_template);
    try validateTemplateSequence(try member(&object, "pair"), &pair_template);

    const special_tokens = try asObject(try member(&object, "special_tokens"));
    try expectKeys(&special_tokens, &.{ "[CLS]", "[SEP]" });
    try validateSpecialBinding(&special_tokens, "[CLS]", 101);
    try validateSpecialBinding(&special_tokens, "[SEP]", 102);
}

fn validateTemplateSequence(
    value: std.json.Value,
    expected: []const TemplatePiece,
) error{UnsupportedPipeline}!void {
    const array = try asArray(value);
    if (array.items.len != expected.len) return error.UnsupportedPipeline;
    for (array.items, expected) |item, expected_piece| {
        const outer = try asObject(item);
        const key: []const u8 = if (expected_piece.special) "SpecialToken" else "Sequence";
        try expectKeys(&outer, &.{key});
        const piece = try asObject(try member(&outer, key));
        try expectKeys(&piece, &.{ "id", "type_id" });
        try expectString(try member(&piece, "id"), expected_piece.id);
        try expectInteger(try member(&piece, "type_id"), expected_piece.type_id);
    }
}

fn validateSpecialBinding(
    object: *const std.json.ObjectMap,
    key: []const u8,
    expected_id: i64,
) error{UnsupportedPipeline}!void {
    const binding = try asObject(try member(object, key));
    try expectKeys(&binding, &.{ "id", "ids", "tokens" });
    try expectString(try member(&binding, "id"), key);

    const ids = try asArray(try member(&binding, "ids"));
    if (ids.items.len != 1) return error.UnsupportedPipeline;
    try expectInteger(ids.items[0], expected_id);

    const tokens = try asArray(try member(&binding, "tokens"));
    if (tokens.items.len != 1) return error.UnsupportedPipeline;
    try expectString(tokens.items[0], key);
}

fn expectKeys(
    object: *const std.json.ObjectMap,
    keys: []const []const u8,
) error{UnsupportedPipeline}!void {
    if (object.count() != keys.len) return error.UnsupportedPipeline;
    for (keys) |key| {
        if (!object.contains(key)) return error.UnsupportedPipeline;
    }
}

fn member(
    object: *const std.json.ObjectMap,
    key: []const u8,
) error{UnsupportedPipeline}!std.json.Value {
    const value = object.get(key) orelse return error.UnsupportedPipeline;
    return value;
}

fn asObject(value: std.json.Value) error{UnsupportedPipeline}!std.json.ObjectMap {
    if (value != .object) return error.UnsupportedPipeline;
    return value.object;
}

fn asArray(value: std.json.Value) error{UnsupportedPipeline}!std.json.Array {
    if (value != .array) return error.UnsupportedPipeline;
    return value.array;
}

fn expectString(
    value: std.json.Value,
    expected: []const u8,
) error{UnsupportedPipeline}!void {
    if (value != .string) return error.UnsupportedPipeline;
    if (!std.mem.eql(u8, value.string, expected)) return error.UnsupportedPipeline;
}

fn expectInteger(value: std.json.Value, expected: i64) error{UnsupportedPipeline}!void {
    if (value != .integer) return error.UnsupportedPipeline;
    if (value.integer != expected) return error.UnsupportedPipeline;
}

fn expectBool(value: std.json.Value, expected: bool) error{UnsupportedPipeline}!void {
    if (value != .bool) return error.UnsupportedPipeline;
    if (value.bool != expected) return error.UnsupportedPipeline;
}

fn expectNull(value: std.json.Value) error{UnsupportedPipeline}!void {
    if (value != .null) return error.UnsupportedPipeline;
}
