const std = @import("std");

const model = @import("../model/model.zig");
const specs = @import("../encode/grammars/specs.zig");

pub const Error = error{
    OutOfMemory,
    InvalidJson,
    UnsupportedPipeline,
    InvalidVocab,
    InvalidMerges,
    InvalidAdded,
};

/// Copied verbatim from the pinned fixture's `Split.pattern.Regex` value after
/// JSON escape decoding. Keeping this as data makes any grammar drift fail closed.
pub const pinned_split_regex = specs.qwen_regex;

pub const Family = enum {
    bpe_byte_level,
    wordpiece,
    unigram_sentencepiece,
};

pub const Detection = struct {
    family: Family,
    grammar: model.Grammar = .gpt2_split_byte_level,
    normalizer: model.Normalizer = .nfc,
    ignore_merges: bool = false,
};

const Inspection = struct {
    nfc: bool = false,
    sequence: bool = false,
    null_normalizer: bool = false,
    byte_level: bool = false,
    bert_normalizer: bool = false,
    bert_pre_tokenizer: bool = false,
    precompiled: bool = false,
    whitespace_split: bool = false,
    metaspace: bool = false,
    merges: bool = false,
    max_input_chars: bool = false,
    unk_id: bool = false,
    ignore_merges: bool = false,
    qwen_regex: bool = false,
    llama3_regex: bool = false,
    deepseek_regex: bool = false,

    fn observeType(self: *Inspection, value: []const u8) void {
        if (std.mem.eql(u8, value, "NFC")) self.nfc = true;
        if (std.mem.eql(u8, value, "Sequence")) self.sequence = true;
        if (std.mem.eql(u8, value, "ByteLevel")) self.byte_level = true;
        if (std.mem.eql(u8, value, "BertNormalizer")) self.bert_normalizer = true;
        if (std.mem.eql(u8, value, "BertPreTokenizer")) self.bert_pre_tokenizer = true;
        if (std.mem.eql(u8, value, "Precompiled")) self.precompiled = true;
        if (std.mem.eql(u8, value, "WhitespaceSplit")) self.whitespace_split = true;
        if (std.mem.eql(u8, value, "Metaspace")) self.metaspace = true;
    }

    fn observeRegex(self: *Inspection, value: []const u8) void {
        if (std.mem.eql(u8, value, specs.qwen_regex)) self.qwen_regex = true;
        if (std.mem.eql(u8, value, specs.llama3_regex)) self.llama3_regex = true;
        if (std.mem.eql(u8, value, specs.deepseek_general_regex)) {
            self.deepseek_regex = true;
        }
    }
};

/// Detects a family from pipeline shape without materializing either the BPE
/// vocabulary or its merge array. The full parser subsequently validates every
/// field of the selected fingerprint, so detection never widens acceptance.
pub fn detect(allocator: std.mem.Allocator, source: []const u8) Error!Detection {
    var scanner = std.json.Scanner.initCompleteInput(allocator, source);
    defer scanner.deinit();
    var normalizer: Inspection = .{};
    var pre_tokenizer: Inspection = .{};
    var model_inspection: Inspection = .{};
    var normalizer_seen = false;
    var pre_tokenizer_seen = false;
    var model_seen = false;

    try expectObjectBegin(&scanner);
    while (try nextKey(&scanner, allocator)) |key_value| {
        var key = key_value;
        defer key.deinit(allocator);
        if (std.mem.eql(u8, key.bytes, "normalizer")) {
            if (normalizer_seen) return error.InvalidJson;
            normalizer_seen = true;
            if (try next(&scanner) == .null) {
                normalizer.null_normalizer = true;
            } else {
                try inspectObject(&scanner, allocator, &normalizer, 0);
            }
        } else if (std.mem.eql(u8, key.bytes, "pre_tokenizer")) {
            if (pre_tokenizer_seen) return error.InvalidJson;
            pre_tokenizer_seen = true;
            try inspectValue(&scanner, allocator, &pre_tokenizer, 0);
        } else if (std.mem.eql(u8, key.bytes, "model")) {
            if (model_seen) return error.InvalidJson;
            model_seen = true;
            try inspectValue(&scanner, allocator, &model_inspection, 0);
        } else {
            try skipValue(&scanner);
        }
    }
    switch (try next(&scanner)) {
        .end_of_document => {},
        else => return error.InvalidJson,
    }
    if (!normalizer_seen) return error.UnsupportedPipeline;
    if (!pre_tokenizer_seen) return error.UnsupportedPipeline;
    if (!model_seen) return error.UnsupportedPipeline;

    if (model_inspection.max_input_chars) {
        if (normalizer.bert_normalizer and pre_tokenizer.bert_pre_tokenizer) {
            return .{ .family = .wordpiece };
        }
    }
    if (model_inspection.unk_id) {
        if (normalizer.precompiled and
            pre_tokenizer.whitespace_split and
            pre_tokenizer.metaspace)
        {
            return .{ .family = .unigram_sentencepiece };
        }
    }
    if (model_inspection.merges and pre_tokenizer.byte_level) {
        if (normalizer.nfc and pre_tokenizer.qwen_regex) {
            return .{
                .family = .bpe_byte_level,
                .grammar = .gpt2_split_byte_level,
                .normalizer = .nfc,
                .ignore_merges = model_inspection.ignore_merges,
            };
        }
        if (normalizer.null_normalizer and
            pre_tokenizer.byte_level and
            !pre_tokenizer.sequence)
        {
            return .{
                .family = .bpe_byte_level,
                .grammar = .gpt2_plain_byte_level,
                .normalizer = .none,
                .ignore_merges = model_inspection.ignore_merges,
            };
        }
        if (normalizer.null_normalizer and pre_tokenizer.llama3_regex) {
            return .{
                .family = .bpe_byte_level,
                .grammar = .llama3_split_byte_level,
                .normalizer = .none,
                .ignore_merges = model_inspection.ignore_merges,
            };
        }
        if (normalizer.sequence and pre_tokenizer.deepseek_regex) {
            return .{
                .family = .bpe_byte_level,
                .grammar = .deepseek_v4_triple_split,
                .normalizer = .identity,
                .ignore_merges = model_inspection.ignore_merges,
            };
        }
    }
    return error.UnsupportedPipeline;
}

fn inspectValue(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
    inspection: *Inspection,
    depth: u8,
) Error!void {
    const token = try next(scanner);
    try inspectToken(token, scanner, allocator, inspection, depth);
}

fn inspectToken(
    token: std.json.Token,
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
    inspection: *Inspection,
    depth: u8,
) Error!void {
    if (depth >= 16) return error.UnsupportedPipeline;
    switch (token) {
        .object_begin => try inspectObject(scanner, allocator, inspection, depth),
        .array_begin => {
            while (true) {
                const element = try next(scanner);
                if (element == .array_end) break;
                try inspectToken(element, scanner, allocator, inspection, depth + 1);
            }
        },
        else => {},
    }
}

fn inspectObject(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
    inspection: *Inspection,
    depth: u8,
) Error!void {
    if (depth >= 16) return error.UnsupportedPipeline;
    while (try nextKey(scanner, allocator)) |key_value| {
        var key = key_value;
        defer key.deinit(allocator);
        if (std.mem.eql(u8, key.bytes, "type")) {
            var value = try nextString(scanner, allocator);
            defer value.deinit(allocator);
            inspection.observeType(value.bytes);
        } else if (std.mem.eql(u8, key.bytes, "Regex")) {
            var value = try nextString(scanner, allocator);
            defer value.deinit(allocator);
            inspection.observeRegex(value.bytes);
        } else if (std.mem.eql(u8, key.bytes, "merges")) {
            inspection.merges = true;
            try skipValue(scanner);
        } else if (std.mem.eql(u8, key.bytes, "max_input_chars_per_word")) {
            inspection.max_input_chars = true;
            try skipValue(scanner);
        } else if (std.mem.eql(u8, key.bytes, "unk_id")) {
            inspection.unk_id = true;
            try skipValue(scanner);
        } else if (std.mem.eql(u8, key.bytes, "ignore_merges")) {
            inspection.ignore_merges = try expectBool(scanner);
        } else if (std.mem.eql(u8, key.bytes, "vocab")) {
            try skipValue(scanner);
        } else {
            try inspectValue(scanner, allocator, inspection, depth + 1);
        }
    }
}

pub const VocabEntry = struct {
    id: u32,
    bytes: []u8,
};

pub const MergeText = struct {
    left: []u8,
    right: []u8,
};

pub const ParsedAddedToken = struct {
    id: u32,
    content: []const u8,
    special: bool,
    normalized: bool,
};

pub const Parsed = struct {
    vocab: []VocabEntry,
    merges: []MergeText,
    added: []ParsedAddedToken,
    grammar: model.Grammar,
    normalizer: model.Normalizer,
    ignore_merges: bool,

    pub fn deinit(self: *Parsed, allocator: std.mem.Allocator) void {
        for (self.vocab) |entry| {
            allocator.free(entry.bytes);
        }
        for (self.merges) |merge| {
            allocator.free(merge.left);
            allocator.free(merge.right);
        }
        for (self.added) |added_token| {
            allocator.free(added_token.content);
        }
        allocator.free(self.added);
        allocator.free(self.merges);
        allocator.free(self.vocab);
        self.* = undefined;
    }
};

const Builder = struct {
    vocab: std.ArrayList(VocabEntry) = .empty,
    merges: std.ArrayList(MergeText) = .empty,
    added: std.ArrayList(ParsedAddedToken) = .empty,

    fn deinit(self: *Builder, allocator: std.mem.Allocator) void {
        for (self.vocab.items) |entry| {
            allocator.free(entry.bytes);
        }
        for (self.merges.items) |merge| {
            allocator.free(merge.left);
            allocator.free(merge.right);
        }
        for (self.added.items) |added_token| {
            allocator.free(added_token.content);
        }
        self.added.deinit(allocator);
        self.merges.deinit(allocator);
        self.vocab.deinit(allocator);
    }
};

const JsonString = struct {
    bytes: []const u8,
    owned: ?[]u8,

    fn deinit(self: *JsonString, allocator: std.mem.Allocator) void {
        if (self.owned) |owned| {
            allocator.free(owned);
        }
        self.* = undefined;
    }
};

fn scannerError(err: anyerror) Error {
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.InvalidJson,
    };
}

fn next(scanner: *std.json.Scanner) Error!std.json.Token {
    return scanner.next() catch |err| return scannerError(err);
}

fn skipValue(scanner: *std.json.Scanner) Error!void {
    scanner.skipValue() catch |err| return scannerError(err);
}

fn nextAlloc(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
) Error!std.json.Token {
    return scanner.nextAlloc(allocator, .alloc_if_needed) catch |err| {
        return scannerError(err);
    };
}

fn nextKey(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
) Error!?JsonString {
    const token = try nextAlloc(scanner, allocator);
    return switch (token) {
        .object_end => null,
        .string => |bytes| JsonString{ .bytes = bytes, .owned = null },
        .allocated_string => |bytes| blk: {
            const owned: []u8 = bytes;
            break :blk JsonString{ .bytes = owned, .owned = owned };
        },
        else => error.InvalidJson,
    };
}

fn nextArrayString(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
) Error!?JsonString {
    const token = try nextAlloc(scanner, allocator);
    return switch (token) {
        .array_end => null,
        .string => |bytes| JsonString{ .bytes = bytes, .owned = null },
        .allocated_string => |bytes| blk: {
            const owned: []u8 = bytes;
            break :blk JsonString{ .bytes = owned, .owned = owned };
        },
        else => error.InvalidJson,
    };
}

fn nextString(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
) Error!JsonString {
    const token = try nextAlloc(scanner, allocator);
    return switch (token) {
        .string => |bytes| JsonString{ .bytes = bytes, .owned = null },
        .allocated_string => |bytes| blk: {
            const owned: []u8 = bytes;
            break :blk JsonString{ .bytes = owned, .owned = owned };
        },
        else => error.InvalidJson,
    };
}

fn parseU32(bytes: []const u8) Error!u32 {
    return std.fmt.parseInt(u32, bytes, 10) catch return error.InvalidJson;
}

fn nextU32(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
) Error!u32 {
    const token = try nextAlloc(scanner, allocator);
    return switch (token) {
        .number => |bytes| parseU32(bytes),
        .allocated_number => |bytes| blk: {
            defer allocator.free(bytes);
            break :blk parseU32(bytes);
        },
        else => error.InvalidJson,
    };
}

fn expectObjectBegin(scanner: *std.json.Scanner) Error!void {
    switch (try next(scanner)) {
        .object_begin => {},
        else => return error.InvalidJson,
    }
}

fn expectArrayBegin(scanner: *std.json.Scanner) Error!void {
    switch (try next(scanner)) {
        .array_begin => {},
        else => return error.InvalidJson,
    }
}

fn expectArrayEnd(scanner: *std.json.Scanner) Error!void {
    switch (try next(scanner)) {
        .array_end => {},
        else => return error.InvalidJson,
    }
}

fn expectNull(scanner: *std.json.Scanner) Error!void {
    switch (try next(scanner)) {
        .null => {},
        else => return error.UnsupportedPipeline,
    }
}

fn expectFalse(scanner: *std.json.Scanner) Error!void {
    switch (try next(scanner)) {
        .false => {},
        else => return error.UnsupportedPipeline,
    }
}

fn expectBool(scanner: *std.json.Scanner) Error!bool {
    return switch (try next(scanner)) {
        .true => true,
        .false => false,
        else => error.InvalidJson,
    };
}

fn expectString(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
    expected: []const u8,
) Error!void {
    var actual = try nextString(scanner, allocator);
    defer actual.deinit(allocator);
    if (!std.mem.eql(u8, actual.bytes, expected)) {
        return error.UnsupportedPipeline;
    }
}

fn expectEmptyString(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
) Error!void {
    try expectString(scanner, allocator, "");
}

/// Parses only the supported pipeline, materializing owned vocabulary, merge
/// and added-token arrays but never a dynamically typed JSON tree.
pub fn parse(
    allocator: std.mem.Allocator,
    source: []const u8,
    detection: Detection,
) Error!Parsed {
    if (detection.family != .bpe_byte_level) return error.UnsupportedPipeline;
    var scanner = std.json.Scanner.initCompleteInput(allocator, source);
    defer scanner.deinit();
    var builder: Builder = .{};
    errdefer builder.deinit(allocator);

    var added_seen = false;
    var normalizer_seen = false;
    var pre_tokenizer_seen = false;
    var post_processor_seen = false;
    var decoder_seen = false;
    var model_seen = false;

    try expectObjectBegin(&scanner);
    while (try nextKey(&scanner, allocator)) |key_value| {
        var key = key_value;
        defer key.deinit(allocator);
        if (std.mem.eql(u8, key.bytes, "added_tokens")) {
            if (added_seen) return error.InvalidJson;
            added_seen = true;
            try parseAddedTokens(&scanner, allocator, &builder, detection.normalizer);
        } else if (std.mem.eql(u8, key.bytes, "normalizer")) {
            if (normalizer_seen) return error.InvalidJson;
            normalizer_seen = true;
            try parseNormalizer(&scanner, allocator, detection.normalizer);
        } else if (std.mem.eql(u8, key.bytes, "pre_tokenizer")) {
            if (pre_tokenizer_seen) return error.InvalidJson;
            pre_tokenizer_seen = true;
            try parsePreTokenizer(&scanner, allocator, detection.grammar);
        } else if (std.mem.eql(u8, key.bytes, "post_processor")) {
            if (post_processor_seen) return error.InvalidJson;
            post_processor_seen = true;
            try parsePostProcessor(&scanner, allocator, detection.grammar);
        } else if (std.mem.eql(u8, key.bytes, "decoder")) {
            if (decoder_seen) return error.InvalidJson;
            decoder_seen = true;
            try parseDecoder(&scanner, allocator, detection.grammar);
        } else if (std.mem.eql(u8, key.bytes, "model")) {
            if (model_seen) return error.InvalidJson;
            model_seen = true;
            try parseModel(&scanner, allocator, &builder, detection);
        } else {
            try skipValue(&scanner);
        }
    }
    switch (try next(&scanner)) {
        .end_of_document => {},
        else => return error.InvalidJson,
    }

    if (!added_seen) return error.UnsupportedPipeline;
    if (!normalizer_seen) return error.UnsupportedPipeline;
    if (!pre_tokenizer_seen) return error.UnsupportedPipeline;
    if (!post_processor_seen) return error.UnsupportedPipeline;
    if (!decoder_seen) return error.UnsupportedPipeline;
    if (!model_seen) return error.UnsupportedPipeline;

    const vocab = try builder.vocab.toOwnedSlice(allocator);
    errdefer {
        for (vocab) |entry| allocator.free(entry.bytes);
        allocator.free(vocab);
    }
    const merges = try builder.merges.toOwnedSlice(allocator);
    errdefer {
        for (merges) |merge| {
            allocator.free(merge.left);
            allocator.free(merge.right);
        }
        allocator.free(merges);
    }
    const added = try builder.added.toOwnedSlice(allocator);
    errdefer {
        for (added) |added_token| allocator.free(added_token.content);
        allocator.free(added);
    }
    return .{
        .vocab = vocab,
        .merges = merges,
        .added = added,
        .grammar = detection.grammar,
        .normalizer = detection.normalizer,
        .ignore_merges = detection.ignore_merges,
    };
}

const RegexPresence = enum {
    missing,
    disabled,
    enabled,
};

const ByteLevelConfig = struct {
    add_prefix_space: bool,
    trim_offsets: bool,
    use_regex: RegexPresence,
};

fn expectBoolValue(scanner: *std.json.Scanner, expected: bool) Error!void {
    const actual = try expectBool(scanner);
    if (actual != expected) return error.UnsupportedPipeline;
}

fn parseNormalizer(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
    normalizer: model.Normalizer,
) Error!void {
    if (normalizer == .none) {
        try expectNull(scanner);
        return;
    }

    var type_seen = false;
    var normalizers_seen = false;
    try expectObjectBegin(scanner);
    while (try nextKey(scanner, allocator)) |key_value| {
        var key = key_value;
        defer key.deinit(allocator);
        if (std.mem.eql(u8, key.bytes, "type")) {
            if (type_seen) return error.InvalidJson;
            type_seen = true;
            try expectString(
                scanner,
                allocator,
                if (normalizer == .nfc) "NFC" else "Sequence",
            );
        } else if (normalizer == .identity and
            std.mem.eql(u8, key.bytes, "normalizers"))
        {
            if (normalizers_seen) return error.InvalidJson;
            normalizers_seen = true;
            try expectArrayBegin(scanner);
            try expectArrayEnd(scanner);
        } else {
            return error.UnsupportedPipeline;
        }
    }
    if (!type_seen) return error.UnsupportedPipeline;
    if (normalizer == .identity and !normalizers_seen) {
        return error.UnsupportedPipeline;
    }
}

fn parseByteLevel(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
    config: ByteLevelConfig,
) Error!void {
    var type_seen = false;
    var prefix_seen = false;
    var trim_seen = false;
    var regex_seen = false;
    try expectObjectBegin(scanner);
    while (try nextKey(scanner, allocator)) |key_value| {
        var key = key_value;
        defer key.deinit(allocator);
        if (std.mem.eql(u8, key.bytes, "type")) {
            if (type_seen) return error.InvalidJson;
            type_seen = true;
            try expectString(scanner, allocator, "ByteLevel");
        } else if (std.mem.eql(u8, key.bytes, "add_prefix_space")) {
            if (prefix_seen) return error.InvalidJson;
            prefix_seen = true;
            try expectBoolValue(scanner, config.add_prefix_space);
        } else if (std.mem.eql(u8, key.bytes, "trim_offsets")) {
            if (trim_seen) return error.InvalidJson;
            trim_seen = true;
            try expectBoolValue(scanner, config.trim_offsets);
        } else if (std.mem.eql(u8, key.bytes, "use_regex")) {
            if (regex_seen) return error.InvalidJson;
            regex_seen = true;
            switch (config.use_regex) {
                .missing => return error.UnsupportedPipeline,
                .disabled => try expectFalse(scanner),
                .enabled => try expectBoolValue(scanner, true),
            }
        } else {
            return error.UnsupportedPipeline;
        }
    }
    if (!type_seen) return error.UnsupportedPipeline;
    if (!prefix_seen) return error.UnsupportedPipeline;
    if (!trim_seen) return error.UnsupportedPipeline;
    if (config.use_regex == .missing) {
        if (regex_seen) return error.UnsupportedPipeline;
    } else {
        if (!regex_seen) return error.UnsupportedPipeline;
    }
}

fn parsePreTokenizer(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
    grammar: model.Grammar,
) Error!void {
    if (grammar == .gpt2_plain_byte_level) {
        return parseByteLevel(scanner, allocator, .{
            .add_prefix_space = false,
            .trim_offsets = true,
            .use_regex = .missing,
        });
    }

    var type_seen = false;
    var sequence_seen = false;
    try expectObjectBegin(scanner);
    while (try nextKey(scanner, allocator)) |key_value| {
        var key = key_value;
        defer key.deinit(allocator);
        if (std.mem.eql(u8, key.bytes, "type")) {
            if (type_seen) return error.InvalidJson;
            type_seen = true;
            try expectString(scanner, allocator, "Sequence");
        } else if (std.mem.eql(u8, key.bytes, "pretokenizers")) {
            if (sequence_seen) return error.InvalidJson;
            sequence_seen = true;
            try expectArrayBegin(scanner);
            switch (grammar) {
                .gpt2_split_byte_level => {
                    try parseSplit(scanner, allocator, specs.qwen_regex);
                },
                .llama3_split_byte_level => {
                    try parseSplit(scanner, allocator, specs.llama3_regex);
                },
                .deepseek_v4_triple_split => {
                    try parseSplit(scanner, allocator, specs.deepseek_digit_regex);
                    try parseSplit(scanner, allocator, specs.deepseek_cjk_regex);
                    try parseSplit(scanner, allocator, specs.deepseek_general_regex);
                },
                .gpt2_plain_byte_level => unreachable,
            }
            try parseByteLevel(scanner, allocator, .{
                .add_prefix_space = false,
                .trim_offsets = grammar != .gpt2_split_byte_level,
                .use_regex = .disabled,
            });
            try expectArrayEnd(scanner);
        } else {
            return error.UnsupportedPipeline;
        }
    }
    if (!type_seen) return error.UnsupportedPipeline;
    if (!sequence_seen) return error.UnsupportedPipeline;
}

fn parseSplit(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
    expected_regex: []const u8,
) Error!void {
    var type_seen = false;
    var pattern_seen = false;
    var behavior_seen = false;
    var invert_seen = false;
    try expectObjectBegin(scanner);
    while (try nextKey(scanner, allocator)) |key_value| {
        var key = key_value;
        defer key.deinit(allocator);
        if (std.mem.eql(u8, key.bytes, "type")) {
            if (type_seen) return error.InvalidJson;
            type_seen = true;
            try expectString(scanner, allocator, "Split");
        } else if (std.mem.eql(u8, key.bytes, "pattern")) {
            if (pattern_seen) return error.InvalidJson;
            pattern_seen = true;
            try parseSplitPattern(scanner, allocator, expected_regex);
        } else if (std.mem.eql(u8, key.bytes, "behavior")) {
            if (behavior_seen) return error.InvalidJson;
            behavior_seen = true;
            try expectString(scanner, allocator, "Isolated");
        } else if (std.mem.eql(u8, key.bytes, "invert")) {
            if (invert_seen) return error.InvalidJson;
            invert_seen = true;
            try expectFalse(scanner);
        } else {
            return error.UnsupportedPipeline;
        }
    }
    if (!type_seen) return error.UnsupportedPipeline;
    if (!pattern_seen) return error.UnsupportedPipeline;
    if (!behavior_seen) return error.UnsupportedPipeline;
    if (!invert_seen) return error.UnsupportedPipeline;
}

fn parseSplitPattern(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
    expected_regex: []const u8,
) Error!void {
    var regex_seen = false;
    try expectObjectBegin(scanner);
    while (try nextKey(scanner, allocator)) |key_value| {
        var key = key_value;
        defer key.deinit(allocator);
        if (!std.mem.eql(u8, key.bytes, "Regex")) {
            return error.UnsupportedPipeline;
        }
        if (regex_seen) return error.InvalidJson;
        regex_seen = true;
        try expectString(scanner, allocator, expected_regex);
    }
    if (!regex_seen) return error.UnsupportedPipeline;
}

fn parsePostProcessor(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
    grammar: model.Grammar,
) Error!void {
    switch (grammar) {
        .gpt2_split_byte_level => return parseByteLevel(scanner, allocator, .{
            .add_prefix_space = false,
            .trim_offsets = false,
            .use_regex = .disabled,
        }),
        .gpt2_plain_byte_level => return parseByteLevel(scanner, allocator, .{
            .add_prefix_space = true,
            .trim_offsets = false,
            .use_regex = .missing,
        }),
        .deepseek_v4_triple_split => return parseByteLevel(scanner, allocator, .{
            .add_prefix_space = true,
            .trim_offsets = false,
            .use_regex = .enabled,
        }),
        .llama3_split_byte_level => {},
    }

    var type_seen = false;
    var processors_seen = false;
    try expectObjectBegin(scanner);
    while (try nextKey(scanner, allocator)) |key_value| {
        var key = key_value;
        defer key.deinit(allocator);
        if (std.mem.eql(u8, key.bytes, "type")) {
            if (type_seen) return error.InvalidJson;
            type_seen = true;
            try expectString(scanner, allocator, "Sequence");
        } else if (std.mem.eql(u8, key.bytes, "processors")) {
            if (processors_seen) return error.InvalidJson;
            processors_seen = true;
            try expectArrayBegin(scanner);
            try parseByteLevel(scanner, allocator, .{
                .add_prefix_space = true,
                .trim_offsets = false,
                .use_regex = .enabled,
            });
            try parseLlamaTemplate(scanner, allocator);
            try expectArrayEnd(scanner);
        } else {
            return error.UnsupportedPipeline;
        }
    }
    if (!type_seen) return error.UnsupportedPipeline;
    if (!processors_seen) return error.UnsupportedPipeline;
}

fn parseDecoder(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
    grammar: model.Grammar,
) Error!void {
    const config: ByteLevelConfig = switch (grammar) {
        .gpt2_split_byte_level => .{
            .add_prefix_space = false,
            .trim_offsets = false,
            .use_regex = .disabled,
        },
        .gpt2_plain_byte_level => .{
            .add_prefix_space = true,
            .trim_offsets = true,
            .use_regex = .missing,
        },
        .llama3_split_byte_level, .deepseek_v4_triple_split => .{
            .add_prefix_space = true,
            .trim_offsets = true,
            .use_regex = .enabled,
        },
    };
    return parseByteLevel(scanner, allocator, config);
}

const TemplateItem = struct {
    special: bool,
    id: []const u8,
    type_id: u32,
};

const llama_bos = "<|begin_of_text|>";

fn parseLlamaTemplate(scanner: *std.json.Scanner, allocator: std.mem.Allocator) Error!void {
    const single = [_]TemplateItem{
        .{ .special = true, .id = llama_bos, .type_id = 0 },
        .{ .special = false, .id = "A", .type_id = 0 },
    };
    const pair = [_]TemplateItem{
        .{ .special = true, .id = llama_bos, .type_id = 0 },
        .{ .special = false, .id = "A", .type_id = 0 },
        .{ .special = true, .id = llama_bos, .type_id = 1 },
        .{ .special = false, .id = "B", .type_id = 1 },
    };
    var type_seen = false;
    var single_seen = false;
    var pair_seen = false;
    var specials_seen = false;
    try expectObjectBegin(scanner);
    while (try nextKey(scanner, allocator)) |key_value| {
        var key = key_value;
        defer key.deinit(allocator);
        if (std.mem.eql(u8, key.bytes, "type")) {
            if (type_seen) return error.InvalidJson;
            type_seen = true;
            try expectString(scanner, allocator, "TemplateProcessing");
        } else if (std.mem.eql(u8, key.bytes, "single")) {
            if (single_seen) return error.InvalidJson;
            single_seen = true;
            try parseTemplateArray(scanner, allocator, &single);
        } else if (std.mem.eql(u8, key.bytes, "pair")) {
            if (pair_seen) return error.InvalidJson;
            pair_seen = true;
            try parseTemplateArray(scanner, allocator, &pair);
        } else if (std.mem.eql(u8, key.bytes, "special_tokens")) {
            if (specials_seen) return error.InvalidJson;
            specials_seen = true;
            try parseLlamaSpecialTokens(scanner, allocator);
        } else {
            return error.UnsupportedPipeline;
        }
    }
    if (!type_seen) return error.UnsupportedPipeline;
    if (!single_seen) return error.UnsupportedPipeline;
    if (!pair_seen) return error.UnsupportedPipeline;
    if (!specials_seen) return error.UnsupportedPipeline;
}

fn parseTemplateArray(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
    expected: []const TemplateItem,
) Error!void {
    try expectArrayBegin(scanner);
    for (expected) |item| try parseTemplateItem(scanner, allocator, item);
    try expectArrayEnd(scanner);
}

fn parseTemplateItem(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
    expected: TemplateItem,
) Error!void {
    var wrapper_seen = false;
    try expectObjectBegin(scanner);
    while (try nextKey(scanner, allocator)) |key_value| {
        var key = key_value;
        defer key.deinit(allocator);
        if (wrapper_seen) return error.UnsupportedPipeline;
        wrapper_seen = true;
        const expected_key = if (expected.special) "SpecialToken" else "Sequence";
        if (!std.mem.eql(u8, key.bytes, expected_key)) {
            return error.UnsupportedPipeline;
        }
        var id_seen = false;
        var type_id_seen = false;
        try expectObjectBegin(scanner);
        while (try nextKey(scanner, allocator)) |field_value| {
            var field = field_value;
            defer field.deinit(allocator);
            if (std.mem.eql(u8, field.bytes, "id")) {
                if (id_seen) return error.InvalidJson;
                id_seen = true;
                try expectString(scanner, allocator, expected.id);
            } else if (std.mem.eql(u8, field.bytes, "type_id")) {
                if (type_id_seen) return error.InvalidJson;
                type_id_seen = true;
                if (try nextU32(scanner, allocator) != expected.type_id) {
                    return error.UnsupportedPipeline;
                }
            } else {
                return error.UnsupportedPipeline;
            }
        }
        if (!id_seen) return error.UnsupportedPipeline;
        if (!type_id_seen) return error.UnsupportedPipeline;
    }
    if (!wrapper_seen) return error.UnsupportedPipeline;
}

fn parseLlamaSpecialTokens(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
) Error!void {
    var bos_seen = false;
    try expectObjectBegin(scanner);
    while (try nextKey(scanner, allocator)) |key_value| {
        var key = key_value;
        defer key.deinit(allocator);
        if (bos_seen) return error.UnsupportedPipeline;
        bos_seen = true;
        if (!std.mem.eql(u8, key.bytes, llama_bos)) return error.UnsupportedPipeline;
        var id_seen = false;
        var ids_seen = false;
        var tokens_seen = false;
        try expectObjectBegin(scanner);
        while (try nextKey(scanner, allocator)) |field_value| {
            var field = field_value;
            defer field.deinit(allocator);
            if (std.mem.eql(u8, field.bytes, "id")) {
                if (id_seen) return error.InvalidJson;
                id_seen = true;
                try expectString(scanner, allocator, llama_bos);
            } else if (std.mem.eql(u8, field.bytes, "ids")) {
                if (ids_seen) return error.InvalidJson;
                ids_seen = true;
                try expectArrayBegin(scanner);
                if (try nextU32(scanner, allocator) != 128000) {
                    return error.UnsupportedPipeline;
                }
                try expectArrayEnd(scanner);
            } else if (std.mem.eql(u8, field.bytes, "tokens")) {
                if (tokens_seen) return error.InvalidJson;
                tokens_seen = true;
                try expectArrayBegin(scanner);
                try expectString(scanner, allocator, llama_bos);
                try expectArrayEnd(scanner);
            } else {
                return error.UnsupportedPipeline;
            }
        }
        if (!id_seen) return error.UnsupportedPipeline;
        if (!ids_seen) return error.UnsupportedPipeline;
        if (!tokens_seen) return error.UnsupportedPipeline;
    }
    if (!bos_seen) return error.UnsupportedPipeline;
}

fn parseModel(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
    builder: *Builder,
    detection: Detection,
) Error!void {
    const grammar = detection.grammar;
    const type_required = grammar != .gpt2_plain_byte_level;
    const fallback_required = type_required;
    const ignore_required = grammar == .gpt2_split_byte_level or
        grammar == .llama3_split_byte_level;
    const null_affixes = grammar == .llama3_split_byte_level or
        grammar == .deepseek_v4_triple_split;
    var type_seen = false;
    var dropout_seen = false;
    var unknown_seen = false;
    var prefix_seen = false;
    var suffix_seen = false;
    var fuse_seen = false;
    var fallback_seen = false;
    var ignore_seen = false;
    var vocab_seen = false;
    var merges_seen = false;

    try expectObjectBegin(scanner);
    while (try nextKey(scanner, allocator)) |key_value| {
        var key = key_value;
        defer key.deinit(allocator);
        if (std.mem.eql(u8, key.bytes, "type")) {
            if (!type_required) return error.UnsupportedPipeline;
            if (type_seen) return error.InvalidJson;
            type_seen = true;
            try expectString(scanner, allocator, "BPE");
        } else if (std.mem.eql(u8, key.bytes, "dropout")) {
            if (dropout_seen) return error.InvalidJson;
            dropout_seen = true;
            try expectNull(scanner);
        } else if (std.mem.eql(u8, key.bytes, "unk_token")) {
            if (unknown_seen) return error.InvalidJson;
            unknown_seen = true;
            try expectNull(scanner);
        } else if (std.mem.eql(u8, key.bytes, "continuing_subword_prefix")) {
            if (prefix_seen) return error.InvalidJson;
            prefix_seen = true;
            if (null_affixes) {
                try expectNull(scanner);
            } else {
                try expectEmptyString(scanner, allocator);
            }
        } else if (std.mem.eql(u8, key.bytes, "end_of_word_suffix")) {
            if (suffix_seen) return error.InvalidJson;
            suffix_seen = true;
            if (null_affixes) {
                try expectNull(scanner);
            } else {
                try expectEmptyString(scanner, allocator);
            }
        } else if (std.mem.eql(u8, key.bytes, "fuse_unk")) {
            if (fuse_seen) return error.InvalidJson;
            fuse_seen = true;
            try expectFalse(scanner);
        } else if (std.mem.eql(u8, key.bytes, "byte_fallback")) {
            if (!fallback_required) return error.UnsupportedPipeline;
            if (fallback_seen) return error.InvalidJson;
            fallback_seen = true;
            try expectFalse(scanner);
        } else if (std.mem.eql(u8, key.bytes, "ignore_merges")) {
            if (!ignore_required) return error.UnsupportedPipeline;
            if (ignore_seen) return error.InvalidJson;
            ignore_seen = true;
            try expectBoolValue(scanner, grammar == .llama3_split_byte_level);
        } else if (std.mem.eql(u8, key.bytes, "vocab")) {
            if (vocab_seen) return error.InvalidJson;
            vocab_seen = true;
            try parseVocab(scanner, allocator, builder, grammar);
        } else if (std.mem.eql(u8, key.bytes, "merges")) {
            if (merges_seen) return error.InvalidJson;
            merges_seen = true;
            try parseMerges(scanner, allocator, builder);
        } else {
            return error.UnsupportedPipeline;
        }
    }
    if (type_required and !type_seen) return error.UnsupportedPipeline;
    if (!dropout_seen) return error.UnsupportedPipeline;
    if (!unknown_seen) return error.UnsupportedPipeline;
    if (!prefix_seen) return error.UnsupportedPipeline;
    if (!suffix_seen) return error.UnsupportedPipeline;
    if (!fuse_seen) return error.UnsupportedPipeline;
    if (fallback_required and !fallback_seen) return error.UnsupportedPipeline;
    if (ignore_required and !ignore_seen) return error.UnsupportedPipeline;
    if (!vocab_seen) return error.UnsupportedPipeline;
    if (!merges_seen) return error.UnsupportedPipeline;
}

fn parseVocab(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
    builder: *Builder,
    grammar: model.Grammar,
) Error!void {
    try expectObjectBegin(scanner);
    while (try nextKey(scanner, allocator)) |key_value| {
        var key = key_value;
        defer key.deinit(allocator);
        const id = try nextU32(scanner, allocator);
        const bytes = decodeByteLevel(allocator, key.bytes) catch |err| literal: {
            if (err != error.InvalidVocab) return err;
            if (grammar != .deepseek_v4_triple_split) return err;
            if (id >= 3) return err;
            // DeepSeek's three low aliases are literal UTF-8, not ByteLevel
            // spellings. Tokenizers falls back to the whole token verbatim.
            break :literal try allocator.dupe(u8, key.bytes);
        };
        errdefer allocator.free(bytes);
        try builder.vocab.append(allocator, .{ .id = id, .bytes = bytes });
    }
}

fn parseMerges(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
    builder: *Builder,
) Error!void {
    try expectArrayBegin(scanner);
    while (try nextArrayString(scanner, allocator)) |merge_value| {
        var merge_string = merge_value;
        defer merge_string.deinit(allocator);
        const separator = std.mem.indexOfScalar(u8, merge_string.bytes, ' ') orelse {
            return error.InvalidMerges;
        };
        if (separator == 0) return error.InvalidMerges;
        if (separator + 1 >= merge_string.bytes.len) return error.InvalidMerges;
        const left = decodeMergePart(allocator, merge_string.bytes[0..separator]) catch |err| {
            return err;
        };
        errdefer allocator.free(left);
        const right = decodeMergePart(allocator, merge_string.bytes[separator + 1 ..]) catch |err| {
            return err;
        };
        errdefer allocator.free(right);
        try builder.merges.append(allocator, .{ .left = left, .right = right });
    }
}

fn decodeMergePart(allocator: std.mem.Allocator, text: []const u8) Error![]u8 {
    return decodeByteLevel(allocator, text) catch |err| {
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.InvalidVocab => error.InvalidMerges,
            else => unreachable,
        };
    };
}

fn decodeByteLevel(allocator: std.mem.Allocator, text: []const u8) Error![]u8 {
    var decoded = try std.ArrayList(u8).initCapacity(allocator, text.len);
    errdefer decoded.deinit(allocator);
    var byte_index: usize = 0;
    while (byte_index < text.len) {
        const sequence_len = std.unicode.utf8ByteSequenceLength(text[byte_index]) catch {
            return error.InvalidVocab;
        };
        const next_index = std.math.add(usize, byte_index, sequence_len) catch {
            return error.InvalidVocab;
        };
        if (next_index > text.len) return error.InvalidVocab;
        const codepoint = std.unicode.utf8Decode(text[byte_index..next_index]) catch {
            return error.InvalidVocab;
        };
        if (codepoint >= model.canonical_byte_inverse.len) {
            return error.InvalidVocab;
        }
        const mapped = model.canonical_byte_inverse[codepoint];
        if (mapped == 0xffff) return error.InvalidVocab;
        decoded.appendAssumeCapacity(@intCast(mapped));
        byte_index = next_index;
    }
    return decoded.toOwnedSlice(allocator);
}

fn parseAddedTokens(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
    builder: *Builder,
    normalizer: model.Normalizer,
) Error!void {
    try expectArrayBegin(scanner);
    while (true) {
        const token = try next(scanner);
        switch (token) {
            .array_end => break,
            .object_begin => try parseAddedToken(
                scanner,
                allocator,
                builder,
                normalizer,
            ),
            else => return error.InvalidJson,
        }
    }
}

fn parseAddedToken(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
    builder: *Builder,
    normalizer: model.Normalizer,
) Error!void {
    var id: ?u32 = null;
    var content: ?[]u8 = null;
    errdefer if (content) |owned| allocator.free(owned);
    var special: ?bool = null;
    var normalized: ?bool = null;
    var lstrip_seen = false;
    var rstrip_seen = false;
    var single_word_seen = false;

    while (try nextKey(scanner, allocator)) |key_value| {
        var key = key_value;
        defer key.deinit(allocator);
        if (std.mem.eql(u8, key.bytes, "id")) {
            if (id != null) return error.InvalidJson;
            id = try nextU32(scanner, allocator);
        } else if (std.mem.eql(u8, key.bytes, "content")) {
            if (content != null) return error.InvalidJson;
            var value = try nextString(scanner, allocator);
            if (value.owned) |owned| {
                content = owned;
                value.owned = null;
            } else {
                content = try allocator.dupe(u8, value.bytes);
            }
            value.deinit(allocator);
        } else if (std.mem.eql(u8, key.bytes, "special")) {
            if (special != null) return error.InvalidJson;
            special = try expectBool(scanner);
        } else if (std.mem.eql(u8, key.bytes, "normalized")) {
            if (normalized != null) return error.InvalidJson;
            normalized = try expectBool(scanner);
        } else if (std.mem.eql(u8, key.bytes, "lstrip")) {
            if (lstrip_seen) return error.InvalidJson;
            lstrip_seen = true;
            try expectFalse(scanner);
        } else if (std.mem.eql(u8, key.bytes, "rstrip")) {
            if (rstrip_seen) return error.InvalidJson;
            rstrip_seen = true;
            try expectFalse(scanner);
        } else if (std.mem.eql(u8, key.bytes, "single_word")) {
            if (single_word_seen) return error.InvalidJson;
            single_word_seen = true;
            try expectFalse(scanner);
        } else {
            return error.UnsupportedPipeline;
        }
    }

    const token_normalized = normalized orelse return error.UnsupportedPipeline;
    if (token_normalized and normalizer == .nfc) return error.UnsupportedPipeline;
    if (!lstrip_seen) return error.UnsupportedPipeline;
    if (!rstrip_seen) return error.UnsupportedPipeline;
    if (!single_word_seen) return error.UnsupportedPipeline;
    const token_id = id orelse return error.InvalidAdded;
    const token_special = special orelse return error.InvalidAdded;
    const token_content = content orelse return error.InvalidAdded;
    if (token_content.len == 0) return error.InvalidAdded;
    try builder.added.append(allocator, .{
        .id = token_id,
        .content = token_content,
        .special = token_special,
        .normalized = token_normalized,
    });
    content = null;
}

test "merge separator is absent from the byte-level Unicode image" {
    // U+0020 cannot occur in either merge side: original space maps to U+0120.
    for (model.byte_to_unicode) |codepoint| {
        try std.testing.expect(codepoint != 0x20);
    }
}

test "the pinned split regex is the fixture grammar" {
    // This literal is the decoded value at pre_tokenizer.pretokenizers[0].
    // Comparing length and a few significant operators guards accidental edits.
    try std.testing.expect(std.mem.startsWith(u8, pinned_split_regex, "(?i:'s|'t|'re"));
    try std.testing.expect(std.mem.endsWith(u8, pinned_split_regex, "\\s+(?!\\S)|\\s+"));
    try std.testing.expect(std.mem.indexOf(u8, pinned_split_regex, "[\\p{L}\\p{M}]+") != null);
}
