const std = @import("std");
const categories = @import("../unicode/cat_tables.zig");
const deepseek_categories = @import("grammars/deepseek_tables.zig");
const specs = @import("grammars/specs.zig");
const ascii = @import("../simd/ascii.zig");
const scanner_simd = @import("scanner_simd.zig");
const block_scanner = @import("block_scanner.zig");

pub const Grammar = specs.Grammar;

pub const SplitOptions = struct {
    /// Disable this per call for scalar differential checks or backend ablation.
    use_simd: bool = true,
    /// Select the 64-byte bit-parallel GPT-2 scanner when SIMD is enabled.
    /// False retains the existing run scanner as the differential baseline.
    gpt2_block: bool = true,
};

pub const FusedOptions = struct {
    use_simd: bool = true,
    /// N3a stops at the first true attention point; N3b retains a raw split
    /// skeleton for localized repair and therefore completes the optimistic scan.
    stop_on_attention: bool = true,
};

pub const Split = struct {
    start: u32,
    end: u32,
};

const Decoded = struct {
    code_point: u21,
    len: u8,
};

const NullObserver = struct {
    fn decoded(_: *const @This(), _: usize, _: u21) void {}
    fn hasAttention(_: *const @This()) bool {
        return false;
    }
};

const null_observer: NullObserver = .{};

/// Decode once for both the grammar and an experimental NFC observer. ASCII is
/// already proven NFC-clear and does not pay for a candidate-table lookup.
fn decodeObserved(text: []const u8, index: usize, observer: anytype) !Decoded {
    const result = try decodeAt(text, index);
    if (result.len > 1) observer.decoded(index, result.code_point);
    return result;
}

const WhiteSpaceRun = struct {
    end: usize,
    last_start: usize,
    last_newline_end: ?usize,
};

const Stage = enum {
    qwen,
    gpt2,
    llama3,
    deepseek_digits,
    deepseek_cjk,
    deepseek_general,
};

const LetterGrammar = enum {
    qwen,
    gpt2,
    llama3,
    deepseek,
};

const NumberGrammar = enum {
    single,
    gpt2,
    triple,
};

const PunctuationGrammar = enum {
    qwen,
    gpt2,
    llama3,
    deepseek,
};

const ContractionFolding = enum {
    sensitive,
    ascii_and_long_s,
};

const contraction_alternatives = [_][]const u8{
    "'s", "'t", "'re", "'ve", "'m", "'ll", "'d",
};

const utf8_validation_block_len = 32;

const AsciiByteClass = enum {
    letter,
    digit,
    space,
    apostrophe,
    other_whitespace,
    punctuation,
    high_bit,
};

fn buildAsciiByteClasses() [256]AsciiByteClass {
    var table: [256]AsciiByteClass = undefined;
    for (&table, 0..) |*class, byte| {
        class.* = switch (byte) {
            'A'...'Z', 'a'...'z' => .letter,
            '0'...'9' => .digit,
            ' ' => .space,
            '\'' => .apostrophe,
            0x09...0x0d => .other_whitespace,
            0x80...0xff => .high_bit,
            else => .punctuation,
        };
    }
    return table;
}

const ascii_byte_classes = buildAsciiByteClasses();

// Short English words stay scalar; vector classification is reserved for runs
// with enough remaining bytes to amortize block setup.
const ascii_run_scalar_prefix = 4;
const ascii_run_simd_min = 16;

/// Validate without normalizing or changing the input. This is separate from
/// split because added-token contents must be validated even when they are
/// removed before the grammar runs.
pub fn validateUtf8(text: []const u8) error{InvalidUtf8}!void {
    _ = try validateUtf8WithAsciiProof(text, true);
}

/// Classify ASCII without repeating UTF-8 validation when the caller has
/// already established validity. This proof still selects NFC bypass and
/// parallel eligibility; it is not a validation substitute on checked paths.
pub fn isAscii(text: []const u8) bool {
    const Block = @Vector(utf8_validation_block_len, u8);
    var index: usize = 0;
    while (text.len - index >= utf8_validation_block_len) {
        const block: Block = text[index..][0..utf8_validation_block_len].*;
        const non_ascii = block >= @as(Block, @splat(0x80));
        if (@reduce(.Or, non_ascii)) return false;
        index += utf8_validation_block_len;
    }
    for (text[index..]) |byte| {
        if (byte >= 0x80) return false;
    }
    return true;
}

/// Validate UTF-8 and return whether every byte is ASCII. Vector blocks skip
/// the common ASCII case; the first block containing a non-ASCII byte and the
/// final partial block retain the scalar decoder's exact acceptance rules.
/// Disabling the proof selects the original scalar loop and returns false.
pub fn validateUtf8WithAsciiProof(
    text: []const u8,
    use_ascii_proof: bool,
) error{InvalidUtf8}!bool {
    if (!use_ascii_proof) {
        try validateUtf8Scalar(text);
        return false;
    }

    const Block = @Vector(utf8_validation_block_len, u8);
    var index: usize = 0;
    var all_ascii = true;
    while (text.len - index >= utf8_validation_block_len) {
        const block: Block = text[index..][0..utf8_validation_block_len].*;
        const non_ascii = block >= @as(Block, @splat(0x80));
        if (@reduce(.Or, non_ascii)) {
            all_ascii = false;
            break;
        }
        index += utf8_validation_block_len;
    }
    while (index < text.len) {
        if (text[index] >= 0x80) all_ascii = false;
        const decoded = try decodeAt(text, index);
        index += decoded.len;
    }
    return all_ascii;
}

fn validateUtf8Scalar(text: []const u8) error{InvalidUtf8}!void {
    var index: usize = 0;
    while (index < text.len) {
        const decoded = try decodeAt(text, index);
        index += decoded.len;
    }
}

/// Preserve the original Qwen entry point for encode.zig. Model dispatch can
/// select another grammar without changing the existing caller's behavior.
pub fn split(
    allocator: std.mem.Allocator,
    text: []const u8,
    out: *std.ArrayList(Split),
) !void {
    try splitWithGrammar(allocator, text, .qwen, out);
}

/// Append isolated pre-token byte ranges for the selected model grammar.
/// Qwen, GPT-2, and Llama matches cover every scalar. DeepSeek's Isolated
/// semantics also retain unmatched gaps, so its output still covers every byte.
pub fn splitWithGrammar(
    allocator: std.mem.Allocator,
    text: []const u8,
    grammar: Grammar,
    out: *std.ArrayList(Split),
) !void {
    try splitWithGrammarOptions(allocator, text, grammar, out, .{});
}

/// Select scalar or ASCII-accelerated scanning without changing the frozen
/// entry points used by encode.zig and model integration.
pub fn splitWithGrammarOptions(
    allocator: std.mem.Allocator,
    text: []const u8,
    grammar: Grammar,
    out: *std.ArrayList(Split),
    options: SplitOptions,
) !void {
    if (text.len > std.math.maxInt(u32)) return error.Unsupported;

    switch (grammar) {
        .qwen => try splitFullyMatchedOptions(
            allocator,
            text,
            .qwen,
            0,
            out,
            options.use_simd,
        ),
        .gpt2 => {
            if (options.use_simd and options.gpt2_block) {
                try block_scanner.splitGpt2(allocator, text, out, decodeAt);
            } else {
                try splitFullyMatchedOptions(
                    allocator,
                    text,
                    .gpt2,
                    0,
                    out,
                    options.use_simd,
                );
            }
        },
        .llama3 => try splitFullyMatchedOptions(
            allocator,
            text,
            .llama3,
            0,
            out,
            options.use_simd,
        ),
        .deepseek_v4 => try splitDeepseek(
            allocator,
            text,
            out,
            options.use_simd,
        ),
    }
}

/// Compose digit, CJK, and general Splits in their serialized order. Every
/// later stage runs independently inside each earlier range: it may subdivide
/// that range, but no code path can rejoin two ranges from an earlier stage.
fn splitDeepseek(
    allocator: std.mem.Allocator,
    text: []const u8,
    out: *std.ArrayList(Split),
    use_simd: bool,
) !void {
    if (use_simd) {
        try splitDeepseekStreaming(allocator, text, out, true);
    } else {
        try splitDeepseekStreaming(allocator, text, out, false);
    }
}

const DeepseekRange = struct {
    start: usize,
    end: usize,
};

const DeepseekDigitRange = struct {
    range: DeepseekRange,
    all_ascii: bool,
};

const DeepseekDigitMatch = struct {
    end: usize,
    all_ascii: bool,
};

/// Yield the same matched and unmatched ranges as isolated digit splitting.
/// ASCII provenance is recorded as the digit matcher consumes each range so
/// the CJK stage can be bypassed without a separate classification pass.
const DeepseekDigitRangeIterator = struct {
    text: []const u8,
    index: usize = 0,
    gap_start: usize = 0,
    gap_all_ascii: bool = true,
    pending_match: ?DeepseekDigitRange = null,

    fn init(text: []const u8) DeepseekDigitRangeIterator {
        return .{ .text = text };
    }

    fn next(
        self: *DeepseekDigitRangeIterator,
        comptime use_simd: bool,
    ) !?DeepseekDigitRange {
        std.debug.assert(self.index <= self.text.len);
        std.debug.assert(self.gap_start <= self.index);

        if (self.pending_match) |matched| {
            self.pending_match = null;
            return matched;
        }

        while (self.index < self.text.len) {
            const match_start = self.index;
            if (try matchDeepseekDigitsFastDetailed(
                self.text,
                match_start,
                use_simd,
            )) |matched| {
                std.debug.assert(matched.end > match_start);
                std.debug.assert(matched.end <= self.text.len);
                const matched_range = DeepseekDigitRange{
                    .range = .{
                        .start = match_start,
                        .end = matched.end,
                    },
                    .all_ascii = matched.all_ascii,
                };
                self.index = matched.end;

                if (self.gap_start < match_start) {
                    const gap = DeepseekDigitRange{
                        .range = .{
                            .start = self.gap_start,
                            .end = match_start,
                        },
                        .all_ascii = self.gap_all_ascii,
                    };
                    self.pending_match = matched_range;
                    self.gap_start = matched.end;
                    self.gap_all_ascii = true;
                    return gap;
                }

                self.gap_start = matched.end;
                self.gap_all_ascii = true;
                return matched_range;
            }

            if (self.text[match_start] >= 0x80) self.gap_all_ascii = false;
            const decoded = try decodeAt(self.text, match_start);
            self.index += decoded.len;
        }

        if (self.gap_start < self.text.len) {
            const gap = DeepseekDigitRange{
                .range = .{
                    .start = self.gap_start,
                    .end = self.text.len,
                },
                .all_ascii = self.gap_all_ascii,
            };
            self.gap_start = self.text.len;
            self.gap_all_ascii = true;
            return gap;
        }
        return null;
    }
};

/// Apply isolated CJK matching inside one digit range. The bounded slice
/// prevents a match from crossing that earlier stage's boundary; returned
/// offsets remain relative to the original input.
const DeepseekCjkRangeIterator = struct {
    text: []const u8,
    base_offset: usize,
    index: usize = 0,
    gap_start: usize = 0,
    pending_match: ?DeepseekRange = null,

    fn init(text: []const u8, range: DeepseekRange) DeepseekCjkRangeIterator {
        std.debug.assert(range.start < range.end);
        std.debug.assert(range.end <= text.len);
        return .{
            .text = text[range.start..range.end],
            .base_offset = range.start,
        };
    }

    fn next(self: *DeepseekCjkRangeIterator) !?DeepseekRange {
        std.debug.assert(self.index <= self.text.len);
        std.debug.assert(self.gap_start <= self.index);

        if (self.pending_match) |matched| {
            self.pending_match = null;
            return matched;
        }

        while (self.index < self.text.len) {
            const match_start = self.index;
            if (try matchDeepseekCjkFast(self.text, match_start)) |match_end| {
                std.debug.assert(match_end > match_start);
                std.debug.assert(match_end <= self.text.len);
                const matched_range = DeepseekRange{
                    .start = self.base_offset + match_start,
                    .end = self.base_offset + match_end,
                };
                self.index = match_end;

                if (self.gap_start < match_start) {
                    const gap = DeepseekRange{
                        .start = self.base_offset + self.gap_start,
                        .end = self.base_offset + match_start,
                    };
                    self.pending_match = matched_range;
                    self.gap_start = match_end;
                    return gap;
                }

                self.gap_start = match_end;
                return matched_range;
            }

            const decoded = try decodeAt(self.text, match_start);
            self.index += decoded.len;
        }

        if (self.gap_start < self.text.len) {
            const gap = DeepseekRange{
                .start = self.base_offset + self.gap_start,
                .end = self.base_offset + self.text.len,
            };
            self.gap_start = self.text.len;
            return gap;
        }
        return null;
    }
};

fn splitDeepseekGeneralRange(
    allocator: std.mem.Allocator,
    text: []const u8,
    range: DeepseekRange,
    out: *std.ArrayList(Split),
    comptime use_simd: bool,
) !void {
    std.debug.assert(range.start < range.end);
    std.debug.assert(range.end <= text.len);
    try splitIsolated(
        allocator,
        text[range.start..range.end],
        .deepseek_general,
        range.start,
        out,
        use_simd,
    );
}

/// Stream the three ordered isolation stages without materializing their
/// intermediate range arrays. Every stage still evaluates the same bounded
/// slices as the original pipeline, including their independent gap ends.
fn splitDeepseekStreaming(
    allocator: std.mem.Allocator,
    text: []const u8,
    out: *std.ArrayList(Split),
    comptime use_simd: bool,
) !void {
    var digits = DeepseekDigitRangeIterator.init(text);
    while (try digits.next(use_simd)) |digit| {
        if (digit.all_ascii) {
            // Every CJK production starts with a non-ASCII scalar, so this
            // stage would emit one unmatched range identical to its input.
            try splitDeepseekGeneralRange(
                allocator,
                text,
                digit.range,
                out,
                use_simd,
            );
            continue;
        }

        var cjk = DeepseekCjkRangeIterator.init(text, digit.range);
        while (try cjk.next()) |cjk_range| {
            try splitDeepseekGeneralRange(
                allocator,
                text,
                cjk_range,
                out,
                use_simd,
            );
        }
    }
}

fn splitFullyMatchedOptions(
    allocator: std.mem.Allocator,
    text: []const u8,
    comptime stage: Stage,
    base_offset: usize,
    out: *std.ArrayList(Split),
    use_simd: bool,
) !void {
    if (use_simd) {
        try splitFullyMatched(allocator, text, stage, base_offset, out, true);
    } else {
        try splitFullyMatched(allocator, text, stage, base_offset, out, false);
    }
}

/// Reproduce leftmost-first matching for grammars whose alternatives cover all
/// valid UTF-8. Failure is a hard error rather than permission to skip input.
/// Stage and SIMD selection are compile-time so neither dispatch remains in the
/// per-position loop.
fn splitFullyMatched(
    allocator: std.mem.Allocator,
    text: []const u8,
    comptime stage: Stage,
    base_offset: usize,
    out: *std.ArrayList(Split),
    comptime use_simd: bool,
) !void {
    var index: usize = 0;
    while (index < text.len) {
        const start = index;
        const match_end = (try switch (stage) {
            .qwen => matchQwenFast(text, index, use_simd),
            .gpt2 => matchGpt2Fast(text, index, use_simd),
            .llama3 => matchLlama3Fast(text, index, use_simd),
            .deepseek_digits => matchDeepseekDigitsFast(text, index, use_simd),
            .deepseek_cjk => matchDeepseekCjkFast(text, index),
            .deepseek_general => matchDeepseekGeneralFast(text, index, use_simd),
        }) orelse return error.Unsupported;
        std.debug.assert(match_end > start);
        std.debug.assert(match_end <= text.len);
        try appendRange(allocator, base_offset, start, match_end, out);
        index = match_end;
    }
}

/// Optimistically split raw Qwen text while sharing every non-ASCII scalar
/// decode with the NFC observer. The output remains uncommitted to downstream
/// consumers until the caller certifies or repairs the normalization unit.
/// Returns false only when stop_on_attention requested an early exact replay.
pub fn splitQwenFused(
    allocator: std.mem.Allocator,
    text: []const u8,
    base_offset: usize,
    out: *std.ArrayList(Split),
    observer: anytype,
    options: FusedOptions,
) !bool {
    if (text.len > std.math.maxInt(u32)) return error.Unsupported;
    var index: usize = 0;
    while (index < text.len) {
        const start = index;
        const match_end = (if (options.use_simd)
            try matchQwenFastObserved(text, index, true, observer)
        else
            try matchQwenFastObserved(text, index, false, observer)) orelse
            return error.Unsupported;
        std.debug.assert(match_end > start);
        std.debug.assert(match_end <= text.len);
        try appendRange(allocator, base_offset, start, match_end, out);
        index = match_end;
        if (options.stop_on_attention and observer.hasAttention()) return false;
    }
    return true;
}

fn splitIsolatedOptions(
    allocator: std.mem.Allocator,
    text: []const u8,
    comptime stage: Stage,
    base_offset: usize,
    out: *std.ArrayList(Split),
    use_simd: bool,
) !void {
    if (use_simd) {
        try splitIsolated(allocator, text, stage, base_offset, out, true);
    } else {
        try splitIsolated(allocator, text, stage, base_offset, out, false);
    }
}

/// Reproduce tokenizers' Isolated behavior, including unmatched gaps. The
/// search advances one scalar at a time until the leftmost match; gaps become
/// their own ranges instead of being dropped or merged across a match.
fn splitIsolated(
    allocator: std.mem.Allocator,
    text: []const u8,
    comptime stage: Stage,
    base_offset: usize,
    out: *std.ArrayList(Split),
    comptime use_simd: bool,
) !void {
    var index: usize = 0;
    var gap_start: usize = 0;
    while (index < text.len) {
        if (try matchAt(stage, text, index, use_simd)) |match_end| {
            std.debug.assert(match_end > index);
            std.debug.assert(match_end <= text.len);
            if (gap_start < index) {
                try appendRange(allocator, base_offset, gap_start, index, out);
            }
            try appendRange(allocator, base_offset, index, match_end, out);
            index = match_end;
            gap_start = match_end;
        } else {
            const decoded = try decodeAt(text, index);
            index += decoded.len;
        }
    }
    if (gap_start < text.len) {
        try appendRange(allocator, base_offset, gap_start, text.len, out);
    }
}

fn appendRange(
    allocator: std.mem.Allocator,
    base_offset: usize,
    start: usize,
    end: usize,
    out: *std.ArrayList(Split),
) !void {
    std.debug.assert(end > start);
    std.debug.assert(base_offset <= std.math.maxInt(u32));
    std.debug.assert(end <= std.math.maxInt(u32) - base_offset);
    try out.append(allocator, .{
        .start = @intCast(base_offset + start),
        .end = @intCast(base_offset + end),
    });
}

fn matchAt(
    comptime stage: Stage,
    text: []const u8,
    index: usize,
    comptime use_simd: bool,
) !?usize {
    return switch (stage) {
        .qwen => matchQwenFast(text, index, use_simd),
        .gpt2 => matchGpt2Fast(text, index, use_simd),
        .llama3 => matchLlama3Fast(text, index, use_simd),
        .deepseek_digits => matchDeepseekDigitsFast(text, index, use_simd),
        .deepseek_cjk => matchDeepseekCjkFast(text, index),
        .deepseek_general => matchDeepseekGeneralFast(text, index, use_simd),
    };
}

fn matchQwen(text: []const u8, index: usize, use_simd: bool) !?usize {
    return matchQwenObserved(text, index, use_simd, &null_observer);
}

fn matchQwenObserved(
    text: []const u8,
    index: usize,
    use_simd: bool,
    observer: anytype,
) !?usize {
    var end = contractionEnd(text, index, .ascii_and_long_s);
    if (end == null) end = try letterRunEndObserved(
        text,
        index,
        .qwen,
        use_simd,
        observer,
    );
    if (end == null) end = try numberRunEndObserved(
        text,
        index,
        .single,
        use_simd,
        observer,
    );
    if (end == null) end = try punctuationEndObserved(
        text,
        index,
        .qwen,
        use_simd,
        observer,
    );
    if (end == null) end = try whiteSpaceEndObserved(
        text,
        index,
        true,
        use_simd,
        observer,
    );
    return end;
}

fn matchGpt2(text: []const u8, index: usize, use_simd: bool) !?usize {
    var end = contractionEnd(text, index, .sensitive);
    if (end == null) end = try letterRunEnd(text, index, .gpt2, use_simd);
    if (end == null) end = try numberRunEnd(text, index, .gpt2, use_simd);
    if (end == null) end = try punctuationEnd(text, index, .gpt2, use_simd);
    if (end == null) end = try whiteSpaceEnd(text, index, false, use_simd);
    return end;
}

fn matchLlama3(text: []const u8, index: usize, use_simd: bool) !?usize {
    var end = contractionEnd(text, index, .ascii_and_long_s);
    if (end == null) end = try letterRunEnd(text, index, .llama3, use_simd);
    if (end == null) end = try numberRunEnd(text, index, .triple, use_simd);
    if (end == null) end = try punctuationEnd(text, index, .llama3, use_simd);
    if (end == null) end = try whiteSpaceEnd(text, index, true, use_simd);
    return end;
}

fn matchDeepseekGeneral(text: []const u8, index: usize, use_simd: bool) !?usize {
    var end = asciiPunctuationWordEnd(text, index, use_simd);
    if (end == null) end = try letterRunEnd(text, index, .deepseek, use_simd);
    if (end == null) end = try punctuationEnd(text, index, .deepseek, use_simd);
    if (end == null) end = try whiteSpaceEnd(text, index, true, use_simd);
    return end;
}

fn asciiByteInRun(byte: u8, comptime run_class: scanner_simd.RunClass) bool {
    return switch (run_class) {
        .letter, .letter_or_mark => ascii_byte_classes[byte] == .letter,
        .number => ascii_byte_classes[byte] == .digit,
        .punct_like => switch (ascii_byte_classes[byte]) {
            .punctuation, .apostrophe => true,
            else => false,
        },
        .white_space => switch (ascii_byte_classes[byte]) {
            .space, .other_whitespace => true,
            else => false,
        },
        .cr_lf => byte == '\r' or byte == '\n',
    };
}

fn asciiRunEnd(
    text: []const u8,
    start: usize,
    comptime run_class: scanner_simd.RunClass,
    comptime use_simd: bool,
) usize {
    std.debug.assert(start <= text.len);
    var cursor = start;
    var prefix_count: usize = 0;
    while (prefix_count < ascii_run_scalar_prefix) : (prefix_count += 1) {
        if (cursor == text.len) return cursor;
        if (!asciiByteInRun(text[cursor], run_class)) return cursor;
        cursor += 1;
    }

    if (use_simd) {
        if (text.len - cursor >= ascii_run_simd_min) {
            if (asciiByteInRun(text[cursor], run_class)) {
                return scanner_simd.runEnd(text, cursor, text.len, run_class);
            }
            return cursor;
        }
    }

    while (cursor < text.len) {
        if (!asciiByteInRun(text[cursor], run_class)) break;
        cursor += 1;
    }
    return cursor;
}

fn asciiLetterRunEndFast(
    text: []const u8,
    letter_start: usize,
    comptime grammar: LetterGrammar,
    comptime use_simd: bool,
) ?usize {
    std.debug.assert(letter_start < text.len);
    std.debug.assert(ascii_byte_classes[text[letter_start]] == .letter);
    const run_class: scanner_simd.RunClass = switch (grammar) {
        .qwen, .deepseek => .letter_or_mark,
        .gpt2, .llama3 => .letter,
    };
    const end = asciiRunEnd(text, letter_start, run_class, use_simd);
    if (end < text.len) {
        // A non-ASCII letter or mark can extend the Unicode letter production.
        if (ascii_byte_classes[text[end]] == .high_bit) return null;
    }
    return end;
}

fn qwenLetterRunEndFast(
    text: []const u8,
    letter_start: usize,
    comptime use_simd: bool,
) ?usize {
    return asciiLetterRunEndFast(text, letter_start, .qwen, use_simd);
}

fn asciiPunctuationEndFast(
    text: []const u8,
    punctuation_start: usize,
    comptime grammar: PunctuationGrammar,
    comptime use_simd: bool,
) ?usize {
    std.debug.assert(grammar != .deepseek);
    std.debug.assert(punctuation_start < text.len);
    std.debug.assert(asciiByteInRun(text[punctuation_start], .punct_like));
    const punctuation_end = asciiRunEnd(
        text,
        punctuation_start,
        .punct_like,
        use_simd,
    );
    if (punctuation_end < text.len) {
        // Unicode properties have different priorities, so restart on them.
        if (ascii_byte_classes[text[punctuation_end]] == .high_bit) return null;
    }
    // GPT-2 has no trailing newline class. Qwen and Llama attach exactly CR/LF.
    if (grammar == .gpt2) return punctuation_end;
    return asciiRunEnd(text, punctuation_end, .cr_lf, use_simd);
}

fn qwenPunctuationEndFast(
    text: []const u8,
    punctuation_start: usize,
    comptime use_simd: bool,
) ?usize {
    return asciiPunctuationEndFast(text, punctuation_start, .qwen, use_simd);
}

fn asciiWhiteSpaceEndFast(
    text: []const u8,
    index: usize,
    comptime has_newline_alternative: bool,
    comptime use_simd: bool,
) ?usize {
    std.debug.assert(index < text.len);
    std.debug.assert(asciiByteInRun(text[index], .white_space));
    const end = asciiRunEnd(text, index, .white_space, use_simd);
    if (end < text.len) {
        // Unicode whitespace can extend the run and change its backtracking.
        if (ascii_byte_classes[text[end]] == .high_bit) return null;
    }

    if (has_newline_alternative) {
        var cursor = end;
        while (cursor > index) {
            cursor -= 1;
            if (text[cursor] == '\r' or text[cursor] == '\n') return cursor + 1;
        }
    }
    if (end == text.len) return end;
    if (end - index > 1) return end - 1;
    return end;
}

fn qwenWhiteSpaceEndFast(
    text: []const u8,
    index: usize,
    comptime use_simd: bool,
) ?usize {
    return asciiWhiteSpaceEndFast(text, index, true, use_simd);
}

fn qwenAsciiContractionEnd(text: []const u8, index: usize) ?usize {
    std.debug.assert(index < text.len);
    std.debug.assert(text[index] == '\'');
    const second_index = index + 1;
    if (second_index == text.len) return null;
    switch (lowerAscii(text[second_index])) {
        's', 't', 'm', 'd' => return second_index + 1,
        'r', 'v' => {
            const third_index = second_index + 1;
            if (third_index < text.len) {
                if (lowerAscii(text[third_index]) == 'e') return third_index + 1;
            }
        },
        'l' => {
            const third_index = second_index + 1;
            if (third_index < text.len) {
                if (lowerAscii(text[third_index]) == 'l') return third_index + 1;
            }
        },
        else => {},
    }
    return null;
}

fn qwenApostropheEndFast(
    text: []const u8,
    index: usize,
    comptime use_simd: bool,
) ?usize {
    if (qwenAsciiContractionEnd(text, index)) |end| return end;
    const next_index = index + 1;
    if (next_index < text.len) {
        if (ascii_byte_classes[text[next_index]] == .letter) {
            return qwenLetterRunEndFast(text, next_index, use_simd);
        }
    }
    return qwenPunctuationEndFast(text, index, use_simd);
}

fn qwenPunctuationOrLetterEndFast(
    text: []const u8,
    index: usize,
    comptime use_simd: bool,
) ?usize {
    const next_index = index + 1;
    if (next_index < text.len) {
        if (ascii_byte_classes[text[next_index]] == .letter) {
            return qwenLetterRunEndFast(text, next_index, use_simd);
        }
    }
    return qwenPunctuationEndFast(text, index, use_simd);
}

fn qwenSpaceOrWhiteSpaceEndFast(
    text: []const u8,
    index: usize,
    comptime use_simd: bool,
) ?usize {
    const first = text[index];
    const next_index = index + 1;
    if (next_index < text.len) {
        const next_class = ascii_byte_classes[text[next_index]];
        if (next_class == .letter) {
            // Qwen permits one non-CR/LF prefix before its letter run.
            if (first != '\r' and first != '\n') {
                return qwenLetterRunEndFast(text, next_index, use_simd);
            }
        }
        if (first == ' ') {
            switch (next_class) {
                .punctuation, .apostrophe => {
                    return qwenPunctuationEndFast(text, next_index, use_simd);
                },
                else => {},
            }
        }
    }
    return qwenWhiteSpaceEndFast(text, index, use_simd);
}

fn matchQwenFast(
    text: []const u8,
    index: usize,
    comptime use_simd: bool,
) !?usize {
    return matchQwenFastObserved(text, index, use_simd, &null_observer);
}

fn matchQwenFastObserved(
    text: []const u8,
    index: usize,
    comptime use_simd: bool,
    observer: anytype,
) !?usize {
    std.debug.assert(index < text.len);
    const end: ?usize = switch (ascii_byte_classes[text[index]]) {
        .letter => qwenLetterRunEndFast(text, index, use_simd),
        .digit => index + 1, // Qwen's Number production is exactly one scalar.
        .space, .other_whitespace => qwenSpaceOrWhiteSpaceEndFast(
            text,
            index,
            use_simd,
        ),
        .apostrophe => qwenApostropheEndFast(text, index, use_simd),
        .punctuation => qwenPunctuationOrLetterEndFast(text, index, use_simd),
        .high_bit => null,
    };
    if (end) |match_end| return match_end;
    // Every ambiguous edge restarts the complete reference cascade at the
    // original token start; no partially scanned fast-path state is reused.
    return matchQwenObserved(text, index, use_simd, observer);
}

fn asciiContractionEnd(
    text: []const u8,
    index: usize,
    comptime fold_case: bool,
) ?usize {
    std.debug.assert(index < text.len);
    std.debug.assert(text[index] == '\'');
    const second_index = index + 1;
    if (second_index == text.len) return null;
    const second = if (fold_case)
        lowerAscii(text[second_index])
    else
        text[second_index];
    switch (second) {
        's', 't', 'm', 'd' => return second_index + 1,
        'r', 'v' => {
            const third_index = second_index + 1;
            if (third_index < text.len) {
                const third = if (fold_case)
                    lowerAscii(text[third_index])
                else
                    text[third_index];
                if (third == 'e') return third_index + 1;
            }
        },
        'l' => {
            const third_index = second_index + 1;
            if (third_index < text.len) {
                const third = if (fold_case)
                    lowerAscii(text[third_index])
                else
                    text[third_index];
                if (third == 'l') return third_index + 1;
            }
        },
        else => {},
    }
    return null;
}

fn gpt2NumberRunEndFast(
    text: []const u8,
    number_start: usize,
    comptime use_simd: bool,
) ?usize {
    std.debug.assert(number_start < text.len);
    std.debug.assert(ascii_byte_classes[text[number_start]] == .digit);
    const end = asciiRunEnd(text, number_start, .number, use_simd);
    if (end < text.len) {
        if (ascii_byte_classes[text[end]] == .high_bit) return null;
    }
    return end;
}

fn asciiTripleNumberRunEndFast(text: []const u8, number_start: usize) ?usize {
    std.debug.assert(number_start < text.len);
    std.debug.assert(ascii_byte_classes[text[number_start]] == .digit);
    var cursor = number_start;
    while (cursor < text.len) {
        if (cursor - number_start == 3) return cursor;
        if (ascii_byte_classes[text[cursor]] != .digit) break;
        cursor += 1;
    }
    if (cursor < text.len) {
        if (ascii_byte_classes[text[cursor]] == .high_bit) return null;
    }
    return cursor;
}

fn gpt2SpaceOrWhiteSpaceEndFast(
    text: []const u8,
    index: usize,
    comptime use_simd: bool,
) ?usize {
    std.debug.assert(text[index] == ' ');
    const next_index = index + 1;
    if (next_index < text.len) {
        switch (ascii_byte_classes[text[next_index]]) {
            .letter => return asciiLetterRunEndFast(text, next_index, .gpt2, use_simd),
            .digit => return gpt2NumberRunEndFast(text, next_index, use_simd),
            .punctuation, .apostrophe => return asciiPunctuationEndFast(
                text,
                next_index,
                .gpt2,
                use_simd,
            ),
            else => {},
        }
    }
    return asciiWhiteSpaceEndFast(text, index, false, use_simd);
}

fn gpt2ApostropheEndFast(
    text: []const u8,
    index: usize,
    comptime use_simd: bool,
) ?usize {
    if (asciiContractionEnd(text, index, false)) |end| return end;
    return asciiPunctuationEndFast(text, index, .gpt2, use_simd);
}

fn matchGpt2Fast(
    text: []const u8,
    index: usize,
    comptime use_simd: bool,
) !?usize {
    std.debug.assert(index < text.len);
    const end: ?usize = switch (ascii_byte_classes[text[index]]) {
        .letter => asciiLetterRunEndFast(text, index, .gpt2, use_simd),
        .digit => gpt2NumberRunEndFast(text, index, use_simd),
        .space => gpt2SpaceOrWhiteSpaceEndFast(text, index, use_simd),
        .apostrophe => gpt2ApostropheEndFast(text, index, use_simd),
        .punctuation => asciiPunctuationEndFast(text, index, .gpt2, use_simd),
        .other_whitespace => asciiWhiteSpaceEndFast(text, index, false, use_simd),
        .high_bit => null,
    };
    if (end) |match_end| return match_end;
    return matchGpt2(text, index, use_simd);
}

fn llama3ApostropheEndFast(
    text: []const u8,
    index: usize,
    comptime use_simd: bool,
) ?usize {
    if (asciiContractionEnd(text, index, true)) |end| return end;
    const next_index = index + 1;
    if (next_index < text.len) {
        if (ascii_byte_classes[text[next_index]] == .letter) {
            return asciiLetterRunEndFast(text, next_index, .llama3, use_simd);
        }
    }
    return asciiPunctuationEndFast(text, index, .llama3, use_simd);
}

fn llama3PunctuationOrLetterEndFast(
    text: []const u8,
    index: usize,
    comptime use_simd: bool,
) ?usize {
    const next_index = index + 1;
    if (next_index < text.len) {
        if (ascii_byte_classes[text[next_index]] == .letter) {
            return asciiLetterRunEndFast(text, next_index, .llama3, use_simd);
        }
    }
    return asciiPunctuationEndFast(text, index, .llama3, use_simd);
}

fn llama3SpaceOrWhiteSpaceEndFast(
    text: []const u8,
    index: usize,
    comptime use_simd: bool,
) ?usize {
    const first = text[index];
    const next_index = index + 1;
    if (next_index < text.len) {
        const next_class = ascii_byte_classes[text[next_index]];
        if (next_class == .letter) {
            if (first != '\r' and first != '\n') {
                return asciiLetterRunEndFast(text, next_index, .llama3, use_simd);
            }
        }
        if (first == ' ') {
            switch (next_class) {
                .punctuation, .apostrophe => return asciiPunctuationEndFast(
                    text,
                    next_index,
                    .llama3,
                    use_simd,
                ),
                else => {},
            }
        }
    }
    return asciiWhiteSpaceEndFast(text, index, true, use_simd);
}

fn matchLlama3Fast(
    text: []const u8,
    index: usize,
    comptime use_simd: bool,
) !?usize {
    std.debug.assert(index < text.len);
    const end: ?usize = switch (ascii_byte_classes[text[index]]) {
        .letter => asciiLetterRunEndFast(text, index, .llama3, use_simd),
        .digit => asciiTripleNumberRunEndFast(text, index),
        .space, .other_whitespace => llama3SpaceOrWhiteSpaceEndFast(
            text,
            index,
            use_simd,
        ),
        .apostrophe => llama3ApostropheEndFast(text, index, use_simd),
        .punctuation => llama3PunctuationOrLetterEndFast(text, index, use_simd),
        .high_bit => null,
    };
    if (end) |match_end| return match_end;
    return matchLlama3(text, index, use_simd);
}

fn matchDeepseekDigitsFast(
    text: []const u8,
    index: usize,
    comptime use_simd: bool,
) !?usize {
    if (try matchDeepseekDigitsFastDetailed(text, index, use_simd)) |matched| {
        return matched.end;
    }
    return null;
}

fn matchDeepseekDigitsFastDetailed(
    text: []const u8,
    index: usize,
    comptime use_simd: bool,
) !?DeepseekDigitMatch {
    std.debug.assert(index < text.len);
    if (text[index] < 0x80) {
        // Most English positions cannot begin this stage. Reject them before
        // UTF-8 decoding and the Unicode number-range search.
        if (ascii_byte_classes[text[index]] != .digit) return null;
        if (asciiTripleNumberRunEndFast(text, index)) |end| {
            return .{ .end = end, .all_ascii = true };
        }
    }
    return deepseekNumberRunEndDetailed(text, index, use_simd);
}

/// Preserve the three-Number production while recording only scalars consumed
/// by the match. A non-ASCII scalar beyond the match must not poison the proof.
fn deepseekNumberRunEndDetailed(
    text: []const u8,
    index: usize,
    comptime use_simd: bool,
) !?DeepseekDigitMatch {
    var cursor = index;
    var decoded = try decodeAt(text, cursor);
    if (!categories.isNumber(decoded.code_point)) return null;

    const count_max: usize = 3;
    var count: usize = 0;
    var all_ascii = true;
    while (cursor < text.len) {
        if (count == count_max) break;
        if (use_simd) {
            if (text[cursor] < 0x80) {
                // The cap counts scalars. ASCII digits are one byte, so the
                // same cap safely bounds each classified range.
                const remaining = count_max - count;
                const limit = @min(text.len, cursor + remaining);
                const next = scanner_simd.runEnd(text, cursor, limit, .number);
                count += next - cursor;
                cursor = next;
                if (count == count_max) break;
                if (cursor == text.len) break;
            }
        }
        decoded = try decodeAt(text, cursor);
        if (!categories.isNumber(decoded.code_point)) break;
        if (decoded.len != 1) all_ascii = false;
        cursor += decoded.len;
        count += 1;
    }
    std.debug.assert(count > 0);
    return .{ .end = cursor, .all_ascii = all_ascii };
}

fn matchDeepseekCjkFast(text: []const u8, index: usize) !?usize {
    std.debug.assert(index < text.len);
    if (text[index] < 0x80) return null;
    return cjkRunEnd(text, index);
}

fn deepseekPunctuationWordEndFast(
    text: []const u8,
    index: usize,
    comptime use_simd: bool,
) usize {
    std.debug.assert(index + 1 < text.len);
    std.debug.assert(isDeepseekAsciiPunctuation(text[index]));
    std.debug.assert(ascii_byte_classes[text[index + 1]] == .letter);
    // This production is explicitly [A-Za-z]+, so a non-ASCII suffix ends it
    // directly instead of making the general Unicode letter production ambiguous.
    return asciiRunEnd(text, index + 1, .letter, use_simd);
}

fn deepseekPunctuationEndFast(
    text: []const u8,
    punctuation_start: usize,
    comptime use_simd: bool,
) ?usize {
    std.debug.assert(punctuation_start < text.len);
    std.debug.assert(isDeepseekAsciiPunctuation(text[punctuation_start]));
    var cursor = punctuation_start;
    while (cursor < text.len) {
        if (!isDeepseekAsciiPunctuation(text[cursor])) break;
        cursor += 1;
    }
    if (cursor < text.len) {
        if (ascii_byte_classes[text[cursor]] == .high_bit) return null;
    }
    return asciiRunEnd(text, cursor, .cr_lf, use_simd);
}

fn matchDeepseekGeneralFast(
    text: []const u8,
    index: usize,
    comptime use_simd: bool,
) !?usize {
    std.debug.assert(index < text.len);
    const first = text[index];
    const next_index = index + 1;
    switch (ascii_byte_classes[first]) {
        .letter => {
            if (asciiLetterRunEndFast(text, index, .deepseek, use_simd)) |end| {
                return end;
            }
        },
        .digit => {
            // A digit is a legal optional letter prefix in the isolated general
            // grammar, although the earlier digit stage normally prevents it.
            if (next_index == text.len) return null;
            const next_class = ascii_byte_classes[text[next_index]];
            if (next_class == .letter) {
                if (asciiLetterRunEndFast(text, next_index, .deepseek, use_simd)) |end| {
                    return end;
                }
            } else {
                if (next_class != .high_bit) return null;
            }
        },
        .space, .other_whitespace => {
            if (next_index < text.len) {
                const next_class = ascii_byte_classes[text[next_index]];
                if (next_class == .letter) {
                    if (first != '\r' and first != '\n') {
                        if (asciiLetterRunEndFast(
                            text,
                            next_index,
                            .deepseek,
                            use_simd,
                        )) |end| {
                            return end;
                        }
                        return matchDeepseekGeneral(text, index, use_simd);
                    }
                }
                if (next_class == .high_bit) {
                    return matchDeepseekGeneral(text, index, use_simd);
                }
                if (first == ' ') {
                    switch (next_class) {
                        .punctuation, .apostrophe => {
                            // The shared class includes controls, unlike DeepSeek P/S.
                            if (isDeepseekAsciiPunctuation(text[next_index])) {
                                if (deepseekPunctuationEndFast(
                                    text,
                                    next_index,
                                    use_simd,
                                )) |end| {
                                    return end;
                                }
                            }
                            return matchDeepseekGeneral(text, index, use_simd);
                        },
                        else => {},
                    }
                }
            }
            if (asciiWhiteSpaceEndFast(text, index, true, use_simd)) |end| return end;
        },
        .apostrophe, .punctuation => {
            if (isDeepseekAsciiPunctuation(first)) {
                if (next_index < text.len) {
                    if (ascii_byte_classes[text[next_index]] == .letter) {
                        return deepseekPunctuationWordEndFast(text, index, use_simd);
                    }
                }
                if (deepseekPunctuationEndFast(text, index, use_simd)) |end| return end;
            } else {
                // ASCII controls are not P/S, but one can prefix a letter run.
                if (next_index == text.len) return null;
                const next_class = ascii_byte_classes[text[next_index]];
                if (next_class == .letter) {
                    if (asciiLetterRunEndFast(
                        text,
                        next_index,
                        .deepseek,
                        use_simd,
                    )) |end| {
                        return end;
                    }
                } else {
                    if (next_class != .high_bit) return null;
                }
            }
        },
        .high_bit => {},
    }
    // Restart the complete ordered cascade whenever Unicode or a failed ASCII
    // prefix makes the selected alternative ambiguous.
    return matchDeepseekGeneral(text, index, use_simd);
}

fn decodeAt(text: []const u8, index: usize) error{InvalidUtf8}!Decoded {
    std.debug.assert(index < text.len);
    const first = text[index];
    if (first < 0x80) {
        return .{ .code_point = first, .len = 1 };
    }

    var len: u8 = 0;
    var minimum: u32 = 0;
    if (first >= 0xc2) {
        if (first <= 0xdf) {
            len = 2;
            minimum = 0x80;
        } else if (first <= 0xef) {
            len = 3;
            minimum = 0x800;
        } else if (first <= 0xf4) {
            len = 4;
            minimum = 0x10000;
        } else {
            return error.InvalidUtf8;
        }
    } else {
        return error.InvalidUtf8;
    }

    if (len > text.len - index) return error.InvalidUtf8;
    var code_point: u32 = switch (len) {
        2 => first & 0x1f,
        3 => first & 0x0f,
        4 => first & 0x07,
        else => unreachable,
    };
    var continuation_index: usize = 1;
    while (continuation_index < len) : (continuation_index += 1) {
        const byte = text[index + continuation_index];
        if ((byte & 0xc0) != 0x80) return error.InvalidUtf8;
        code_point = (code_point << 6) | (byte & 0x3f);
    }
    if (code_point < minimum) return error.InvalidUtf8;
    if (code_point > 0x10ffff) return error.InvalidUtf8;
    if (code_point >= 0xd800) {
        if (code_point <= 0xdfff) return error.InvalidUtf8;
    }
    return .{ .code_point = @intCast(code_point), .len = len };
}

fn lowerAscii(byte: u8) u8 {
    if (byte >= 'A') {
        if (byte <= 'Z') return byte + ('a' - 'A');
    }
    return byte;
}

fn contractionEnd(
    text: []const u8,
    index: usize,
    folding: ContractionFolding,
) ?usize {
    if (folding == .ascii_and_long_s) {
        // Fresh direct PreTokenizedString probes measured U+017F as the only
        // non-ASCII scalar satisfying 's. U+00DF and U+1E9E did not match, so
        // this is deliberately not a general Unicode case-fold operation.
        const long_s_contraction = "'\u{017F}";
        if (long_s_contraction.len <= text.len - index) {
            const candidate = text[index..][0..long_s_contraction.len];
            if (std.mem.eql(u8, candidate, long_s_contraction)) {
                return index + long_s_contraction.len;
            }
        }
    }
    for (contraction_alternatives) |alternative| {
        if (alternative.len > text.len - index) continue;
        var matched = true;
        for (alternative, 0..) |expected, offset| {
            const actual = text[index + offset];
            const comparable = switch (folding) {
                .sensitive => actual,
                // ASCII case variants use the established bytewise fold.
                .ascii_and_long_s => lowerAscii(actual),
            };
            if (comparable != expected) {
                matched = false;
                break;
            }
        }
        if (matched) return index + alternative.len;
    }
    return null;
}

fn isLetterTarget(code_point: u21, grammar: LetterGrammar) bool {
    if (categories.isLetter(code_point)) return true;
    return switch (grammar) {
        .qwen, .deepseek => categories.isMark(code_point),
        .gpt2, .llama3 => false,
    };
}

fn canPrefixLetters(code_point: u21, grammar: LetterGrammar) bool {
    switch (grammar) {
        .gpt2 => return code_point == ' ',
        .qwen, .llama3 => {
            if (code_point == '\r') return false;
            if (code_point == '\n') return false;
            if (categories.isLetter(code_point)) return false;
            if (categories.isNumber(code_point)) return false;
            return true;
        },
        .deepseek => {
            if (code_point == '\r') return false;
            if (code_point == '\n') return false;
            if (categories.isLetter(code_point)) return false;
            if (deepseek_categories.isPunctuationOrSymbol(code_point)) return false;
            return true;
        },
    }
}

fn letterRunEnd(
    text: []const u8,
    index: usize,
    grammar: LetterGrammar,
    use_simd: bool,
) !?usize {
    return letterRunEndObserved(text, index, grammar, use_simd, &null_observer);
}

fn letterRunEndObserved(
    text: []const u8,
    index: usize,
    grammar: LetterGrammar,
    use_simd: bool,
    observer: anytype,
) !?usize {
    const first = try decodeObserved(text, index, observer);
    var cursor = index;
    if (isLetterTarget(first.code_point, grammar)) {
        cursor += first.len;
    } else {
        if (!canPrefixLetters(first.code_point, grammar)) return null;
        const prefix_end = index + first.len;
        if (prefix_end == text.len) return null;
        const next = try decodeObserved(text, prefix_end, observer);
        if (!isLetterTarget(next.code_point, grammar)) return null;
        // Greedy optional prefixes backtrack when a mark can join the target
        // run. Starting the run at prefix_end preserves the same match end.
        cursor = prefix_end;
    }

    const ascii_class: scanner_simd.RunClass = switch (grammar) {
        .qwen, .deepseek => .letter_or_mark,
        .gpt2, .llama3 => .letter,
    };
    var steps: usize = 0;
    while (cursor < text.len) : (steps += 1) {
        std.debug.assert(steps <= text.len);
        if (use_simd) {
            if (text[cursor] < 0x80) {
                cursor = scanner_simd.runEnd(text, cursor, text.len, ascii_class);
                if (cursor == text.len) break;
            }
        }
        const decoded = try decodeObserved(text, cursor, observer);
        if (!isLetterTarget(decoded.code_point, grammar)) break;
        cursor += decoded.len;
    }
    return cursor;
}

fn numberRunEnd(
    text: []const u8,
    index: usize,
    grammar: NumberGrammar,
    use_simd: bool,
) !?usize {
    return numberRunEndObserved(text, index, grammar, use_simd, &null_observer);
}

fn numberRunEndObserved(
    text: []const u8,
    index: usize,
    grammar: NumberGrammar,
    use_simd: bool,
    observer: anytype,
) !?usize {
    var cursor = index;
    var decoded = try decodeObserved(text, cursor, observer);
    if (grammar == .gpt2) {
        if (decoded.code_point == ' ') {
            cursor += decoded.len;
            if (cursor == text.len) return null;
            decoded = try decodeObserved(text, cursor, observer);
        }
    }
    if (!categories.isNumber(decoded.code_point)) return null;

    const count_max: usize = switch (grammar) {
        .single => 1,
        .triple => 3,
        .gpt2 => text.len,
    };
    var count: usize = 0;
    while (cursor < text.len) {
        if (count == count_max) break;
        if (use_simd) {
            if (text[cursor] < 0x80) {
                // The cap counts scalars. ASCII digits are one byte, so the
                // same cap safely bounds each classified range.
                const remaining = count_max - count;
                const limit = @min(text.len, cursor + remaining);
                const next = scanner_simd.runEnd(text, cursor, limit, .number);
                count += next - cursor;
                cursor = next;
                if (count == count_max) break;
                if (cursor == text.len) break;
            }
        }
        decoded = try decodeObserved(text, cursor, observer);
        if (!categories.isNumber(decoded.code_point)) break;
        cursor += decoded.len;
        count += 1;
    }
    std.debug.assert(count > 0);
    return cursor;
}

fn isPunctuationTarget(code_point: u21, grammar: PunctuationGrammar) bool {
    if (grammar == .deepseek) {
        return deepseek_categories.isPunctuationOrSymbol(code_point);
    }
    if (categories.isWhiteSpace(code_point)) return false;
    if (categories.isLetter(code_point)) return false;
    if (categories.isNumber(code_point)) return false;
    if (grammar == .qwen) {
        if (categories.isMark(code_point)) return false;
    }
    return true;
}

fn punctuationEnd(
    text: []const u8,
    index: usize,
    grammar: PunctuationGrammar,
    use_simd: bool,
) !?usize {
    return punctuationEndObserved(text, index, grammar, use_simd, &null_observer);
}

fn punctuationEndObserved(
    text: []const u8,
    index: usize,
    grammar: PunctuationGrammar,
    use_simd: bool,
    observer: anytype,
) !?usize {
    const first = try decodeObserved(text, index, observer);
    var cursor = index;
    var decoded = first;
    if (first.code_point == ' ') {
        cursor += first.len;
        if (cursor == text.len) return null;
        decoded = try decodeObserved(text, cursor, observer);
        if (!isPunctuationTarget(decoded.code_point, grammar)) return null;
    } else {
        if (!isPunctuationTarget(first.code_point, grammar)) return null;
    }

    var steps: usize = 0;
    while (cursor < text.len) : (steps += 1) {
        std.debug.assert(steps <= text.len);
        if (use_simd) {
            // DeepSeek P/S is not punct_like. For the other grammars the
            // classifier's ASCII complement is exact because ASCII has no marks.
            if (grammar != .deepseek) {
                if (text[cursor] < 0x80) {
                    cursor = scanner_simd.runEnd(text, cursor, text.len, .punct_like);
                    if (cursor == text.len) break;
                }
            }
        }
        decoded = try decodeObserved(text, cursor, observer);
        if (!isPunctuationTarget(decoded.code_point, grammar)) break;
        cursor += decoded.len;
    }

    // GPT-2's built-in pattern has no trailing CR/LF class. The other three
    // general grammars consume precisely CR and LF, not all line separators.
    if (grammar != .gpt2) {
        while (cursor < text.len) : (steps += 1) {
            std.debug.assert(steps <= text.len);
            if (use_simd) {
                if (text[cursor] < 0x80) {
                    cursor = scanner_simd.runEnd(text, cursor, text.len, .cr_lf);
                    if (cursor == text.len) break;
                }
            }
            decoded = try decodeObserved(text, cursor, observer);
            if (decoded.code_point != '\r') {
                if (decoded.code_point != '\n') break;
            }
            cursor += decoded.len;
        }
    }
    return cursor;
}

fn whiteSpaceEnd(
    text: []const u8,
    index: usize,
    has_newline_alternative: bool,
    use_simd: bool,
) !?usize {
    return whiteSpaceEndObserved(
        text,
        index,
        has_newline_alternative,
        use_simd,
        &null_observer,
    );
}

fn whiteSpaceEndObserved(
    text: []const u8,
    index: usize,
    has_newline_alternative: bool,
    use_simd: bool,
    observer: anytype,
) !?usize {
    const run = try whiteSpaceRunObserved(text, index, use_simd, observer);
    if (run.end == index) return null;

    if (has_newline_alternative) {
        if (run.last_newline_end) |newline_end| {
            // Greedy \s* backtracks to the last CR/LF. Later non-newline
            // whitespace remains for another match.
            return newline_end;
        }
    }
    if (run.end == text.len) {
        // At the end of this pre-token, greedy \s+ satisfies (?!\S). Added
        // token extraction and DeepSeek stages therefore supply true gap ends.
        return run.end;
    }
    if (run.last_start > index) {
        // Before a nonspace, A6 leaves exactly the final Unicode scalar. The
        // lookahead then sees whitespace rather than \S.
        return run.last_start;
    }
    // A lone scalar cannot backtrack to an empty \s+, so the final \s+ wins.
    return run.end;
}

fn whiteSpaceRun(text: []const u8, index: usize, use_simd: bool) !WhiteSpaceRun {
    return whiteSpaceRunObserved(text, index, use_simd, &null_observer);
}

fn whiteSpaceRunObserved(
    text: []const u8,
    index: usize,
    use_simd: bool,
    observer: anytype,
) !WhiteSpaceRun {
    var cursor = index;
    var last_start = index;
    var last_newline_end: ?usize = null;
    var steps: usize = 0;
    while (cursor < text.len) : (steps += 1) {
        std.debug.assert(steps <= text.len);
        if (use_simd) {
            if (text[cursor] < 0x80) {
                const classified = ascii.classifyAsciiRun(text, cursor, text.len);
                const count = ascii.runEnd(classified.classes.white_space, 0);
                std.debug.assert(count <= classified.asciiPrefixLen());
                if (count > 0) {
                    // Mask off later lanes before finding the final newline.
                    // Updating last_start per block preserves run-minus-last-
                    // scalar semantics even when that scalar straddles a block.
                    const members = scanner_simd.prefixMask(count);
                    const newlines = classified.classes.cr_lf.bitAnd(members);
                    if (ascii.lastSet(newlines)) |lane| {
                        last_newline_end = cursor + lane + 1;
                    }
                    cursor += count;
                    last_start = cursor - 1;
                    if (count == classified.len) continue;
                }
            }
        }
        const decoded = try decodeObserved(text, cursor, observer);
        if (!categories.isWhiteSpace(decoded.code_point)) break;
        last_start = cursor;
        cursor += decoded.len;
        if (decoded.code_point == '\r') {
            last_newline_end = cursor;
        } else if (decoded.code_point == '\n') {
            last_newline_end = cursor;
        }
    }
    return .{
        .end = cursor,
        .last_start = last_start,
        .last_newline_end = last_newline_end,
    };
}

fn isDeepseekCjk(code_point: u21) bool {
    if (code_point >= 0x4E00) {
        if (code_point <= 0x9FA5) return true;
    }
    if (code_point >= 0x3040) {
        if (code_point <= 0x309F) return true;
    }
    if (code_point >= 0x30A0) {
        if (code_point <= 0x30FF) return true;
    }
    return false;
}

fn cjkRunEnd(text: []const u8, index: usize) !?usize {
    const first = try decodeAt(text, index);
    if (!isDeepseekCjk(first.code_point)) return null;

    var cursor = index;
    var steps: usize = 0;
    while (cursor < text.len) : (steps += 1) {
        std.debug.assert(steps <= text.len);
        const decoded = try decodeAt(text, cursor);
        if (!isDeepseekCjk(decoded.code_point)) break;
        cursor += decoded.len;
    }
    return cursor;
}

fn isDeepseekAsciiPunctuation(byte: u8) bool {
    return switch (byte) {
        0x21...0x2f, 0x3a...0x40, 0x5b...0x60, 0x7b...0x7e => true,
        else => false,
    };
}

fn isAsciiLetter(byte: u8) bool {
    if (byte >= 'A') {
        if (byte <= 'Z') return true;
    }
    if (byte >= 'a') {
        if (byte <= 'z') return true;
    }
    return false;
}

fn asciiPunctuationWordEnd(text: []const u8, index: usize, use_simd: bool) ?usize {
    if (!isDeepseekAsciiPunctuation(text[index])) return null;
    var cursor = index + 1;
    if (cursor == text.len) return null;
    if (!isAsciiLetter(text[cursor])) return null;
    if (use_simd) {
        return scanner_simd.runEnd(text, cursor, text.len, .letter);
    }
    while (cursor < text.len) {
        if (!isAsciiLetter(text[cursor])) break;
        cursor += 1;
    }
    return cursor;
}

fn expectSplitTexts(text: []const u8, expected: []const []const u8) !void {
    try expectGrammarSplitTexts(.qwen, text, expected);
}

fn expectGrammarSplitTexts(
    grammar: Grammar,
    text: []const u8,
    expected: []const []const u8,
) !void {
    var splits: std.ArrayList(Split) = .empty;
    defer splits.deinit(std.testing.allocator);
    try splitWithGrammar(std.testing.allocator, text, grammar, &splits);
    try std.testing.expectEqual(expected.len, splits.items.len);
    var covered: usize = 0;
    for (splits.items, expected) |range, expected_text| {
        try std.testing.expectEqual(@as(u32, @intCast(covered)), range.start);
        try std.testing.expect(range.end > range.start);
        try std.testing.expectEqualStrings(
            expected_text,
            text[range.start..range.end],
        );
        covered = range.end;
    }
    try std.testing.expectEqual(text.len, covered);
}

fn matchReferenceAt(comptime stage: Stage, text: []const u8, index: usize) !?usize {
    return switch (stage) {
        .qwen => matchQwen(text, index, false),
        .gpt2 => matchGpt2(text, index, false),
        .llama3 => matchLlama3(text, index, false),
        .deepseek_digits => numberRunEnd(text, index, .triple, false),
        .deepseek_cjk => cjkRunEnd(text, index),
        .deepseek_general => matchDeepseekGeneral(text, index, false),
    };
}

fn splitFullyMatchedReference(
    allocator: std.mem.Allocator,
    text: []const u8,
    comptime stage: Stage,
    out: *std.ArrayList(Split),
) !void {
    var index: usize = 0;
    while (index < text.len) {
        const start = index;
        const match_end = (try matchReferenceAt(stage, text, start)) orelse
            return error.Unsupported;
        std.debug.assert(match_end > start);
        std.debug.assert(match_end <= text.len);
        try appendRange(allocator, 0, start, match_end, out);
        index = match_end;
    }
}

fn splitIsolatedReference(
    allocator: std.mem.Allocator,
    text: []const u8,
    comptime stage: Stage,
    base_offset: usize,
    out: *std.ArrayList(Split),
) !void {
    var index: usize = 0;
    var gap_start: usize = 0;
    while (index < text.len) {
        if (try matchReferenceAt(stage, text, index)) |match_end| {
            std.debug.assert(match_end > index);
            std.debug.assert(match_end <= text.len);
            if (gap_start < index) {
                try appendRange(allocator, base_offset, gap_start, index, out);
            }
            try appendRange(allocator, base_offset, index, match_end, out);
            index = match_end;
            gap_start = match_end;
        } else {
            const decoded = try decodeAt(text, index);
            index += decoded.len;
        }
    }
    if (gap_start < text.len) {
        try appendRange(allocator, base_offset, gap_start, text.len, out);
    }
}

fn splitDeepseekReference(
    allocator: std.mem.Allocator,
    text: []const u8,
    out: *std.ArrayList(Split),
) !void {
    var digit_splits: std.ArrayList(Split) = .empty;
    defer digit_splits.deinit(allocator);
    try splitIsolatedReference(allocator, text, .deepseek_digits, 0, &digit_splits);

    var cjk_splits: std.ArrayList(Split) = .empty;
    defer cjk_splits.deinit(allocator);
    for (digit_splits.items) |range| {
        const base_offset: usize = range.start;
        const piece = text[range.start..range.end];
        try splitIsolatedReference(
            allocator,
            piece,
            .deepseek_cjk,
            base_offset,
            &cjk_splits,
        );
    }

    for (cjk_splits.items) |range| {
        const base_offset: usize = range.start;
        const piece = text[range.start..range.end];
        try splitIsolatedReference(
            allocator,
            piece,
            .deepseek_general,
            base_offset,
            out,
        );
    }
}

fn splitGrammarReference(
    allocator: std.mem.Allocator,
    text: []const u8,
    grammar: Grammar,
    out: *std.ArrayList(Split),
) !void {
    switch (grammar) {
        .qwen => try splitFullyMatchedReference(allocator, text, .qwen, out),
        .gpt2 => try splitFullyMatchedReference(allocator, text, .gpt2, out),
        .llama3 => try splitFullyMatchedReference(allocator, text, .llama3, out),
        .deepseek_v4 => try splitDeepseekReference(allocator, text, out),
    }
}

fn expectGpt2BlockParity(text: []const u8) !void {
    var baseline: std.ArrayList(Split) = .empty;
    defer baseline.deinit(std.testing.allocator);
    var block: std.ArrayList(Split) = .empty;
    defer block.deinit(std.testing.allocator);
    try splitWithGrammarOptions(
        std.testing.allocator,
        text,
        .gpt2,
        &baseline,
        .{ .use_simd = true, .gpt2_block = false },
    );
    try splitWithGrammarOptions(
        std.testing.allocator,
        text,
        .gpt2,
        &block,
        .{ .use_simd = true, .gpt2_block = true },
    );
    try std.testing.expectEqualSlices(Split, baseline.items, block.items);
}

fn expectSameSplits(grammar: Grammar, text: []const u8) !void {
    var reference_splits: std.ArrayList(Split) = .empty;
    defer reference_splits.deinit(std.testing.allocator);
    var scalar_splits: std.ArrayList(Split) = .empty;
    defer scalar_splits.deinit(std.testing.allocator);
    var simd_splits: std.ArrayList(Split) = .empty;
    defer simd_splits.deinit(std.testing.allocator);
    try splitGrammarReference(std.testing.allocator, text, grammar, &reference_splits);
    try splitWithGrammarOptions(
        std.testing.allocator,
        text,
        grammar,
        &scalar_splits,
        .{ .use_simd = false },
    );
    try splitWithGrammarOptions(
        std.testing.allocator,
        text,
        grammar,
        &simd_splits,
        .{ .use_simd = true },
    );
    try std.testing.expectEqualSlices(Split, reference_splits.items, scalar_splits.items);
    try std.testing.expectEqualSlices(Split, reference_splits.items, simd_splits.items);
}

fn expectExhaustiveCoverage(
    grammar: Grammar,
    atoms: []const []const u8,
    length_max: usize,
) !void {
    var splits: std.ArrayList(Split) = .empty;
    defer splits.deinit(std.testing.allocator);
    var reference_splits: std.ArrayList(Split) = .empty;
    defer reference_splits.deinit(std.testing.allocator);
    var scalar_splits: std.ArrayList(Split) = .empty;
    defer scalar_splits.deinit(std.testing.allocator);

    var combination_count: usize = 1;
    var length: usize = 0;
    while (length <= length_max) : (length += 1) {
        var combination: usize = 0;
        while (combination < combination_count) : (combination += 1) {
            var encoded: [48]u8 = undefined;
            var encoded_len: usize = 0;
            var digits = combination;
            var position: usize = 0;
            while (position < length) : (position += 1) {
                const atom = atoms[digits % atoms.len];
                digits /= atoms.len;
                std.debug.assert(atom.len <= encoded.len - encoded_len);
                @memcpy(encoded[encoded_len..][0..atom.len], atom);
                encoded_len += atom.len;
            }
            const text = encoded[0..encoded_len];
            splits.clearRetainingCapacity();
            reference_splits.clearRetainingCapacity();
            scalar_splits.clearRetainingCapacity();
            try splitWithGrammar(std.testing.allocator, text, grammar, &splits);
            try splitGrammarReference(
                std.testing.allocator,
                text,
                grammar,
                &reference_splits,
            );
            try splitWithGrammarOptions(
                std.testing.allocator,
                text,
                grammar,
                &scalar_splits,
                .{ .use_simd = false },
            );
            try std.testing.expectEqualSlices(
                Split,
                reference_splits.items,
                scalar_splits.items,
            );
            try std.testing.expectEqualSlices(Split, reference_splits.items, splits.items);
            var covered: usize = 0;
            for (splits.items) |range| {
                try std.testing.expectEqual(@as(u32, @intCast(covered)), range.start);
                try std.testing.expect(range.end > range.start);
                try std.testing.expect(range.end <= text.len);
                covered = range.end;
            }
            try std.testing.expectEqual(text.len, covered);
        }
        combination_count *= atoms.len;
    }
}

fn expectUtf8ValidationMatchesScalar(text: []const u8) !void {
    var expected_ascii = true;
    for (text) |byte| {
        if (byte >= 0x80) {
            expected_ascii = false;
            break;
        }
    }

    if (validateUtf8Scalar(text)) |_| {
        try validateUtf8(text);
        const actual_ascii = try validateUtf8WithAsciiProof(text, true);
        try std.testing.expectEqual(expected_ascii, actual_ascii);
        try std.testing.expectEqual(expected_ascii, isAscii(text));
        const disabled_proof = try validateUtf8WithAsciiProof(text, false);
        try std.testing.expect(!disabled_proof);
    } else |validation_error| {
        std.debug.assert(validation_error == error.InvalidUtf8);
        try std.testing.expectError(error.InvalidUtf8, validateUtf8(text));
        try std.testing.expectError(
            error.InvalidUtf8,
            validateUtf8WithAsciiProof(text, true),
        );
        try std.testing.expectError(
            error.InvalidUtf8,
            validateUtf8WithAsciiProof(text, false),
        );
    }
}

fn expectUtf8ValidationPrefixesMatchScalar(text: []const u8) !void {
    for (0..text.len + 1) |end| {
        try expectUtf8ValidationMatchesScalar(text[0..end]);
    }
}

test "UTF-8 validation matches scalar across vector block edges" {
    // Every prefix of a malformed input is compared as well as the full input.
    // This distinguishes an invalid lead, continuation, and truncated tail at
    // the same byte positions instead of merely checking that both eventually
    // return an error somewhere in the input.
    var ascii_run: [200]u8 = @splat('a');
    for ([_]usize{ 0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 200 }) |length| {
        try expectUtf8ValidationMatchesScalar(ascii_run[0..length]);
    }

    const prefix_lengths = [_]usize{ 0, 15, 16, 17, 31, 32, 33 };
    const valid_sequences = [_][]const u8{
        "\u{00E9}",
        "\u{20AC}",
        "\u{1F600}",
    };
    for (valid_sequences) |sequence| {
        try expectUtf8ValidationMatchesScalar(sequence);
        for (prefix_lengths) |prefix_length| {
            var bytes: [80]u8 = undefined;
            @memset(bytes[0..prefix_length], 'a');
            @memcpy(bytes[prefix_length..][0..sequence.len], sequence);
            const sequence_end = prefix_length + sequence.len;
            bytes[sequence_end] = 'z';
            try expectUtf8ValidationMatchesScalar(bytes[0 .. sequence_end + 1]);
        }
    }

    const malformed = [_][]const u8{
        "\xF0\x9F\x92",
        "\xC0\x80",
        "\x80",
        "\xE0\x80\x80",
        "\xED\xA0\x80",
        "\xF0\x80\x80\x80",
        "\xF4\x90\x80\x80",
        "\xF5\x80\x80\x80",
        "\xE2\x82",
        "\xFF",
    };
    for (malformed) |sequence| {
        try expectUtf8ValidationPrefixesMatchScalar(sequence);
        for (prefix_lengths) |prefix_length| {
            var bytes: [80]u8 = undefined;
            @memset(bytes[0..prefix_length], 'a');
            @memcpy(bytes[prefix_length..][0..sequence.len], sequence);
            const sequence_end = prefix_length + sequence.len;
            bytes[sequence_end] = 'z';
            try expectUtf8ValidationPrefixesMatchScalar(bytes[0 .. sequence_end + 1]);
        }
    }
}

test "UTF-8 validation differential covers randomized bytes and ASCII runs" {
    // Arbitrary bytes stress rejection while alternating generated ASCII runs
    // of 1-64 bytes with valid and invalid multibyte atoms guarantees mixed
    // coverage, including atoms cut by the randomized 0-200 byte length.
    var prng = std.Random.DefaultPrng.init(0x5a77c0de20261212);
    const random = prng.random();
    var bytes: [200]u8 = undefined;
    for (0..128) |_| {
        const length = random.uintLessThan(usize, bytes.len + 1);
        random.bytes(bytes[0..length]);
        try expectUtf8ValidationMatchesScalar(bytes[0..length]);
    }

    const atoms = [_][]const u8{
        "\u{00E9}",
        "\u{0301}",
        "\u{4E2D}",
        "\u{1F600}",
        "\x80",
        "\xC0\x80",
        "\xF0\x9F\x92",
        "\xED\xA0\x80",
        "\xF4\x90\x80\x80",
    };
    for (0..128) |_| {
        const target_length = random.uintLessThan(usize, bytes.len + 1);
        var length: usize = 0;
        var append_ascii = true;
        while (length < target_length) {
            if (append_ascii) {
                const run_length = 1 + random.uintLessThan(usize, 64);
                const copy_length = @min(run_length, target_length - length);
                const byte = random.uintLessThan(u8, 0x80);
                @memset(bytes[length..][0..copy_length], byte);
                length += copy_length;
            } else {
                const atom = atoms[random.uintLessThan(usize, atoms.len)];
                const copy_length = @min(atom.len, target_length - length);
                @memcpy(bytes[length..][0..copy_length], atom[0..copy_length]);
                length += copy_length;
            }
            append_ascii = !append_ascii;
        }
        try expectUtf8ValidationMatchesScalar(bytes[0..length]);
    }
}

test "grammar alternatives preserve contractions, digits, punctuation, and whitespace" {
    // These focused cases pair expected byte strings with the scanner so a
    // wrong alternation priority cannot hide behind coverage alone.
    try expectSplitTexts("I'm you're THEY'LL abc'D", &.{
        "I", "'m", " you", "'re", " THEY", "'LL", " abc", "'D",
    });
    try expectSplitTexts("a's", &.{ "a", "'s" });
    try expectSplitTexts("a'S", &.{ "a", "'S" });
    try expectSplitTexts("t't", &.{ "t", "'t" });
    try expectSplitTexts("v've", &.{ "v", "'ve" });
    try expectSplitTexts("abc...123", &.{ "abc", "...", "1", "2", "3" });
    try expectSplitTexts("1234567890", &.{
        "1", "2", "3", "4", "5", "6", "7", "8", "9", "0",
    });
    try expectSplitTexts("...\r\n  ", &.{ "...\r\n", "  " });
    try expectSplitTexts(" \t\r\n  x", &.{ " \t\r\n", " ", " x" });
    try expectSplitTexts("\t\t", &.{"\t\t"});
    try expectSplitTexts("  hello  ", &.{ " ", " hello", "  " });
    try expectSplitTexts("a   b", &.{ "a", "  ", " b" });
    try expectSplitTexts("a   ", &.{ "a", "   " });
    try expectSplitTexts("\tword", &.{"\tword"});
    try expectSplitTexts("\u{2003}hello", &.{"\u{2003}hello"});
    try expectSplitTexts("\x00\x00a", &.{ "\x00\x00", "a" });
    try expectSplitTexts("\x00a", &.{"\x00a"});
    try expectSplitTexts("\n\n\r\n", &.{"\n\n\r\n"});
    try expectSplitTexts("é\u{0308}", &.{"é\u{0308}"});
    try expectSplitTexts("\u{0308}", &.{"\u{0308}"});
}

test "Qwen fast path matches reference ranges at adversarial ASCII boundaries" {
    // Compare ranges rather than ids so contraction priority, optional prefixes,
    // newline attachment, and Unicode fallback cannot hide behind later merges.
    const inputs = [_][]const u8{
        "",
        "a",
        " a",
        "a ",
        "  hello  ",
        "'tis",
        "'TIS",
        "'s",
        "'st",
        "'re",
        "'ve",
        "'m",
        "'ll",
        "'d",
        "'x",
        "'",
        "a'",
        "''s",
        " 's",
        "!'s",
        "'\u{017F}s",
        "'\u{00DF}a",
        "1234567890",
        "a1b23",
        " 1",
        "1\u{00B2}",
        "\r\n",
        "a\r\nb",
        "...\r\n  ",
        " ...\r\n ",
        "!!abc\r\n",
        " \t\r\n  x",
        "\t\n\r\u{000B}\u{000C} ",
        "\tword",
        "\rword",
        "\nword",
        "abcé",
        "abc\u{0301}",
        "éabc",
        "abc\u{00A0}def",
        "!é",
        "!\u{0301}",
        "\u{00A0}hello",
        "\u{2003}hello",
        "\u{2019}st",
        "\x00a",
        "\x00\x00a",
    };
    for (inputs) |text| try expectSameSplits(.qwen, text);

    var bytes: [96]u8 = undefined;
    for (0..49) |letter_count| {
        @memset(bytes[0..letter_count], 'a');
        bytes[letter_count] = '!';
        @memcpy(bytes[letter_count + 1 ..][0..2], "\r\n");
        const ascii_end = letter_count + 3;
        @memcpy(bytes[ascii_end..][0..2], "\u{0301}");
        bytes[ascii_end + 2] = 'b';
        try expectSameSplits(.qwen, bytes[0 .. ascii_end + 3]);
    }
}

test "scanner covers every exhaustive short mixed-category string" {
    // Enumerate all 16,105 strings of length zero through four over ASCII,
    // multibyte, and combining-code-point atoms, then assert exact coverage and
    // differential equivalence with the reference matcher.
    const atoms = [_][]const u8{
        "a",        " ", "\r", "\n", "'", "\"", "t", ".", "1",
        "é",
        "\u{0308}",
    };
    var splits: std.ArrayList(Split) = .empty;
    defer splits.deinit(std.testing.allocator);

    var combination_count: usize = 1;
    var length: usize = 0;
    while (length <= 4) : (length += 1) {
        var combination: usize = 0;
        while (combination < combination_count) : (combination += 1) {
            var encoded: [8]u8 = undefined;
            var encoded_len: usize = 0;
            var digits = combination;
            var position: usize = 0;
            while (position < length) : (position += 1) {
                const atom = atoms[digits % atoms.len];
                digits /= atoms.len;
                @memcpy(encoded[encoded_len..][0..atom.len], atom);
                encoded_len += atom.len;
            }
            const text = encoded[0..encoded_len];
            splits.clearRetainingCapacity();
            try split(std.testing.allocator, text, &splits);
            try expectSameSplits(.qwen, text);
            var covered: usize = 0;
            for (splits.items) |range| {
                try std.testing.expectEqual(@as(u32, @intCast(covered)), range.start);
                try std.testing.expect(range.end > range.start);
                try std.testing.expect(range.end <= text.len);
                covered = range.end;
            }
            try std.testing.expectEqual(text.len, covered);
        }
        combination_count *= atoms.len;
    }
}

test "scanner rejects malformed UTF-8" {
    const malformed = [_][]const u8{
        "\x80",             "\xc0\x80",         "\xe0\x80\x80",     "\xed\xa0\x80",
        "\xf0\x80\x80\x80", "\xf4\x90\x80\x80", "\xf5\x80\x80\x80", "\xe2\x82",
        "valid\xff",
    };
    for (malformed) |text| {
        var splits: std.ArrayList(Split) = .empty;
        defer splits.deinit(std.testing.allocator);
        try std.testing.expectError(
            error.InvalidUtf8,
            split(std.testing.allocator, text, &splits),
        );
    }
}

test "GPT-2 built-in ByteLevel grammar matches the oracle probe spans" {
    // Assert original input spans rather than ids because BPE can hide an
    // incorrect boundary when no merge crosses it.
    try expectGrammarSplitTexts(.gpt2, "hello world, 123! don't stop", &.{
        "hello", " world", ",", " 123", "!", " don", "'t", " stop",
    });
    try expectGrammarSplitTexts(.gpt2, "1234567890", &.{"1234567890"});
    try expectGrammarSplitTexts(.gpt2, "DON'T 'RE", &.{
        "DON", "'", "T", " '", "RE",
    });
    try expectGrammarSplitTexts(.gpt2, "don't stop 'Re 'LL", &.{
        "don", "'t", " stop", " '", "Re", " '", "LL",
    });
    try expectGrammarSplitTexts(.gpt2, "...\r\n  ", &.{ "...", "\r\n  " });
}

test "Llama grammar matches digit, contraction, mark, and whitespace probes" {
    // The explicit Llama Split has letters without marks, one optional broad
    // prefix, and at most three Number scalars per match.
    try expectGrammarSplitTexts(.llama3, "1234567890", &.{
        "123", "456", "789", "0",
    });
    try expectGrammarSplitTexts(.llama3, "don't don'T", &.{
        "don", "'t", " don", "'T",
    });
    try expectGrammarSplitTexts(.llama3, "a\u{0301}\u{0302}b", &.{
        "a", "\u{0301}\u{0302}", "b",
    });
    try expectGrammarSplitTexts(.llama3, "a   b\r\nc", &.{
        "a", "  ", " b", "\r\n", "c",
    });
}

test "DeepSeek sequential Split composition preserves earlier boundaries" {
    // These are the final spans after digit, then CJK, then general Split;
    // U+30A0/U+30FF specifically proves that stage three subdivides stage two.
    try expectGrammarSplitTexts(.deepseek_v4, "1234567890", &.{
        "123", "456", "789", "0",
    });
    try expectGrammarSplitTexts(
        .deepseek_v4,
        "中文abcひらがな123カタカナ!hello",
        &.{ "中文", "abc", "ひらがな", "123", "カタカナ", "!hello" },
    );
    try expectGrammarSplitTexts(.deepseek_v4, "!hello ?World !é", &.{
        "!hello", " ?", "World", " !",
        "é",
    });
    try expectGrammarSplitTexts(
        .deepseek_v4,
        "\u{4DFF}\u{4E00}\u{9FA5}\u{9FA6}\u{303F}" ++
            "\u{3040}\u{309F}\u{30A0}\u{30FF}\u{3100}",
        &.{
            "\u{4DFF}",
            "\u{4E00}\u{9FA5}",
            "\u{9FA6}",
            "\u{303F}",
            "\u{3040}\u{309F}",
            "\u{30A0}",
            "\u{30FF}",
            "\u{3100}",
        },
    );
}

test "DeepSeek CJK edges and Isolated gaps retain exact input spans" {
    // Outside scalars can group with each other in stage three, but cannot
    // rejoin a CJK range isolated by stage two. Controls can remain unmatched.
    try expectGrammarSplitTexts(
        .deepseek_v4,
        "\u{4DFF}\u{4E00}\u{9FA5}\u{9FA6}\u{9FFF}",
        &.{
            "\u{4DFF}",
            "\u{4E00}\u{9FA5}",
            "\u{9FA6}\u{9FFF}",
        },
    );
    try expectGrammarSplitTexts(
        .deepseek_v4,
        "\u{303F}\u{3040}\u{309F}\u{30A0}\u{30FF}\u{3100}",
        &.{
            "\u{303F}",
            "\u{3040}\u{309F}",
            "\u{30A0}",
            "\u{30FF}",
            "\u{3100}",
        },
    );
    try expectGrammarSplitTexts(.deepseek_v4, "\x00\x01a", &.{
        "\x00", "\x01a",
    });
    try expectGrammarSplitTexts(.deepseek_v4, "a\u{0301}\u{0302}b", &.{
        "a\u{0301}\u{0302}b",
    });
}

test "GPT-2 ASCII fast path matches reference ranges at adversarial boundaries" {
    // Case-sensitive contractions, all three optional space prefixes, Unicode
    // continuation, and punctuation without newline attachment restart exactly
    // at the original token start whenever the ASCII proof ends ambiguously.
    const inputs = [_][]const u8{
        "",
        "a",
        " a",
        "  a",
        "a ",
        "  ",
        "1",
        " 1",
        "1234567890",
        "1\u{00B2}2",
        "12\u{00B2}",
        "123\u{00B2}",
        "'s",
        "'S",
        "'re",
        "'Re",
        "'LL",
        "'st",
        "!'s",
        " 's",
        "\r\n",
        "...\r\n  ",
        " ...\r\n ",
        "!abc",
        "!abcé",
        "abcé",
        "abc\u{0301}",
        "abc\u{00B2}",
        "abc\u{00A0}def",
        "!é",
        "!\u{0301}",
        "\u{00A0}hello",
        "\x00a",
        "\x00\x00a",
        "a\r\nb",
    };
    for (inputs) |text| try expectSameSplits(.gpt2, text);

    var bytes: [128]u8 = undefined;
    for (0..49) |letter_count| {
        @memset(bytes[0..letter_count], 'a');
        bytes[letter_count] = ' ';
        const digit_start = letter_count + 1;
        @memset(bytes[digit_start..][0..24], '1');
        const punctuation_start = digit_start + 24;
        @memcpy(bytes[punctuation_start..][0..3], "...");
        const mark_start = punctuation_start + 3;
        @memcpy(bytes[mark_start..][0..2], "\u{0301}");
        bytes[mark_start + 2] = 'z';
        try expectSameSplits(.gpt2, bytes[0 .. mark_start + 3]);
    }
}

test "GPT-2 block scanner matches baseline on grammar edge cases" {
    // Every alternative and its interactions are represented, including
    // contractions that chain, Unicode marks as other, and final whitespace
    // scalars that cannot be given back at end of input.
    const inputs = [_][]const u8{
        "",
        "a",
        " ",
        "  ",
        "   a",
        "a ",
        "a  ",
        "a   b",
        "a \t\r\n b",
        "\t\r\n",
        "'s",
        "'t",
        "'re",
        "'ve",
        "'m",
        "'ll",
        "'d",
        "'S",
        "'Re",
        "don't",
        "a's",
        "!'s",
        " 's",
        "'s're've'll'd'm't",
        "y'all'd've",
        "'st",
        "a  123",
        "a  !!!",
        "a  \t\r\n",
        "a\x00b",
        "é²\u{0301}\u{00A0}",
        "\u{4E00}\u{2167}\u{20AC}\u{2003}",
        "\u{10400}\u{1D7D8}\u{1D167}\u{1F600}",
        "a\u{0301}b\u{00B2}c\u{00A0}d",
        " \u{00A0}\u{2003}letters",
        " \u{00A0}\u{2003}",
        "...\r\n  ",
        "...\nnext",
    };
    for (inputs) |text| try expectGpt2BlockParity(text);
}

test "GPT-2 block scanner matches baseline at all 64 block phases" {
    // A homogeneous prefix moves the identical mixed suffix through every lane.
    // Repetition also puts contractions and multibyte scalars on both sides of
    // several block edges rather than checking only one ragged final block.
    const pattern = " !'s're've'll'd'm't 01234567890!!!...???\r\n\t  " ++
        "tailé²\u{0301}\u{00A0}\u{4E00}\u{2167}\u{20AC}\u{2003}" ++
        "\u{1F600}\u{10400}\u{1D7D8}\u{1D167}end";
    var bytes: [1024]u8 = undefined;
    for (0..64) |phase| {
        @memset(bytes[0..phase], 'a');
        var len = phase;
        for (0..4) |_| {
            @memcpy(bytes[len..][0..pattern.len], pattern);
            len += pattern.len;
        }
        try expectGpt2BlockParity(bytes[0..len]);
    }
}

test "GPT-2 block scanner matches baseline for runs crossing block boundaries" {
    const run_lengths = [_]usize{
        1,   2,  3,  7,  15, 16, 17, 31, 32,  33,
        60,  61, 62, 63, 64, 65, 66, 95, 127, 128,
        129,
    };
    const suffix = "Z9!\r\n's\u{00A0}\u{1F600}";
    var bytes: [256]u8 = undefined;
    for ([_]u8{ 'a', '1', '!', ' ', '\t', '\n' }) |byte| {
        for (run_lengths) |run_len| {
            @memset(bytes[0..run_len], byte);
            @memcpy(bytes[run_len..][0..suffix.len], suffix);
            try expectGpt2BlockParity(bytes[0 .. run_len + suffix.len]);
        }
    }
}

test "GPT-2 block scanner matches baseline on deterministic mixed strings" {
    // Whole UTF-8 atoms make generation deterministic without an ASCII-only
    // assumption. Lengths through 96 atoms repeatedly cover ragged blocks,
    // scalar widths from one to four bytes, and ambiguous literal priorities.
    const atoms = [_][]const u8{
        "a",        "Z",        "0",        "9",        " ",        "  ",       "\t",       "\r",        "\n",        "'",         "!",
        "\x00",     "'s",       "'t",       "'re",      "'ve",      "'m",       "'ll",      "'d",        "'S",
        "é",
        "²",
        "\u{0301}", "\u{00A0}",
        "¢",
        "ª",
        "\u{4E00}", "\u{2167}", "\u{20AC}", "\u{2003}", "\u{0903}", "\u{3001}", "\u{2028}", "\u{1F600}", "\u{10400}", "\u{1D7D8}", "\u{1D167}",
    };
    var random: u32 = 0x6d2b79f5;
    var bytes: [1024]u8 = undefined;
    for (0..256) |_| {
        random = random *% 1664525 +% 1013904223;
        const atom_count = random % 97;
        var len: usize = 0;
        for (0..atom_count) |_| {
            random = random *% 1664525 +% 1013904223;
            const atom = atoms[random % atoms.len];
            std.debug.assert(atom.len <= bytes.len - len);
            @memcpy(bytes[len..][0..atom.len], atom);
            len += atom.len;
        }
        try expectGpt2BlockParity(bytes[0..len]);
    }
}

test "GPT-2 block scanner preserves malformed UTF-8 errors" {
    const malformed = [_][]const u8{
        "\x80",             "\xc0\x80",         "\xe0\x80\x80", "\xed\xa0\x80",
        "\xf0\x80\x80\x80", "\xf4\x90\x80\x80", "\xe2\x82",     "valid\xff",
    };
    for (malformed) |text| {
        var block: std.ArrayList(Split) = .empty;
        defer block.deinit(std.testing.allocator);
        try std.testing.expectError(
            error.InvalidUtf8,
            splitWithGrammarOptions(
                std.testing.allocator,
                text,
                .gpt2,
                &block,
                .{ .use_simd = true, .gpt2_block = true },
            ),
        );
    }
}

test "Llama ASCII fast path preserves contractions and numeric length caps" {
    // Non-ASCII numbers immediately before and after the three-scalar cap
    // distinguish a byte-capped shortcut from the actual Unicode production.
    const inputs = [_][]const u8{
        "",
        "a",
        " a",
        "\tword",
        "\rword",
        "\nword",
        "1234567890",
        "12\u{00B2}",
        "123\u{00B2}",
        "1234\u{00B2}",
        "1\u{00B2}23",
        "123\u{00B2}4",
        "'s",
        "'S",
        "'VeX",
        "'x",
        "'\u{017F}s",
        "!'s",
        " 's",
        "...abc\r\n",
        " ...\r\n ",
        "abcé",
        "abc\u{0301}",
        "a\u{0301}\u{0302}b",
        "abc\u{00A0}def",
        "!é",
        "!\u{0301}",
        "\u{00A0}hello",
        "\x00a",
        "\x00\x00a",
    };
    for (inputs) |text| try expectSameSplits(.llama3, text);
    try expectGrammarSplitTexts(.llama3, "123\u{00B2}4", &.{
        "123", "\u{00B2}4",
    });

    var bytes: [128]u8 = undefined;
    for (0..49) |letter_count| {
        @memset(bytes[0..letter_count], 'a');
        const digit_start = letter_count;
        @memset(bytes[digit_start..][0..24], '1');
        const punctuation_start = digit_start + 24;
        @memcpy(bytes[punctuation_start..][0..6], "... \r\n");
        const mark_start = punctuation_start + 6;
        @memcpy(bytes[mark_start..][0..2], "\u{0301}");
        bytes[mark_start + 2] = 'b';
        try expectSameSplits(.llama3, bytes[0 .. mark_start + 3]);
    }
}

test "DeepSeek ASCII fast paths preserve staged and numeric edge semantics" {
    // The digit-stage cases cross the three-number cap in both directions.
    // Punctuation+ASCII-word cases also prove that its explicit ASCII suffix
    // ends before a non-ASCII scalar instead of joining the general letter run.
    const inputs = [_][]const u8{
        "",
        "a",
        " abc",
        "\tabc",
        "\rabc",
        "\nabc",
        "1a",
        "11a",
        "1234567890",
        "12\u{00B2}",
        "123\u{00B2}",
        "1234\u{00B2}",
        "1\u{00B2}23",
        "123\u{00B2}4",
        "!hello",
        "!helloé",
        "!hello\u{0301}",
        " !hello",
        "!!!\r\n  ",
        "!abc\r\n",
        "'st",
        "'\u{017F}s",
        "\x00\x01a",
        "\x00é",
        "\x00\u{0301}a",
        "abcé",
        "abc\u{0301}",
        "abc\u{00A0}def",
        "!é",
        "!\u{0301}",
        "!中文",
        "中文abc123カタカナ",
    };
    for (inputs) |text| try expectSameSplits(.deepseek_v4, text);
    try expectGrammarSplitTexts(.deepseek_v4, " !hello", &.{ " !", "hello" });

    var bytes: [128]u8 = undefined;
    for (0..65) |digit_count| {
        @memset(bytes[0..digit_count], '1');
        @memcpy(bytes[digit_count..][0..2], "\u{00B2}");
        bytes[digit_count + 2] = 'a';
        try expectSameSplits(.deepseek_v4, bytes[0 .. digit_count + 3]);
    }
    for (0..49) |letter_count| {
        bytes[0] = '!';
        @memset(bytes[1..][0..letter_count], 'a');
        const mark_start = letter_count + 1;
        @memcpy(bytes[mark_start..][0..2], "\u{0301}");
        bytes[mark_start + 2] = 'z';
        try expectSameSplits(.deepseek_v4, bytes[0 .. mark_start + 3]);
    }
}

test "whitespace backtracking consumes scalars and observes each gap end" {
    // NBSP is one scalar despite its two UTF-8 bytes. DeepSeek's digit stage
    // also turns `a  1` into a gap ending in whitespace before stage three.
    try expectGrammarSplitTexts(.qwen, "a\t\u{00A0}b", &.{
        "a", "\t", "\u{00A0}b",
    });
    try expectGrammarSplitTexts(.gpt2, "a\t\u{00A0}b", &.{
        "a", "\t", "\u{00A0}", "b",
    });
    try expectGrammarSplitTexts(.llama3, "a\t\u{00A0}b", &.{
        "a", "\t", "\u{00A0}b",
    });
    try expectGrammarSplitTexts(.deepseek_v4, "a\t\u{00A0}b", &.{
        "a", "\t", "\u{00A0}b",
    });

    try expectGrammarSplitTexts(.qwen, "a  1", &.{ "a", " ", " ", "1" });
    try expectGrammarSplitTexts(.gpt2, "a  1", &.{ "a", " ", " 1" });
    try expectGrammarSplitTexts(.llama3, "a  1", &.{ "a", " ", " ", "1" });
    try expectGrammarSplitTexts(.deepseek_v4, "a  1", &.{ "a", "  ", "1" });

    try expectGrammarSplitTexts(.qwen, "a \r\t\n  b", &.{
        "a", " \r\t\n", " ", " b",
    });
    try expectGrammarSplitTexts(.gpt2, "a \r\t\n  b", &.{
        "a", " \r\t\n ", " b",
    });
    try expectGrammarSplitTexts(.llama3, "a \r\t\n  b", &.{
        "a", " \r\t\n", " ", " b",
    });
    try expectGrammarSplitTexts(.deepseek_v4, "a \r\t\n  b", &.{
        "a", " \r\t\n", " ", " b",
    });

    try expectGrammarSplitTexts(.qwen, "a\r\n\r\n   ", &.{
        "a", "\r\n\r\n", "   ",
    });
    try expectGrammarSplitTexts(.gpt2, "a\r\n\r\n   ", &.{
        "a", "\r\n\r\n   ",
    });
    try expectGrammarSplitTexts(.qwen, " \n ", &.{ " \n", " " });
    try expectGrammarSplitTexts(.gpt2, " \n ", &.{" \n "});
}

test "explicit newline classes mean CR and LF only" {
    // U+2028 is White_Space but cannot be absorbed by a trailing [\r\n]*.
    const line_separator = "!\u{2028}";
    const separated = [_][]const u8{ "!", "\u{2028}" };
    try expectGrammarSplitTexts(.qwen, line_separator, &separated);
    try expectGrammarSplitTexts(.gpt2, line_separator, &separated);
    try expectGrammarSplitTexts(.llama3, line_separator, &separated);
    try expectGrammarSplitTexts(.deepseek_v4, line_separator, &separated);

    // DeepSeek's literal stored CR/LF bytes have the same matching meaning as
    // regex escapes, including their priority after punctuation+ASCII-word.
    try expectGrammarSplitTexts(.deepseek_v4, "!!!\r\n  ", &.{
        "!!!\r\n", "  ",
    });
    try expectGrammarSplitTexts(.deepseek_v4, "!abc\r\n", &.{
        "!abc", "\r\n",
    });
}

test "number grammars include Nl and No rather than only decimal digits" {
    // Roman numeral seven is Nl and superscript two is No. Both are \p{N}.
    try std.testing.expect(categories.isNumber(0x2167));
    try std.testing.expect(!categories.isLetter(0x2167));
    try std.testing.expect(categories.isNumber(0x00B2));
    const numbers = "\u{2167}\u{00B2}";
    try expectGrammarSplitTexts(.qwen, numbers, &.{
        "\u{2167}", "\u{00B2}",
    });
    try expectGrammarSplitTexts(.gpt2, numbers, &.{numbers});
    try expectGrammarSplitTexts(.llama3, numbers, &.{numbers});
    try expectGrammarSplitTexts(.deepseek_v4, numbers, &.{numbers});
}

test "scanner whitespace uses the Unicode White_Space property" {
    // These positive and negative cases prevent replacing Oniguruma's class
    // with ASCII whitespace, Python isspace, or a general-category shortcut.
    const whitespace = [_]u21{
        0x00A0, 0x0085, 0x1680, 0x2028, 0x2029,
        0x202F, 0x205F, 0x3000,
    };
    for (whitespace) |code_point| {
        try std.testing.expect(categories.isWhiteSpace(code_point));
    }
    var code_point: u21 = 0x2000;
    while (code_point <= 0x200A) : (code_point += 1) {
        try std.testing.expect(categories.isWhiteSpace(code_point));
    }
    for ([_]u21{ 0x200B, 0xFEFF, 0x001C }) |non_whitespace| {
        try std.testing.expect(!categories.isWhiteSpace(non_whitespace));
    }
}

test "Unicode 16 classification excludes letters first assigned in Unicode 17" {
    // U+A7CE is Lu in Unicode 17 and unassigned in the pinned Unicode 16 UCD.
    // Treating it as a letter would incorrectly join all three scalars.
    try std.testing.expect(!categories.isLetter(0xA7CE));
    const text = "a\u{A7CE}b";
    try expectGrammarSplitTexts(.qwen, text, &.{ "a", "\u{A7CE}b" });
    try expectGrammarSplitTexts(.gpt2, text, &.{ "a", "\u{A7CE}", "b" });
    try expectGrammarSplitTexts(.llama3, text, &.{ "a", "\u{A7CE}b" });
    try expectGrammarSplitTexts(.deepseek_v4, text, &.{ "a", "\u{A7CE}b" });
}

test "ordered contractions have no boundary and follow earlier punctuation" {
    // A punctuation run beginning at `!` consumes the apostrophe before the
    // contraction alternative can run there. Conversely, `'s` needs no boundary.
    for ([_]Grammar{ .qwen, .gpt2, .llama3, .deepseek_v4 }) |grammar| {
        try expectGrammarSplitTexts(grammar, "!'s", &.{ "!'", "s" });
    }
    for ([_]Grammar{ .qwen, .gpt2, .llama3 }) |grammar| {
        try expectGrammarSplitTexts(grammar, "'st", &.{ "'s", "t" });
    }
    for ([_]Grammar{ .qwen, .llama3 }) |grammar| {
        try expectGrammarSplitTexts(grammar, "'VeX", &.{ "'Ve", "X" });
    }
    try expectGrammarSplitTexts(.deepseek_v4, "'st", &.{"'st"});
    try expectGrammarSplitTexts(.deepseek_v4, "'VeX", &.{"'VeX"});
    // GPT-2's built-in alternatives are case-sensitive, so uppercase V uses
    // the punctuation split followed by a letter split (docs/models/gpt2.md).
    try expectGrammarSplitTexts(.gpt2, "'VeX", &.{ "'", "VeX" });
    try expectGrammarSplitTexts(.qwen, "'ERemainder", &.{"'ERemainder"});
    try expectGrammarSplitTexts(.llama3, "'ERemainder", &.{"'ERemainder"});
    try expectGrammarSplitTexts(.gpt2, "'ERemainder", &.{ "'", "ERemainder" });
    try expectGrammarSplitTexts(.deepseek_v4, "'ERemainder", &.{"'ERemainder"});

    const right_apostrophe = "\u{2019}st";
    try expectGrammarSplitTexts(.qwen, right_apostrophe, &.{right_apostrophe});
    try expectGrammarSplitTexts(.gpt2, right_apostrophe, &.{
        "\u{2019}", "st",
    });
    try expectGrammarSplitTexts(.llama3, right_apostrophe, &.{right_apostrophe});
    try expectGrammarSplitTexts(.deepseek_v4, right_apostrophe, &.{
        "\u{2019}", "st",
    });

    // U+02BC is a modifier letter, not an ASCII contraction delimiter.
    const modifier_apostrophe = "\u{02BC}st";
    for ([_]Grammar{ .qwen, .gpt2, .llama3, .deepseek_v4 }) |grammar| {
        try expectGrammarSplitTexts(grammar, modifier_apostrophe, &.{
            modifier_apostrophe,
        });
    }
}

test "contraction folding matches fresh oracle pre-tokenizer spans" {
    // The contraction_spans oracle binary measured these spans directly. The
    // first case is also golden-edges/scanner.jsonl:19 (input_hex 27c5bf61);
    // span assertions are necessary because its ids are boundary-insensitive.
    const LongSCase = struct {
        input: []const u8,
        remainder: []const u8,
    };
    const long_s_cases = [_]LongSCase{
        .{ .input = "'\u{017F}a", .remainder = "a" },
        .{ .input = "'\u{017F}s", .remainder = "s" },
        .{ .input = "'\u{017F}t", .remainder = "t" },
        .{ .input = "'\u{017F}re", .remainder = "re" },
        .{ .input = "'\u{017F}ve", .remainder = "ve" },
        .{ .input = "'\u{017F}m", .remainder = "m" },
        .{ .input = "'\u{017F}ll", .remainder = "ll" },
        .{ .input = "'\u{017F}d", .remainder = "d" },
    };
    const full_fold_controls = [_][]const u8{ "'\u{1E9E}a", "'\u{00DF}a" };

    for ([_]Grammar{ .qwen, .llama3 }) |grammar| {
        for (long_s_cases) |case| {
            try expectGrammarSplitTexts(grammar, case.input, &.{
                "'\u{017F}", case.remainder,
            });
        }
        try expectGrammarSplitTexts(grammar, "'sa", &.{ "'s", "a" });
        try expectGrammarSplitTexts(grammar, "'s", &.{"'s"});
        try expectGrammarSplitTexts(grammar, "'sta", &.{ "'s", "ta" });
        try expectGrammarSplitTexts(grammar, "'SA", &.{ "'S", "A" });
        for (full_fold_controls) |input| {
            // Neither sharp-S spelling matched 's in the fresh measurement.
            try expectGrammarSplitTexts(grammar, input, &.{input});
        }
    }

    // GPT-2 is case-sensitive and DeepSeek has no contraction alternative.
    // Both therefore isolate ASCII apostrophe before the non-ASCII letter run.
    for ([_]Grammar{ .gpt2, .deepseek_v4 }) |grammar| {
        try expectGrammarSplitTexts(grammar, "'\u{017F}a", &.{
            "'", "\u{017F}a",
        });
        for (full_fold_controls) |input| {
            try expectGrammarSplitTexts(grammar, input, &.{ "'", input[1..] });
        }
    }
    try expectGrammarSplitTexts(.gpt2, "'sa", &.{ "'s", "a" });
    try expectGrammarSplitTexts(.gpt2, "'s", &.{"'s"});
    try expectGrammarSplitTexts(.gpt2, "'sta", &.{ "'s", "ta" });
    try expectGrammarSplitTexts(.gpt2, "'SA", &.{ "'", "SA" });

    // DeepSeek's first general alternative groups punctuation and ASCII word.
    for ([_][]const u8{ "'sa", "'s", "'sta", "'SA" }) |input| {
        try expectGrammarSplitTexts(.deepseek_v4, input, &.{input});
    }
}

test "GPT-2 covers every exhaustive short mixed-category string" {
    // Include marks, NBSP, and a non-ASCII number so coverage alone cannot be
    // satisfied by an ASCII-only approximation of the built-in grammar.
    const atoms = [_][]const u8{
        "a",        " ",        "\n", "'", "!", "1",
        "é",
        "\u{0308}", "\u{00A0}",
    };
    try expectExhaustiveCoverage(.gpt2, &atoms, 4);
}

test "Llama covers every exhaustive short mixed-category string" {
    // Digit groups, marks, CRLF, and Unicode whitespace all interact with the
    // optional prefix and therefore belong in the same enumeration alphabet.
    const atoms = [_][]const u8{
        "a", " ", "\r", "\n", "'", "1", "\u{0308}", "\u{00A0}", "\u{2167}",
    };
    try expectExhaustiveCoverage(.llama3, &atoms, 4);
}

test "DeepSeek covers every exhaustive short staged-grammar string" {
    // NUL exercises retained unmatched gaps; the CJK atoms cross all three
    // stages. Every output range must remain nonempty and contiguous.
    const atoms = [_][]const u8{
        "a",        " ",        "\n",       "!", "1", "\x00", "\u{0308}",
        "\u{4E00}", "\u{30A0}", "\u{30FF}",
    };
    try expectExhaustiveCoverage(.deepseek_v4, &atoms, 4);
}

test "SIMD matches scalar across block edges and multibyte whitespace tails" {
    // Vary the ASCII run length across several block boundaries. A final NBSP
    // exercises scalar fallback before A6 retains the complete final scalar.
    const grammars = [_]Grammar{ .qwen, .gpt2, .llama3, .deepseek_v4 };
    var bytes: [128]u8 = undefined;
    for (grammars) |grammar| {
        for (1..49) |space_count| {
            var len: usize = 0;
            bytes[len] = 'a';
            len += 1;
            @memset(bytes[len..][0..space_count], ' ');
            len += space_count;
            @memcpy(bytes[len..][0..2], "\u{00A0}");
            len += 2;
            bytes[len] = 'b';
            len += 1;
            try expectSameSplits(grammar, bytes[0..len]);
        }

        const mixed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ" ++
            "0123456789012345678901234567890!!!...é\u{0301}tail";
        try expectSameSplits(grammar, mixed);
        const newlines = "a \r\t\n \r\t\n \r\t\n \r\t\n \r\t\n  b";
        try expectSameSplits(grammar, newlines);
        try expectSameSplits(grammar, "a                                   ");
    }
}

test "golden edge scanner inputs match every grammar reference at both SIMD settings" {
    // Decode every input_hex row rather than comparing ids, which cannot see
    // all pre-token boundaries. The fixture remains the differential source.
    const fixture = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "tests/fixtures/golden-edges/scanner.jsonl",
        std.testing.allocator,
        .limited(1024 * 1024),
    );
    defer std.testing.allocator.free(fixture);
    const key = "\"input_hex\":\"";
    var lines = std.mem.splitScalar(u8, fixture, '\n');
    var record_count: usize = 0;
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        const key_start = std.mem.indexOf(u8, line, key) orelse
            return error.MissingInputHex;
        const hex_start = key_start + key.len;
        const hex_len = std.mem.indexOfScalar(u8, line[hex_start..], '"') orelse
            return error.InvalidFixture;
        const hex = line[hex_start..][0..hex_len];
        if (hex.len % 2 != 0) return error.InvalidFixture;
        const byte_count = hex.len / 2;
        var bytes: [1024]u8 = undefined;
        if (byte_count > bytes.len) return error.FixtureTooLong;
        for (0..byte_count) |index| {
            bytes[index] = try std.fmt.parseInt(u8, hex[index * 2 ..][0..2], 16);
        }
        for ([_]Grammar{ .qwen, .gpt2, .llama3, .deepseek_v4 }) |grammar| {
            try expectSameSplits(grammar, bytes[0..byte_count]);
        }
        record_count += 1;
    }
    try std.testing.expectEqual(@as(usize, 41), record_count);
}

test "new grammars reject malformed UTF-8" {
    // Rust &str cannot represent these inputs, so native rejection is tested
    // independently of the oracle fixtures for every newly selectable grammar.
    const malformed = [_][]const u8{
        "\x80",             "\xc0\x80",         "\xe0\x80\x80",     "\xed\xa0\x80",
        "\xf0\x80\x80\x80", "\xf4\x90\x80\x80", "\xf5\x80\x80\x80", "\xe2\x82",
        "valid\xff",
    };
    for ([_]Grammar{ .gpt2, .llama3, .deepseek_v4 }) |grammar| {
        for (malformed) |text| {
            var splits: std.ArrayList(Split) = .empty;
            defer splits.deinit(std.testing.allocator);
            try std.testing.expectError(
                error.InvalidUtf8,
                splitWithGrammar(std.testing.allocator, text, grammar, &splits),
            );
        }
    }
}
