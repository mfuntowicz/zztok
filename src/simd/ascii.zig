//! Exact ASCII block classification for the pre-tokenizer.
//!
//! NON-ASCII CONTRACT: every Unicode property mask is false for bytes >= 0x80,
//! even when the byte value interpreted as Latin-1 would have that property.
//! The `ascii` mask owns non-ASCII detection; the scanner must decode from the
//! first clear ASCII bit with its scalar Unicode path. In particular, U+0085,
//! U+00AA, and U+00B2 encoded as single bytes are not whitespace, letter, or
//! number here. No function in this module reads outside the supplied range.

const std = @import("std");
const builtin = @import("builtin");
const categories = @import("../unicode/cat_tables.zig");

const assert = std.debug.assert;
const block_length = 16;
const ByteVector = @Vector(block_length, u8);
const BoolVector = @Vector(block_length, bool);

pub const BlockClass = struct {
    // Bit i describes byte i. All property masks are ASCII-only as documented above.
    ascii: u16,
    letter: u16,
    mark: u16,
    number: u16,
    white_space: u16,
    cr_lf: u16,
    punct_like: u16,
};

pub const Implementation = enum {
    /// Portable @Vector comparisons; useful on targets without NEON and as an ablation.
    portable,
    /// Two packed nibble TBL lookups on NEON, with a portable lookup fallback elsewhere.
    tbl,
};

const neon_tbl_available = switch (builtin.target.cpu.arch) {
    .aarch64 => builtin.target.cpu.has(.aarch64, .neon),
    else => false,
};
// Vector comparisons generate baseline NEON without target-specific assembly. They
// outperformed packed TBL on Cortex-A725, so TBL remains an explicit ablation only.
const default_implementation: Implementation = .portable;

pub const ClassifiedBlock = struct {
    classes: BlockClass,
    /// Number of source bytes represented. Class bits at and above len are always zero.
    len: u5,

    /// Return the ASCII prefix length, stopping at the first non-ASCII byte or len.
    /// This is the byte count the scanner can consume before scalar UTF-8 fallback.
    pub fn asciiPrefixLen(self: ClassifiedBlock) u5 {
        const inverted = ~self.classes.ascii;
        if (inverted == 0) return self.len;
        const prefix: u5 = @ctz(inverted);
        return @min(prefix, self.len);
    }
};

/// Half-open byte range within a 16-byte block. End may be 16.
pub const MaskRun = struct {
    start: u5,
    end: u5,
};

const Property = enum(u3) {
    letter,
    mark,
    number,
    white_space,
    cr_lf,
};
const properties = [_]Property{
    .letter,
    .mark,
    .number,
    .white_space,
    .cr_lf,
};
const property_count = properties.len;

fn propertyBit(property: Property) u8 {
    return switch (property) {
        .letter => 1 << 0,
        .mark => 1 << 1,
        .number => 1 << 2,
        .white_space => 1 << 3,
        .cr_lf => 1 << 4,
    };
}

fn byteProperties(byte: u8) u8 {
    var result: u8 = 0;
    if (byte == '\r' or byte == '\n') result |= propertyBit(.cr_lf);
    if (byte < 0x80) {
        const code_point: u21 = byte;
        if (categories.isLetter(code_point)) result |= propertyBit(.letter);
        if (categories.isMark(code_point)) result |= propertyBit(.mark);
        if (categories.isNumber(code_point)) result |= propertyBit(.number);
        if (categories.isWhiteSpace(code_point)) result |= propertyBit(.white_space);
    }
    return result;
}

fn buildByteProperties() [256]u8 {
    @setEvalBranchQuota(1_000_000);
    var table: [256]u8 = @splat(0);
    for (0..256) |byte| table[byte] = byteProperties(@intCast(byte));
    return table;
}

const byte_properties = buildByteProperties();

const NibbleTables = struct {
    low: [block_length]u8,
    high: [block_length]u8,
    property_masks: [property_count]u8,
    pattern_count: u4,
};

/// Build the classic two-TBL representation from the full 256-byte property table.
/// Each distinct low-nibble row pattern for one property receives one bit. The low
/// and high lookups are ANDed; a surviving property bit proves membership. Six bits
/// suffice for Unicode 16 ASCII: two letter rows, one number row, two whitespace
/// rows, and one CR/LF row. The construction fails at comptime rather than silently
/// truncating if the pinned predicates ever require more than eight patterns.
fn buildNibbleTables() NibbleTables {
    @setEvalBranchQuota(100_000);
    var result: NibbleTables = .{
        .low = @splat(0),
        .high = @splat(0),
        .property_masks = @splat(0),
        .pattern_count = 0,
    };
    var assigned_patterns: [property_count][block_length]u16 =
        @splat(@splat(0));
    var assigned_masks: [property_count][block_length]u8 =
        @splat(@splat(0));
    var assigned_counts: [property_count]usize = @splat(0);
    var next_bit: u4 = 0;

    for (properties) |property| {
        const property_index = @backingInt(property);
        const property_bit = propertyBit(property);
        for (0..block_length) |high| {
            var low_set: u16 = 0;
            for (0..block_length) |low| {
                if (byte_properties[high * block_length + low] & property_bit != 0) {
                    low_set |= @as(u16, 1) << @as(u4, @intCast(low));
                }
            }
            if (low_set == 0) continue;

            var row_mask: u8 = 0;
            var pattern_index: usize = 0;
            while (pattern_index < assigned_counts[property_index]) : (pattern_index += 1) {
                if (assigned_patterns[property_index][pattern_index] == low_set) {
                    row_mask = assigned_masks[property_index][pattern_index];
                    break;
                }
            }
            if (row_mask == 0) {
                assert(next_bit < 8);
                row_mask = @as(u8, 1) << @as(u3, @intCast(next_bit));
                const new_index = assigned_counts[property_index];
                assigned_patterns[property_index][new_index] = low_set;
                assigned_masks[property_index][new_index] = row_mask;
                assigned_counts[property_index] += 1;
                next_bit += 1;
            }

            result.high[high] |= row_mask;
            result.property_masks[property_index] |= row_mask;
            for (0..block_length) |low| {
                const low_bit = @as(u16, 1) << @as(u4, @intCast(low));
                if (low_set & low_bit != 0) result.low[low] |= row_mask;
            }
        }
    }
    result.pattern_count = next_bit;
    return result;
}

const nibble_tables = buildNibbleTables();

comptime {
    @setEvalBranchQuota(100_000);
    assert(nibble_tables.pattern_count <= 8);
    for (0..256) |byte| {
        const matches = nibble_tables.low[byte & 0x0f] &
            nibble_tables.high[byte >> 4];
        for (properties) |property| {
            const property_index = @backingInt(property);
            const actual = matches & nibble_tables.property_masks[property_index] != 0;
            const expected = byte_properties[byte] & propertyBit(property) != 0;
            assert(actual == expected);
        }
    }
}

fn tableLookup(
    comptime implementation: Implementation,
    table: *const [block_length]u8,
    indices: ByteVector,
) ByteVector {
    if (comptime implementation == .tbl) {
        if (comptime neon_tbl_available) {
            const table_vector: ByteVector = table.*;
            // std.simd has no runtime-indexed table primitive. Isolate NEON TBL here;
            // all target selection and the equivalent portable fallback stay explicit.
            return asm ("tbl %[result].16b, { %[table].16b }, %[indices].16b"
                : [result] "=&x" (-> ByteVector),
                : [table] "x" (table_vector),
                  [indices] "x" (indices),
            );
        }
    }

    var result: [block_length]u8 = undefined;
    inline for (0..block_length) |lane| {
        const index: usize = indices[lane];
        assert(index < block_length);
        result[lane] = table[index];
    }
    return result;
}

fn predicateMask(predicate: BoolVector) u16 {
    return @bitCast(predicate);
}

fn punctLikeMask(classes: BlockClass) u16 {
    return classes.ascii &
        ~(classes.letter | classes.mark | classes.number | classes.white_space);
}

fn classifyBlockTbl(block: *const [block_length]u8) BlockClass {
    const bytes: ByteVector = block.*;
    const low = bytes & @as(ByteVector, @splat(0x0f));
    const high = bytes >> @as(@Vector(block_length, u3), @splat(4));
    const low_hits = tableLookup(.tbl, &nibble_tables.low, low);
    const high_hits = tableLookup(.tbl, &nibble_tables.high, high);
    const matches = low_hits & high_hits;

    var classes: BlockClass = .{
        .ascii = predicateMask(bytes < @as(ByteVector, @splat(0x80))),
        .letter = 0,
        .mark = 0,
        .number = 0,
        .white_space = 0,
        .cr_lf = 0,
        .punct_like = 0,
    };
    inline for (properties) |property| {
        const property_mask = nibble_tables.property_masks[@backingInt(property)];
        const present = predicateMask(
            matches & @as(ByteVector, @splat(property_mask)) !=
                @as(ByteVector, @splat(0)),
        );
        switch (property) {
            .letter => classes.letter = present,
            .mark => classes.mark = present,
            .number => classes.number = present,
            .white_space => classes.white_space = present,
            .cr_lf => classes.cr_lf = present,
        }
    }
    classes.punct_like = punctLikeMask(classes);
    return classes;
}

fn classifyBlockPortable(block: *const [block_length]u8) BlockClass {
    const bytes: ByteVector = block.*;
    const ascii = bytes < @as(ByteVector, @splat(0x80));
    const uppercase = (bytes >= @as(ByteVector, @splat('A'))) &
        (bytes <= @as(ByteVector, @splat('Z')));
    const lowercase = (bytes >= @as(ByteVector, @splat('a'))) &
        (bytes <= @as(ByteVector, @splat('z')));
    const digits = (bytes >= @as(ByteVector, @splat('0'))) &
        (bytes <= @as(ByteVector, @splat('9')));
    const controls = (bytes >= @as(ByteVector, @splat('\t'))) &
        (bytes <= @as(ByteVector, @splat('\r')));

    var classes: BlockClass = .{
        .ascii = predicateMask(ascii),
        .letter = predicateMask(ascii & (uppercase | lowercase)),
        // No ASCII byte has the Mark property; non-ASCII bytes always fall back.
        .mark = 0,
        .number = predicateMask(ascii & digits),
        .white_space = predicateMask(
            ascii & (controls | (bytes == @as(ByteVector, @splat(' ')))),
        ),
        .cr_lf = predicateMask(
            (bytes == @as(ByteVector, @splat('\r'))) |
                (bytes == @as(ByteVector, @splat('\n'))),
        ),
        .punct_like = 0,
    };
    classes.punct_like = punctLikeMask(classes);
    return classes;
}

/// Classify one full block using the selected target implementation.
pub fn classifyBlockWith(
    comptime implementation: Implementation,
    block: *const [block_length]u8,
) BlockClass {
    return switch (implementation) {
        .portable => classifyBlockPortable(block),
        .tbl => classifyBlockTbl(block),
    };
}

/// Classify one full block with portable vector compares (NEON on AArch64).
pub fn classifyBlock(block: *const [block_length]u8) BlockClass {
    return classifyBlockWith(default_implementation, block);
}

fn validMask(len: u5) u16 {
    assert(len <= block_length);
    if (len == block_length) return std.math.maxInt(u16);
    return (@as(u16, 1) << @as(u4, @intCast(len))) - 1;
}

fn clearAboveLen(classes: *BlockClass, len: u5) void {
    const valid = validMask(len);
    classes.ascii &= valid;
    classes.letter &= valid;
    classes.mark &= valid;
    classes.number &= valid;
    classes.white_space &= valid;
    classes.cr_lf &= valid;
    classes.punct_like &= valid;
}

/// Classify the next min(16, end-start) bytes without an overread. Full blocks are
/// loaded directly at arbitrary alignment. Tails use a zero-padded local block and
/// then clear every padding lane, since NUL itself is punct_like. Empty ranges are
/// valid and return len=0 with empty masks.
pub fn classifyAsciiRunWith(
    comptime implementation: Implementation,
    text: []const u8,
    start: usize,
    end: usize,
) ClassifiedBlock {
    assert(start <= end);
    assert(end <= text.len);
    const len: u5 = @intCast(@min(block_length, end - start));
    if (len == block_length) {
        const block: *const [block_length]u8 = text[start..][0..block_length];
        return .{
            .classes = classifyBlockWith(implementation, block),
            .len = len,
        };
    }

    var padded: [block_length]u8 = @splat(0);
    if (len > 0) @memcpy(padded[0..len], text[start..end]);
    var classes = classifyBlockWith(implementation, &padded);
    clearAboveLen(&classes, len);
    return .{ .classes = classes, .len = len };
}

/// Higher-level per-block entry point for scanner integration.
pub fn classifyAsciiRun(text: []const u8, start: usize, end: usize) ClassifiedBlock {
    return classifyAsciiRunWith(default_implementation, text, start, end);
}

/// Find the lowest set bit at or after from. Bits below from are ignored.
pub fn firstSet(mask: u16, from: u4) ?u4 {
    const remaining = mask & (@as(u16, std.math.maxInt(u16)) << from);
    if (remaining == 0) return null;
    return @intCast(@ctz(remaining));
}

/// Find the lowest clear bit at or after from. Bits below from are ignored.
pub fn firstClear(mask: u16, from: u4) ?u4 {
    return firstSet(~mask, from);
}

/// Return the end of the contiguous set run beginning at from, or 16 at the block edge.
pub fn runEnd(mask: u16, from: u4) u5 {
    if (firstClear(mask, from)) |index| return index;
    return block_length;
}

/// Find the highest set bit. This supports grammar rules that retain the final scalar.
pub fn lastSet(mask: u16) ?u4 {
    if (mask == 0) return null;
    const highest_zero: u5 = @clz(mask);
    return @intCast(block_length - 1 - highest_zero);
}

/// Return the suffix of clear bits following the final set bit. An empty mask yields
/// the whole block; a set bit 15 yields an empty run at [16,16). This is useful when
/// a grammar needs the boundary between a final member and its trailing nonmembers.
pub fn lastClearRun(mask: u16) MaskRun {
    if (mask == 0) return .{ .start = 0, .end = block_length };
    const leading_zeros: u5 = @clz(mask);
    return .{
        .start = block_length - leading_zeros,
        .end = block_length,
    };
}

fn scalarClassify(text: []const u8, start: usize, len: u5) BlockClass {
    var classes: BlockClass = .{
        .ascii = 0,
        .letter = 0,
        .mark = 0,
        .number = 0,
        .white_space = 0,
        .cr_lf = 0,
        .punct_like = 0,
    };
    for (0..len) |lane| {
        const byte = text[start + lane];
        const bit = @as(u16, 1) << @as(u4, @intCast(lane));
        if (byte == '\r' or byte == '\n') classes.cr_lf |= bit;
        if (byte < 0x80) {
            const code_point: u21 = byte;
            classes.ascii |= bit;
            if (categories.isLetter(code_point)) classes.letter |= bit;
            if (categories.isMark(code_point)) classes.mark |= bit;
            if (categories.isNumber(code_point)) classes.number |= bit;
            if (categories.isWhiteSpace(code_point)) classes.white_space |= bit;
        }
    }
    classes.punct_like = punctLikeMask(classes);
    return classes;
}

test "all 256 byte values exactly match the scalar Unicode predicates" {
    // Sixteen blocks exhaust the byte domain, including Latin-1 values that must
    // remain false in every property mask. The comptime nibble proof above covers
    // the table algebra; this runtime test covers NEON and mask-lane extraction.
    for (0..block_length) |block_index| {
        var block: [block_length]u8 = undefined;
        for (&block, 0..) |*byte, lane| {
            byte.* = @intCast(block_index * block_length + lane);
        }
        const expected = scalarClassify(&block, 0, block_length);
        try std.testing.expectEqual(expected, classifyBlock(&block));
        try std.testing.expectEqual(expected, classifyBlockWith(.portable, &block));
        try std.testing.expectEqual(expected, classifyBlockWith(.tbl, &block));
    }
}

test "tails and arbitrary offsets never expose padding classifications" {
    // Compare every start/length pair in a 32-byte mixed buffer. Besides checking
    // exact masks, this exercises zero-length calls and all fifteen partial tails.
    var bytes: [32]u8 = undefined;
    for (&bytes, 0..) |*byte, index| byte.* = @truncate(index * 13 + 0x70);
    for (0..bytes.len + 1) |start| {
        const len_max = @min(block_length, bytes.len - start);
        for (0..len_max + 1) |len| {
            const actual = classifyAsciiRun(&bytes, start, start + len);
            const expected = scalarClassify(&bytes, start, @intCast(len));
            try std.testing.expectEqual(@as(u5, @intCast(len)), actual.len);
            try std.testing.expectEqual(expected, actual.classes);
            try std.testing.expectEqual(
                expected,
                classifyAsciiRunWith(.portable, &bytes, start, start + len).classes,
            );
            try std.testing.expectEqual(
                expected,
                classifyAsciiRunWith(.tbl, &bytes, start, start + len).classes,
            );
        }
    }
}

fn expectedFirst(mask: u16, from: u4, wanted: bool) ?u4 {
    var index: u5 = from;
    while (index < block_length) : (index += 1) {
        const bit = @as(u16, 1) << @as(u4, @intCast(index));
        if ((mask & bit != 0) == wanted) return @intCast(index);
    }
    return null;
}

fn expectedRunEnd(mask: u16, from: u4) u5 {
    if (expectedFirst(mask, from, false)) |index| return index;
    return block_length;
}

fn expectedLastSet(mask: u16) ?u4 {
    var index: u5 = block_length;
    while (index > 0) {
        index -= 1;
        const bit = @as(u16, 1) << @as(u4, @intCast(index));
        if (mask & bit != 0) return @intCast(index);
    }
    return null;
}

fn expectedLastClearRun(mask: u16) MaskRun {
    if (expectedLastSet(mask)) |index| {
        return .{ .start = @as(u5, index) + 1, .end = block_length };
    }
    return .{ .start = 0, .end = block_length };
}

test "boundary derivation is exhaustive over masks and starting lanes" {
    // Exhaust all 65,536 masks and all sixteen origins for first/run scans. The
    // independent scalar loops catch shift, sentinel, empty, and full-block errors.
    for (0..65536) |raw_mask| {
        const mask: u16 = @intCast(raw_mask);
        try std.testing.expectEqual(expectedLastSet(mask), lastSet(mask));
        try std.testing.expectEqual(expectedLastClearRun(mask), lastClearRun(mask));
        for (0..block_length) |from| {
            const origin: u4 = @intCast(from);
            try std.testing.expectEqual(expectedFirst(mask, origin, true), firstSet(mask, origin));
            try std.testing.expectEqual(
                expectedFirst(mask, origin, false),
                firstClear(mask, origin),
            );
            try std.testing.expectEqual(expectedRunEnd(mask, origin), runEnd(mask, origin));
        }
    }
}

const RunKind = enum {
    letter,
    number,
    white_space,
    punct_like,
};

fn runMask(classes: BlockClass, kind: RunKind) u16 {
    return switch (kind) {
        .letter => classes.letter,
        .number => classes.number,
        .white_space => classes.white_space,
        .punct_like => classes.punct_like,
    };
}

fn expectClassRun(kind: RunKind, alignment: usize, run_length: usize) !void {
    var bytes: [96]u8 = @splat('a');
    if (kind == .letter) @memset(&bytes, '1');
    const member: u8 = switch (kind) {
        .letter => 'Z',
        .number => '7',
        .white_space => ' ',
        .punct_like => '!',
    };
    @memset(bytes[alignment..][0..run_length], member);

    var cursor = alignment;
    var iterations: usize = 0;
    while (iterations < 8) : (iterations += 1) {
        const classified = classifyAsciiRun(&bytes, cursor, bytes.len);
        const count = runEnd(runMask(classified.classes, kind), 0);
        cursor += count;
        if (count < classified.len) break;
    }
    try std.testing.expect(iterations < 8);
    try std.testing.expectEqual(alignment + run_length, cursor);
}

test "classified runs cross blocks at every alignment and include empty runs" {
    // Lengths 0 through 33 cover empty, one-byte, exact-block, and multi-block runs.
    // A different surrounding class makes each expected end observable.
    inline for (.{ RunKind.letter, .number, .white_space, .punct_like }) |kind| {
        for (0..block_length) |alignment| {
            for (0..34) |run_length| {
                try expectClassRun(kind, alignment, run_length);
            }
        }
    }
}

test "corpus blocks match scalar predicates and locate exact fallback" {
    // Walk each real corpus block by block. Mixed blocks must report fallback at
    // precisely the first high byte, while every property remains ASCII-only.
    const paths = [_][]const u8{
        "fixtures/english.txt",
        "fixtures/chinese.txt",
        "fixtures/math-latex.txt",
    };
    for (paths) |path| {
        const text = try std.Io.Dir.cwd().readFileAlloc(
            std.testing.io,
            path,
            std.testing.allocator,
            .limited(8 * 1024 * 1024),
        );
        defer std.testing.allocator.free(text);

        var cursor: usize = 0;
        var ascii_blocks: usize = 0;
        var mixed_blocks: usize = 0;
        while (cursor < text.len) {
            const actual = classifyAsciiRun(text, cursor, text.len);
            try std.testing.expect(actual.len > 0);
            const expected = scalarClassify(text, cursor, actual.len);
            try std.testing.expectEqual(expected, actual.classes);
            try std.testing.expectEqual(
                expected,
                classifyAsciiRunWith(.portable, text, cursor, text.len).classes,
            );
            try std.testing.expectEqual(
                expected,
                classifyAsciiRunWith(.tbl, text, cursor, text.len).classes,
            );

            var expected_prefix = actual.len;
            for (0..actual.len) |lane| {
                if (text[cursor + lane] >= 0x80) {
                    expected_prefix = @intCast(lane);
                    break;
                }
            }
            try std.testing.expectEqual(expected_prefix, actual.asciiPrefixLen());
            if (expected_prefix == actual.len) {
                ascii_blocks += 1;
            } else {
                mixed_blocks += 1;
            }
            cursor += actual.len;
        }
        try std.testing.expectEqual(text.len, cursor);
        try std.testing.expect(ascii_blocks > 0);
        if (std.mem.eql(u8, path, "fixtures/chinese.txt")) {
            try std.testing.expect(mixed_blocks > 0);
        }
    }
}
