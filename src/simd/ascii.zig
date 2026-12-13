//! Exact native-width ASCII classification for the pre-tokenizer.
//!
//! NON-ASCII CONTRACT: every Unicode property mask is false for bytes >= 0x80,
//! even when the byte value interpreted as Latin-1 would have that property.
//! The `ascii` mask owns non-ASCII detection; the scanner decodes from the first
//! clear ASCII bit with its scalar Unicode path. No function reads outside the
//! supplied range. Bits above a returned chunk's length are always zero.

const std = @import("std");
const categories = @import("../unicode/cat_tables.zig");
const kernel = @import("kernel.zig");
const dispatch = @import("dispatch.zig");

const assert = std.debug.assert;
const chunk_capacity = kernel.chunk_capacity;

pub const ClassMask = kernel.ClassMask;
pub const ChunkClass = kernel.ChunkClass;

pub const ClassifiedChunk = struct {
    classes: ChunkClass,
    /// Number of source bytes represented; bits at and above len are zero.
    len: u16,

    /// Return the ASCII prefix length, stopping at the first non-ASCII byte or len.
    pub fn asciiPrefixLen(self: ClassifiedChunk) u16 {
        const prefix = firstClear(self.classes.ascii, 0) orelse chunk_capacity;
        return @min(prefix, self.len);
    }
};

/// Classify the next runtime-ladder chunk. The scanner retains its pull-based
/// run loop, but each iteration now advances by 16, 32, 64, or the host SVE VL.
pub fn classifyAsciiRun(text: []const u8, start: usize, end: usize) ClassifiedChunk {
    var classes: ChunkClass = undefined;
    const len = dispatch.classifyNext(text, start, end, &classes);
    return .{ .classes = classes, .len = len };
}

/// Find the lowest set bit at or after from. Bits below from are ignored.
pub fn firstSet(mask: ClassMask, from: u16) ?u16 {
    assert(from <= chunk_capacity);
    var index = from;
    while (index < chunk_capacity) {
        const word_index: usize = index >> 6;
        const word_start: u16 = @intCast(word_index * 64);
        const shift: u6 = @truncate(index);
        const all_bits: u64 = std.math.maxInt(u64);
        const remaining = mask.words[word_index] & (all_bits << shift);
        if (remaining != 0) return word_start + @ctz(remaining);
        index = word_start + 64;
    }
    return null;
}

/// Find the lowest clear bit at or after from. Bits below from are ignored.
pub fn firstClear(mask: ClassMask, from: u16) ?u16 {
    return firstSet(mask.bitNot(), from);
}

/// Return the end of the contiguous set run beginning at from. Zero padding
/// above the chunk length makes that length the first clear bit at a full run.
pub fn runEnd(mask: ClassMask, from: u16) u16 {
    return firstClear(mask, from) orelse chunk_capacity;
}

/// Find the highest set bit. This supports grammar rules that retain the final scalar.
pub fn lastSet(mask: ClassMask) ?u16 {
    var word_index: usize = kernel.mask_word_count;
    while (word_index > 0) {
        word_index -= 1;
        const word = mask.words[word_index];
        if (word != 0) {
            const highest: u16 = @intCast(63 - @clz(word));
            return @intCast(word_index * 64 + highest);
        }
    }
    return null;
}

fn scalarClassify(text: []const u8, start: usize, len: u16) ChunkClass {
    assert(start + len <= text.len);
    var classes: ChunkClass = .empty;
    for (0..len) |lane_usize| {
        const lane: u16 = @intCast(lane_usize);
        const byte = text[start + lane];
        if (byte == '\r' or byte == '\n') classes.cr_lf.setBit(lane);
        if (byte < 0x80) {
            const code_point: u21 = byte;
            classes.ascii.setBit(lane);
            if (categories.isLetter(code_point)) classes.letter.setBit(lane);
            if (categories.isMark(code_point)) classes.mark.setBit(lane);
            if (categories.isNumber(code_point)) classes.number.setBit(lane);
            if (categories.isWhiteSpace(code_point)) classes.white_space.setBit(lane);
        }
    }
    classes.punct_like = kernel.punctLikeMask(classes);
    return classes;
}

fn classifyPortableExact(text: []const u8, start: usize, len: u16) ChunkClass {
    assert(start + len <= text.len);
    var classes: ChunkClass = undefined;
    kernel.classifyChunkPortable(text[start..].ptr, len, &classes);
    return classes;
}

test "all 256 byte values exactly match the scalar Unicode predicates" {
    // The independent scalar loop covers Latin-1 values that must remain false
    // in every property. The arbitrary-length oracle also verifies word assembly.
    var bytes: [chunk_capacity]u8 = undefined;
    for (&bytes, 0..) |*byte, lane| byte.* = @intCast(lane);
    for (0..kernel.block_length) |block_index| {
        var classes: ChunkClass = undefined;
        const start = block_index * kernel.block_length;
        kernel.classifyBlockPortable(bytes[start..].ptr, &classes);
        try std.testing.expectEqual(scalarClassify(&bytes, start, 16), classes);
    }
    try std.testing.expectEqual(
        scalarClassify(&bytes, 0, chunk_capacity),
        classifyPortableExact(&bytes, 0, chunk_capacity),
    );
}

test "runtime tails and arbitrary offsets match scalar without overreads" {
    // Every start and length in this mixed buffer covers empty input, all partial
    // native widths, unaligned full chunks, and zero bits above the returned len.
    var bytes: [2 * chunk_capacity]u8 = undefined;
    for (&bytes, 0..) |*byte, index| byte.* = @truncate(index * 13 + 0x70);
    for (0..97) |start| {
        for (0..97) |len| {
            const end = start + len;
            const actual = classifyAsciiRun(&bytes, start, end);
            try std.testing.expect(actual.len <= len);
            const expected = scalarClassify(&bytes, start, actual.len);
            try std.testing.expectEqual(expected, actual.classes);
            try std.testing.expectEqual(
                expected,
                classifyPortableExact(&bytes, start, actual.len),
            );
        }
    }
}

fn expectedFirst(mask: ClassMask, from: u16, wanted: bool) ?u16 {
    var index = from;
    while (index < chunk_capacity) : (index += 1) {
        const word_index: usize = index >> 6;
        const shift: u6 = @truncate(index);
        const present = mask.words[word_index] & (@as(u64, 1) << shift) != 0;
        if (present == wanted) return index;
    }
    return null;
}

fn expectedLastSet(mask: ClassMask) ?u16 {
    var index: u16 = chunk_capacity;
    while (index > 0) {
        index -= 1;
        const word_index: usize = index >> 6;
        const shift: u6 = @truncate(index);
        if (mask.words[word_index] & (@as(u64, 1) << shift) != 0) return index;
    }
    return null;
}

test "boundary derivation is exhaustive over legacy masks and native word edges" {
    // Exhaust all former u16 masks and origins, then exercise every prefix length
    // through all four words. This preserves the old proof and extends it to 256.
    for (0..65536) |raw_mask| {
        const mask = ClassMask.fromWord(@intCast(raw_mask));
        try std.testing.expectEqual(expectedLastSet(mask), lastSet(mask));
        for (0..kernel.block_length) |from_usize| {
            const from: u16 = @intCast(from_usize);
            try std.testing.expectEqual(expectedFirst(mask, from, true), firstSet(mask, from));
            try std.testing.expectEqual(
                expectedFirst(mask, from, false),
                firstClear(mask, from),
            );
            const expected_end = expectedFirst(mask, from, false) orelse chunk_capacity;
            try std.testing.expectEqual(expected_end, runEnd(mask, from));
        }
    }
    for (0..chunk_capacity + 1) |len_usize| {
        const len: u16 = @intCast(len_usize);
        const mask = ClassMask.prefix(len);
        try std.testing.expectEqual(len, runEnd(mask, 0));
        if (len == 0) {
            try std.testing.expectEqual(@as(?u16, null), lastSet(mask));
        } else {
            try std.testing.expectEqual(@as(?u16, len - 1), lastSet(mask));
        }
    }
}

const RunKind = enum {
    letter,
    number,
    white_space,
    punct_like,
};

fn runMask(classes: ChunkClass, kind: RunKind) ClassMask {
    return switch (kind) {
        .letter => classes.letter,
        .number => classes.number,
        .white_space => classes.white_space,
        .punct_like => classes.punct_like,
    };
}

fn expectClassRun(kind: RunKind, alignment: usize, run_length: usize) !void {
    var bytes: [384]u8 = @splat('a');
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
    while (iterations < 24) : (iterations += 1) {
        const classified = classifyAsciiRun(&bytes, cursor, bytes.len);
        const count = runEnd(runMask(classified.classes, kind), 0);
        cursor += count;
        if (count < classified.len) break;
    }
    try std.testing.expect(iterations < 24);
    try std.testing.expectEqual(alignment + run_length, cursor);
}

test "classified runs cross native chunks at every alignment and include empty runs" {
    // Lengths through 129 cover empty, scalar-tail, AVX2, AVX512, and multi-chunk
    // runs even when the test host itself only has sixteen-byte vectors.
    inline for (.{ RunKind.letter, .number, .white_space, .punct_like }) |kind| {
        for (0..33) |alignment| {
            for (0..130) |run_length| {
                try expectClassRun(kind, alignment, run_length);
            }
        }
    }
}

test "corpus chunks match scalar predicates and locate exact fallback" {
    // Walk complete real corpora. Mixed chunks must report fallback at precisely
    // the first high byte, while every property remains ASCII-only.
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
        var ascii_chunks: usize = 0;
        var mixed_chunks: usize = 0;
        while (cursor < text.len) {
            const actual = classifyAsciiRun(text, cursor, text.len);
            try std.testing.expect(actual.len > 0);
            const expected = scalarClassify(text, cursor, actual.len);
            try std.testing.expectEqual(expected, actual.classes);
            try std.testing.expectEqual(
                expected,
                classifyPortableExact(text, cursor, actual.len),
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
                ascii_chunks += 1;
            } else {
                mixed_chunks += 1;
            }
            cursor += actual.len;
        }
        try std.testing.expectEqual(text.len, cursor);
        try std.testing.expect(ascii_chunks > 0);
        if (std.mem.eql(u8, path, "fixtures/chinese.txt")) {
            try std.testing.expect(mixed_chunks > 0);
        }
    }
}
