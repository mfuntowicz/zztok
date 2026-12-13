//! Stable C ABI shared by all separately compiled ISA tiers.
//!
//! A kernel classifies exactly its native byte width. Seven 256-bit masks cover
//! every architectural SVE vector length; bit i always describes source byte i.
//! Only fixed-width C types and function pointers cross tier object boundaries.

const std = @import("std");

const assert = std.debug.assert;

pub const block_length = 16;
pub const chunk_capacity = 256;
pub const mask_word_count = chunk_capacity / 64;
pub const abi_version: u32 = 2;

const ByteVector = @Vector(block_length, u8);
const BoolVector = @Vector(block_length, bool);

pub const Tier = enum(u32) {
    scalar = 1,
    neon = 2,
    sve = 3,
    sve2 = 4,
    avx2 = 5,
    avx512 = 6,
    sse2 = 7,
};

/// One bit per source byte, stored in little-endian lane order. Fixed-width
/// words keep the C ABI identical on every host and accommodate SVE up to 2048
/// bits. Bits above a classified chunk's length are always zero.
pub const ClassMask = extern struct {
    words: [mask_word_count]u64,

    pub const empty: ClassMask = .{ .words = @splat(0) };

    pub fn fromWord(word: u64) ClassMask {
        return .{ .words = .{ word, 0, 0, 0 } };
    }

    pub fn prefix(len: u16) ClassMask {
        assert(len <= chunk_capacity);
        const full: ClassMask = .{ .words = @splat(std.math.maxInt(u64)) };
        return full.keepPrefix(len);
    }

    pub fn keepPrefix(self: ClassMask, len: u16) ClassMask {
        assert(len <= chunk_capacity);
        var result = self;
        inline for (0..mask_word_count) |word_index| {
            const word_start: u16 = @intCast(word_index * 64);
            if (len <= word_start) {
                result.words[word_index] = 0;
            } else if (len - word_start < 64) {
                const bit_count: u6 = @intCast(len - word_start);
                result.words[word_index] &= (@as(u64, 1) << bit_count) - 1;
            }
        }
        return result;
    }

    pub fn bitAnd(self: ClassMask, other: ClassMask) ClassMask {
        var result: ClassMask = undefined;
        inline for (0..mask_word_count) |word_index| {
            result.words[word_index] = self.words[word_index] & other.words[word_index];
        }
        return result;
    }

    pub fn bitOr(self: ClassMask, other: ClassMask) ClassMask {
        var result: ClassMask = undefined;
        inline for (0..mask_word_count) |word_index| {
            result.words[word_index] = self.words[word_index] | other.words[word_index];
        }
        return result;
    }

    pub fn bitNot(self: ClassMask) ClassMask {
        var result: ClassMask = undefined;
        inline for (0..mask_word_count) |word_index| {
            result.words[word_index] = ~self.words[word_index];
        }
        return result;
    }

    pub fn setBit(self: *ClassMask, lane: u16) void {
        assert(lane < chunk_capacity);
        const word_index: usize = lane >> 6;
        const shift: u6 = @truncate(lane);
        self.words[word_index] |= @as(u64, 1) << shift;
    }

    /// Append one aligned sixteen-byte oracle block to a wider output mask.
    pub fn appendBlock(self: *ClassMask, offset: u16, bits: u16) void {
        assert(offset % block_length == 0);
        assert(offset + block_length <= chunk_capacity);
        const word_index: usize = offset >> 6;
        const shift: u6 = @truncate(offset);
        self.words[word_index] |= @as(u64, bits) << shift;
    }
};

pub const ChunkClass = extern struct {
    ascii: ClassMask,
    letter: ClassMask,
    mark: ClassMask,
    number: ClassMask,
    white_space: ClassMask,
    cr_lf: ClassMask,
    punct_like: ClassMask,

    pub const empty: ChunkClass = .{
        .ascii = .empty,
        .letter = .empty,
        .mark = .empty,
        .number = .empty,
        .white_space = .empty,
        .cr_lf = .empty,
        .punct_like = .empty,
    };

    pub fn keepPrefix(self: ChunkClass, len: u16) ChunkClass {
        return .{
            .ascii = self.ascii.keepPrefix(len),
            .letter = self.letter.keepPrefix(len),
            .mark = self.mark.keepPrefix(len),
            .number = self.number.keepPrefix(len),
            .white_space = self.white_space.keepPrefix(len),
            .cr_lf = self.cr_lf.keepPrefix(len),
            .punct_like = self.punct_like.keepPrefix(len),
        };
    }
};

comptime {
    assert(@sizeOf(ClassMask) == 32);
    assert(@sizeOf(ChunkClass) == 7 * 32);
}

pub const ChunkWidthFn = *const fn () callconv(.c) u32;

pub const ClassifyChunkFn = *const fn (
    block: [*c]const u8,
    classes: [*c]ChunkClass,
) callconv(.c) void;

pub const Vtable = extern struct {
    abi_version: u32,
    tier: u32,
    chunk_width: ChunkWidthFn,
    classify_chunk: ClassifyChunkFn,
};

fn predicateMask(predicate: BoolVector) u16 {
    return @bitCast(predicate);
}

pub fn punctLikeMask(classes: ChunkClass) ClassMask {
    const members = classes.letter
        .bitOr(classes.mark)
        .bitOr(classes.number)
        .bitOr(classes.white_space);
    return classes.ascii.bitAnd(members.bitNot());
}

/// The exact sixteen-byte reference retained from the original block ABI.
/// The caller guarantees that all sixteen source bytes are readable.
pub fn classifyBlockPortable(block: [*c]const u8, out_classes: [*c]ChunkClass) void {
    assert(block != null);
    assert(out_classes != null);

    const bytes: ByteVector = block[0..block_length].*;
    const ascii = bytes < @as(ByteVector, @splat(0x80));
    const uppercase = (bytes >= @as(ByteVector, @splat('A'))) &
        (bytes <= @as(ByteVector, @splat('Z')));
    const lowercase = (bytes >= @as(ByteVector, @splat('a'))) &
        (bytes <= @as(ByteVector, @splat('z')));
    const digits = (bytes >= @as(ByteVector, @splat('0'))) &
        (bytes <= @as(ByteVector, @splat('9')));
    const controls = (bytes >= @as(ByteVector, @splat('\t'))) &
        (bytes <= @as(ByteVector, @splat('\r')));

    var classes: ChunkClass = .{
        .ascii = .fromWord(predicateMask(ascii)),
        .letter = .fromWord(predicateMask(ascii & (uppercase | lowercase))),
        .mark = .empty,
        .number = .fromWord(predicateMask(ascii & digits)),
        .white_space = .fromWord(predicateMask(
            ascii & (controls | (bytes == @as(ByteVector, @splat(' ')))),
        )),
        .cr_lf = .fromWord(predicateMask(
            (bytes == @as(ByteVector, @splat('\r'))) |
                (bytes == @as(ByteVector, @splat('\n'))),
        )),
        .punct_like = .empty,
    };
    classes.punct_like = punctLikeMask(classes);
    out_classes.* = classes;
}

fn appendBlock(out_classes: *ChunkClass, offset: u16, classes: ChunkClass) void {
    out_classes.ascii.appendBlock(offset, @truncate(classes.ascii.words[0]));
    out_classes.letter.appendBlock(offset, @truncate(classes.letter.words[0]));
    out_classes.mark.appendBlock(offset, @truncate(classes.mark.words[0]));
    out_classes.number.appendBlock(offset, @truncate(classes.number.words[0]));
    out_classes.white_space.appendBlock(offset, @truncate(classes.white_space.words[0]));
    out_classes.cr_lf.appendBlock(offset, @truncate(classes.cr_lf.words[0]));
    out_classes.punct_like.appendBlock(offset, @truncate(classes.punct_like.words[0]));
}

/// Shared scalar epilog and arbitrary-length oracle. Full sixteen-byte groups
/// go through the original vector oracle; the final partial group is zero-padded
/// and masked exactly as in the former run-level implementation. No source byte
/// beyond `len` is read, and every output bit above `len` remains clear.
pub fn classifyChunkPortable(
    block: [*c]const u8,
    len: u16,
    out_classes: [*c]ChunkClass,
) void {
    assert(block != null);
    assert(out_classes != null);
    assert(len <= chunk_capacity);

    out_classes.* = .empty;
    var offset: u16 = 0;
    while (offset + block_length <= len) : (offset += block_length) {
        var classes: ChunkClass = undefined;
        classifyBlockPortable(block + offset, &classes);
        appendBlock(out_classes, offset, classes);
    }

    if (offset < len) {
        var padded: [block_length]u8 = @splat(0);
        const tail_len: u16 = len - offset;
        for (0..tail_len) |lane| padded[lane] = block[offset + lane];
        var classes: ChunkClass = undefined;
        classifyBlockPortable(&padded, &classes);
        classes = classes.keepPrefix(tail_len);
        appendBlock(out_classes, offset, classes);
    }
}
