//! Target-specialized x86 native-width classification.
//!
//! Each tier separately instantiates the same vector predicates at sixteen,
//! thirty-two, or sixty-four bytes. LLVM therefore emits SSE2, AVX2, or AVX512
//! operations while the oracle's lane semantics remain source-level invariants.

const std = @import("std");
const kernel = @import("kernel.zig");

const assert = std.debug.assert;

fn predicateMask(comptime width: u16, predicate: @Vector(width, bool)) u64 {
    const MaskInteger = switch (width) {
        16 => u16,
        32 => u32,
        64 => u64,
        else => comptime unreachable,
    };
    const mask: MaskInteger = @bitCast(predicate);
    return mask;
}

pub fn classifyChunk(
    comptime width: u16,
    block: [*c]const u8,
    out_classes: [*c]kernel.ChunkClass,
) void {
    comptime assert(width == 16 or width == 32 or width == 64);
    assert(block != null);
    assert(out_classes != null);

    const ByteVector = @Vector(width, u8);
    const bytes: ByteVector = block[0..width].*;
    const ascii = bytes < @as(ByteVector, @splat(0x80));
    const uppercase = (bytes >= @as(ByteVector, @splat('A'))) &
        (bytes <= @as(ByteVector, @splat('Z')));
    const lowercase = (bytes >= @as(ByteVector, @splat('a'))) &
        (bytes <= @as(ByteVector, @splat('z')));
    const digits = (bytes >= @as(ByteVector, @splat('0'))) &
        (bytes <= @as(ByteVector, @splat('9')));
    const controls = (bytes >= @as(ByteVector, @splat('\t'))) &
        (bytes <= @as(ByteVector, @splat('\r')));

    var classes: kernel.ChunkClass = .{
        .ascii = .fromWord(predicateMask(width, ascii)),
        .letter = .fromWord(predicateMask(width, ascii & (uppercase | lowercase))),
        .mark = .empty,
        .number = .fromWord(predicateMask(width, ascii & digits)),
        .white_space = .fromWord(predicateMask(
            width,
            ascii & (controls | (bytes == @as(ByteVector, @splat(' ')))),
        )),
        .cr_lf = .fromWord(predicateMask(
            width,
            (bytes == @as(ByteVector, @splat('\r'))) |
                (bytes == @as(ByteVector, @splat('\n'))),
        )),
        .punct_like = .empty,
    };
    classes.punct_like = kernel.punctLikeMask(classes);
    out_classes.* = classes;
}
