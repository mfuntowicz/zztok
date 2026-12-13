const std = @import("std");
const kernel = @import("kernel.zig");

const assert = std.debug.assert;

pub export fn zztok_kernel_chunk_width_sve2() callconv(.c) u32 {
    const width = asm volatile ("cntb %[result]"
        : [result] "=r" (-> u64),
    );
    assert(width >= kernel.block_length);
    assert(width <= kernel.chunk_capacity);
    return @intCast(width);
}

/// SVE2 counterpart of the full-VL SVE kernel, using UQSUB and MATCH for their
/// native semantics while writing packed predicates at the complete host VL.
pub export fn zztok_kernel_classify_sve2(
    block: [*c]const u8,
    out_classes: [*c]kernel.ChunkClass,
) callconv(.c) void {
    assert(block != null);
    assert(out_classes != null);
    const result: *kernel.ChunkClass = @ptrCast(out_classes);
    result.* = .empty;

    asm volatile (
        \\ ptrue p0.b
        \\ ld1b {z0.b}, p0/z, [%[block]]
        // SVE2 unsigned saturating subtraction is zero exactly for ASCII bytes.
        \\ mov z1.b, #127
        \\ uqsub z1.b, z0.b, z1.b
        \\ cmpeq p1.b, p0/z, z1.b, #0
        \\ str p1, [%[ascii]]
        // The signed range tests reject high bytes without separate ASCII ANDs.
        \\ mov z1.b, #65
        \\ cmpge p1.b, p0/z, z0.b, z1.b
        \\ mov z1.b, #90
        \\ cmple p2.b, p0/z, z0.b, z1.b
        \\ and p1.b, p0/z, p1.b, p2.b
        \\ mov z1.b, #97
        \\ cmpge p2.b, p0/z, z0.b, z1.b
        \\ mov z1.b, #122
        \\ cmple p3.b, p0/z, z0.b, z1.b
        \\ and p2.b, p0/z, p2.b, p3.b
        \\ orr p1.b, p0/z, p1.b, p2.b
        \\ str p1, [%[letter]]
        \\ mov z1.b, #48
        \\ cmpge p1.b, p0/z, z0.b, z1.b
        \\ mov z1.b, #57
        \\ cmple p2.b, p0/z, z0.b, z1.b
        \\ and p1.b, p0/z, p1.b, p2.b
        \\ str p1, [%[number]]
        \\ cmpge p1.b, p0/z, z0.b, #9
        \\ cmple p2.b, p0/z, z0.b, #13
        \\ and p1.b, p0/z, p1.b, p2.b
        \\ mov z1.b, #32
        \\ cmpeq p2.b, p0/z, z0.b, z1.b
        \\ orr p1.b, p0/z, p1.b, p2.b
        \\ str p1, [%[white_space]]
        // MATCH sees LF in every lane and CR in lane zero at every legal VL.
        \\ ptrue p1.b, vl1
        \\ mov z1.b, #10
        \\ mov z1.b, p1/m, #13
        \\ match p1.b, p0/z, z0.b, z1.b
        \\ str p1, [%[cr_lf]]
        :
        : [block] "r" (block),
          [ascii] "r" (&result.ascii),
          [letter] "r" (&result.letter),
          [number] "r" (&result.number),
          [white_space] "r" (&result.white_space),
          [cr_lf] "r" (&result.cr_lf),
        : .{
            .memory = true,
            .z0 = true,
            .z1 = true,
            .p0 = true,
            .p1 = true,
            .p2 = true,
            .p3 = true,
        }
    );
    result.punct_like = kernel.punctLikeMask(result.*);
}
