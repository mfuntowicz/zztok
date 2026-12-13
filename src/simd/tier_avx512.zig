const kernel = @import("kernel.zig");
const x86_classify = @import("tier_x86_classify.zig");

pub export fn zztok_kernel_chunk_width_avx512() callconv(.c) u32 {
    return 64;
}

pub export fn zztok_kernel_classify_avx512(
    block: [*c]const u8,
    classes: [*c]kernel.ChunkClass,
) callconv(.c) void {
    x86_classify.classifyChunk(64, block, classes);
}
