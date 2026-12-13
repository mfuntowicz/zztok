const kernel = @import("kernel.zig");

pub export fn zztok_kernel_chunk_width_scalar() callconv(.c) u32 {
    return kernel.block_length;
}

pub export fn zztok_kernel_classify_scalar(
    block: [*c]const u8,
    classes: [*c]kernel.ChunkClass,
) callconv(.c) void {
    kernel.classifyBlockPortable(block, classes);
}
