//! Standalone N3 benchmark runner. Non-scalar SIMD names use portable kernels;
//! records therefore identify the test backend rather than native NEON speed.

const std = @import("std");
const zztok = @import("zztok");
const kernel = zztok.simd_kernel;
const scalar = zztok.simd_tier_scalar;

pub export fn zztok_kernel_chunk_width_neon() callconv(.c) u32 {
    return scalar.zztok_kernel_chunk_width_scalar();
}

pub export fn zztok_kernel_chunk_width_sve() callconv(.c) u32 {
    return scalar.zztok_kernel_chunk_width_scalar();
}

pub export fn zztok_kernel_chunk_width_sve2() callconv(.c) u32 {
    return scalar.zztok_kernel_chunk_width_scalar();
}

pub export fn zztok_kernel_classify_neon(
    block: [*c]const u8,
    classes: [*c]kernel.ChunkClass,
) callconv(.c) void {
    scalar.zztok_kernel_classify_scalar(block, classes);
}

pub export fn zztok_kernel_classify_sve(
    block: [*c]const u8,
    classes: [*c]kernel.ChunkClass,
) callconv(.c) void {
    scalar.zztok_kernel_classify_scalar(block, classes);
}

pub export fn zztok_kernel_classify_sve2(
    block: [*c]const u8,
    classes: [*c]kernel.ChunkClass,
) callconv(.c) void {
    scalar.zztok_kernel_classify_scalar(block, classes);
}

pub fn main(init: std.process.Init) void {
    @import("nfc3_bench.zig").main(init);
}
