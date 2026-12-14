//! Standalone targeted N3 test runner. SIMD non-scalar names use the portable
//! implementation here; native tier qualification remains a separate gate.

const kernel = @import("simd/kernel.zig");
const scalar = @import("simd/tier_scalar.zig");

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

test {
    _ = @import("unicode/nfc_scan.zig");
    _ = @import("unicode/nfc_pages.zig");
    _ = @import("unicode/nfc_regression.zig");
    _ = @import("unicode/nfc_test_truth.zig");
    _ = @import("unicode/nfc_segment.zig");
    _ = @import("unicode/nfc_repair.zig");
    _ = @import("unicode/nfc_model_test.zig");
    _ = @import("encode/scanner.zig");
    _ = @import("encode/scanner_simd.zig");
    _ = @import("encode/encode.zig");
    _ = @import("model/worker.zig");
}
