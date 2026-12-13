const kernel = @import("kernel.zig");

extern fn zztok_kernel_chunk_width_scalar() callconv(.c) u32;
extern fn zztok_kernel_classify_scalar(
    block: [*c]const u8,
    classes: [*c]kernel.ChunkClass,
) callconv(.c) void;

const scalar_vtable: kernel.Vtable = .{
    .abi_version = kernel.abi_version,
    .tier = @backingInt(kernel.Tier.scalar),
    .chunk_width = &zztok_kernel_chunk_width_scalar,
    .classify_chunk = &zztok_kernel_classify_scalar,
};

pub fn autoVtable() *const kernel.Vtable {
    return &scalar_vtable;
}

pub fn tableForTier(tier: kernel.Tier) ?*const kernel.Vtable {
    return switch (tier) {
        .scalar => &scalar_vtable,
        else => null,
    };
}
