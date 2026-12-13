const std = @import("std");
const builtin = @import("builtin");
const kernel = @import("kernel.zig");

extern fn zztok_kernel_chunk_width_scalar() callconv(.c) u32;
extern fn zztok_kernel_chunk_width_neon() callconv(.c) u32;
extern fn zztok_kernel_chunk_width_sve() callconv(.c) u32;
extern fn zztok_kernel_chunk_width_sve2() callconv(.c) u32;
extern fn zztok_kernel_classify_scalar(
    block: [*c]const u8,
    classes: [*c]kernel.ChunkClass,
) callconv(.c) void;
extern fn zztok_kernel_classify_neon(
    block: [*c]const u8,
    classes: [*c]kernel.ChunkClass,
) callconv(.c) void;
extern fn zztok_kernel_classify_sve(
    block: [*c]const u8,
    classes: [*c]kernel.ChunkClass,
) callconv(.c) void;
extern fn zztok_kernel_classify_sve2(
    block: [*c]const u8,
    classes: [*c]kernel.ChunkClass,
) callconv(.c) void;

const scalar_vtable: kernel.Vtable = .{
    .abi_version = kernel.abi_version,
    .tier = @backingInt(kernel.Tier.scalar),
    .chunk_width = &zztok_kernel_chunk_width_scalar,
    .classify_chunk = &zztok_kernel_classify_scalar,
};
const neon_vtable: kernel.Vtable = .{
    .abi_version = kernel.abi_version,
    .tier = @backingInt(kernel.Tier.neon),
    .chunk_width = &zztok_kernel_chunk_width_neon,
    .classify_chunk = &zztok_kernel_classify_neon,
};
const sve_vtable: kernel.Vtable = .{
    .abi_version = kernel.abi_version,
    .tier = @backingInt(kernel.Tier.sve),
    .chunk_width = &zztok_kernel_chunk_width_sve,
    .classify_chunk = &zztok_kernel_classify_sve,
};
const sve2_vtable: kernel.Vtable = .{
    .abi_version = kernel.abi_version,
    .tier = @backingInt(kernel.Tier.sve2),
    .chunk_width = &zztok_kernel_chunk_width_sve2,
    .classify_chunk = &zztok_kernel_classify_sve2,
};

const hwcap_asimd: usize = 1 << 1;
const hwcap_sve: usize = 1 << 22;
const hwcap2_sve2: usize = 1 << 1;

fn auxval(index: usize) usize {
    if (builtin.link_libc) return std.c.getauxval(index);
    return std.os.linux.getauxval(index);
}

fn vtableForCompiledTier(tier: kernel.Tier) ?*const kernel.Vtable {
    return switch (tier) {
        .scalar => &scalar_vtable,
        .neon => &neon_vtable,
        .sve => &sve_vtable,
        .sve2 => &sve2_vtable,
        .sse2, .avx2, .avx512 => null,
    };
}

pub fn supported(tier: kernel.Tier, hwcap: usize, hwcap2: usize) bool {
    return switch (tier) {
        .scalar => true,
        .neon => hwcap & hwcap_asimd != 0,
        .sve => hwcap & hwcap_sve != 0,
        .sve2 => hwcap & hwcap_sve != 0 and hwcap2 & hwcap2_sve2 != 0,
        .sse2, .avx2, .avx512 => false,
    };
}

pub fn selectTier(hwcap: usize, hwcap2: usize) kernel.Tier {
    if (supported(.sve2, hwcap, hwcap2)) return .sve2;
    if (supported(.sve, hwcap, hwcap2)) return .sve;
    if (supported(.neon, hwcap, hwcap2)) return .neon;
    return .scalar;
}

pub fn autoVtable() *const kernel.Vtable {
    const tier = selectTier(auxval(std.elf.AT.HWCAP), auxval(std.elf.AT.HWCAP2));
    return switch (tier) {
        .sve2 => &sve2_vtable,
        .sve => &sve_vtable,
        .neon => &neon_vtable,
        .scalar => &scalar_vtable,
        else => unreachable,
    };
}

pub fn tableForTier(tier: kernel.Tier) ?*const kernel.Vtable {
    const table = vtableForCompiledTier(tier) orelse return null;
    if (!supported(tier, auxval(std.elf.AT.HWCAP), auxval(std.elf.AT.HWCAP2))) {
        return null;
    }
    return table;
}
