const kernel = @import("kernel.zig");

extern fn zztok_kernel_chunk_width_sse2() callconv(.c) u32;
extern fn zztok_kernel_chunk_width_avx2() callconv(.c) u32;
extern fn zztok_kernel_chunk_width_avx512() callconv(.c) u32;
extern fn zztok_kernel_classify_sse2(
    block: [*c]const u8,
    classes: [*c]kernel.ChunkClass,
) callconv(.c) void;
extern fn zztok_kernel_classify_avx2(
    block: [*c]const u8,
    classes: [*c]kernel.ChunkClass,
) callconv(.c) void;
extern fn zztok_kernel_classify_avx512(
    block: [*c]const u8,
    classes: [*c]kernel.ChunkClass,
) callconv(.c) void;

const sse2_vtable: kernel.Vtable = .{
    .abi_version = kernel.abi_version,
    .tier = @backingInt(kernel.Tier.sse2),
    .chunk_width = &zztok_kernel_chunk_width_sse2,
    .classify_chunk = &zztok_kernel_classify_sse2,
};
const avx2_vtable: kernel.Vtable = .{
    .abi_version = kernel.abi_version,
    .tier = @backingInt(kernel.Tier.avx2),
    .chunk_width = &zztok_kernel_chunk_width_avx2,
    .classify_chunk = &zztok_kernel_classify_avx2,
};
const avx512_vtable: kernel.Vtable = .{
    .abi_version = kernel.abi_version,
    .tier = @backingInt(kernel.Tier.avx512),
    .chunk_width = &zztok_kernel_chunk_width_avx512,
    .classify_chunk = &zztok_kernel_classify_avx512,
};

const CpuidLeaf = struct {
    eax: u32,
    ebx: u32,
    ecx: u32,
    edx: u32,
};

pub const Features = struct {
    avx2: bool,
    avx512: bool,
};

fn cpuid(leaf_id: u32, subleaf_id: u32) CpuidLeaf {
    var eax: u32 = undefined;
    var ebx: u32 = undefined;
    var ecx: u32 = undefined;
    var edx: u32 = undefined;
    asm volatile ("cpuid"
        : [_] "={eax}" (eax),
          [_] "={ebx}" (ebx),
          [_] "={ecx}" (ecx),
          [_] "={edx}" (edx),
        : [_] "{eax}" (leaf_id),
          [_] "{ecx}" (subleaf_id),
    );
    return .{ .eax = eax, .ebx = ebx, .ecx = ecx, .edx = edx };
}

fn getXCR0() u32 {
    return asm volatile (
        \\ xor %%ecx, %%ecx
        \\ xgetbv
        : [_] "={eax}" (-> u32),
        :
        : .{ .edx = true, .ecx = true }
    );
}

fn bitSet(value: u32, bit: u5) bool {
    return value & (@as(u32, 1) << bit) != 0;
}

/// Evaluate synthetic or hardware-supplied CPUID/XCR0 values without executing
/// privileged instructions. XCR0 is ignored unless CPUID permits XGETBV.
pub fn evaluateFeatures(
    maximum_leaf: u32,
    leaf1_ecx: u32,
    leaf7_ebx: u32,
    xcr0: u32,
) Features {
    if (maximum_leaf < 7) return .{ .avx2 = false, .avx512 = false };
    const has_osxsave = bitSet(leaf1_ecx, 27);
    const has_avx = bitSet(leaf1_ecx, 28);
    if (!has_osxsave or !has_avx) return .{ .avx2 = false, .avx512 = false };

    // YMM state is required for AVX2; opmask plus both ZMM state components
    // are additionally required for AVX512. CPUID alone is not sufficient.
    const has_ymm_state = xcr0 & 0x6 == 0x6;
    const has_zmm_state = xcr0 & 0xe6 == 0xe6;
    const has_avx2 = has_ymm_state and bitSet(leaf7_ebx, 5);
    const has_avx512_bits = bitSet(leaf7_ebx, 16) and
        bitSet(leaf7_ebx, 17) and
        bitSet(leaf7_ebx, 30) and
        bitSet(leaf7_ebx, 31);
    return .{
        .avx2 = has_avx2,
        .avx512 = has_avx2 and has_zmm_state and has_avx512_bits,
    };
}

pub fn selectTier(features: Features) kernel.Tier {
    if (features.avx512) return .avx512;
    if (features.avx2) return .avx2;
    return .sse2;
}

fn detectFeatures() Features {
    const maximum_leaf = cpuid(0, 0).eax;
    if (maximum_leaf < 1) return evaluateFeatures(maximum_leaf, 0, 0, 0);

    const leaf1 = cpuid(1, 0);
    const has_osxsave = bitSet(leaf1.ecx, 27);
    const has_avx = bitSet(leaf1.ecx, 28);
    if (!has_osxsave or !has_avx) {
        return evaluateFeatures(maximum_leaf, leaf1.ecx, 0, 0);
    }
    if (maximum_leaf < 7) return evaluateFeatures(maximum_leaf, leaf1.ecx, 0, 0);

    // XGETBV is legal only after CPUID reports OSXSAVE.
    const xcr0 = getXCR0();
    const leaf7 = cpuid(7, 0);
    return evaluateFeatures(maximum_leaf, leaf1.ecx, leaf7.ebx, xcr0);
}

pub fn autoVtable() *const kernel.Vtable {
    return switch (selectTier(detectFeatures())) {
        .avx512 => &avx512_vtable,
        .avx2 => &avx2_vtable,
        .sse2 => &sse2_vtable,
        else => unreachable,
    };
}

pub fn tableForTier(tier: kernel.Tier) ?*const kernel.Vtable {
    switch (tier) {
        .sse2 => return &sse2_vtable,
        .avx2, .avx512 => {},
        .scalar, .neon, .sve, .sve2 => return null,
    }
    const features = detectFeatures();
    return switch (tier) {
        .avx512 => if (features.avx512) &avx512_vtable else null,
        .avx2 => if (features.avx2) &avx2_vtable else null,
        else => unreachable,
    };
}
