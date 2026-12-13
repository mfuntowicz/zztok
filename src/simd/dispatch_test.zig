//! Synthetic feature-set tests for runtime ISA selection.
//!
//! These tests never execute a non-host ISA. Architecture-specific pure seams
//! consume synthetic HWCAP or CPUID/XCR0 values and expose the production ladder.

const std = @import("std");
const builtin = @import("builtin");
const kernel = @import("kernel.zig");
const cost_model = @import("ladder.zig");
const dispatch = @import("dispatch.zig");

const hwcap_asimd: usize = 1 << 1;
const hwcap_sve: usize = 1 << 22;
const hwcap2_sve2: usize = 1 << 1;

const leaf1_osxsave: u32 = 1 << 27;
const leaf1_avx: u32 = 1 << 28;
const leaf7_avx2: u32 = 1 << 5;
const leaf7_avx512: u32 = (1 << 16) | (1 << 17) | (1 << 30) | (1 << 31);
const xcr0_ymm: u32 = 0x6;
const xcr0_avx512: u32 = 0xe6;

fn expectX86Selection(
    comptime platform: type,
    maximum_leaf: u32,
    leaf1_ecx: u32,
    leaf7_ebx: u32,
    xcr0: u32,
    expected_tier: kernel.Tier,
) !void {
    const features = platform.evaluateFeatures(
        maximum_leaf,
        leaf1_ecx,
        leaf7_ebx,
        xcr0,
    );
    switch (expected_tier) {
        .sse2 => {
            try std.testing.expect(!features.avx2);
            try std.testing.expect(!features.avx512);
        },
        .avx2 => {
            try std.testing.expect(features.avx2);
            try std.testing.expect(!features.avx512);
        },
        .avx512 => {
            try std.testing.expect(features.avx2);
            try std.testing.expect(features.avx512);
        },
        else => unreachable,
    }
    try std.testing.expectEqual(expected_tier, platform.selectTier(features));
}

test "aarch64 synthetic HWCAP selects the widest tier and falls back" {
    if (comptime builtin.target.cpu.arch != .aarch64) return;
    const platform = @import("dispatch_aarch64.zig");

    // Bits 0, 1, and 2 of the index synthesize ASIMD, SVE, and SVE2. The
    // expectations include incomplete SVE2 sets and SVE without ASIMD.
    const expected_tiers = [8]kernel.Tier{
        .scalar,
        .neon,
        .sve,
        .sve,
        .scalar,
        .neon,
        .sve2,
        .sve2,
    };
    for (expected_tiers, 0..) |expected_tier, feature_set| {
        var hwcap: usize = 0;
        if (feature_set & 0b001 != 0) hwcap |= hwcap_asimd;
        if (feature_set & 0b010 != 0) hwcap |= hwcap_sve;
        const hwcap2: usize = if (feature_set & 0b100 != 0) hwcap2_sve2 else 0;

        try std.testing.expect(platform.supported(.scalar, hwcap, hwcap2));
        try std.testing.expectEqual(
            feature_set & 0b001 != 0,
            platform.supported(.neon, hwcap, hwcap2),
        );
        try std.testing.expectEqual(
            feature_set & 0b010 != 0,
            platform.supported(.sve, hwcap, hwcap2),
        );
        try std.testing.expectEqual(
            feature_set & 0b110 == 0b110,
            platform.supported(.sve2, hwcap, hwcap2),
        );
        try std.testing.expectEqual(expected_tier, platform.selectTier(hwcap, hwcap2));

        // Unrelated auxiliary-vector bits must not affect support or selection.
        const noisy_hwcap = hwcap | (@as(usize, 1) << 0) |
            (@as(usize, 1) << 3) | (@as(usize, 1) << 63);
        const noisy_hwcap2 = hwcap2 | (@as(usize, 1) << 0) |
            (@as(usize, 1) << 63);
        try std.testing.expectEqual(
            expected_tier,
            platform.selectTier(noisy_hwcap, noisy_hwcap2),
        );
    }

    inline for (.{ kernel.Tier.sse2, kernel.Tier.avx2, kernel.Tier.avx512 }) |tier| {
        try std.testing.expect(!platform.supported(
            tier,
            std.math.maxInt(usize),
            std.math.maxInt(usize),
        ));
    }
}

test "x86 synthetic CPUID and XCR0 select the widest tier and fall back" {
    if (comptime builtin.target.cpu.arch != .x86_64) return;
    const platform = @import("dispatch_x86_64.zig");

    const Case = struct {
        maximum_leaf: u32 = 7,
        leaf1_ecx: u32 = leaf1_osxsave | leaf1_avx,
        leaf7_ebx: u32 = leaf7_avx2 | leaf7_avx512,
        xcr0: u32 = xcr0_avx512,
        expected_tier: kernel.Tier,
    };
    const cases = [_]Case{
        .{ .expected_tier = .avx512 },
        .{ .maximum_leaf = 8, .expected_tier = .avx512 },
        .{ .maximum_leaf = 0, .expected_tier = .sse2 },
        .{ .maximum_leaf = 1, .expected_tier = .sse2 },
        .{ .maximum_leaf = 6, .expected_tier = .sse2 },
        .{ .leaf1_ecx = 0, .expected_tier = .sse2 },
        .{ .leaf1_ecx = leaf1_osxsave, .expected_tier = .sse2 },
        .{ .leaf1_ecx = leaf1_avx, .expected_tier = .sse2 },
        .{ .leaf7_ebx = leaf7_avx512, .expected_tier = .sse2 },
        .{ .xcr0 = 0, .expected_tier = .sse2 },
        .{ .xcr0 = 0x2, .expected_tier = .sse2 },
        .{ .xcr0 = 0x4, .expected_tier = .sse2 },
        .{
            .leaf7_ebx = leaf7_avx2,
            .xcr0 = xcr0_ymm,
            .expected_tier = .avx2,
        },
        .{ .xcr0 = xcr0_ymm, .expected_tier = .avx2 },
    };
    for (cases) |case| {
        try expectX86Selection(
            platform,
            case.maximum_leaf,
            case.leaf1_ecx,
            case.leaf7_ebx,
            case.xcr0,
            case.expected_tier,
        );
    }
}

test "x86 AVX512 requires every CPUID and operating-system state component" {
    if (comptime builtin.target.cpu.arch != .x86_64) return;
    const platform = @import("dispatch_x86_64.zig");
    const leaf1 = leaf1_osxsave | leaf1_avx;
    const leaf7 = leaf7_avx2 | leaf7_avx512;

    // Losing any architectural AVX512 bit leaves a valid AVX2 selection.
    inline for (.{ 16, 17, 30, 31 }) |bit| {
        const missing_bit = leaf7 & ~(@as(u32, 1) << bit);
        try expectX86Selection(
            platform,
            7,
            leaf1,
            missing_bit,
            xcr0_avx512,
            .avx2,
        );
    }

    // Losing opmask or either ZMM state component also leaves AVX2 available.
    inline for (.{ 5, 6, 7 }) |bit| {
        const missing_bit = xcr0_avx512 & ~(@as(u32, 1) << bit);
        try expectX86Selection(platform, 7, leaf1, leaf7, missing_bit, .avx2);
    }

    // YMM state is shared by AVX2 and AVX512, so either missing bit falls back
    // all the way to the baseline SSE2 tier despite the AVX512 CPUID bits.
    inline for (.{ 1, 2 }) |bit| {
        const missing_bit = xcr0_avx512 & ~(@as(u32, 1) << bit);
        try expectX86Selection(platform, 7, leaf1, leaf7, missing_bit, .sse2);
    }
}

fn expectChoice(
    remaining: usize,
    widths: []const u16,
    expected_step: ?u8,
    expected_length: u16,
) !void {
    const choice = cost_model.choose(remaining, widths);
    try std.testing.expectEqual(expected_step, choice.step_index);
    try std.testing.expectEqual(expected_length, choice.length);
}

test "synthetic available widths select the expected native ladder and scalar tail" {
    // AVX512 owns full 64-byte chunks, AVX2 owns a sub-64 remainder down to 32,
    // and everything shorter goes directly to scalar rather than adding a planner.
    const avx512_widths = [_]u16{ 64, 32 };
    try expectChoice(160, &avx512_widths, 0, 64);
    try expectChoice(64, &avx512_widths, 0, 64);
    try expectChoice(63, &avx512_widths, 1, 32);
    try expectChoice(32, &avx512_widths, 1, 32);
    try expectChoice(31, &avx512_widths, null, 31);
    try expectChoice(16, &avx512_widths, null, 16);
    try expectChoice(1, &avx512_widths, null, 1);
    try expectChoice(0, &avx512_widths, null, 0);

    const avx2_widths = [_]u16{32};
    try expectChoice(65, &avx2_widths, 0, 32);
    try expectChoice(31, &avx2_widths, null, 31);
    const neon_widths = [_]u16{16};
    try expectChoice(17, &neon_widths, 0, 16);
    try expectChoice(15, &neon_widths, null, 15);

    // A scalable 256-byte vector can peel any shorter remainder through NEON.
    const sve_widths = [_]u16{ 256, 16 };
    try expectChoice(511, &sve_widths, 0, 256);
    try expectChoice(255, &sve_widths, 1, 16);
    try expectChoice(15, &sve_widths, null, 15);
}

test "repeated synthetic choices drain bulk, remainder, and scalar epilog" {
    const widths = [_]u16{ 64, 32 };
    const expected = [_]cost_model.Choice{
        .{ .step_index = 0, .length = 64 },
        .{ .step_index = 0, .length = 64 },
        .{ .step_index = 1, .length = 32 },
        .{ .step_index = null, .length = 15 },
    };
    var remaining: usize = 175;
    for (expected) |expected_choice| {
        const actual = cost_model.choose(remaining, &widths);
        try std.testing.expectEqual(expected_choice, actual);
        remaining -= actual.length;
    }
    try std.testing.expectEqual(@as(usize, 0), remaining);
}

test "detected widths are native, descending, and host safe" {
    const widths = dispatch.activeWidths();
    try std.testing.expect(widths.len > 0);
    try std.testing.expect(widths.len <= dispatch.max_ladder_steps);
    for (widths, 0..) |width, index| {
        try std.testing.expect(width >= kernel.block_length);
        try std.testing.expect(width <= kernel.chunk_capacity);
        try std.testing.expectEqual(@as(u16, 0), width % kernel.block_length);
        if (index > 0) try std.testing.expect(widths[index - 1] > width);
    }
}
test "requestTier rejects unavailable tiers and conflicting pins after publication" {
    // The selection publishes on first access; a pin requested afterwards can
    // only confirm the live selection, never change it.
    const published = dispatch.selectedTier();

    // Tiers the host does not provide are always rejected.
    if (comptime builtin.target.cpu.arch == .aarch64) {
        try std.testing.expect(!dispatch.requestTier(.sse2));
        try std.testing.expect(!dispatch.requestTier(.avx2));
        try std.testing.expect(!dispatch.requestTier(.avx512));
    } else if (comptime builtin.target.cpu.arch == .x86_64) {
        try std.testing.expect(!dispatch.requestTier(.neon));
        try std.testing.expect(!dispatch.requestTier(.sve));
        try std.testing.expect(!dispatch.requestTier(.sve2));
    }

    // A host-supported tier differing from the published selection is rejected
    // once the selection is live.
    const tiers = [_]kernel.Tier{
        .scalar, .neon, .sve, .sve2, .avx2, .avx512, .sse2,
    };
    for (tiers) |tier| {
        if (tier == published) continue;
        if (!dispatch.tierAvailable(tier)) continue;
        try std.testing.expect(!dispatch.requestTier(tier));
    }
    // Re-requesting the published tier is accepted; it is already effective.
    try std.testing.expect(dispatch.requestTier(published));
}
