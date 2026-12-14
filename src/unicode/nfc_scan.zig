//! N1 conservative UTF-8 leading-byte candidate detection.
//!
//! A candidate is only a request for N2 or exact repair. These kernels neither
//! validate UTF-8 nor classify continuation bytes. All tails are scalar, except
//! SVE2's predicated native tail, so no padding byte is ever exposed as input.

const std = @import("std");
const builtin = @import("builtin");
const generated = @import("nfc_attention_tables.zig");

const assert = std.debug.assert;

// Root-imported modules are compiled at the project's baseline CPU. Runtime
// hardware detection alone cannot make inline assembly legal in that object.
const compiled_sve2 = builtin.target.cpu.arch == .aarch64 and
    std.Target.aarch64.featureSetHas(builtin.target.cpu.features, .sve2);
const compiled_avx2 = builtin.target.cpu.arch == .x86_64 and
    std.Target.x86.featureSetHas(builtin.target.cpu.features, .avx2);
const compiled_avx512 = builtin.target.cpu.arch == .x86_64 and
    std.Target.x86.featureSetHasAll(
        builtin.target.cpu.features,
        .{ .avx512f, .avx512bw },
    );

pub const max_block_bytes: usize = 256;
pub const neon_block_bytes: usize = 16;
pub const avx2_block_bytes: usize = 32;
pub const avx512_block_bytes: usize = 64;

pub const CandidateMask = extern struct {
    words: [4]u64,

    pub const empty: CandidateMask = .{ .words = @splat(0) };

    pub fn isEmpty(self: CandidateMask) bool {
        return self.words[0] | self.words[1] | self.words[2] | self.words[3] == 0;
    }

    pub fn bitCount(self: CandidateMask) u32 {
        var count: u32 = 0;
        for (self.words) |word| count += @popCount(word);
        return count;
    }

    pub fn contains(self: CandidateMask, lane: usize) bool {
        assert(lane < max_block_bytes);
        const shift: u6 = @truncate(lane);
        return (self.words[lane >> 6] >> shift) & 1 != 0;
    }

    pub fn set(self: *CandidateMask, lane: usize) void {
        assert(lane < max_block_bytes);
        const shift: u6 = @truncate(lane);
        self.words[lane >> 6] |= @as(u64, 1) << shift;
    }

    pub fn append16(self: *CandidateMask, offset: usize, bits: u16) void {
        assert(offset % 16 == 0);
        assert(offset + 16 <= max_block_bytes);
        const shift: u6 = @truncate(offset);
        self.words[offset >> 6] |= @as(u64, bits) << shift;
    }

    pub fn keepPrefix(self: CandidateMask, length: usize) CandidateMask {
        assert(length <= max_block_bytes);
        var result = self;
        inline for (0..4) |word_index| {
            const start = word_index * 64;
            if (length <= start) {
                result.words[word_index] = 0;
            } else if (length - start < 64) {
                const shift: u6 = @intCast(length - start);
                result.words[word_index] &= (@as(u64, 1) << shift) - 1;
            }
        }
        return result;
    }

    pub fn takeLowest(self: *CandidateMask) ?u16 {
        inline for (0..4) |word_index| {
            if (self.words[word_index] != 0) {
                const lane: u6 = @intCast(@ctz(self.words[word_index]));
                self.words[word_index] &= self.words[word_index] - 1;
                return @intCast(word_index * 64 + lane);
            }
        }
        return null;
    }
};

pub const Backend = enum {
    scalar_nibble,
    scalar_lookup,
    neon,
    sve2,
    avx2,
    avx512,
};

pub const N1Diagnostics = struct {
    cycles: u64 = 0,
    input_bytes: u64 = 0,
    blocks: u64 = 0,
    masks_generated: u64 = 0,
    candidates: u64 = 0,
    tail_bytes: u64 = 0,
    tail_cycles: u64 = 0,
    hit_blocks: u64 = 0,
    hits_per_block: [17]u32 = @splat(0),

    pub fn cyclesPerByte(self: N1Diagnostics) ?f64 {
        if (self.input_bytes == 0) return null;
        return @as(f64, @floatFromInt(self.cycles)) /
            @as(f64, @floatFromInt(self.input_bytes));
    }
};

pub const MaskFunction = *const fn ([]const u8) CandidateMask;
pub const AnyFunction = *const fn ([]const u8) bool;

pub const Kernel = struct {
    backend: Backend,
    vector_bytes: u16,
    preferred_bytes: u16,
    mask: MaskFunction,
    any: AnyFunction,

    pub fn candidateMask(self: Kernel, block: []const u8) CandidateMask {
        assert(block.len <= max_block_bytes);
        return self.mask(block);
    }

    pub fn anyCandidate(self: Kernel, block: []const u8) bool {
        return self.any(block);
    }
};

const scalar_nibble_kernel: Kernel = .{
    .backend = .scalar_nibble,
    .vector_bytes = 1,
    .preferred_bytes = 16,
    .mask = maskNibble,
    .any = anyNibble,
};
const scalar_lookup_kernel: Kernel = .{
    .backend = .scalar_lookup,
    .vector_bytes = 1,
    .preferred_bytes = 16,
    .mask = maskLookup,
    .any = anyLookup,
};

pub fn vectorLengthSve2() u16 {
    if (comptime !compiled_sve2) return 0;
    const width = asm volatile ("cntb %[result]"
        : [result] "=r" (-> u64),
    );
    assert(width >= 16);
    assert(width <= max_block_bytes);
    return @intCast(width);
}

pub fn autoKernel() Kernel {
    if (comptime builtin.target.cpu.arch == .aarch64) {
        const hwcap = auxval(std.elf.AT.HWCAP);
        const hwcap2 = auxval(std.elf.AT.HWCAP2);
        if (comptime compiled_sve2) {
            if (hwcap & (1 << 22) != 0 and hwcap2 & (1 << 1) != 0) return sve2Kernel();
        }
        if (hwcap & (1 << 1) != 0) return neonKernel();
        return scalar_nibble_kernel;
    }
    if (comptime compiled_avx512) {
        if (detectX86Features().avx512) return avx512Kernel();
    }
    if (comptime compiled_avx2) {
        if (detectX86Features().avx2) return avx2Kernel();
    }
    return scalar_nibble_kernel;
}

pub fn kernelForBackend(backend: Backend) error{UnsupportedIsa}!Kernel {
    return switch (backend) {
        .scalar_nibble => scalar_nibble_kernel,
        .scalar_lookup => scalar_lookup_kernel,
        .neon => if (backendSupported(.neon)) neonKernel() else error.UnsupportedIsa,
        .sve2 => if (backendSupported(.sve2)) sve2Kernel() else error.UnsupportedIsa,
        .avx2 => if (backendSupported(.avx2)) avx2Kernel() else error.UnsupportedIsa,
        .avx512 => if (backendSupported(.avx512)) avx512Kernel() else error.UnsupportedIsa,
    };
}

pub fn backendSupported(backend: Backend) bool {
    return switch (backend) {
        .scalar_nibble, .scalar_lookup => true,
        .neon => builtin.target.cpu.arch == .aarch64 and auxval(std.elf.AT.HWCAP) & (1 << 1) != 0,
        .sve2 => compiled_sve2 and
            auxval(std.elf.AT.HWCAP) & (1 << 22) != 0 and
            auxval(std.elf.AT.HWCAP2) & (1 << 1) != 0,
        .avx2 => compiled_avx2 and detectX86Features().avx2,
        .avx512 => compiled_avx512 and detectX86Features().avx512,
    };
}

fn auxval(index: usize) usize {
    if (comptime builtin.target.cpu.arch != .aarch64) return 0;
    if (builtin.link_libc) return std.c.getauxval(index);
    return std.os.linux.getauxval(index);
}

fn neonKernel() Kernel {
    return .{
        .backend = .neon,
        .vector_bytes = 16,
        .preferred_bytes = 16,
        .mask = maskNeon,
        .any = anyNeon,
    };
}

fn sve2Kernel() Kernel {
    const width = vectorLengthSve2();
    return .{
        .backend = .sve2,
        .vector_bytes = width,
        .preferred_bytes = width,
        .mask = maskSve2,
        .any = anySve2,
    };
}

fn avx2Kernel() Kernel {
    return .{
        .backend = .avx2,
        .vector_bytes = 32,
        .preferred_bytes = 32,
        .mask = maskAvx2,
        .any = anyAvx2,
    };
}

fn avx512Kernel() Kernel {
    return .{
        .backend = .avx512,
        .vector_bytes = 64,
        .preferred_bytes = 64,
        .mask = maskAvx512,
        .any = anyAvx512,
    };
}

/// Stable portable entry point. Resolve `autoKernel` once per worker for ISA dispatch.
pub fn anyCandidate(block: []const u8) bool {
    return anyNibble(block);
}

/// Stable portable entry point for at most 256 source bytes.
pub fn candidateMask(block: []const u8) CandidateMask {
    return maskNibble(block);
}

pub fn nextCandidate(input: []const u8, from: usize) ?usize {
    var iterator = Iterator.init(input, from);
    return iterator.next();
}

pub fn nextCandidateBackend(input: []const u8, from: usize, backend: Backend) !?usize {
    var iterator = try Iterator.initBackend(input, from, backend);
    return iterator.next();
}

pub const Iterator = struct {
    input: []const u8,
    cursor: usize,
    block_start: usize = 0,
    remaining: CandidateMask = .empty,
    kernel: Kernel,
    diagnostics: ?*N1Diagnostics = null,

    pub fn init(input: []const u8, from: usize) Iterator {
        return .{
            .input = input,
            .cursor = @min(from, input.len),
            .kernel = scalar_nibble_kernel,
        };
    }

    pub fn initBackend(input: []const u8, from: usize, backend: Backend) !Iterator {
        return .{
            .input = input,
            .cursor = @min(from, input.len),
            .kernel = try kernelForBackend(backend),
        };
    }

    pub fn initKernel(input: []const u8, from: usize, kernel: Kernel) Iterator {
        return .{ .input = input, .cursor = @min(from, input.len), .kernel = kernel };
    }

    /// Enumerates retained mask bits with CTZ. A hit never rescans earlier bytes.
    pub fn next(self: *Iterator) ?usize {
        while (true) {
            if (self.remaining.takeLowest()) |lane| {
                const offset = self.block_start + lane;
                if (self.diagnostics) |diagnostics| diagnostics.candidates += 1;
                return offset;
            }
            if (self.cursor == self.input.len) return null;

            self.block_start = self.cursor;
            const length = @min(
                @as(usize, self.kernel.preferred_bytes),
                self.input.len - self.cursor,
            );
            const block = self.input[self.cursor..][0..length];
            self.remaining = self.kernel.candidateMask(block);
            self.cursor += length;
            if (self.diagnostics) |diagnostics| {
                diagnostics.input_bytes += length;
                diagnostics.blocks += 1;
                diagnostics.masks_generated += 1;
                if (length < self.kernel.preferred_bytes) diagnostics.tail_bytes += length;
                const hits = self.remaining.bitCount();
                if (hits != 0) {
                    diagnostics.hit_blocks += 1;
                    const bucket: usize = @intCast(@min(hits, 16));
                    diagnostics.hits_per_block[bucket] += 1;
                }
            }
        }
    }
};

inline fn scalarCandidate(byte: u8) bool {
    return generated.hi[byte >> 4] & generated.lo[byte & 15] != 0;
}

fn maskNibble(block: []const u8) CandidateMask {
    assert(block.len <= max_block_bytes);
    var result: CandidateMask = .empty;
    for (block, 0..) |byte, lane| {
        if (scalarCandidate(byte)) result.set(lane);
    }
    return result;
}

fn maskLookup(block: []const u8) CandidateMask {
    assert(block.len <= max_block_bytes);
    var result: CandidateMask = .empty;
    for (block, 0..) |byte, lane| {
        if (generated.lookup[byte] != 0) result.set(lane);
    }
    return result;
}

fn anyNibble(block: []const u8) bool {
    for (block) |byte| {
        if (scalarCandidate(byte)) return true;
    }
    return false;
}

fn anyLookup(block: []const u8) bool {
    for (block) |byte| {
        if (generated.lookup[byte] != 0) return true;
    }
    return false;
}

fn tableLookupNeon(table: *const [16]u8, indices: @Vector(16, u8)) @Vector(16, u8) {
    const table_vector: @Vector(16, u8) = table.*;
    return asm ("tbl %[result].16b, { %[table].16b }, %[indices].16b"
        : [result] "=&x" (-> @Vector(16, u8)),
        : [table] "x" (table_vector),
          [indices] "x" (indices),
    );
}

fn neonMatches(block: *const [16]u8) @Vector(16, u8) {
    const bytes: @Vector(16, u8) = block.*;
    const low = bytes & @as(@Vector(16, u8), @splat(0x0f));
    const high = bytes >> @as(@Vector(16, u3), @splat(4));
    const low_hits = tableLookupNeon(&generated.lo, low);
    const high_hits = tableLookupNeon(&generated.hi, high);
    return low_hits & high_hits;
}

fn maskNeon(block: []const u8) CandidateMask {
    if (comptime builtin.target.cpu.arch != .aarch64) unreachable;
    assert(block.len <= max_block_bytes);
    var result: CandidateMask = .empty;
    var offset: usize = 0;
    while (offset + 16 <= block.len) : (offset += 16) {
        const matches = neonMatches(block[offset..][0..16]);
        const nonzero = matches != @as(@Vector(16, u8), @splat(0));
        const bits: u16 = @bitCast(nonzero);
        result.append16(offset, bits);
    }
    while (offset < block.len) : (offset += 1) {
        if (scalarCandidate(block[offset])) result.set(offset);
    }
    return result;
}

fn anyNeon(block: []const u8) bool {
    if (comptime builtin.target.cpu.arch != .aarch64) unreachable;
    var offset: usize = 0;
    while (offset + 16 <= block.len) : (offset += 16) {
        const matches = neonMatches(block[offset..][0..16]);
        if (@reduce(.Max, matches) != 0) return true;
    }
    while (offset < block.len) : (offset += 1) {
        if (scalarCandidate(block[offset])) return true;
    }
    return false;
}

/// Benchmark control for 16-, 32-, and 64-byte NEON loop bodies. The source
/// bytes are loaded once per sixteen-byte chunk and the tail remains scalar.
pub fn anyCandidateNeonBlocks(comptime block_bytes: u8, input: []const u8) bool {
    if (block_bytes != 16 and block_bytes != 32 and block_bytes != 64) {
        @compileError("NEON loop body must be 16, 32, or 64 bytes");
    }
    if (comptime builtin.target.cpu.arch != .aarch64) unreachable;
    var offset: usize = 0;
    while (offset + block_bytes <= input.len) : (offset += block_bytes) {
        inline for (0..block_bytes / 16) |chunk| {
            const matches = neonMatches(input[offset + chunk * 16 ..][0..16]);
            if (@reduce(.Max, matches) != 0) return true;
        }
    }
    return anyNibble(input[offset..]);
}

fn sve2BlockMask(block: []const u8) CandidateMask {
    if (comptime !compiled_sve2) unreachable;
    assert(block.len <= vectorLengthSve2());
    var result: CandidateMask = .empty;
    const zero: usize = 0;
    asm volatile (
        \\ whilelo p0.b, %[zero], %[length]
        \\ ld1b {z0.b}, p0/z, [%[block]]
        \\ mov z1.b, p0/m, z0.b
        \\ and z1.b, z1.b, #0x0f
        \\ mov z2.b, p0/m, z0.b
        \\ lsr z2.b, z2.b, #4
        \\ ptrue p1.b, vl16
        \\ ld1b {z3.b}, p1/z, [%[low_table]]
        \\ ld1b {z4.b}, p1/z, [%[high_table]]
        \\ tbl z5.b, {z3.b}, z1.b
        \\ tbl z6.b, {z4.b}, z2.b
        \\ and z5.b, z5.b, z6.b
        \\ cmpne p2.b, p0/z, z5.b, #0
        \\ str p2, [%[output]]
        :
        : [zero] "r" (zero),
          [length] "r" (block.len),
          [block] "r" (block.ptr),
          [low_table] "r" (&generated.lo),
          [high_table] "r" (&generated.hi),
          [output] "r" (&result),
        : .{ .memory = true, .z0 = true, .z1 = true, .z2 = true, .z3 = true,
             .z4 = true, .z5 = true, .z6 = true, .p0 = true, .p1 = true, .p2 = true }
    );
    return result.keepPrefix(block.len);
}

fn maskSve2(block: []const u8) CandidateMask {
    if (comptime !compiled_sve2) unreachable;
    assert(block.len <= max_block_bytes);
    const width = vectorLengthSve2();
    assert(block.len <= width);
    return sve2BlockMask(block);
}

fn anySve2(block: []const u8) bool {
    if (comptime !compiled_sve2) unreachable;
    const width: usize = vectorLengthSve2();
    var offset: usize = 0;
    while (offset < block.len) {
        const length = @min(width, block.len - offset);
        const zero: usize = 0;
        const count = asm volatile (
            \\ whilelo p0.b, %[zero], %[length]
            \\ ld1b {z0.b}, p0/z, [%[block]]
            \\ mov z1.b, p0/m, z0.b
            \\ and z1.b, z1.b, #0x0f
            \\ mov z2.b, p0/m, z0.b
            \\ lsr z2.b, z2.b, #4
            \\ ptrue p1.b, vl16
            \\ ld1b {z3.b}, p1/z, [%[low_table]]
            \\ ld1b {z4.b}, p1/z, [%[high_table]]
            \\ tbl z5.b, {z3.b}, z1.b
            \\ tbl z6.b, {z4.b}, z2.b
            \\ and z5.b, z5.b, z6.b
            \\ cmpne p2.b, p0/z, z5.b, #0
            \\ cntp %[result], p0, p2.b
            : [result] "=r" (-> u64),
            : [zero] "r" (zero),
              [length] "r" (length),
              [block] "r" (block.ptr + offset),
              [low_table] "r" (&generated.lo),
              [high_table] "r" (&generated.hi),
            : .{ .memory = true, .z0 = true, .z1 = true, .z2 = true, .z3 = true,
                 .z4 = true, .z5 = true, .z6 = true, .p0 = true, .p1 = true, .p2 = true }
        );
        if (count != 0) return true;
        offset += length;
    }
    return false;
}

fn repeatedTable(comptime width: usize, comptime table: *const [16]u8) @Vector(width, u8) {
    var values: [width]u8 = undefined;
    for (0..width) |lane| values[lane] = table[lane & 15];
    return values;
}

fn x86TableLookup(
    comptime width: usize,
    comptime table: *const [16]u8,
    indices: @Vector(width, u8),
) @Vector(width, u8) {
    const table_vector = comptime repeatedTable(width, table);
    return asm ("vpshufb %[indices], %[table], %[result]"
        : [result] "=x" (-> @Vector(width, u8)),
        : [indices] "x" (indices),
          [table] "x" (table_vector),
    );
}

fn x86Matches(comptime width: usize, block: *const [width]u8) @Vector(width, u8) {
    if (comptime width == 32 and !compiled_avx2) unreachable;
    if (comptime width == 64 and !compiled_avx512) unreachable;
    const bytes: @Vector(width, u8) = block.*;
    const low = bytes & @as(@Vector(width, u8), @splat(0x0f));
    // The explicit post-shift mask prevents adjacent-byte word-shift contamination.
    const high = (bytes >> @as(@Vector(width, u3), @splat(4))) &
        @as(@Vector(width, u8), @splat(0x0f));
    return x86TableLookup(width, &generated.lo, low) &
        x86TableLookup(width, &generated.hi, high);
}

fn maskAvx2(block: []const u8) CandidateMask {
    if (comptime !compiled_avx2) unreachable;
    assert(block.len <= max_block_bytes);
    var result: CandidateMask = .empty;
    var offset: usize = 0;
    while (offset + 32 <= block.len) : (offset += 32) {
        const matches = x86Matches(32, block[offset..][0..32]);
        const bits: u32 = @bitCast(matches != @as(@Vector(32, u8), @splat(0)));
        result.words[offset >> 6] |= @as(u64, bits) << @intCast(offset & 63);
    }
    while (offset < block.len) : (offset += 1) {
        if (scalarCandidate(block[offset])) result.set(offset);
    }
    return result;
}

fn anyAvx2(block: []const u8) bool {
    if (comptime !compiled_avx2) unreachable;
    var offset: usize = 0;
    while (offset + 32 <= block.len) : (offset += 32) {
        if (@reduce(.Max, x86Matches(32, block[offset..][0..32])) != 0) return true;
    }
    return anyNibble(block[offset..]);
}

fn maskAvx512(block: []const u8) CandidateMask {
    if (comptime !compiled_avx512) unreachable;
    assert(block.len <= max_block_bytes);
    var result: CandidateMask = .empty;
    var offset: usize = 0;
    while (offset + 64 <= block.len) : (offset += 64) {
        const matches = x86Matches(64, block[offset..][0..64]);
        const bits: u64 = @bitCast(matches != @as(@Vector(64, u8), @splat(0)));
        result.words[offset >> 6] = bits;
    }
    while (offset < block.len) : (offset += 1) {
        if (scalarCandidate(block[offset])) result.set(offset);
    }
    return result;
}

fn anyAvx512(block: []const u8) bool {
    if (comptime !compiled_avx512) unreachable;
    var offset: usize = 0;
    while (offset + 64 <= block.len) : (offset += 64) {
        if (@reduce(.Max, x86Matches(64, block[offset..][0..64])) != 0) return true;
    }
    return anyNibble(block[offset..]);
}

const X86Features = struct { avx2: bool, avx512: bool };

fn detectX86Features() X86Features {
    if (comptime builtin.target.cpu.arch != .x86_64) return .{ .avx2 = false, .avx512 = false };
    const maximum_leaf = cpuid(0, 0).eax;
    if (maximum_leaf < 7) return .{ .avx2 = false, .avx512 = false };
    const leaf1 = cpuid(1, 0);
    if (leaf1.ecx & (1 << 27) == 0 or leaf1.ecx & (1 << 28) == 0) {
        return .{ .avx2 = false, .avx512 = false };
    }
    const xcr0 = getXcr0();
    const leaf7 = cpuid(7, 0);
    const avx2 = xcr0 & 0x6 == 0x6 and leaf7.ebx & (1 << 5) != 0;
    const avx512 = avx2 and xcr0 & 0xe6 == 0xe6 and
        leaf7.ebx & (1 << 16) != 0 and leaf7.ebx & (1 << 17) != 0 and
        leaf7.ebx & (1 << 30) != 0 and leaf7.ebx & (1 << 31) != 0;
    return .{ .avx2 = avx2, .avx512 = avx512 };
}

const Cpuid = struct { eax: u32, ebx: u32, ecx: u32, edx: u32 };

fn cpuid(leaf: u32, subleaf: u32) Cpuid {
    if (comptime builtin.target.cpu.arch != .x86_64) unreachable;
    var eax: u32 = undefined;
    var ebx: u32 = undefined;
    var ecx: u32 = undefined;
    var edx: u32 = undefined;
    asm volatile ("cpuid"
        : [_] "={eax}" (eax), [_] "={ebx}" (ebx), [_] "={ecx}" (ecx), [_] "={edx}" (edx),
        : [_] "{eax}" (leaf), [_] "{ecx}" (subleaf),
    );
    return .{ .eax = eax, .ebx = ebx, .ecx = ecx, .edx = edx };
}

fn getXcr0() u32 {
    if (comptime builtin.target.cpu.arch != .x86_64) unreachable;
    return asm volatile (
        \\ xor %%ecx, %%ecx
        \\ xgetbv
        : [_] "={eax}" (-> u32),
        :
        : .{ .edx = true, .ecx = true }
    );
}

pub const NormalizerKind = enum { nfc, nfd, nfkc, other };
pub const NormalizerDescriptor = struct {
    kind: NormalizerKind,
    unicode_version: []const u8,
};

pub const Dispatch = union(enum) {
    fallback,
    kernel: Kernel,
};

/// Version and normalizer semantics gate the table, independently of model names.
pub fn resolveDispatch(
    descriptor: NormalizerDescriptor,
    forced_backend: ?Backend,
) !Dispatch {
    const supported_version = descriptor.kind == .nfc and
        std.mem.eql(u8, descriptor.unicode_version, generated.unicode_version);
    if (!supported_version) {
        if (forced_backend != null) return error.UnsupportedUnicodeVersion;
        return .fallback;
    }
    if (forced_backend) |backend| return .{ .kernel = try kernelForBackend(backend) };
    return .{ .kernel = autoKernel() };
}

test "nfc_lead_membership_256" {
    // Every byte agrees across the generated set, nibble lookup, and byte control.
    for (0..256) |byte| {
        const expected = generated.lead_set[byte];
        try std.testing.expectEqual(expected, scalarCandidate(@intCast(byte)));
        try std.testing.expectEqual(expected, generated.lookup[byte] != 0);
        var block: [16]u8 = @splat('A');
        block[7] = @intCast(byte);
        try std.testing.expectEqual(expected, candidateMask(&block).contains(7));
        if (backendSupported(.neon)) {
            try std.testing.expectEqual(expected, maskNeon(&block).contains(7));
        }
        if (backendSupported(.sve2)) {
            try std.testing.expectEqual(expected, maskSve2(&block).contains(7));
        }
    }
}

test "nfc_scalar_truth_all N1 implication and surrogate domain" {
    var checked: u32 = 0;
    var surrogates: u32 = 0;
    for (0..0x110000) |scalar| {
        if (scalar >= 0xD800 and scalar <= 0xDFFF) {
            const word = generated.direct_bits[scalar >> 6];
            try std.testing.expectEqual(@as(u64, 0), word);
            surrogates += 1;
            continue;
        }
        checked += 1;
        const attention = (generated.direct_bits[scalar >> 6] >>
            @as(u6, @truncate(scalar))) & 1 != 0;
        if (attention) {
            var encoded: [4]u8 = undefined;
            const length = try std.unicode.utf8Encode(@intCast(scalar), &encoded);
            try std.testing.expect(scalarCandidate(encoded[0]));
            try std.testing.expect(length >= 1);
        }
    }
    try std.testing.expectEqual(@as(u32, 1_112_064), checked);
    try std.testing.expectEqual(@as(u32, 2_048), surrogates);
}

test "N1 retained-mask enumeration is ordered and linear" {
    const input = "A\xE2\x9C\x93B\xF0\x9F\x98\x80C\xCC\x81";
    var iterator = Iterator.init(input, 0);
    var expected = Iterator.init(input, 0);
    while (expected.next()) |offset| {
        try std.testing.expectEqual(offset, iterator.next());
        try std.testing.expectEqual(offset, nextCandidate(input, offset));
    }
    try std.testing.expectEqual(@as(?usize, null), iterator.next());
    try std.testing.expectEqual(@as(?usize, null), nextCandidate(input, input.len));
}

test "N1 NEON 16 32 64 loop-body controls" {
    if (!backendSupported(.neon)) return;
    const input = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\xCCAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
    inline for (.{ 16, 32, 64 }) |block_bytes| {
        try std.testing.expectEqual(
            anyNibble(input),
            anyCandidateNeonBlocks(block_bytes, input),
        );
        try std.testing.expectEqual(
            anyNibble(input[0..17]),
            anyCandidateNeonBlocks(block_bytes, input[0..17]),
        );
    }
}

test "N1 every byte in every native lane and simultaneous-hit patterns" {
    // Each backend is forced independently; nonzero predicates are compared as full masks.
    const candidates = [_]Backend{ .scalar_nibble, .scalar_lookup, .neon, .sve2, .avx2, .avx512 };
    for (candidates) |backend| {
        if (!backendSupported(backend)) continue;
        const kernel = try kernelForBackend(backend);
        const lane_count: usize = if (backend == .scalar_nibble or backend == .scalar_lookup)
            16
        else
            kernel.vector_bytes;
        var block: [max_block_bytes]u8 = @splat('A');
        for (0..256) |byte| {
            for (0..lane_count) |lane| {
                block[lane] = @intCast(byte);
                const input = block[0..lane_count];
                const expected = maskNibble(input);
                const actual = kernel.candidateMask(input);
                try std.testing.expectEqual(expected, actual);
                try std.testing.expectEqual(anyNibble(input), kernel.anyCandidate(input));
                block[lane] = 'A';
            }
        }

        const pattern_lengths = [_]usize{ 16, 32, 64 };
        for (pattern_lengths) |length| {
            if (length > lane_count) continue;
            @memset(block[0..length], 0xCC);
            try std.testing.expectEqual(maskNibble(block[0..length]), kernel.candidateMask(block[0..length]));
            @memset(block[0..length], 'A');
            for (0..length) |lane| block[lane] = if (lane & 1 == 0) 0xE2 else 'A';
            try std.testing.expectEqual(maskNibble(block[0..length]), kernel.candidateMask(block[0..length]));
            @memset(block[0..length], 'A');
            block[0] = 0xCC;
            block[length - 1] = 0xF0;
            try std.testing.expectEqual(maskNibble(block[0..length]), kernel.candidateMask(block[0..length]));
            @memset(block[0..length], 'A');
            try std.testing.expect(kernel.candidateMask(block[0..length]).isEmpty());
            try std.testing.expect(!kernel.anyCandidate(block[0..length]));
        }
    }
}

fn checkTailCase(kernel: Kernel, buffer: []const u8, alignment: usize, length: usize) !void {
    const input = buffer[alignment..][0..length];
    try std.testing.expectEqual(anyNibble(input), kernel.anyCandidate(input));
    if (input.len <= max_block_bytes and
        (kernel.backend != .sve2 or input.len <= kernel.vector_bytes))
    {
        try std.testing.expectEqual(maskNibble(input), kernel.candidateMask(input));
    }

    var expected = Iterator.init(input, 0);
    var actual = Iterator.initKernel(input, 0, kernel);
    while (expected.next()) |offset| try std.testing.expectEqual(offset, actual.next());
    try std.testing.expectEqual(@as(?usize, null), actual.next());
}

test "N1 alignment 0-63 and scalar/predicated tail sweeps" {
    // Lengths cover every short tail, vector-adjacent sizes, and page-sized spans.
    const candidates = [_]Backend{ .scalar_nibble, .scalar_lookup, .neon, .sve2, .avx2, .avx512 };
    var buffer: [4097 + 64]u8 = undefined;
    for (candidates) |backend| {
        if (!backendSupported(backend)) continue;
        const kernel = try kernelForBackend(backend);
        for (0..64) |alignment| {
            for (0..buffer.len - alignment) |index| {
                buffer[alignment + index] = switch (index % 31) {
                    0 => 0xCC,
                    7 => 0xE2,
                    19 => 0xF0,
                    else => 'A',
                };
            }
            for (0..130) |length| try checkTailCase(kernel, &buffer, alignment, length);
            const lengths = [_]usize{ 255, 256, 257, 4095, 4096, 4097 };
            for (lengths) |length| {
                if (length > 0) buffer[alignment + length - 1] = switch (length % 3) {
                    0 => 0xCC,
                    1 => 0xE2,
                    else => 0xF0,
                };
                try checkTailCase(kernel, &buffer, alignment, length);
            }
        }
    }
}

test "N1 diagnostics count masks, candidates, tails, and hit distribution" {
    const input = "A\xE2\x9C\x93B\xCC\x81";
    var diagnostics: N1Diagnostics = .{};
    var iterator = Iterator.init(input, 0);
    iterator.diagnostics = &diagnostics;
    while (iterator.next() != null) {}
    try std.testing.expect(diagnostics.input_bytes == input.len);
    try std.testing.expect(diagnostics.masks_generated >= 1);
    try std.testing.expect(diagnostics.candidates >= 2);
    try std.testing.expect(diagnostics.tail_bytes > 0);
    try std.testing.expect(diagnostics.hit_blocks >= 1);
    try std.testing.expectEqual(@as(?f64, 0.0), diagnostics.cyclesPerByte());
}

test "N1 native backend identity" {
    const kernel = autoKernel();
    std.debug.print("N1 resolved backend={s} vector_bytes={d} preferred_bytes={d}.\n", .{
        @tagName(kernel.backend), kernel.vector_bytes, kernel.preferred_bytes,
    });
    try std.testing.expect(kernel.vector_bytes > 0);
}

test "nfc_dispatch_version_mismatch" {
    const wrong_kind = NormalizerDescriptor{ .kind = .nfkc, .unicode_version = "17.0.0" };
    const wrong_version = NormalizerDescriptor{ .kind = .nfc, .unicode_version = "16.0.0" };
    try std.testing.expect((try resolveDispatch(wrong_kind, null)) == .fallback);
    try std.testing.expect((try resolveDispatch(wrong_version, null)) == .fallback);
    try std.testing.expectError(
        error.UnsupportedUnicodeVersion,
        resolveDispatch(wrong_version, .scalar_nibble),
    );
    const right = NormalizerDescriptor{ .kind = .nfc, .unicode_version = "17.0.0" };
    try std.testing.expect((try resolveDispatch(right, .scalar_nibble)) == .kernel);
}
