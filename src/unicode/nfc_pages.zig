//! N2 exact attention confirmation over deduplicated Unicode pages.
//!
//! Surrogate addresses have zero reserved bits but are rejected at scalar APIs.
//! The flat direct bitmap remains an independent control for every compressed row.

const std = @import("std");
const builtin = @import("builtin");
const gen = @import("nfc_gen.zig");
const generated = @import("nfc_attention_tables.zig");
const scan = @import("nfc_scan.zig");

const assert = std.debug.assert;

pub fn AttentionTable(comptime k: u8, comptime RowId: type) type {
    if (k < 6 or k > 10) @compileError("N2 supports page exponents 6 through 10");
    const row_id_info = @typeInfo(RowId);
    if (row_id_info != .int or row_id_info.int.signedness != .unsigned) {
        @compileError("N2 row identifiers must be unsigned integers");
    }
    const page_size = @as(u32, 1) << @intCast(k);
    const words = page_size / 64;
    return struct {
        index: []const RowId,
        rows: []const [words]u64,

        pub const page_exponent = k;
        pub const page_scalars = page_size;
        pub const row_words = words;
        pub const page_count = gen.code_point_count / page_size;

        /// Caller supplies a validated, non-surrogate Unicode scalar.
        pub inline fn contains(self: @This(), scalar: u21) bool {
            assert(gen.Data.isValidScalar(scalar));
            const row_id = self.index[scalar >> @intCast(k)];
            assert(row_id < self.rows.len);
            const word = self.rows[row_id][(scalar & (page_size - 1)) >> 6];
            const bit: u6 = @truncate(scalar);
            return ((word >> bit) & 1) != 0;
        }

        pub inline fn rowId(self: @This(), page: u32) RowId {
            assert(page < page_count);
            return self.index[page];
        }

        pub fn validate(self: @This()) !void {
            if (self.index.len != page_count) return error.PageCountMismatch;
            if (gen.code_point_count % page_size != 0) return error.PageAlignmentMismatch;
            if (self.rows.len == 0) return error.EmptyRowPool;
            if (self.rows.len > std.math.maxInt(RowId) + 1) return error.RowIdTooNarrow;
            for (self.rows[0]) |word| {
                if (word != 0) return error.ZeroRowNotCanonical;
            }
            for (self.index) |row_id| {
                if (row_id >= self.rows.len) return error.RowIndexOutOfBounds;
            }
            const highest = gen.code_point_max;
            const expected = (generated.direct_bits[highest >> 6] >>
                @as(u6, @truncate(highest))) & 1 != 0;
            if (self.contains(highest) != expected) return error.HighestScalarMismatch;
        }

        pub fn sharedBytes(self: @This()) usize {
            return self.index.len * @sizeOf(RowId) + self.rows.len * words * 8;
        }
    };
}

const Table64 = AttentionTable(6, u8);
const Table128 = AttentionTable(7, u8);
const Table256 = AttentionTable(8, u8);
const Table512 = AttentionTable(9, u8);
const Table1024 = AttentionTable(10, u8);

const rows_64: []const [1]u64 = @ptrCast(generated.rows_64[0..]);
const rows_128: []const [2]u64 = @ptrCast(generated.rows_128[0..]);
const rows_256: []const [4]u64 = @ptrCast(generated.rows_256[0..]);
const rows_512: []const [8]u64 = @ptrCast(generated.rows_512[0..]);
const rows_1024: []const [16]u64 = @ptrCast(generated.rows_1024[0..]);

pub const table_64: Table64 = .{ .index = &generated.index_64, .rows = rows_64 };
pub const table_128: Table128 = .{ .index = &generated.index_128, .rows = rows_128 };
pub const table_256: Table256 = .{ .index = &generated.index_256, .rows = rows_256 };
pub const table_512: Table512 = .{ .index = &generated.index_512, .rows = rows_512 };
pub const table_1024: Table1024 = .{ .index = &generated.index_1024, .rows = rows_1024 };

pub const DirectAttentionTable = struct {
    pub inline fn contains(self: @This(), scalar: u21) bool {
        _ = self;
        assert(gen.Data.isValidScalar(scalar));
        const bit: u6 = @truncate(scalar);
        return (generated.direct_bits[scalar >> 6] >> bit) & 1 != 0;
    }

    pub fn sharedBytes(self: @This()) usize {
        _ = self;
        return generated.direct_bits.len * 8;
    }
};

pub const direct_table: DirectAttentionTable = .{};

pub const Layout = union(enum) {
    page64: Table64,
    page128: Table128,
    page256: Table256,
    page512: Table512,
    page1024: Table1024,
    direct: DirectAttentionTable,

    pub inline fn contains(self: Layout, scalar: u21) bool {
        return switch (self) {
            inline else => |table| table.contains(scalar),
        };
    }

    pub fn sharedBytes(self: Layout) usize {
        return switch (self) {
            inline else => |table| table.sharedBytes(),
        };
    }

    pub fn pageExponent(self: Layout) ?u8 {
        return switch (self) {
            .page64 => 6,
            .page128 => 7,
            .page256 => 8,
            .page512 => 9,
            .page1024 => 10,
            .direct => null,
        };
    }

    fn rowId(self: Layout, page: u32) ?u32 {
        return switch (self) {
            .page64 => |table| table.rowId(page),
            .page128 => |table| table.rowId(page),
            .page256 => |table| table.rowId(page),
            .page512 => |table| table.rowId(page),
            .page1024 => |table| table.rowId(page),
            .direct => null,
        };
    }

    pub fn validate(self: Layout) !void {
        switch (self) {
            .direct => {},
            inline else => |table| try table.validate(),
        }
    }
};

pub const all_layouts = [_]Layout{
    .{ .page64 = table_64 },
    .{ .page128 = table_128 },
    .{ .page256 = table_256 },
    .{ .page512 = table_512 },
    .{ .page1024 = table_1024 },
};

/// clear(u) implies safe_before(u) for this UCD. The violation list is a
/// conservative extension point if a future UCD invalidates the certificate.
pub fn safeBefore(layout: Layout, scalar: u21) bool {
    assert(gen.Data.isValidScalar(scalar));
    if (layout.contains(scalar)) return false;
    if (comptime generated.safe_before_certificate_holds) return true;
    var lower: usize = 0;
    var upper: usize = generated.safe_before_violations.len;
    while (lower < upper) {
        const middle = lower + (upper - lower) / 2;
        const candidate = generated.safe_before_violations[middle];
        if (candidate < scalar) {
            lower = middle + 1;
        } else {
            upper = middle;
        }
    }
    return lower == generated.safe_before_violations.len or
        generated.safe_before_violations[lower] != scalar;
}

pub fn boundaryCandidate(byte: u8) bool {
    return generated.boundary_hi[byte >> 4] & generated.boundary_lo[byte & 15] != 0;
}

pub const N2Diagnostics = struct {
    cycles: u64 = 0,
    candidates: u64 = 0,
    attention_hits: u64 = 0,
    cleared_collisions: u64 = 0,
    scalar_decodes: u64 = 0,
    page_queries: u64 = 0,
    repeated_pages: u64 = 0,
    zero_row_early_returns: u64 = 0,
    last_page_cache_hits: u64 = 0,
    last_page_cache_updates: u64 = 0,
    dense_fallbacks: u64 = 0,
    cache_misses: u64 = 0,

    pub fn cyclesPerCandidate(self: N2Diagnostics) ?f64 {
        if (self.candidates == 0) return null;
        return @as(f64, @floatFromInt(self.cycles)) /
            @as(f64, @floatFromInt(self.candidates));
    }

    pub fn pageRepeatFrequency(self: N2Diagnostics) ?f64 {
        if (self.page_queries == 0) return null;
        return @as(f64, @floatFromInt(self.repeated_pages)) /
            @as(f64, @floatFromInt(self.page_queries));
    }
};

pub const QueryOptions = struct {
    zero_row_early: bool = false,
    last_page_cache: bool = false,
};

/// Optional per-worker page cache. Both optional paths are off by default and
/// their branches and updates are charged to diagnostics when enabled.
pub const QueryTracker = struct {
    last_page: ?u32 = null,
    last_row: u32 = 0,
    diagnostics: N2Diagnostics = .{},

    pub fn contains(
        self: *QueryTracker,
        layout: Layout,
        scalar: u21,
        options: QueryOptions,
    ) bool {
        assert(gen.Data.isValidScalar(scalar));
        self.diagnostics.page_queries += 1;
        const exponent = layout.pageExponent() orelse return layout.contains(scalar);
        const page = @as(u32, scalar) >> @intCast(exponent);
        if (self.last_page != null and self.last_page.? == page) {
            self.diagnostics.repeated_pages += 1;
        }

        var row: u32 = undefined;
        if (options.last_page_cache and self.last_page != null and self.last_page.? == page) {
            row = self.last_row;
            self.diagnostics.last_page_cache_hits += 1;
        } else {
            row = layout.rowId(page).?;
            if (options.last_page_cache) {
                self.last_page = page;
                self.last_row = row;
                self.diagnostics.last_page_cache_updates += 1;
            }
        }
        if (options.zero_row_early and row == 0) {
            self.diagnostics.zero_row_early_returns += 1;
            return false;
        }
        return layout.contains(scalar);
    }
};

pub const Candidate = struct {
    offset: usize,
    scalar: u21,
    attention: bool,
};

pub fn decodeAt(input: []const u8, offset: usize) !u21 {
    assert(offset < input.len);
    const length = std.unicode.utf8ByteSequenceLength(input[offset]) catch {
        return error.InvalidUtf8;
    };
    if (length > input.len - offset) return error.InvalidUtf8;
    return std.unicode.utf8Decode(input[offset..][0..length]) catch error.InvalidUtf8;
}

pub const CandidateIterator = struct {
    candidates: scan.Iterator,
    layout: Layout,
    diagnostics: ?*N2Diagnostics = null,

    pub fn init(input: []const u8, from: usize, layout: Layout) CandidateIterator {
        return .{ .candidates = scan.Iterator.init(input, from), .layout = layout };
    }

    pub fn initBackend(
        input: []const u8,
        from: usize,
        layout: Layout,
        backend: scan.Backend,
    ) !CandidateIterator {
        return .{
            .candidates = try scan.Iterator.initBackend(input, from, backend),
            .layout = layout,
        };
    }

    /// Decodes each flagged lead once from the complete validated slice, including
    /// continuation bytes that lie beyond the current N1 block.
    pub fn next(self: *CandidateIterator) !?Candidate {
        const offset = self.candidates.next() orelse return null;
        const scalar = try decodeAt(self.candidates.input, offset);
        const attention = self.layout.contains(scalar);
        if (self.diagnostics) |diagnostics| {
            diagnostics.candidates += 1;
            diagnostics.scalar_decodes += 1;
            if (attention) {
                diagnostics.attention_hits += 1;
            } else {
                diagnostics.cleared_collisions += 1;
            }
        }
        return .{ .offset = offset, .scalar = scalar, .attention = attention };
    }

    pub fn nextAttention(self: *CandidateIterator) !?Candidate {
        while (try self.next()) |candidate| {
            if (candidate.attention) return candidate;
        }
        return null;
    }
};

pub const DensityPolicy = struct {
    threshold: u8,

    pub fn init(threshold: u8) !DensityPolicy {
        if (threshold != 1 and threshold != 2 and threshold != 4 and threshold != 8) {
            return error.InvalidDensityThreshold;
        }
        return .{ .threshold = threshold };
    }

    pub fn mode(self: DensityPolicy, mask: scan.CandidateMask) ConfirmationMode {
        return if (mask.bitCount() >= self.threshold) .dense_fallback else .sparse;
    }
};

pub const ConfirmationMode = enum { sparse, dense_fallback };

pub const BlockConfirmation = struct {
    items: [16]Candidate = undefined,
    len: u8 = 0,
    mode: ConfirmationMode,

    fn append(self: *BlockConfirmation, candidate: Candidate) void {
        assert(self.len < self.items.len);
        self.items[self.len] = candidate;
        self.len += 1;
    }
};

/// Produces identical N1 candidate offsets in sparse and dense modes. Dense mode
/// decodes every scalar in the block as the scalar-classifier control; sparse mode
/// decodes only retained N1 hits. A split scalar is decoded from the full input.
pub fn confirmBlock(
    input: []const u8,
    block_start: usize,
    block_length: u8,
    layout: Layout,
    policy: DensityPolicy,
    diagnostics: ?*N2Diagnostics,
) !BlockConfirmation {
    assert(block_start <= input.len);
    assert(block_length <= 16);
    assert(block_length <= input.len - block_start);
    const block = input[block_start..][0..block_length];
    const mask = scan.candidateMask(block);
    const mode = policy.mode(mask);
    var result: BlockConfirmation = .{ .mode = mode };
    if (diagnostics) |counters| {
        if (mode == .dense_fallback) counters.dense_fallbacks += 1;
    }

    if (mode == .sparse) {
        var retained = mask;
        while (retained.takeLowest()) |lane| {
            const candidate = try confirmAt(input, block_start + lane, layout, diagnostics);
            result.append(candidate);
        }
        return result;
    }

    var local_offset: usize = 0;
    while (local_offset < block.len) {
        const byte = block[local_offset];
        if (byte >= 0x80 and byte < 0xC0) {
            local_offset += 1;
            continue;
        }
        const scalar = try decodeAt(input, block_start + local_offset);
        const length = std.unicode.utf8ByteSequenceLength(byte) catch return error.InvalidUtf8;
        if (diagnostics) |counters| counters.scalar_decodes += 1;
        if (mask.contains(local_offset)) {
            const attention = layout.contains(scalar);
            recordCandidate(attention, diagnostics);
            result.append(.{
                .offset = block_start + local_offset,
                .scalar = scalar,
                .attention = attention,
            });
        }
        local_offset += length;
    }
    return result;
}

fn confirmAt(
    input: []const u8,
    offset: usize,
    layout: Layout,
    diagnostics: ?*N2Diagnostics,
) !Candidate {
    const scalar = try decodeAt(input, offset);
    if (diagnostics) |counters| counters.scalar_decodes += 1;
    const attention = layout.contains(scalar);
    recordCandidate(attention, diagnostics);
    return .{ .offset = offset, .scalar = scalar, .attention = attention };
}

fn recordCandidate(attention: bool, diagnostics: ?*N2Diagnostics) void {
    const counters = diagnostics orelse return;
    counters.candidates += 1;
    if (attention) {
        counters.attention_hits += 1;
    } else {
        counters.cleared_collisions += 1;
    }
}

test "N2 layouts validate page alignment, indices, and shared zero rows" {
    for (all_layouts) |layout| {
        try layout.validate();
        try std.testing.expectEqual(layout.sharedBytes(), switch (layout.pageExponent().?) {
            6 => generated.layout_64_total_bytes,
            7 => generated.layout_128_total_bytes,
            8 => generated.layout_256_total_bytes,
            9 => generated.layout_512_total_bytes,
            10 => generated.layout_1024_total_bytes,
            else => unreachable,
        });
    }
    try std.testing.expectEqual(@as(usize, 139264), direct_table.sharedBytes());
}

test "nfc_scalar_truth_all every N2 layout" {
    var checked: u32 = 0;
    for (0..0x110000) |scalar| {
        if (!gen.Data.isValidScalar(@intCast(scalar))) continue;
        checked += 1;
        const expected = direct_table.contains(@intCast(scalar));
        for (all_layouts) |layout| {
            try std.testing.expectEqual(expected, layout.contains(@intCast(scalar)));
        }
    }
    try std.testing.expectEqual(gen.valid_scalar_count, checked);
}

test "N2 bit zero, bit 63, page edges, and surrogate gap" {
    const edge_scalars = [_]u21{
        0, 1, 63, 64, 65, 127, 128, 255, 256, 511, 512, 1023, 1024,
        0xD7FF, 0xE000, 0x10FFFE, 0x10FFFF,
    };
    for (edge_scalars) |scalar| {
        const expected = direct_table.contains(scalar);
        for (all_layouts) |layout| try std.testing.expectEqual(expected, layout.contains(scalar));
    }
    for (0xD800..0xE000) |scalar| {
        try std.testing.expect(!gen.Data.isValidScalar(@intCast(scalar)));
        try std.testing.expect((generated.direct_bits[scalar >> 6] >>
            @as(u6, @truncate(scalar))) & 1 == 0);
    }
}

test "N1 hits N2 clears check mark and emoji" {
    const examples = [_]u21{ 0x2713, 0x1F600 };
    for (examples) |scalar| {
        var encoded: [4]u8 = undefined;
        const length = try std.unicode.utf8Encode(scalar, &encoded);
        try std.testing.expect(scan.anyCandidate(encoded[0..length]));
        for (all_layouts) |layout| try std.testing.expect(!layout.contains(scalar));
        try std.testing.expect(safeBefore(.{ .page256 = table_256 }, scalar));
    }
}

test "N2 sparse and dense confirmation preserve offsets" {
    const input = "A\xE2\x9C\x93\xCC\x81\xF0\x9F\x98\x80Z123456";
    const thresholds = [_]u8{ 1, 2, 4, 8 };
    for (thresholds) |threshold| {
        const policy = try DensityPolicy.init(threshold);
        var diagnostics: N2Diagnostics = .{};
        const result = try confirmBlock(input, 0, 16, .{ .page256 = table_256 }, policy, &diagnostics);
        var sparse_diagnostics: N2Diagnostics = .{};
        const sparse_policy = try DensityPolicy.init(8);
        const expected = try confirmBlock(input, 0, 16, .{ .page256 = table_256 }, sparse_policy, &sparse_diagnostics);
        try std.testing.expectEqual(expected.len, result.len);
        for (expected.items[0..expected.len], result.items[0..result.len]) |left, right| {
            try std.testing.expectEqual(left.offset, right.offset);
            try std.testing.expectEqual(left.scalar, right.scalar);
            try std.testing.expectEqual(left.attention, right.attention);
        }
    }
    try std.testing.expectError(error.InvalidDensityThreshold, DensityPolicy.init(3));
}

test "N2 split scalar decodes from the complete slice" {
    const input = "A\xF0\x9F\x98\x80";
    const policy = try DensityPolicy.init(8);
    const result = try confirmBlock(input, 0, 2, .{ .page256 = table_256 }, policy, null);
    try std.testing.expectEqual(@as(u8, 1), result.len);
    try std.testing.expectEqual(@as(u21, 0x1F600), result.items[0].scalar);
    try std.testing.expect(!result.items[0].attention);
}

fn expectCombinedDifferential(input: []const u8, backend: scan.Backend) !void {
    // The oracle decodes every scalar independently and uses generated lead-set
    // membership plus the flat bitmap, not the SIMD iterator or compressed pages.
    var actual = try CandidateIterator.initBackend(
        input,
        0,
        .{ .page256 = table_256 },
        backend,
    );
    var offset: usize = 0;
    while (offset < input.len) {
        const length = std.unicode.utf8ByteSequenceLength(input[offset]) catch {
            return error.InvalidUtf8;
        };
        if (length > input.len - offset) return error.InvalidUtf8;
        const scalar = std.unicode.utf8Decode(input[offset..][0..length]) catch {
            return error.InvalidUtf8;
        };
        if (generated.lead_set[input[offset]]) {
            const candidate = (try actual.next()) orelse {
                std.debug.print("Missing {s} candidate at byte {d}.\n", .{
                    @tagName(backend), offset,
                });
                return error.MissingCandidate;
            };
            try std.testing.expectEqual(offset, candidate.offset);
            try std.testing.expectEqual(scalar, candidate.scalar);
            try std.testing.expectEqual(direct_table.contains(scalar), candidate.attention);
        }
        offset += length;
    }
    try std.testing.expect((try actual.next()) == null);
}

test "nfc_combined_simd_n2_boundary_differential" {
    // Each two-, three-, and four-byte scalar crosses every block boundary in
    // both an attention and an N2-clear collision form.
    const examples = [_][]const u8{
        "\u{0301}", // Two-byte attention.
        "\u{034F}", // Two-byte clear collision.
        "\u{212B}", // Three-byte attention.
        "\u{2713}", // Three-byte clear collision.
        "\u{1D165}", // Four-byte attention.
        "\u{1F600}", // Four-byte clear collision.
    };
    const boundaries = [_]usize{ 16, 32, 64, 128 };
    const backends = [_]scan.Backend{
        .scalar_nibble, .scalar_lookup, .neon, .sve2, .avx2, .avx512,
    };
    var storage: [192]u8 = undefined;
    for (backends) |backend| {
        if (!scan.backendSupported(backend)) continue;
        for (boundaries) |boundary| {
            for (examples) |example| {
                var continuation_index: usize = 1;
                while (continuation_index < example.len) : (continuation_index += 1) {
                    @memset(&storage, 'A');
                    const start = boundary - continuation_index;
                    @memcpy(storage[start..][0..example.len], example);
                    const logical_length = start + example.len + 7;
                    try expectCombinedDifferential(storage[0..logical_length], backend);
                }
            }
        }
    }
}

test "nfc_combined_final_scalar_and_logical_slice_sentinels" {
    // Readable candidate bytes beyond the logical slice must not be returned;
    // a truncated final scalar must not consume its readable continuation sentinel.
    const examples = [_][]const u8{
        "\u{0301}", "\u{034F}", "\u{212B}", "\u{2713}",
        "\u{1D165}", "\u{1F600}",
    };
    const backends = [_]scan.Backend{ .scalar_nibble, .neon, .sve2 };
    var storage: [128]u8 = undefined;
    for (backends) |backend| {
        if (!scan.backendSupported(backend)) continue;
        for (examples) |example| {
            for (0..34) |prefix_length| {
                @memset(&storage, 'A');
                @memcpy(storage[prefix_length..][0..example.len], example);
                const logical_length = prefix_length + example.len;
                @memcpy(storage[logical_length..][0..4], "\u{1F600}");
                try expectCombinedDifferential(storage[0..logical_length], backend);
            }
        }

        @memset(&storage, 'A');
        const logical_length = 17;
        storage[logical_length - 1] = 0xF0;
        @memcpy(storage[logical_length..][0..3], "\x9F\x98\x80");
        var truncated = try CandidateIterator.initBackend(
            storage[0..logical_length],
            0,
            .{ .page256 = table_256 },
            backend,
        );
        try std.testing.expectError(error.InvalidUtf8, truncated.next());
    }
}

fn expectBlockAgainstScalar(
    input: []const u8,
    block_start: usize,
    block_length: u8,
    actual: BlockConfirmation,
) !void {
    var expected_index: usize = 0;
    var offset: usize = 0;
    while (offset < input.len) {
        const length = std.unicode.utf8ByteSequenceLength(input[offset]) catch {
            return error.InvalidUtf8;
        };
        if (length > input.len - offset) return error.InvalidUtf8;
        const scalar = std.unicode.utf8Decode(input[offset..][0..length]) catch {
            return error.InvalidUtf8;
        };
        const in_block = offset >= block_start and offset < block_start + block_length;
        if (in_block and generated.lead_set[input[offset]]) {
            if (expected_index >= actual.len) return error.MissingBlockCandidate;
            const candidate = actual.items[expected_index];
            try std.testing.expectEqual(offset, candidate.offset);
            try std.testing.expectEqual(scalar, candidate.scalar);
            try std.testing.expectEqual(direct_table.contains(scalar), candidate.attention);
            expected_index += 1;
        }
        offset += length;
    }
    try std.testing.expectEqual(actual.len, expected_index);
}

test "nfc_sparse_dense_threshold_differential" {
    // Exercise both sides of each threshold with mixed clear and true-attention
    // candidates. The independent oracle scans the complete input, not either path.
    const patterns = [_][]const u8{ "\u{0301}", "\u{034F}" };
    const thresholds = [_]u8{ 1, 2, 4, 8 };
    for (thresholds) |threshold| {
        const first_count: usize = if (threshold == 1) 0 else threshold - 1;
        const last_count: usize = @min(@as(usize, threshold) + 1, 8);
        for (first_count..last_count + 1) |candidate_count| {
            var storage: [32]u8 = @splat('A');
            var offset: usize = 0;
            for (0..candidate_count) |candidate_index| {
                const pattern = patterns[candidate_index & 1];
                @memcpy(storage[offset..][0..pattern.len], pattern);
                offset += pattern.len;
            }
            const policy = try DensityPolicy.init(threshold);
            const result = try confirmBlock(
                storage[0..],
                0,
                16,
                .{ .page256 = table_256 },
                policy,
                null,
            );
            const expected_mode: ConfirmationMode = if (candidate_count >= threshold)
                .dense_fallback
            else
                .sparse;
            try std.testing.expectEqual(expected_mode, result.mode);
            try expectBlockAgainstScalar(storage[0..], 0, 16, result);
        }
    }
}

test "nfc_combined_guarded_page_end" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;
    // The following page contains candidate-valued bytes but is PROT_NONE. Any
    // full-width or predicated read beyond the logical input faults immediately.
    const page_size = std.heap.page_size_min;
    const mapping = try std.posix.mmap(
        null,
        page_size * 2,
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    defer std.posix.munmap(mapping);
    @memset(mapping, 'A');
    @memset(mapping[page_size..], 0xCC);
    try std.process.protectMemory(mapping[page_size..], .{});

    const cases = [_][]const u8{
        "\u{0301}",
        "A\u{2713}",
        "AA\u{1D165}",
        "AAAAAAAAAAAAA\u{0301}",
        "AAAAAAAAAAAAAA\u{0301}",
        "AAAAAAAAAAAAAAA\u{0301}",
        "AAAAAAAAAAAAAA\u{2713}",
        "AAAAAAAAAAAAA\u{1F600}",
    };
    const backends = [_]scan.Backend{ .scalar_nibble, .neon, .sve2 };
    for (cases) |case| {
        const start = page_size - case.len;
        @memcpy(mapping[start..page_size], case);
        for (backends) |backend| {
            if (!scan.backendSupported(backend)) continue;
            try expectCombinedDifferential(mapping[start..page_size], backend);
        }
    }
}

test "N2 optional caches charge their operations" {
    var tracker: QueryTracker = .{};
    const options: QueryOptions = .{ .zero_row_early = true, .last_page_cache = true };
    _ = tracker.contains(.{ .page256 = table_256 }, 'A', options);
    _ = tracker.contains(.{ .page256 = table_256 }, 'B', options);
    _ = tracker.contains(.{ .page256 = table_256 }, 0x0301, options);
    try std.testing.expect(tracker.diagnostics.last_page_cache_hits >= 1);
    try std.testing.expect(tracker.diagnostics.zero_row_early_returns >= 1);
    try std.testing.expectEqual(@as(u64, 3), tracker.diagnostics.page_queries);
    try std.testing.expect(tracker.diagnostics.pageRepeatFrequency() != null);
}
