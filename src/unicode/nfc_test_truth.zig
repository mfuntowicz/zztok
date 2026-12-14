//! Test-only Unicode 17 truth and N1/N2 dependency stub.
//!
//! This file deliberately parses the pinned UCD inputs instead of consulting
//! nfc_tables.zig. Agent A's generated kernels replace Candidate and Truth at
//! integration; the frozen call signatures used here are the merge boundary.

const std = @import("std");

pub const scalar_count: usize = 0x110000;

const S_BASE: u21 = 0xAC00;
const S_COUNT: u32 = 11172;
const L_BASE: u21 = 0x1100;
const V_BASE: u21 = 0x1161;
const V_COUNT: u32 = 21;
const T_BASE: u21 = 0x11A7;
const T_COUNT: u32 = 28;
const N_COUNT: u32 = V_COUNT * T_COUNT;

pub const Truth = struct {
    attention_bits: []u8,
    safe_before_bits: []u8,
    excluded_bits: []u8,
    second_operand_bits: []u8,
    combining_classes: []u8,
    decomposition_offsets: []u32,
    decomposition_lengths: []u8,
    decomposition_values: std.ArrayList(u21),
    unicode_data: []u8,
    normalization_props: []u8,
    combining_class_data: []u8,
    normalization_test_data: []u8,
    no_count: usize = 0,
    maybe_count: usize = 0,
    nonzero_ccc_count: usize = 0,
    attention_count: usize = 0,

    pub fn init(allocator: std.mem.Allocator) !Truth {
        return initWithIo(allocator, std.testing.io);
    }

    pub fn initWithIo(allocator: std.mem.Allocator, io: std.Io) !Truth {
        var self: Truth = .{
            .attention_bits = &.{},
            .safe_before_bits = &.{},
            .excluded_bits = &.{},
            .second_operand_bits = &.{},
            .combining_classes = &.{},
            .decomposition_offsets = &.{},
            .decomposition_lengths = &.{},
            .decomposition_values = .empty,
            .unicode_data = try readUcd(allocator, io, "UnicodeData.txt"),
            .normalization_props = &.{},
            .combining_class_data = &.{},
            .normalization_test_data = &.{},
        };
        errdefer allocator.free(self.unicode_data);
        self.normalization_props = try readUcd(
            allocator,
            io,
            "DerivedNormalizationProps.txt",
        );
        errdefer allocator.free(self.normalization_props);
        self.combining_class_data = try readUcd(
            allocator,
            io,
            "DerivedCombiningClass.txt",
        );
        errdefer allocator.free(self.combining_class_data);
        self.normalization_test_data = try readUcd(
            allocator,
            io,
            "NormalizationTest.txt",
        );
        errdefer allocator.free(self.normalization_test_data);
        self.attention_bits = try allocator.alloc(u8, scalar_count);
        errdefer allocator.free(self.attention_bits);
        self.safe_before_bits = try allocator.alloc(u8, scalar_count);
        errdefer allocator.free(self.safe_before_bits);
        self.excluded_bits = try allocator.alloc(u8, scalar_count);
        errdefer allocator.free(self.excluded_bits);
        self.second_operand_bits = try allocator.alloc(u8, scalar_count);
        errdefer allocator.free(self.second_operand_bits);
        self.combining_classes = try allocator.alloc(u8, scalar_count);
        errdefer allocator.free(self.combining_classes);
        self.decomposition_offsets = try allocator.alloc(u32, scalar_count);
        errdefer allocator.free(self.decomposition_offsets);
        self.decomposition_lengths = try allocator.alloc(u8, scalar_count);
        errdefer allocator.free(self.decomposition_lengths);
        errdefer self.decomposition_values.deinit(allocator);
        @memset(self.attention_bits, 0);
        @memset(self.safe_before_bits, 0);
        @memset(self.excluded_bits, 0);
        @memset(self.second_operand_bits, 0);
        @memset(self.combining_classes, 0);
        @memset(self.decomposition_offsets, std.math.maxInt(u32));
        @memset(self.decomposition_lengths, 0);

        verifyDigests(&self);
        try self.parseNormalizationProps();
        try self.parseUnicodeData(allocator);
        try self.crossCheckCombiningClasses();
        try self.buildSafeBeforeCertificate();
        return self;
    }

    pub fn deinit(self: *Truth, allocator: std.mem.Allocator) void {
        self.decomposition_values.deinit(allocator);
        allocator.free(self.decomposition_lengths);
        allocator.free(self.decomposition_offsets);
        allocator.free(self.combining_classes);
        allocator.free(self.second_operand_bits);
        allocator.free(self.excluded_bits);
        allocator.free(self.safe_before_bits);
        allocator.free(self.attention_bits);
        allocator.free(self.normalization_test_data);
        allocator.free(self.combining_class_data);
        allocator.free(self.normalization_props);
        allocator.free(self.unicode_data);
        self.* = undefined;
    }

    /// Frozen N2 merge signature. Surrogates are outside the scalar domain.
    pub fn contains(self: *const Truth, scalar: u21) bool {
        std.debug.assert(scalar <= 0x10FFFF);
        std.debug.assert(scalar < 0xD800 or scalar > 0xDFFF);
        return self.attention_bits[scalar] != 0;
    }

    pub fn safeBefore(self: *const Truth, scalar: u21) bool {
        std.debug.assert(scalar <= 0x10FFFF);
        std.debug.assert(scalar < 0xD800 or scalar > 0xDFFF);
        return self.safe_before_bits[scalar] != 0;
    }

    pub fn combiningClass(self: *const Truth, scalar: u21) u8 {
        std.debug.assert(scalar <= 0x10FFFF);
        return self.combining_classes[scalar];
    }

    fn parseNormalizationProps(self: *Truth) !void {
        var lines = std.mem.splitScalar(u8, self.normalization_props, '\n');
        while (lines.next()) |raw_line| {
            const line = stripComment(raw_line);
            if (line.len == 0) continue;
            var fields = std.mem.splitScalar(u8, line, ';');
            const range_text = std.mem.trim(
                u8,
                fields.next() orelse return error.InvalidNormalizationProps,
                " \t\r",
            );
            const property = std.mem.trim(
                u8,
                fields.next() orelse return error.InvalidNormalizationProps,
                " \t\r",
            );
            if (std.mem.eql(u8, property, "NFC_QC")) {
                const value = std.mem.trim(
                    u8,
                    fields.next() orelse return error.InvalidNormalizationProps,
                    " \t\r",
                );
                const is_no = std.mem.eql(u8, value, "N");
                const is_maybe = std.mem.eql(u8, value, "M");
                if (!is_no and !is_maybe) return error.InvalidNormalizationProps;
                const range = try parseRange(range_text);
                setRange(self.attention_bits, range.start, range.end);
                const count = range.end - range.start + 1;
                if (is_no) self.no_count += count;
                if (is_maybe) self.maybe_count += count;
            } else if (std.mem.eql(u8, property, "Full_Composition_Exclusion")) {
                const range = try parseRange(range_text);
                setRange(self.excluded_bits, range.start, range.end);
            }
        }
    }

    fn parseUnicodeData(
        self: *Truth,
        allocator: std.mem.Allocator,
    ) !void {
        var lines = std.mem.splitScalar(u8, self.unicode_data, '\n');
        while (lines.next()) |raw_line| {
            const line = std.mem.trim(u8, raw_line, " \t\r");
            if (line.len == 0) continue;
            var fields = std.mem.splitScalar(u8, line, ';');
            const code_point = try std.fmt.parseInt(
                u21,
                fields.next() orelse return error.InvalidUnicodeData,
                16,
            );
            const name = fields.next() orelse return error.InvalidUnicodeData;
            _ = fields.next() orelse return error.InvalidUnicodeData;
            const class = try std.fmt.parseInt(
                u8,
                fields.next() orelse return error.InvalidUnicodeData,
                10,
            );
            _ = fields.next() orelse return error.InvalidUnicodeData;
            const decomposition = fields.next() orelse return error.InvalidUnicodeData;
            if (std.mem.endsWith(u8, name, ", First>") or
                std.mem.endsWith(u8, name, ", Last>"))
            {
                if (class != 0 or decomposition.len != 0) {
                    return error.InvalidUnicodeData;
                }
                continue;
            }
            if (code_point >= 0xD800 and code_point <= 0xDFFF) continue;
            self.combining_classes[code_point] = class;
            if (class != 0) {
                self.attention_bits[code_point] = 1;
                self.nonzero_ccc_count += 1;
            }
            if (decomposition.len == 0) continue;
            if (decomposition[0] == '<') continue;
            const offset = self.decomposition_values.items.len;
            var count: usize = 0;
            var values = std.mem.tokenizeScalar(u8, decomposition, ' ');
            while (values.next()) |value| {
                const child = try std.fmt.parseInt(u21, value, 16);
                try self.decomposition_values.append(allocator, child);
                count += 1;
            }
            if (count == 0 or count > std.math.maxInt(u8)) {
                return error.InvalidUnicodeData;
            }
            self.decomposition_offsets[code_point] = @intCast(offset);
            self.decomposition_lengths[code_point] = @intCast(count);
        }
    }

    fn crossCheckCombiningClasses(self: *Truth) !void {
        var lines = std.mem.splitScalar(u8, self.combining_class_data, '\n');
        while (lines.next()) |raw_line| {
            const line = stripComment(raw_line);
            if (line.len == 0 or line[0] == '@') continue;
            var fields = std.mem.splitScalar(u8, line, ';');
            const range = try parseRange(std.mem.trim(
                u8,
                fields.next() orelse return error.InvalidCombiningClass,
                " \t\r",
            ));
            const class = try std.fmt.parseInt(
                u8,
                std.mem.trim(
                    u8,
                    fields.next() orelse return error.InvalidCombiningClass,
                    " \t\r",
                ),
                10,
            );
            var scalar: u32 = range.start;
            while (scalar <= range.end) : (scalar += 1) {
                if (self.combining_classes[scalar] != class) {
                    return error.CombiningClassMismatch;
                }
            }
        }
    }

    fn buildSafeBeforeCertificate(self: *Truth) !void {
        for (0..scalar_count) |scalar_usize| {
            const scalar: u21 = @intCast(scalar_usize);
            if (scalar >= 0xD800 and scalar <= 0xDFFF) continue;
            const length = self.decomposition_lengths[scalar];
            if (length == 2 and self.excluded_bits[scalar] == 0) {
                const offset = self.decomposition_offsets[scalar];
                const second = self.decomposition_values.items[offset + 1];
                self.second_operand_bits[second] = 1;
            }
        }
        for (0..V_COUNT) |index| {
            self.second_operand_bits[V_BASE + index] = 1;
        }
        for (1..T_COUNT) |index| {
            self.second_operand_bits[T_BASE + index] = 1;
        }

        for (0..scalar_count) |scalar_usize| {
            const scalar: u21 = @intCast(scalar_usize);
            if (scalar >= 0xD800 and scalar <= 0xDFFF) continue;
            if (self.attention_bits[scalar] != 0) {
                self.attention_count += 1;
                continue;
            }
            const first = try self.firstFullyDecomposed(scalar, 0);
            const safe = self.combining_classes[first] == 0 and
                self.second_operand_bits[first] == 0;
            if (!safe) return error.ClearScalarWithoutSafeCut;
            self.safe_before_bits[scalar] = 1;
        }
    }

    fn firstFullyDecomposed(self: *const Truth, scalar: u21, depth: u8) !u21 {
        if (depth > 16) return error.InvalidCanonicalDecomposition;
        if (scalar >= S_BASE and scalar < S_BASE + S_COUNT) return L_BASE;
        const length = self.decomposition_lengths[scalar];
        if (length == 0) return scalar;
        const offset = self.decomposition_offsets[scalar];
        const first = self.decomposition_values.items[offset];
        return self.firstFullyDecomposed(first, depth + 1);
    }
};

/// Frozen N1 merge signatures, backed by the independent flat truth vector.
pub const Candidate = struct {
    hi: [16]u8 = @splat(0),
    lo: [16]u8 = @splat(0),
    lead_bytes: [256]u8 = @splat(0),

    pub fn init(truth: *const Truth) Candidate {
        var self: Candidate = .{};
        for (0..scalar_count) |scalar_usize| {
            if (scalar_usize >= 0xD800 and scalar_usize <= 0xDFFF) continue;
            if (truth.attention_bits[scalar_usize] == 0) continue;
            const scalar: u21 = @intCast(scalar_usize);
            var encoded: [4]u8 = undefined;
            const length = std.unicode.utf8Encode(scalar, &encoded) catch unreachable;
            std.debug.assert(length > 1);
            const lead = encoded[0];
            self.lead_bytes[lead] = 1;
        }
        for (0..256) |byte_usize| {
            if (self.lead_bytes[byte_usize] == 0) continue;
            const byte: u8 = @intCast(byte_usize);
            const high = byte >> 4;
            std.debug.assert(high >= 12);
            const bit: u8 = @as(u8, 1) << @intCast(high - 12);
            self.hi[high] = bit;
            self.lo[byte & 15] |= bit;
        }
        return self;
    }

    pub fn candidate(self: *const Candidate, byte: u8) bool {
        return (self.hi[byte >> 4] & self.lo[byte & 15]) != 0;
    }

    pub fn anyCandidate(self: *const Candidate, block: *const [16]u8) bool {
        for (block) |byte| {
            if (self.candidate(byte)) return true;
        }
        return false;
    }

    pub fn candidateMask(self: *const Candidate, block: *const [16]u8) u16 {
        var mask: u16 = 0;
        for (block, 0..) |byte, lane| {
            if (self.candidate(byte)) mask |= @as(u16, 1) << @intCast(lane);
        }
        return mask;
    }

    pub fn nextCandidate(
        self: *const Candidate,
        input: []const u8,
        from: usize,
    ) ?usize {
        if (from >= input.len) return null;
        for (input[from..], from..) |byte, offset| {
            if (self.candidate(byte)) return offset;
        }
        return null;
    }
};

const Range = struct {
    start: u21,
    end: u21,
};

fn parseRange(text: []const u8) !Range {
    if (std.mem.indexOf(u8, text, "..")) |separator| {
        const start = try std.fmt.parseInt(u21, text[0..separator], 16);
        const end = try std.fmt.parseInt(u21, text[separator + 2 ..], 16);
        if (end < start) return error.InvalidRange;
        return .{ .start = start, .end = end };
    }
    const scalar = try std.fmt.parseInt(u21, text, 16);
    return .{ .start = scalar, .end = scalar };
}

fn setRange(bits: []u8, start: u21, end: u21) void {
    std.debug.assert(start <= end);
    std.debug.assert(end < scalar_count);
    @memset(bits[start .. @as(usize, end) + 1], 1);
}

fn stripComment(raw_line: []const u8) []const u8 {
    const without_comment = if (std.mem.indexOfScalar(u8, raw_line, '#')) |comment|
        raw_line[0..comment]
    else
        raw_line;
    return std.mem.trim(u8, without_comment, " \t\r");
}

fn readUcd(allocator: std.mem.Allocator, io: std.Io, name: []const u8) ![]u8 {
    const path = try allocator.print("tools/unicode-data/{s}", .{name});
    defer allocator.free(path);
    return std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(64 * 1024 * 1024));
}

fn verifyDigests(self: *const Truth) void {
    const Expected = struct {
        data: []const u8,
        hex: *const [64]u8,
    };
    const expected = [_]Expected{
        .{
            .data = self.unicode_data,
            .hex = "2e1efc1dcb59c575eedf5ccae60f95229f706ee6d031835247d843c11d96470c",
        },
        .{
            .data = self.normalization_props,
            .hex = "71fd6a206a2c0cdd41feb6b7f656aa31091db45e9cedc926985d718397f9e488",
        },
        .{
            .data = self.normalization_test_data,
            .hex = "5019ffd530751a741900c849c0e010332f142a3612234639bd200b82138a87db",
        },
        .{
            .data = self.combining_class_data,
            .hex = "191463abfbd202703c6fd6776a92a23ac44ec65e0476a7f95aa91ca492cef29b",
        },
    };
    for (expected) |entry| {
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(entry.data, &digest, .{});
        var actual_hex: [64]u8 = undefined;
        const digits = "0123456789abcdef";
        for (digest, 0..) |byte, index| {
            actual_hex[index * 2] = digits[byte >> 4];
            actual_hex[index * 2 + 1] = digits[byte & 15];
        }
        std.debug.assert(std.mem.eql(u8, &actual_hex, entry.hex));
    }
}

pub fn appendCodePointField(
    allocator: std.mem.Allocator,
    field: []const u8,
    out: *std.ArrayList(u8),
) !void {
    var code_points = std.mem.tokenizeScalar(u8, field, ' ');
    while (code_points.next()) |text| {
        const code_point = try std.fmt.parseInt(u21, text, 16);
        if (code_point >= 0xD800 and code_point <= 0xDFFF) {
            return error.InvalidNormalizationTest;
        }
        var encoded: [4]u8 = undefined;
        const length = try std.unicode.utf8Encode(code_point, &encoded);
        try out.appendSlice(allocator, encoded[0..length]);
    }
}

test "Unicode 17 flat truth certifies every scalar and every N1 lead" {
    // The independent parser checks the complete scalar domain, not appendix
    // counts from another UCD release. Every clear scalar must provide a cut.
    const allocator = std.testing.allocator;
    var truth = try Truth.init(allocator);
    defer truth.deinit(allocator);
    const candidate = Candidate.init(&truth);
    var valid_count: usize = 0;
    for (0..scalar_count) |scalar_usize| {
        const scalar: u21 = @intCast(scalar_usize);
        if (scalar >= 0xD800 and scalar <= 0xDFFF) continue;
        valid_count += 1;
        if (truth.contains(scalar)) {
            var encoded: [4]u8 = undefined;
            const length = try std.unicode.utf8Encode(scalar, &encoded);
            try std.testing.expect(candidate.candidate(encoded[0]));
            std.debug.assert(length > 1);
            try std.testing.expect(!truth.safeBefore(scalar));
        } else {
            try std.testing.expect(truth.safeBefore(scalar));
        }
    }
    try std.testing.expectEqual(@as(usize, 1112064), valid_count);
    try std.testing.expect(truth.no_count > 0);
    try std.testing.expect(truth.maybe_count > 0);
    try std.testing.expect(truth.nonzero_ccc_count > 0);
    try std.testing.expect(truth.attention_count > 0);
    for (0..256) |byte_usize| {
        const byte: u8 = @intCast(byte_usize);
        try std.testing.expectEqual(candidate.lead_bytes[byte] != 0, candidate.candidate(byte));
        var block: [16]u8 = @splat(0);
        block[byte & 15] = byte;
        const mask = candidate.candidateMask(&block);
        try std.testing.expectEqual(candidate.candidate(byte), mask != 0);
        try std.testing.expectEqual(mask != 0, candidate.anyCandidate(&block));
    }
}

test "N1 collisions are confirmed by N2 without changing false-positive semantics" {
    const allocator = std.testing.allocator;
    var truth = try Truth.init(allocator);
    defer truth.deinit(allocator);
    const candidate = Candidate.init(&truth);
    for ([_]u21{ 0x2713, 0x1F600 }) |scalar| {
        var encoded: [4]u8 = undefined;
        _ = try std.unicode.utf8Encode(scalar, &encoded);
        try std.testing.expect(candidate.candidate(encoded[0]));
        try std.testing.expect(!truth.contains(scalar));
        try std.testing.expect(truth.safeBefore(scalar));
    }
    try std.testing.expect(truth.contains(0x0301));
    try std.testing.expect(!truth.safeBefore(0x0301));
}
