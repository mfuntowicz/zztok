//! Strict, deterministic Unicode 17 NFC experiment data construction.
//!
//! This module deliberately keeps the parsed flat truth independent of the
//! compressed page representation. The command-line generator renders both and
//! then re-derives the lookup tables from the flat truth before writing them.

const std = @import("std");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const unicode_version = "17.0.0";
pub const code_point_count: u32 = 0x110000;
pub const code_point_max: u21 = 0x10FFFF;
pub const valid_scalar_count: u32 = 0x110000 - 0x800;
pub const surrogate_start: u21 = 0xD800;
pub const surrogate_end: u21 = 0xDFFF;

pub const unicode_data_sha256 = "2e1efc1dcb59c575eedf5ccae60f95229f706ee6d031835247d843c11d96470c";
pub const normalization_props_sha256 = "71fd6a206a2c0cdd41feb6b7f656aa31091db45e9cedc926985d718397f9e488";
pub const normalization_test_sha256 = "5019ffd530751a741900c849c0e010332f142a3612234639bd200b82138a87db";
pub const combining_class_sha256 = "191463abfbd202703c6fd6776a92a23ac44ec65e0476a7f95aa91ca492cef29b";

pub const L_BASE: u21 = 0x1100;
pub const V_BASE: u21 = 0x1161;
pub const T_BASE: u21 = 0x11A7;
pub const S_BASE: u21 = 0xAC00;
pub const L_COUNT: u32 = 19;
pub const V_COUNT: u32 = 21;
pub const T_COUNT: u32 = 28;
pub const N_COUNT: u32 = V_COUNT * T_COUNT;
pub const S_COUNT: u32 = L_COUNT * N_COUNT;

pub const QuickCheck = enum(u8) {
    yes,
    no,
    maybe,
};

pub const Inputs = struct {
    unicode_data: []const u8,
    normalization_props: []const u8,
    normalization_test: []const u8,
    combining_class: []const u8,
};

pub const CanonicalDecomposition = struct {
    code_point: u21,
    values: [2]u21,
    length: u8,
};

pub const CombiningClass = struct {
    code_point: u21,
    value: u8,
};

pub const QuickCheckRecord = struct {
    code_point: u21,
    value: QuickCheck,
};

pub const Counts = struct {
    no: u32 = 0,
    maybe: u32 = 0,
    nonzero_ccc: u32 = 0,
    attention: u32 = 0,
    leads: u32 = 0,
    valid_scalars: u32 = valid_scalar_count,
    surrogate_code_points: u32 = 0x800,
    canonical_decompositions: u32 = 0,
    composition_exclusions: u32 = 0,
    safe_before_violations: u32 = 0,
};

pub const Data = struct {
    arena: std.heap.ArenaAllocator,
    quick_check: []QuickCheck,
    combining_classes: []u8,
    assigned: []bool,
    attention: []bool,
    safe_before: []bool,
    boundary_attention: []bool,
    second_operands: []bool,
    exclusions: []bool,
    decompositions: []const CanonicalDecomposition,
    lead_set: [256]bool,
    boundary_lead_set: [256]bool,
    hi: [16]u8,
    lo: [16]u8,
    boundary_hi: [16]u8,
    boundary_lo: [16]u8,
    counts: Counts,

    pub fn deinit(self: *Data) void {
        self.arena.deinit();
    }

    pub fn isValidScalar(scalar: u32) bool {
        if (scalar > code_point_max) return false;
        return scalar < surrogate_start or scalar > surrogate_end;
    }

    pub fn canonicalDecomposition(self: *const Data, scalar: u21) ?CanonicalDecomposition {
        var lower: usize = 0;
        var upper: usize = self.decompositions.len;
        while (lower < upper) {
            const middle = lower + (upper - lower) / 2;
            const candidate = self.decompositions[middle];
            if (candidate.code_point < scalar) {
                lower = middle + 1;
            } else {
                upper = middle;
            }
        }
        if (lower == self.decompositions.len) return null;
        const result = self.decompositions[lower];
        if (result.code_point != scalar) return null;
        return result;
    }

    pub fn firstDecomposedScalar(self: *const Data, scalar: u21) !u21 {
        var current = scalar;
        var depth: u8 = 0;
        while (depth < 16) : (depth += 1) {
            if (current >= S_BASE and current < S_BASE + S_COUNT) return L_BASE;
            const mapping = self.canonicalDecomposition(current) orelse return current;
            std.debug.assert(mapping.length > 0);
            current = mapping.values[0];
        }
        return error.DecompositionCycle;
    }

    /// The certified cut predicate includes the N2-clear requirement. When the
    /// sufficient UCD conditions fail, this scalar is conservatively not a cut.
    pub fn safeBefore(self: *const Data, scalar: u21) bool {
        std.debug.assert(isValidScalar(scalar));
        return self.safe_before[scalar];
    }
};

const PendingRange = struct {
    start_cp: u21,
    combining_class: u8,
};

const CodePointRange = struct {
    start_cp: u21,
    end_cp: u21,
};

pub fn verifyInputDigests(inputs: Inputs) !void {
    try verifyDigest(inputs.unicode_data, unicode_data_sha256);
    try verifyDigest(inputs.normalization_props, normalization_props_sha256);
    try verifyDigest(inputs.normalization_test, normalization_test_sha256);
    try verifyDigest(inputs.combining_class, combining_class_sha256);
}

fn verifyDigest(text: []const u8, expected_hex: []const u8) !void {
    var digest: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(text, &digest, .{});
    const actual_hex = std.fmt.bytesToHex(digest, .lower);
    if (!std.mem.eql(u8, expected_hex, &actual_hex)) return error.DigestMismatch;
}

pub fn parse(gpa: Allocator, inputs: Inputs) !Data {
    try verifyInputDigests(inputs);

    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const allocator = arena.allocator();

    const quick_check = try allocator.alloc(QuickCheck, code_point_count);
    @memset(quick_check, .yes);
    const combining_classes = try allocator.alloc(u8, code_point_count);
    @memset(combining_classes, 0);
    const assigned = try allocator.alloc(bool, code_point_count);
    @memset(assigned, false);
    const exclusions = try allocator.alloc(bool, code_point_count);
    @memset(exclusions, false);

    var decompositions: ArrayList(CanonicalDecomposition) = .empty;
    try parseUnicodeData(
        allocator,
        inputs.unicode_data,
        quick_check,
        combining_classes,
        assigned,
        &decompositions,
    );
    try parseNormalizationProps(inputs.normalization_props, quick_check, exclusions);

    const independent_ccc = try allocator.alloc(u8, code_point_count);
    @memset(independent_ccc, 0);
    try parseDerivedCombiningClass(inputs.combining_class, independent_ccc);
    for (combining_classes, independent_ccc, 0..) |left, right, scalar| {
        if (scalar >= surrogate_start and scalar <= surrogate_end) continue;
        if (left != right) return error.CombiningClassMismatch;
    }

    const attention = try allocator.alloc(bool, code_point_count);
    @memset(attention, false);
    var counts: Counts = .{
        .canonical_decompositions = @intCast(decompositions.items.len),
    };
    for (exclusions) |excluded| {
        if (excluded) counts.composition_exclusions += 1;
    }
    for (0..code_point_count) |scalar| {
        if (!Data.isValidScalar(@intCast(scalar))) continue;
        if (quick_check[scalar] == .no) counts.no += 1;
        if (quick_check[scalar] == .maybe) counts.maybe += 1;
        if (combining_classes[scalar] != 0) counts.nonzero_ccc += 1;
        attention[scalar] = quick_check[scalar] != .yes or combining_classes[scalar] != 0;
        if (attention[scalar]) counts.attention += 1;
    }

    const second_operands = try allocator.alloc(bool, code_point_count);
    @memset(second_operands, false);
    for (decompositions.items) |mapping| {
        if (mapping.length == 2 and !exclusions[mapping.code_point]) {
            second_operands[mapping.values[1]] = true;
        }
    }
    markRange(second_operands, V_BASE, V_BASE + V_COUNT - 1);
    markRange(second_operands, T_BASE + 1, T_BASE + T_COUNT - 1);

    const safe_before = try allocator.alloc(bool, code_point_count);
    @memset(safe_before, false);
    const boundary_attention = try allocator.alloc(bool, code_point_count);
    @memset(boundary_attention, false);
    for (0..code_point_count) |scalar| {
        if (!Data.isValidScalar(@intCast(scalar))) continue;
        if (!attention[scalar]) {
            const first = try firstDecomposedScalarSlices(
                decompositions.items,
                @intCast(scalar),
            );
            safe_before[scalar] = combining_classes[first] == 0 and !second_operands[first];
            if (!safe_before[scalar]) counts.safe_before_violations += 1;
        }
        boundary_attention[scalar] = attention[scalar] or !safe_before[scalar];
    }

    const lead_set = makeLeadSet(attention);
    const boundary_lead_set = makeLeadSet(boundary_attention);
    counts.leads = countLeads(lead_set);
    const nibbles = try makeNibbles(lead_set);
    const boundary_nibbles = try makeNibbles(boundary_lead_set);

    var result: Data = .{
        .arena = arena,
        .quick_check = quick_check,
        .combining_classes = combining_classes,
        .assigned = assigned,
        .attention = attention,
        .safe_before = safe_before,
        .boundary_attention = boundary_attention,
        .second_operands = second_operands,
        .exclusions = exclusions,
        .decompositions = decompositions.items,
        .lead_set = lead_set,
        .boundary_lead_set = boundary_lead_set,
        .hi = nibbles.hi,
        .lo = nibbles.lo,
        .boundary_hi = boundary_nibbles.hi,
        .boundary_lo = boundary_nibbles.lo,
        .counts = counts,
    };
    try verifyFromFlat(&result);
    return result;
}

fn markRange(bits: []bool, start_cp: u21, end_cp: u21) void {
    var scalar: u32 = start_cp;
    while (scalar <= end_cp) : (scalar += 1) bits[scalar] = true;
}

fn firstDecomposedScalarSlices(
    mappings: []const CanonicalDecomposition,
    scalar: u21,
) !u21 {
    var current = scalar;
    var depth: u8 = 0;
    while (depth < 16) : (depth += 1) {
        if (current >= S_BASE and current < S_BASE + S_COUNT) return L_BASE;
        const mapping = findDecomposition(mappings, current) orelse return current;
        current = mapping.values[0];
    }
    return error.DecompositionCycle;
}

fn findDecomposition(
    mappings: []const CanonicalDecomposition,
    scalar: u21,
) ?CanonicalDecomposition {
    var lower: usize = 0;
    var upper: usize = mappings.len;
    while (lower < upper) {
        const middle = lower + (upper - lower) / 2;
        const candidate = mappings[middle];
        if (candidate.code_point < scalar) {
            lower = middle + 1;
        } else {
            upper = middle;
        }
    }
    if (lower == mappings.len) return null;
    const result = mappings[lower];
    return if (result.code_point == scalar) result else null;
}

fn parseUnicodeData(
    allocator: Allocator,
    text: []const u8,
    quick_check: []QuickCheck,
    combining_classes: []u8,
    assigned: []bool,
    decompositions: *ArrayList(CanonicalDecomposition),
) !void {
    _ = quick_check;
    var pending_range: ?PendingRange = null;
    var previous_cp: u32 = 0;
    var have_previous = false;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = dataLine(raw_line);
        if (line.len == 0) continue;
        var fields: [15][]const u8 = undefined;
        var field_iterator = std.mem.splitScalar(u8, line, ';');
        for (&fields) |*field| field.* = field_iterator.next() orelse return error.InvalidUcd;
        if (field_iterator.next() != null) return error.InvalidUcd;

        const scalar = try parseCodePoint(fields[0]);
        if (have_previous and scalar <= previous_cp) return error.InvalidUcdOrdering;
        previous_cp = scalar;
        have_previous = true;
        const name = fields[1];
        const combining_class = try std.fmt.parseInt(u8, fields[3], 10);
        const decomposition_field = fields[5];

        if (std.mem.endsWith(u8, name, ", First>")) {
            if (pending_range != null) return error.InvalidUcdRange;
            if (decomposition_field.len != 0) return error.InvalidUcdRange;
            pending_range = .{ .start_cp = scalar, .combining_class = combining_class };
            continue;
        }
        if (std.mem.endsWith(u8, name, ", Last>")) {
            const first = pending_range orelse return error.InvalidUcdRange;
            if (first.combining_class != combining_class) return error.InvalidUcdRange;
            if (decomposition_field.len != 0) return error.InvalidUcdRange;
            if (scalar <= first.start_cp) return error.InvalidUcdRange;
            try assignUnicodeRange(
                combining_classes,
                assigned,
                first.start_cp,
                scalar,
                combining_class,
            );
            pending_range = null;
            continue;
        }
        if (pending_range != null) return error.InvalidUcdRange;
        try assignUnicodeRange(combining_classes, assigned, scalar, scalar, combining_class);

        if (!Data.isValidScalar(scalar)) continue;
        if (decomposition_field.len == 0 or decomposition_field[0] == '<') continue;
        var mapping: CanonicalDecomposition = .{
            .code_point = scalar,
            .values = @splat(0),
            .length = 0,
        };
        var values = std.mem.tokenizeAny(u8, decomposition_field, " \t");
        while (values.next()) |value| {
            if (mapping.length == mapping.values.len) return error.InvalidCanonicalDecomposition;
            const child = try parseCodePoint(value);
            if (!Data.isValidScalar(child)) return error.InvalidCanonicalDecomposition;
            mapping.values[mapping.length] = child;
            mapping.length += 1;
        }
        if (mapping.length == 0) return error.InvalidCanonicalDecomposition;
        try decompositions.append(allocator, mapping);
    }
    if (!have_previous or pending_range != null) return error.InvalidUcd;
}

fn assignUnicodeRange(
    combining_classes: []u8,
    assigned: []bool,
    start_cp: u21,
    end_cp: u21,
    combining_class: u8,
) !void {
    if (start_cp > end_cp) return error.InvalidUcdRange;
    var scalar: u32 = start_cp;
    while (scalar <= end_cp) : (scalar += 1) {
        if (!Data.isValidScalar(scalar)) continue;
        combining_classes[scalar] = combining_class;
        assigned[scalar] = true;
    }
}

fn parseNormalizationProps(
    text: []const u8,
    quick_check: []QuickCheck,
    exclusions: []bool,
) !void {
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = dataLine(raw_line);
        if (line.len == 0) continue;
        var fields = std.mem.splitScalar(u8, line, ';');
        const range = try parseCodePointRange(std.mem.trim(
            u8,
            fields.next() orelse return error.InvalidNormalizationProperties,
            " \t",
        ));
        const property = std.mem.trim(
            u8,
            fields.next() orelse return error.InvalidNormalizationProperties,
            " \t",
        );
        if (std.mem.eql(u8, property, "NFC_QC")) {
            const value_text = std.mem.trim(
                u8,
                fields.next() orelse return error.InvalidNormalizationProperties,
                " \t",
            );
            const value: QuickCheck = if (std.mem.eql(u8, value_text, "N"))
                .no
            else if (std.mem.eql(u8, value_text, "M"))
                .maybe
            else if (std.mem.eql(u8, value_text, "Y"))
                .yes
            else
                return error.UnknownQuickCheckValue;
            try assignPropertyRangeQuickCheck(quick_check, range, value);
        } else if (std.mem.eql(u8, property, "Full_Composition_Exclusion")) {
            try assignPropertyRangeExclusion(exclusions, range);
        }
    }
}

fn assignPropertyRangeQuickCheck(
    quick_check: []QuickCheck,
    range: CodePointRange,
    value: QuickCheck,
) !void {
    var scalar: u32 = range.start_cp;
    while (scalar <= range.end_cp) : (scalar += 1) {
        if (Data.isValidScalar(scalar)) quick_check[scalar] = value;
    }
}

fn assignPropertyRangeExclusion(exclusions: []bool, range: CodePointRange) !void {
    var scalar: u32 = range.start_cp;
    while (scalar <= range.end_cp) : (scalar += 1) {
        if (Data.isValidScalar(scalar)) exclusions[scalar] = true;
    }
}

fn parseDerivedCombiningClass(text: []const u8, combining_classes: []u8) !void {
    var saw_record = false;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = dataLine(raw_line);
        if (line.len == 0) continue;
        var fields = std.mem.splitScalar(u8, line, ';');
        const range = try parseCodePointRange(std.mem.trim(
            u8,
            fields.next() orelse return error.InvalidCombiningClass,
            " \t",
        ));
        const value_text = std.mem.trim(
            u8,
            fields.next() orelse return error.InvalidCombiningClass,
            " \t",
        );
        const value = std.fmt.parseInt(u8, value_text, 10) catch {
            return error.UnknownCombiningClassValue;
        };
        var scalar: u32 = range.start_cp;
        while (scalar <= range.end_cp) : (scalar += 1) {
            if (Data.isValidScalar(scalar)) combining_classes[scalar] = value;
        }
        saw_record = true;
    }
    if (!saw_record) return error.InvalidCombiningClass;
}

fn makeLeadSet(attention: []const bool) [256]bool {
    var result: [256]bool = @splat(false);
    for (0..code_point_count) |scalar| {
        if (!Data.isValidScalar(@intCast(scalar))) continue;
        if (!attention[scalar]) continue;
        const first = firstUtf8Byte(@intCast(scalar));
        result[first] = true;
    }
    return result;
}

fn countLeads(lead_set: [256]bool) u32 {
    var count: u32 = 0;
    for (lead_set) |present| {
        if (present) count += 1;
    }
    return count;
}

const Nibbles = struct { hi: [16]u8, lo: [16]u8 };

fn makeNibbles(lead_set: [256]bool) !Nibbles {
    var result: Nibbles = .{ .hi = @splat(0), .lo = @splat(0) };
    for (0..256) |byte| {
        if (!lead_set[byte]) continue;
        if (byte < 0xC0 or byte >= 0xF5) return error.UnrepresentableLeadSet;
        const high: u4 = @intCast(byte >> 4);
        const bit: u8 = @as(u8, 1) << @intCast(high - 12);
        result.hi[high] |= bit;
        result.lo[byte & 15] |= bit;
    }
    for (0..256) |byte| {
        const actual = result.hi[byte >> 4] & result.lo[byte & 15] != 0;
        if (actual != lead_set[byte]) return error.NibbleConstructionMismatch;
    }
    return result;
}

pub fn firstUtf8Byte(scalar: u21) u8 {
    std.debug.assert(Data.isValidScalar(scalar));
    if (scalar < 0x80) return @intCast(scalar);
    if (scalar < 0x800) return @intCast(0xC0 | (scalar >> 6));
    if (scalar < 0x10000) return @intCast(0xE0 | (scalar >> 12));
    return @intCast(0xF0 | (scalar >> 18));
}

pub fn verifyFromFlat(data: *const Data) !void {
    var checked: u32 = 0;
    var surrogates: u32 = 0;
    for (0..code_point_count) |scalar| {
        if (!Data.isValidScalar(@intCast(scalar))) {
            if (data.attention[scalar]) return error.SurrogateAttention;
            surrogates += 1;
            continue;
        }
        checked += 1;
        const expected = data.quick_check[scalar] != .yes or data.combining_classes[scalar] != 0;
        if (data.attention[scalar] != expected) return error.FlatTruthMismatch;
        if (expected and !data.lead_set[firstUtf8Byte(@intCast(scalar))]) {
            return error.MissedAttentionLead;
        }
        if (!expected and !data.safe_before[scalar]) {
            // A stricter boundary is permitted, but it must be marked as boundary work.
            if (!data.boundary_attention[scalar]) return error.BoundaryTruthMismatch;
        }
    }
    if (checked != valid_scalar_count or surrogates != 0x800) return error.ScalarDomainMismatch;
    for (0..256) |byte| {
        const candidate = data.hi[byte >> 4] & data.lo[byte & 15] != 0;
        if (candidate != data.lead_set[byte]) return error.NibbleVerificationMismatch;
    }
}

fn dataLine(raw_line: []const u8) []const u8 {
    const content = if (std.mem.indexOfScalar(u8, raw_line, '#')) |comment|
        raw_line[0..comment]
    else
        raw_line;
    return std.mem.trim(u8, content, " \t\r");
}

fn parseCodePoint(text: []const u8) !u21 {
    if (text.len == 0) return error.InvalidCodePoint;
    const scalar = std.fmt.parseInt(u21, text, 16) catch return error.InvalidCodePoint;
    if (scalar > code_point_max) return error.InvalidCodePoint;
    return scalar;
}

fn parseCodePointRange(text: []const u8) !CodePointRange {
    if (std.mem.indexOf(u8, text, "..")) |separator| {
        if (std.mem.indexOf(u8, text[separator + 2 ..], "..") != null) {
            return error.InvalidCodePointRange;
        }
        const range: CodePointRange = .{
            .start_cp = try parseCodePoint(text[0..separator]),
            .end_cp = try parseCodePoint(text[separator + 2 ..]),
        };
        if (range.start_cp > range.end_cp) return error.InvalidCodePointRange;
        return range;
    }
    const scalar = try parseCodePoint(text);
    return .{ .start_cp = scalar, .end_cp = scalar };
}

test "UCD parser rejects unknown values and skips surrogate records" {
    const allocator = std.testing.allocator;
    const quick_check = try allocator.alloc(QuickCheck, code_point_count);
    defer allocator.free(quick_check);
    @memset(quick_check, .yes);
    const exclusions = try allocator.alloc(bool, code_point_count);
    defer allocator.free(exclusions);
    @memset(exclusions, false);

    try std.testing.expectError(
        error.UnknownQuickCheckValue,
        parseNormalizationProps("0300; NFC_QC; unknown\n", quick_check, exclusions),
    );
    try parseNormalizationProps("D800..DFFF; NFC_QC; N\n", quick_check, exclusions);
    for (0xD800..0xE000) |scalar| try std.testing.expectEqual(QuickCheck.yes, quick_check[scalar]);
    try std.testing.expectError(
        error.InvalidCodePointRange,
        parseNormalizationProps("0301..0300; NFC_QC; N\n", quick_check, exclusions),
    );

    const combining_classes = try allocator.alloc(u8, code_point_count);
    defer allocator.free(combining_classes);
    @memset(combining_classes, 0);
    try std.testing.expectError(
        error.UnknownCombiningClassValue,
        parseDerivedCombiningClass("0300; Not_A_Class\n", combining_classes),
    );
}

test "flat scalar domain excludes exactly the surrogate gap" {
    var valid: u32 = 0;
    var surrogates: u32 = 0;
    for (0..code_point_count) |scalar| {
        if (Data.isValidScalar(@intCast(scalar))) {
            valid += 1;
        } else {
            surrogates += 1;
        }
    }
    try std.testing.expectEqual(valid_scalar_count, valid);
    try std.testing.expectEqual(@as(u32, 0x800), surrogates);
    try std.testing.expect(!Data.isValidScalar(0x110000));
}
