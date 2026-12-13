const std = @import("std");
const tables = @import("nfd_tables.zig");
const utf8 = @import("utf8.zig");

const HangulDecomposition = struct {
    values: [3]u21,
    len: u8,
};

/// Counts code points entering decomposition, including recursive children.
/// Direct ASCII input runs bypass decomposition and therefore are not counted.
pub const Stats = struct {
    ascii_code_point_count: u64 = 0,
    non_ascii_code_point_count: u64 = 0,
};

/// Appends NFD using the Unicode 9.0.0 tables pinned by the BERT oracle's
/// unicode-normalization-alignments 0.1.12 dependency.
pub fn nfd(
    allocator: std.mem.Allocator,
    text: []const u8,
    out: *std.ArrayList(u8),
) !void {
    return nfdImpl(allocator, text, out, false, undefined);
}

/// Appends NFD and accumulates decomposition diagnostics without allocating.
pub fn nfdWithStats(
    allocator: std.mem.Allocator,
    text: []const u8,
    out: *std.ArrayList(u8),
    stats: *Stats,
) !void {
    return nfdImpl(allocator, text, out, true, stats);
}

fn nfdImpl(
    allocator: std.mem.Allocator,
    text: []const u8,
    out: *std.ArrayList(u8),
    comptime profile: bool,
    stats: *Stats,
) !void {
    if (isAscii(text)) {
        try out.appendSlice(allocator, text);
        return;
    }

    var decomposed: std.ArrayList(u21) = .empty;
    defer decomposed.deinit(allocator);
    var index: usize = 0;
    while (index < text.len) {
        if (text[index] < 0x80) {
            const run_start = index;
            while (index < text.len) : (index += 1) {
                if (text[index] >= 0x80) break;
            }
            const ascii_run = text[run_start..index];
            try decomposed.ensureUnusedCapacity(allocator, ascii_run.len);
            const output_start = decomposed.items.len;
            decomposed.items.len += ascii_run.len;
            for (decomposed.items[output_start..], ascii_run) |*target, byte| {
                target.* = byte;
            }
            continue;
        }

        const decoded = try utf8.decodeAt(text, index);
        index += decoded.len;
        try appendDecomposed(
            allocator,
            decoded.code_point,
            &decomposed,
            0,
            profile,
            stats,
        );
    }

    for (decomposed.items) |code_point| {
        try utf8.append(allocator, code_point, out);
    }
}

fn appendDecomposed(
    allocator: std.mem.Allocator,
    code_point: u21,
    out: *std.ArrayList(u21),
    depth: u8,
    comptime profile: bool,
    stats: *Stats,
) !void {
    if (code_point < 0x80) {
        if (profile) stats.ascii_code_point_count += 1;
        try out.append(allocator, code_point);
        return;
    }
    if (profile) stats.non_ascii_code_point_count += 1;

    if (decomposeHangul(code_point)) |hangul| {
        var index: usize = 0;
        while (index < hangul.len) : (index += 1) {
            try appendOrdered(allocator, hangul.values[index], out);
        }
        return;
    }

    if (tables.canonicalDecomposition(code_point)) |mapping| {
        // Recursive expansion is bounded by the complete Unicode 9 table.
        std.debug.assert(depth < tables.max_canonical_decomposition_depth);
        for (mapping) |child| {
            try appendDecomposed(allocator, child, out, depth + 1, profile, stats);
        }
        return;
    }
    try appendOrdered(allocator, code_point, out);
}

/// Emits the recursively decomposed leaves of one scalar without allocating or
/// performing canonical ordering. The caller owns ordering so a streaming
/// normalizer can project removed marks before sorting the retained sequence.
pub fn decomposeScalar(context: anytype, code_point: u21) anyerror!void {
    return decomposeScalarImpl(context, code_point, 0, false, undefined);
}

fn decomposeScalarImpl(
    context: anytype,
    code_point: u21,
    depth: u8,
    comptime profile: bool,
    stats: *Stats,
) anyerror!void {
    if (code_point < 0x80) {
        if (profile) stats.ascii_code_point_count += 1;
        try context.onDecomposedScalar(code_point);
        return;
    }
    if (profile) stats.non_ascii_code_point_count += 1;

    if (decomposeHangul(code_point)) |hangul| {
        var index: usize = 0;
        while (index < hangul.len) : (index += 1) {
            try context.onDecomposedScalar(hangul.values[index]);
        }
        return;
    }

    if (tables.canonicalDecomposition(code_point)) |mapping| {
        // Recursive expansion is bounded by the complete Unicode 9 table.
        std.debug.assert(depth < tables.max_canonical_decomposition_depth);
        for (mapping) |child| {
            try decomposeScalarImpl(context, child, depth + 1, profile, stats);
        }
        return;
    }
    try context.onDecomposedScalar(code_point);
}

fn appendOrdered(
    allocator: std.mem.Allocator,
    code_point: u21,
    out: *std.ArrayList(u21),
) !void {
    const combining_class = tables.combiningClass(code_point);
    try out.append(allocator, code_point);
    if (combining_class == 0) return;

    var target_index = out.items.len - 1;
    while (target_index > 0) {
        const previous_class = tables.combiningClass(out.items[target_index - 1]);
        if (previous_class <= combining_class) break;
        out.items[target_index] = out.items[target_index - 1];
        target_index -= 1;
    }
    out.items[target_index] = code_point;
}

fn decomposeHangul(code_point: u21) ?HangulDecomposition {
    if (code_point < tables.S_BASE) return null;
    if (code_point >= tables.S_BASE + tables.S_COUNT) return null;

    const syllable_index = @as(u32, code_point) - tables.S_BASE;
    const trailing_index = syllable_index % tables.T_COUNT;
    var result = HangulDecomposition{
        .values = undefined,
        .len = if (trailing_index == 0) 2 else 3,
    };
    result.values[0] = @intCast(tables.L_BASE + syllable_index / tables.N_COUNT);
    result.values[1] = @intCast(
        tables.V_BASE + (syllable_index % tables.N_COUNT) / tables.T_COUNT,
    );
    if (trailing_index != 0) {
        result.values[2] = @intCast(tables.T_BASE + trailing_index);
    }
    return result;
}

fn isAscii(text: []const u8) bool {
    for (text) |byte| {
        if (byte >= 0x80) return false;
    }
    return true;
}

test "NFD recursively decomposes and orders combining marks" {
    // These vectors exercise recursive mappings, canonical ordering, and Hangul.
    const allocator = std.testing.allocator;
    var actual: std.ArrayList(u8) = .empty;
    defer actual.deinit(allocator);
    try nfd(allocator, "\u{01FA}", &actual);
    try std.testing.expectEqualStrings("A\u{030A}\u{0301}", actual.items);

    actual.clearRetainingCapacity();
    try nfd(allocator, "a\u{0315}\u{0300}", &actual);
    try std.testing.expectEqualStrings("a\u{0300}\u{0315}", actual.items);

    actual.clearRetainingCapacity();
    try nfd(allocator, "\u{AC01}", &actual);
    try std.testing.expectEqualStrings("\u{1100}\u{1161}\u{11A8}", actual.items);
}

test "NFD does not apply post-Unicode-9 decompositions" {
    // U+105C9 gained a canonical mapping in a later UCD. The oracle's Unicode 9
    // dependency leaves it unchanged, so a newer shared NFD table would be wrong.
    const allocator = std.testing.allocator;
    var actual: std.ArrayList(u8) = .empty;
    defer actual.deinit(allocator);
    try nfd(allocator, "\u{105C9}", &actual);
    try std.testing.expectEqualStrings("\u{105C9}", actual.items);
}
