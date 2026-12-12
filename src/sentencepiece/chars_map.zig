const std = @import("std");
const grapheme = @import("grapheme.zig");

const Match = struct {
    byte_length: usize,
    value: u32,
};

pub const CharsMap = struct {
    units: []const u32,
    table: []const u8,
    allocator: std.mem.Allocator,

    pub fn parse(allocator: std.mem.Allocator, encoded: []const u8) !CharsMap {
        const decoded_len = std.base64.standard.Decoder.calcSizeForSlice(encoded) catch {
            return error.InvalidCharsMap;
        };
        const decoded = try allocator.alloc(u8, decoded_len);
        defer allocator.free(decoded);
        std.base64.standard.Decoder.decode(decoded, encoded) catch {
            return error.InvalidCharsMap;
        };
        if (decoded.len < 8) return error.InvalidCharsMap;

        const trie_bytes = std.mem.readInt(u32, decoded[0..4], .little);
        if (trie_bytes == 0) return error.InvalidCharsMap;
        if (trie_bytes % 4 != 0) return error.InvalidCharsMap;
        if (trie_bytes > decoded.len - 4) return error.InvalidCharsMap;

        const unit_count = trie_bytes / 4;
        const units = try allocator.alloc(u32, unit_count);
        errdefer allocator.free(units);
        for (units, 0..) |*unit, unit_index| {
            const offset = 4 + unit_index * 4;
            unit.* = std.mem.readInt(u32, decoded[offset..][0..4], .little);
        }

        const table_bytes = decoded[4 + trie_bytes ..];
        if (!std.unicode.utf8ValidateSlice(table_bytes)) return error.InvalidCharsMap;
        const table = try allocator.dupe(u8, table_bytes);
        return .{
            .units = units,
            .table = table,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *CharsMap) void {
        self.allocator.free(self.table);
        self.allocator.free(self.units);
        self.* = undefined;
    }

    fn unitAt(self: *const CharsMap, index: u32) !u32 {
        if (index >= self.units.len) return error.InvalidCharsMap;
        return self.units[index];
    }

    fn unitOffset(unit: u32) !u32 {
        const extended = (unit & 0x200) != 0;
        const shift: u6 = if (extended) 8 else 0;
        const offset = @as(u64, unit >> 10) << shift;
        if (offset > std.math.maxInt(u32)) return error.InvalidCharsMap;
        return @intCast(offset);
    }

    /// Darts common-prefix search returns matches in increasing byte length.
    /// Returning immediately at the first leaf therefore implements the
    /// oracle's `max_num_results=1` behavior, including partial grapheme keys.
    fn firstPrefix(self: *const CharsMap, bytes: []const u8) !?Match {
        if (self.units.len == 0) return error.InvalidCharsMap;
        var state = try unitOffset(try self.unitAt(0));
        for (bytes, 0..) |byte, byte_index| {
            state ^= @as(u32, byte);
            const unit = try self.unitAt(state);
            if ((unit & 0x800000ff) != byte) return null;
            state ^= try unitOffset(unit);
            if ((unit & 0x100) != 0) {
                const leaf = try self.unitAt(state);
                return .{
                    .byte_length = byte_index + 1,
                    .value = leaf & 0x7fffffff,
                };
            }
        }
        return null;
    }

    fn replacement(self: *const CharsMap, value: u32) ![]const u8 {
        if (value >= self.table.len) return error.InvalidCharsMap;
        const suffix = self.table[value..];
        const end = std.mem.indexOfScalar(u8, suffix, 0) orelse {
            return error.InvalidCharsMap;
        };
        return suffix[0..end];
    }

    fn appendScalar(
        self: *const CharsMap,
        allocator: std.mem.Allocator,
        scalar: []const u8,
        out: *std.ArrayList(u8),
    ) !void {
        if (try self.firstPrefix(scalar)) |match| {
            const mapped = try self.replacement(match.value);
            try out.appendSlice(allocator, mapped);
        } else {
            try out.appendSlice(allocator, scalar);
        }
    }

    /// Applies the embedded map with unicode-segmentation's extended grapheme
    /// boundaries. A short-cluster prefix match replaces the whole cluster;
    /// otherwise each scalar is transformed independently.
    pub fn normalize(
        self: *const CharsMap,
        allocator: std.mem.Allocator,
        text: []const u8,
        out: *std.ArrayList(u8),
    ) !void {
        if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;
        var cluster_start: usize = 0;
        while (cluster_start < text.len) {
            const cluster_end = try grapheme.nextEnd(text, cluster_start);
            const cluster = text[cluster_start..cluster_end];
            if (cluster.len < 6) {
                if (try self.firstPrefix(cluster)) |match| {
                    std.debug.assert(match.byte_length <= cluster.len);
                    const mapped = try self.replacement(match.value);
                    try out.appendSlice(allocator, mapped);
                    cluster_start = cluster_end;
                    continue;
                }
            }

            var scalar_start = cluster_start;
            while (scalar_start < cluster_end) {
                const scalar_len = std.unicode.utf8ByteSequenceLength(text[scalar_start]) catch {
                    return error.InvalidUtf8;
                };
                const scalar_end = scalar_start + scalar_len;
                std.debug.assert(scalar_end <= cluster_end);
                try self.appendScalar(
                    allocator,
                    text[scalar_start..scalar_end],
                    out,
                );
                scalar_start = scalar_end;
            }
            cluster_start = cluster_end;
        }
    }
};

fn putUnit(blob: []u8, index: usize, value: u32) void {
    const offset = 4 + index * 4;
    std.mem.writeInt(u32, blob[offset..][0..4], value, .little);
}

test "Darts parser reads little-endian units and NUL-terminated replacements" {
    // This hand-built trie maps ASCII x to y. Root and transition offsets use
    // XOR exactly as Darts 0.32 does, so an incorrect linear offset fails.
    var blob: [4 + 128 * 4 + 2]u8 = @splat(0);
    std.mem.writeInt(u32, blob[0..4], 128 * 4, .little);
    putUnit(&blob, 0, 32 << 10);
    putUnit(&blob, 32 ^ 'x', (8 << 10) | 0x100 | 'x');
    putUnit(&blob, (32 ^ 'x') ^ 8, 0);
    blob[blob.len - 2] = 'y';

    const encoded_len = std.base64.standard.Encoder.calcSize(blob.len);
    const encoded = try std.testing.allocator.alloc(u8, encoded_len);
    defer std.testing.allocator.free(encoded);
    _ = std.base64.standard.Encoder.encode(encoded, &blob);

    var map = try CharsMap.parse(std.testing.allocator, encoded);
    defer map.deinit();
    var normalized: std.ArrayList(u8) = .empty;
    defer normalized.deinit(std.testing.allocator);
    try map.normalize(std.testing.allocator, "x", &normalized);
    try std.testing.expectEqualStrings("y", normalized.items);
}

test "chars-map parser rejects malformed lengths and tables" {
    // Fail-closed parsing is tested independently of the much larger fixture.
    try std.testing.expectError(
        error.InvalidCharsMap,
        CharsMap.parse(std.testing.allocator, "not base64"),
    );
    var short: [8]u8 = @splat(0);
    var encoded: [12]u8 = undefined;
    const encoded_slice = std.base64.standard.Encoder.encode(&encoded, &short);
    try std.testing.expectError(
        error.InvalidCharsMap,
        CharsMap.parse(std.testing.allocator, encoded_slice),
    );

    var invalid_table: [9]u8 = @splat(0);
    std.mem.writeInt(u32, invalid_table[0..4], 4, .little);
    invalid_table[8] = 0xff;
    var invalid_encoded: [12]u8 = undefined;
    const invalid_slice = std.base64.standard.Encoder.encode(
        &invalid_encoded,
        &invalid_table,
    );
    try std.testing.expectError(
        error.InvalidCharsMap,
        CharsMap.parse(std.testing.allocator, invalid_slice),
    );
}

test "pinned chars-map applies every documented normalization probe" {
    // Paths are relative to the repository root, the test runner's cwd. The
    // fixture is required; a missing file fails rather than skipping coverage.
    const source = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "vendor/tokbench/data/models/t5-base/tokenizer.json",
        std.testing.allocator,
        .limited(32 * 1024 * 1024),
    );
    defer std.testing.allocator.free(source);
    var parsed = try std.json.parseFromSlice(
        std.json.Value,
        std.testing.allocator,
        source,
        .{},
    );
    defer parsed.deinit();
    const normalizer = parsed.value.object.get("normalizer").?.object;
    const encoded = normalizer.get("precompiled_charsmap").?.string;
    var map = try CharsMap.parse(std.testing.allocator, encoded);
    defer map.deinit();

    const probes = [_]struct { input: []const u8, expected: []const u8 }{
        .{ .input = "Hello WORLD", .expected = "Hello WORLD" },
        .{ .input = "CAFÉ ÉCOLE", .expected = "CAFÉ ÉCOLE" },
        .{ .input = "cafe\u{0301} re\u{0301}sume\u{0301}", .expected = "café résumé" },
        .{ .input = "ＡＢＣ １２３", .expected = "ABC 123" },
        .{ .input = "oœuf ﬁnance", .expected = "oœuf finance" },
        .{ .input = "Привет мир", .expected = "Привет мир" },
        .{ .input = "hello▁world", .expected = "hello world" },
        .{ .input = "▁▁", .expected = "  " },
        .{ .input = "a\u{00a0}b\u{3000}c", .expected = "a b c" },
        .{ .input = "Ａ\u{0301}", .expected = "A" },
        .{ .input = "Ａ\u{0301}\u{0301}", .expected = "A\u{0301}\u{0301}" },
    };
    var normalized: std.ArrayList(u8) = .empty;
    defer normalized.deinit(std.testing.allocator);
    for (probes) |probe| {
        normalized.clearRetainingCapacity();
        try map.normalize(std.testing.allocator, probe.input, &normalized);
        try std.testing.expectEqualStrings(probe.expected, normalized.items);
    }
}
