//! Differential coverage for native-width tiers and the runtime width ladder.
//!
//! The retained sixteen-byte portable classifier is the oracle. Arbitrary-length
//! expected values are assembled only through that oracle, including padded tails.

const std = @import("std");
const kernel = @import("kernel.zig");
const dispatch = @import("dispatch.zig");
const cost_model = @import("ladder.zig");

const assert = std.debug.assert;

const Classified = struct {
    classes: kernel.ChunkClass,
    len: u16,
};

fn expectVtable(tier: kernel.Tier, table: *const kernel.Vtable) !void {
    try std.testing.expectEqual(kernel.abi_version, table.abi_version);
    try std.testing.expectEqual(@backingInt(tier), table.tier);
    _ = dispatch.chunkWidth(table);
}

fn expectClassesEqual(
    tier: kernel.Tier,
    expected: kernel.ChunkClass,
    actual: kernel.ChunkClass,
) !void {
    std.testing.expectEqual(expected, actual) catch |err| {
        std.debug.print(
            "tier {s} differs from the portable oracle: expected {any}, got {any}\n",
            .{ @tagName(tier), expected, actual },
        );
        return err;
    };
}

fn classifyPortable(text: []const u8, start: usize, len: u16) kernel.ChunkClass {
    assert(start + len <= text.len);
    var classes: kernel.ChunkClass = undefined;
    kernel.classifyChunkPortable(text[start..].ptr, len, &classes);
    return classes;
}

fn classifyNative(table: *const kernel.Vtable, block: [*c]const u8) kernel.ChunkClass {
    var classes: kernel.ChunkClass = undefined;
    const len = dispatch.classifyChunk(table, block, &classes);
    assert(len == dispatch.chunkWidth(table));
    return classes;
}

fn classifyRuntime(text: []const u8, start: usize, end: usize) Classified {
    var classes: kernel.ChunkClass = undefined;
    const len = dispatch.classifyNext(text, start, end, &classes);
    return .{ .classes = classes, .len = len };
}

test "available native tiers match the oracle for all 256 byte values" {
    // Native chunks tile the complete byte domain. Besides every byte value, this
    // exercises every output lane and every output mask word at the host SVE VL.
    var bytes: [kernel.chunk_capacity]u8 = undefined;
    for (&bytes, 0..) |*byte, lane| byte.* = @intCast(lane);

    var available_count: u8 = 0;
    inline for (std.meta.tags(kernel.Tier)) |tier| {
        if (dispatch.tableForTier(tier)) |table| {
            available_count += 1;
            try expectVtable(tier, table);
            const width = dispatch.chunkWidth(table);
            try std.testing.expectEqual(@as(u16, 0), kernel.chunk_capacity % width);
            var cursor: u16 = 0;
            while (cursor < kernel.chunk_capacity) : (cursor += width) {
                const expected = classifyPortable(&bytes, cursor, width);
                const actual = classifyNative(table, bytes[cursor..].ptr);
                try expectClassesEqual(tier, expected, actual);
            }
        }
    }
    try std.testing.expect(available_count > 0);
}

test "available native tiers preserve full-load alignment and padded tail masks" {
    // Full native loads occur at every byte offset. Every partial length is then
    // padded with NUL (itself punct_like) and masked, making any lane leak visible.
    var bytes: [2 * kernel.chunk_capacity]u8 = undefined;
    for (&bytes, 0..) |*byte, index| byte.* = @truncate(index * 13 + 0x70);

    var available_count: u8 = 0;
    inline for (std.meta.tags(kernel.Tier)) |tier| {
        if (dispatch.tableForTier(tier)) |table| {
            available_count += 1;
            try expectVtable(tier, table);
            const width = dispatch.chunkWidth(table);
            for (0..width + 1) |start| {
                const expected = classifyPortable(&bytes, start, width);
                const actual = classifyNative(table, bytes[start..].ptr);
                try expectClassesEqual(tier, expected, actual);
            }

            for (0..width + 1) |len_usize| {
                const len: u16 = @intCast(len_usize);
                var padded: [kernel.chunk_capacity]u8 = @splat(0);
                if (len > 0) @memcpy(padded[0..len], bytes[width..][0..len]);
                const expected = classifyPortable(&padded, 0, len);
                const actual = classifyNative(table, &padded).keepPrefix(len);
                try expectClassesEqual(tier, expected, actual);
            }
        }
    }
    try std.testing.expect(available_count > 0);
}

test "runtime ladder matches the oracle at every remainder and arbitrary offset" {
    // The independently computed choice pins both the ladder step and the exact
    // scalar-tail length. The output comparison then pins every property bit.
    const widths = dispatch.activeWidths();
    var bytes: [2 * kernel.chunk_capacity]u8 = undefined;
    for (&bytes, 0..) |*byte, index| byte.* = @truncate(index * 29 + 0x40);
    for (0..97) |start| {
        for (0..257) |len| {
            const end = start + len;
            const actual = classifyRuntime(&bytes, start, end);
            const choice = cost_model.choose(len, widths);
            try std.testing.expectEqual(choice.length, actual.len);
            const expected = classifyPortable(&bytes, start, actual.len);
            try expectClassesEqual(dispatch.selectedTier(), expected, actual.classes);
        }
    }
}

test "available native tiers match the oracle across the complete fixtures corpus" {
    // Walk each fixture at every tier's real width. The final partial chunk uses
    // the shared padded-tail contract rather than permitting an overread.
    const paths = [_][]const u8{
        "fixtures/english.txt",
        "fixtures/chinese.txt",
        "fixtures/math-latex.txt",
    };
    var available_count: u8 = 0;
    inline for (std.meta.tags(kernel.Tier)) |tier| {
        if (dispatch.tableForTier(tier)) |table| {
            available_count += 1;
            try expectVtable(tier, table);
            const width = dispatch.chunkWidth(table);
            for (paths) |path| {
                const text = try std.Io.Dir.cwd().readFileAlloc(
                    std.testing.io,
                    path,
                    std.testing.allocator,
                    .limited(8 * 1024 * 1024),
                );
                defer std.testing.allocator.free(text);
                try std.testing.expect(text.len > 0);

                var cursor: usize = 0;
                while (cursor + width <= text.len) : (cursor += width) {
                    const expected = classifyPortable(text, cursor, width);
                    const actual = classifyNative(table, text[cursor..].ptr);
                    try expectClassesEqual(tier, expected, actual);
                }
                const tail_len: u16 = @intCast(text.len - cursor);
                if (tail_len > 0) {
                    var padded: [kernel.chunk_capacity]u8 = @splat(0);
                    @memcpy(padded[0..tail_len], text[cursor..][0..tail_len]);
                    const expected = classifyPortable(&padded, 0, tail_len);
                    const actual = classifyNative(table, &padded).keepPrefix(tail_len);
                    try expectClassesEqual(tier, expected, actual);
                    cursor += tail_len;
                }
                try std.testing.expectEqual(text.len, cursor);
            }
        }
    }
    try std.testing.expect(available_count > 0);
}

test "runtime ladder matches the oracle across the complete fixtures corpus" {
    // This is the scanner-facing entry point, so fixture coverage proves the wide
    // bulk, narrower remainder, and scalar epilog together rather than only tiers.
    const paths = [_][]const u8{
        "fixtures/english.txt",
        "fixtures/chinese.txt",
        "fixtures/math-latex.txt",
    };
    for (paths) |path| {
        const text = try std.Io.Dir.cwd().readFileAlloc(
            std.testing.io,
            path,
            std.testing.allocator,
            .limited(8 * 1024 * 1024),
        );
        defer std.testing.allocator.free(text);

        var cursor: usize = 0;
        while (cursor < text.len) {
            const actual = classifyRuntime(text, cursor, text.len);
            try std.testing.expect(actual.len > 0);
            const expected = classifyPortable(text, cursor, actual.len);
            try expectClassesEqual(dispatch.selectedTier(), expected, actual.classes);
            cursor += actual.len;
        }
        try std.testing.expectEqual(text.len, cursor);
    }
}
