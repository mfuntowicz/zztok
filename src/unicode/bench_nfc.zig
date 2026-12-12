// Differentially checks the original and optimized NFC quick-check predicates and
// measures their costs. Run from the repository root:
//   ~/.zig/latest/zig test src/unicode/bench_nfc.zig
//   ~/.zig/latest/zig run -OReleaseFast src/unicode/bench_nfc.zig
const std = @import("std");
const nfc = @import("nfc.zig");
const tables = @import("nfc_tables.zig");
const vectors = @import("vectors.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const run_count = 9;
const differential_chunk_bytes = 64 * 1024;

const CorpusSpec = struct {
    name: []const u8,
    path: []const u8,
};

const corpus_specs = [_]CorpusSpec{
    .{ .name = "english", .path = "fixtures/english.txt" },
    .{ .name = "chinese", .path = "fixtures/chinese.txt" },
    .{ .name = "math-latex", .path = "fixtures/math-latex.txt" },
};

const Predicate = struct {
    name: []const u8,
    function: *const fn ([]const u8) bool,
};

const predicates = [_]Predicate{
    .{ .name = "before", .function = oldIsNfcQuickCheck },
    .{ .name = "after", .function = nfc.isNfcQuickCheck },
};

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("bench_nfc: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn run(init: std.process.Init) !void {
    const ascii = try init.gpa.alloc(u8, 5 * 1024 * 1024);
    defer init.gpa.free(ascii);
    @memset(ascii, 'x');
    try benchmarkText(init.io, "ascii-synthetic", ascii);

    for (corpus_specs) |spec| {
        const text = try std.Io.Dir.cwd().readFileAlloc(
            init.io,
            spec.path,
            init.gpa,
            .limited(8 * 1024 * 1024),
        );
        defer init.gpa.free(text);
        try benchmarkText(init.io, spec.name, text);
    }
}

fn benchmarkText(
    io: std.Io,
    name: []const u8,
    text: []const u8,
) !void {
    var samples: [predicates.len][run_count]u64 = undefined;
    for (predicates) |predicate| {
        const verdict = predicate.function(text);
        std.mem.doNotOptimizeAway(verdict);
    }

    for (0..run_count) |run_index| {
        for (0..predicates.len) |order_index| {
            const predicate_index = (order_index + run_index) % predicates.len;
            const started = std.Io.Clock.awake.now(io);
            const verdict = predicates[predicate_index].function(text);
            const elapsed = started.untilNow(io, .awake).toNanoseconds();
            std.mem.doNotOptimizeAway(verdict);
            if (elapsed <= 0) return error.ClockUnavailable;
            samples[predicate_index][run_index] = @intCast(elapsed);
        }
    }

    var medians: [predicates.len]u64 = undefined;
    for (&samples, 0..) |*algorithm_samples, predicate_index| {
        std.mem.sort(u64, algorithm_samples, {}, std.sort.asc(u64));
        medians[predicate_index] = algorithm_samples[run_count / 2];
    }
    const old_ms_per_mb = millisecondsPerMegabyte(medians[0], text.len);
    const new_ms_per_mb = millisecondsPerMegabyte(medians[1], text.len);
    const verdict = nfc.isNfcQuickCheck(text);
    std.debug.assert(verdict == oldIsNfcQuickCheck(text));
    std.debug.print(
        "{s}: bytes={d} verdict={} before={d:.4} ms/MB " ++
            "after={d:.4} ms/MB speedup={d:.2}x\n",
        .{ name, text.len, verdict, old_ms_per_mb, new_ms_per_mb, old_ms_per_mb / new_ms_per_mb },
    );
}

fn millisecondsPerMegabyte(elapsed_ns: u64, byte_count: usize) f64 {
    // Nanoseconds/byte and milliseconds/million bytes are the same unit ratio.
    return @as(f64, @floatFromInt(elapsed_ns)) / @as(f64, @floatFromInt(byte_count));
}

fn oldIsNfcQuickCheck(text: []const u8) bool {
    if (oldIsAscii(text)) return true;

    var byte_offset: usize = 0;
    var previous: ?u21 = null;
    while (byte_offset < text.len) {
        const code_point = oldNextCodePoint(text, &byte_offset) catch return false;
        if (tables.canonicalDecomposition(code_point) != null) return false;
        if (oldIsHangulSyllable(code_point)) return false;
        if (tables.combiningClass(code_point) != 0) return false;
        if (previous) |first| {
            if (oldComposePair(first, code_point) != null) return false;
        }
        previous = code_point;
    }
    return true;
}

fn oldComposePair(first: u21, second: u21) ?u21 {
    if (first >= tables.L_BASE) {
        if (first < tables.L_BASE + tables.L_COUNT) {
            if (second >= tables.V_BASE) {
                if (second < tables.V_BASE + tables.V_COUNT) {
                    const l_index = @as(u32, first) - tables.L_BASE;
                    const v_index = @as(u32, second) - tables.V_BASE;
                    const s_index = (l_index * tables.V_COUNT + v_index) * tables.T_COUNT;
                    return @intCast(tables.S_BASE + s_index);
                }
            }
        }
    }

    if (oldIsHangulSyllable(first)) {
        if (second > tables.T_BASE) {
            if (second < tables.T_BASE + tables.T_COUNT) {
                const s_index = @as(u32, first) - tables.S_BASE;
                if (s_index % tables.T_COUNT == 0) {
                    const t_index = @as(u32, second) - tables.T_BASE;
                    return @intCast(@as(u32, first) + t_index);
                }
            }
        }
    }

    return tables.composeCanonical(first, second);
}

fn oldIsHangulSyllable(code_point: u21) bool {
    if (code_point < tables.S_BASE) return false;
    return code_point < tables.S_BASE + tables.S_COUNT;
}

fn oldNextCodePoint(text: []const u8, byte_offset: *usize) !u21 {
    std.debug.assert(byte_offset.* < text.len);
    const sequence_length = std.unicode.utf8ByteSequenceLength(text[byte_offset.*]) catch {
        return error.InvalidUtf8;
    };
    const length: usize = sequence_length;
    if (length > text.len - byte_offset.*) return error.InvalidUtf8;
    const code_point = std.unicode.utf8Decode(text[byte_offset.*..][0..length]) catch {
        return error.InvalidUtf8;
    };
    byte_offset.* += length;
    return code_point;
}

fn oldIsAscii(text: []const u8) bool {
    for (text) |byte| {
        if (byte >= 0x80) return false;
    }
    return true;
}

fn appendCodePoint(allocator: Allocator, code_point: u21, out: *ArrayList(u8)) !void {
    var encoded: [4]u8 = undefined;
    const length = try std.unicode.utf8Encode(code_point, &encoded);
    try out.appendSlice(allocator, encoded[0..length]);
}

fn appendCodePointField(
    allocator: Allocator,
    field: []const u8,
    out: *ArrayList(u8),
) !void {
    var code_points = std.mem.tokenizeScalar(u8, field, ' ');
    while (code_points.next()) |text| {
        const code_point = try std.fmt.parseInt(u21, text, 16);
        try appendCodePoint(allocator, code_point, out);
    }
}

fn expectSameVerdict(input: []const u8) !void {
    const before = oldIsNfcQuickCheck(input);
    const after = nfc.isNfcQuickCheck(input);
    std.testing.expectEqual(before, after) catch |err| {
        std.debug.print(
            "Quick-check differential: bytes={d} before={} after={}.\n",
            .{ input.len, before, after },
        );
        return err;
    };
}

test "quick-check optimization is identical on every official input" {
    const allocator = std.testing.allocator;
    var forms: [5]ArrayList(u8) = @splat(.empty);
    defer {
        for (&forms) |*form| form.deinit(allocator);
    }

    var case_count: usize = 0;
    var input_count: usize = 0;
    var lines = std.mem.splitScalar(u8, vectors.normalization_test_data, '\n');
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        case_count += 1;
        var columns = std.mem.splitScalar(u8, line, ';');
        for (&forms) |*form| {
            form.clearRetainingCapacity();
            const field = columns.next() orelse return error.InvalidNormalizationTest;
            try appendCodePointField(allocator, field, form);
            try expectSameVerdict(form.items);
            input_count += 1;
        }
    }
    try std.testing.expectEqual(vectors.normalization_test_case_count, case_count);
    try std.testing.expectEqual(@as(usize, 100170), input_count);
    std.debug.print("Quick-check differential: {d} official inputs identical.\n", .{input_count});
}

test "quick-check optimization is identical on the stress battery" {
    const allocator = std.testing.allocator;
    var input: ArrayList(u8) = .empty;
    defer input.deinit(allocator);
    var pair: ArrayList(u8) = .empty;
    defer pair.deinit(allocator);

    var stress_count: usize = 0;
    for (0..tables.L_COUNT) |l_index| {
        for (0..tables.V_COUNT) |v_index| {
            pair.clearRetainingCapacity();
            try appendCodePoint(allocator, @intCast(tables.L_BASE + l_index), &pair);
            try appendCodePoint(allocator, @intCast(tables.V_BASE + v_index), &pair);
            const pair_length = pair.items.len;
            try expectSameVerdict(pair.items);
            stress_count += 1;
            const s_index = (l_index * tables.V_COUNT + v_index) * tables.T_COUNT;

            for (1..tables.T_COUNT) |t_index| {
                pair.items.len = pair_length;
                try appendCodePoint(allocator, @intCast(tables.T_BASE + t_index), &pair);
                try expectSameVerdict(pair.items);

                input.clearRetainingCapacity();
                try appendCodePoint(allocator, @intCast(tables.S_BASE + s_index), &input);
                try appendCodePoint(allocator, @intCast(tables.T_BASE + t_index), &input);
                try expectSameVerdict(input.items);
                stress_count += 2;
            }
        }
    }

    for (tables.compositions) |composition| {
        input.clearRetainingCapacity();
        try appendCodePoint(allocator, @intCast(composition.pair >> 32), &input);
        try appendCodePoint(allocator, @intCast(composition.pair & 0xFFFFFFFF), &input);
        try expectSameVerdict(input.items);
        stress_count += 1;
    }

    const marks = [_]u21{ 0x0301, 0x0300, 0x0323, 0x0315, 0x0305, 0x034F };
    for (0..3) |prefix_index| {
        for (marks) |first| {
            for (marks) |second| {
                for (marks) |third| {
                    input.clearRetainingCapacity();
                    if (prefix_index == 1) try input.append(allocator, 'A');
                    if (prefix_index == 2) try input.append(allocator, 'e');
                    try appendCodePoint(allocator, first, &input);
                    try appendCodePoint(allocator, second, &input);
                    try appendCodePoint(allocator, third, &input);
                    try expectSameVerdict(input.items);
                    stress_count += 1;
                }
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 23554), stress_count);
    std.debug.print("Quick-check differential: {d} stress inputs identical.\n", .{stress_count});
}

test "quick-check optimization is identical on corpus chunks" {
    const allocator = std.testing.allocator;
    var chunk_count: usize = 0;
    for (corpus_specs) |spec| {
        const text = try std.Io.Dir.cwd().readFileAlloc(
            std.testing.io,
            spec.path,
            allocator,
            .limited(8 * 1024 * 1024),
        );
        defer allocator.free(text);
        try expectSameVerdict(text);
        chunk_count += 1;

        var chunk_start: usize = 0;
        while (chunk_start < text.len) {
            var chunk_end = @min(text.len, chunk_start + differential_chunk_bytes);
            if (chunk_end < text.len) {
                while ((text[chunk_end] & 0xC0) == 0x80) chunk_end -= 1;
            }
            std.debug.assert(chunk_end > chunk_start);
            try expectSameVerdict(text[chunk_start..chunk_end]);
            chunk_count += 1;
            chunk_start = chunk_end;
        }
    }
    std.debug.print("Quick-check differential: {d} corpus inputs identical.\n", .{chunk_count});
}
