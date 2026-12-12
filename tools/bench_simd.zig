// Measure exact scalar, portable-vector, packed-TBL, and selected classification.
// The orchestrator's temporary repo-root launcher imports this file so Zig 0.17's
// module path covers both src/simd and src/unicode. Runs are odd, median >= 5.
const std = @import("std");
const ascii = @import("../src/simd/ascii.zig");
const categories = @import("../src/unicode/cat_tables.zig");

const run_count_default = 7;
const run_count_max = 15;
const benchmark_bytes_max = 1024 * 1024;
const corpus_specs = [_]CorpusSpec{
    .{ .name = "english", .path = "fixtures/english.txt" },
    .{ .name = "chinese", .path = "fixtures/chinese.txt" },
    .{ .name = "math-latex", .path = "fixtures/math-latex.txt" },
};

const CorpusSpec = struct {
    name: []const u8,
    path: []const u8,
};

const Options = struct {
    run_count: usize = run_count_default,
};

const Algorithm = enum {
    scalar,
    portable,
    tbl,
    selected,
};
const algorithms = [_]Algorithm{ .scalar, .portable, .tbl, .selected };

const Checksum = struct {
    low: u64,
    high: u64,
};

const Sample = struct {
    megabytes_per_second: f64,
    blocks_per_second: f64,
};

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("bench_simd: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

pub fn run(init: std.process.Init) !void {
    const options = try parseOptions(init);
    std.debug.print(
        "simd classifier: runs={d} bytes/corpus<={d} algorithms=scalar,portable,tbl,selected\n",
        .{ options.run_count, benchmark_bytes_max },
    );
    for (corpus_specs) |spec| {
        try benchmarkCorpus(init.gpa, init.io, spec, options.run_count);
    }
}

fn parseOptions(init: std.process.Init) !Options {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var options: Options = .{};
    var argument_index: usize = 1;
    while (argument_index < args.len) {
        const argument = args[argument_index];
        if (std.mem.eql(u8, argument, "--runs")) {
            argument_index += 1;
            if (argument_index >= args.len) return error.InvalidArguments;
            options.run_count = std.fmt.parseInt(
                usize,
                args[argument_index],
                10,
            ) catch return error.InvalidArguments;
            if (options.run_count < 5) return error.InvalidArguments;
            if (options.run_count > run_count_max) return error.InvalidArguments;
            if (options.run_count % 2 == 0) return error.InvalidArguments;
            argument_index += 1;
            continue;
        }
        return error.InvalidArguments;
    }
    return options;
}

fn emptyChecksum() Checksum {
    return .{ .low = 0, .high = 0 };
}

fn addClass(checksum: *Checksum, classes: ascii.BlockClass, len: u5) void {
    const low = @as(u64, classes.ascii) |
        (@as(u64, classes.letter) << 16) |
        (@as(u64, classes.mark) << 32) |
        (@as(u64, classes.number) << 48);
    const high = @as(u64, classes.white_space) |
        (@as(u64, classes.cr_lf) << 16) |
        (@as(u64, classes.punct_like) << 32) |
        (@as(u64, len) << 48);
    checksum.low +%= low;
    checksum.high +%= high;
}

fn classifyChecksumWith(
    comptime implementation: ascii.Implementation,
    text: []const u8,
) Checksum {
    var checksum = emptyChecksum();
    var cursor: usize = 0;
    while (cursor < text.len) {
        const classified = ascii.classifyAsciiRunWith(implementation, text, cursor, text.len);
        std.debug.assert(classified.len > 0);
        addClass(&checksum, classified.classes, classified.len);
        cursor += classified.len;
    }
    return checksum;
}

fn classifyChecksumSelected(text: []const u8) Checksum {
    var checksum = emptyChecksum();
    var cursor: usize = 0;
    while (cursor < text.len) {
        const classified = ascii.classifyAsciiRun(text, cursor, text.len);
        std.debug.assert(classified.len > 0);
        addClass(&checksum, classified.classes, classified.len);
        cursor += classified.len;
    }
    return checksum;
}

fn scalarChecksum(text: []const u8) Checksum {
    var checksum = emptyChecksum();
    var cursor: usize = 0;
    while (cursor < text.len) {
        const len: u5 = @intCast(@min(16, text.len - cursor));
        var classes: ascii.BlockClass = .{
            .ascii = 0,
            .letter = 0,
            .mark = 0,
            .number = 0,
            .white_space = 0,
            .cr_lf = 0,
            .punct_like = 0,
        };
        for (0..len) |lane| {
            const byte = text[cursor + lane];
            const bit = @as(u16, 1) << @as(u4, @intCast(lane));
            if (byte == '\r' or byte == '\n') classes.cr_lf |= bit;
            if (byte < 0x80) {
                const code_point: u21 = byte;
                classes.ascii |= bit;
                if (categories.isLetter(code_point)) classes.letter |= bit;
                if (categories.isMark(code_point)) classes.mark |= bit;
                if (categories.isNumber(code_point)) classes.number |= bit;
                if (categories.isWhiteSpace(code_point)) classes.white_space |= bit;
            }
        }
        classes.punct_like = classes.ascii &
            ~(classes.letter | classes.mark | classes.number | classes.white_space);
        addClass(&checksum, classes, len);
        cursor += len;
    }
    return checksum;
}

fn classifyChecksum(algorithm: Algorithm, text: []const u8) Checksum {
    return switch (algorithm) {
        .scalar => scalarChecksum(text),
        .portable => classifyChecksumWith(.portable, text),
        .tbl => classifyChecksumWith(.tbl, text),
        .selected => classifyChecksumSelected(text),
    };
}

fn benchmarkCorpus(
    gpa: std.mem.Allocator,
    io: std.Io,
    spec: CorpusSpec,
    run_count: usize,
) !void {
    const source = try std.Io.Dir.cwd().readFileAlloc(
        io,
        spec.path,
        gpa,
        .limited(8 * 1024 * 1024),
    );
    defer gpa.free(source);
    const text = source[0..@min(source.len, benchmark_bytes_max)];
    const block_count = (text.len + 15) / 16;

    const expected = scalarChecksum(text);
    std.mem.doNotOptimizeAway(expected);
    for (algorithms) |algorithm| {
        const actual = classifyChecksum(algorithm, text);
        std.mem.doNotOptimizeAway(actual);
        try std.testing.expectEqual(expected, actual);
    }

    var samples: [algorithms.len][run_count_max]Sample = undefined;
    for (0..run_count) |run_index| {
        for (0..algorithms.len) |order_index| {
            const algorithm_index = (order_index + run_index) % algorithms.len;
            const algorithm = algorithms[algorithm_index];
            const started = std.Io.Clock.awake.now(io);
            const actual = classifyChecksum(algorithm, text);
            const elapsed_ns = std.Io.Clock.awake.now(io).nanoseconds - started.nanoseconds;
            std.mem.doNotOptimizeAway(actual);
            try std.testing.expectEqual(expected, actual);
            if (elapsed_ns <= 0) return error.ClockUnavailable;
            const seconds = @as(f64, @floatFromInt(elapsed_ns)) / std.time.ns_per_s;
            samples[algorithm_index][run_index] = .{
                .megabytes_per_second = @as(f64, @floatFromInt(text.len)) / seconds / 1e6,
                .blocks_per_second = @as(f64, @floatFromInt(block_count)) / seconds,
            };
        }
    }

    var medians: [algorithms.len]Sample = undefined;
    for (algorithms, 0..) |algorithm, algorithm_index| {
        const measured = samples[algorithm_index][0..run_count];
        std.sort.pdq(Sample, measured, {}, comptime sampleLessThan);
        const median = measured[run_count / 2];
        medians[algorithm_index] = median;
        std.debug.print(
            "{s} {s}: median={d:.3} MB/s blocks/s={d:.0} min={d:.3} max={d:.3} runs=",
            .{
                spec.name,
                @tagName(algorithm),
                median.megabytes_per_second,
                median.blocks_per_second,
                measured[0].megabytes_per_second,
                measured[run_count - 1].megabytes_per_second,
            },
        );
        for (measured) |sample| {
            std.debug.print("{d:.3},", .{sample.megabytes_per_second});
        }
        std.debug.print("\n", .{});
    }
    std.debug.print(
        "{s} speedup: selected/scalar={d:.3}x tbl/scalar={d:.3}x tbl/portable={d:.3}x\n",
        .{
            spec.name,
            medians[@backingInt(Algorithm.selected)].megabytes_per_second /
                medians[@backingInt(Algorithm.scalar)].megabytes_per_second,
            medians[@backingInt(Algorithm.tbl)].megabytes_per_second /
                medians[@backingInt(Algorithm.scalar)].megabytes_per_second,
            medians[@backingInt(Algorithm.tbl)].megabytes_per_second /
                medians[@backingInt(Algorithm.portable)].megabytes_per_second,
        },
    );
}

fn sampleLessThan(_: void, left: Sample, right: Sample) bool {
    return left.megabytes_per_second < right.megabytes_per_second;
}
