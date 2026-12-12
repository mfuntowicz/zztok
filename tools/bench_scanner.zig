// Differential scalar/SIMD scanner verification and scanner-stage throughput.
// Run through a repo-root launcher so relative imports cover src and fixtures.
const std = @import("std");
const scanner = @import("../src/encode/scanner.zig");

const run_count_default = 5;
const run_count_max = 15;
const benchmark_bytes_max = 1024 * 1024;
const differential_chunk_bytes = 64 * 1024;
const grammars = [_]scanner.Grammar{ .qwen, .gpt2, .llama3, .deepseek_v4 };
const algorithm_count = grammars.len * 2;

const CorpusSpec = struct {
    name: []const u8,
    path: []const u8,
};
const corpus_specs = [_]CorpusSpec{
    .{ .name = "english", .path = "fixtures/english.txt" },
    .{ .name = "chinese", .path = "fixtures/chinese.txt" },
    .{ .name = "math-latex", .path = "fixtures/math-latex.txt" },
};

const Options = struct {
    run_count: usize = run_count_default,
};

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("bench_scanner: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn run(init: std.process.Init) !void {
    const options = try parseOptions(init);
    std.debug.print(
        "scanner stage: runs={d} bytes/corpus<={d} differential_chunks={d}\n",
        .{ options.run_count, benchmark_bytes_max, differential_chunk_bytes },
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

fn splitOnce(
    gpa: std.mem.Allocator,
    text: []const u8,
    grammar: scanner.Grammar,
    use_simd: bool,
    out: *std.ArrayList(scanner.Split),
) !void {
    out.clearRetainingCapacity();
    try scanner.splitWithGrammarOptions(
        gpa,
        text,
        grammar,
        out,
        .{ .use_simd = use_simd },
    );
}

fn verifyChunks(
    gpa: std.mem.Allocator,
    text: []const u8,
    scalar_splits: *std.ArrayList(scanner.Split),
    simd_splits: *std.ArrayList(scanner.Split),
) !usize {
    var chunk_count: usize = 0;
    var chunk_start: usize = 0;
    while (chunk_start < text.len) {
        var chunk_end = @min(text.len, chunk_start + differential_chunk_bytes);
        if (chunk_end < text.len) {
            // Arbitrary byte chunks can bisect UTF-8. Move the boundary back
            // to the next scalar's lead byte so each independent gap is valid.
            while ((text[chunk_end] & 0xC0) == 0x80) chunk_end -= 1;
        }
        std.debug.assert(chunk_end > chunk_start);
        const chunk = text[chunk_start..chunk_end];
        for (grammars) |grammar| {
            try splitOnce(gpa, chunk, grammar, false, scalar_splits);
            try splitOnce(gpa, chunk, grammar, true, simd_splits);
            try std.testing.expectEqualSlices(
                scanner.Split,
                scalar_splits.items,
                simd_splits.items,
            );
        }
        chunk_count += 1;
        chunk_start = chunk_end;
    }
    return chunk_count;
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
    var text_end = @min(source.len, benchmark_bytes_max);
    if (text_end < source.len) {
        while ((source[text_end] & 0xC0) == 0x80) text_end -= 1;
    }
    const text = source[0..text_end];

    var scalar_splits: std.ArrayList(scanner.Split) = .empty;
    defer scalar_splits.deinit(gpa);
    var simd_splits: std.ArrayList(scanner.Split) = .empty;
    defer simd_splits.deinit(gpa);
    const chunk_count = try verifyChunks(gpa, text, &scalar_splits, &simd_splits);
    std.debug.print(
        "{s} differential: bytes={d} chunks={d} grammars={d} identical=true\n",
        .{ spec.name, text.len, chunk_count, grammars.len },
    );

    var expected: [grammars.len]std.ArrayList(scanner.Split) = @splat(.empty);
    defer for (&expected) |*list| list.deinit(gpa);
    for (grammars, 0..) |grammar, grammar_index| {
        try splitOnce(gpa, text, grammar, false, &expected[grammar_index]);
        try splitOnce(gpa, text, grammar, true, &simd_splits);
        try std.testing.expectEqualSlices(
            scanner.Split,
            expected[grammar_index].items,
            simd_splits.items,
        );
    }

    var samples: [algorithm_count][run_count_max]f64 = undefined;
    for (0..run_count) |run_index| {
        for (0..algorithm_count) |order_index| {
            const algorithm_index = (order_index + run_index) % algorithm_count;
            const grammar_index = algorithm_index / 2;
            const use_simd = algorithm_index % 2 == 1;
            const started = std.Io.Clock.awake.now(io);
            try splitOnce(
                gpa,
                text,
                grammars[grammar_index],
                use_simd,
                &simd_splits,
            );
            const elapsed_ns = std.Io.Clock.awake.now(io).nanoseconds -
                started.nanoseconds;
            std.mem.doNotOptimizeAway(simd_splits.items);
            try std.testing.expectEqualSlices(
                scanner.Split,
                expected[grammar_index].items,
                simd_splits.items,
            );
            if (elapsed_ns <= 0) return error.ClockUnavailable;
            const seconds = @as(f64, @floatFromInt(elapsed_ns)) / std.time.ns_per_s;
            samples[algorithm_index][run_index] =
                @as(f64, @floatFromInt(text.len)) / seconds / 1e6;
        }
    }

    for (grammars, 0..) |grammar, grammar_index| {
        const scalar_index = grammar_index * 2;
        const simd_index = scalar_index + 1;
        const scalar = samples[scalar_index][0..run_count];
        const simd = samples[simd_index][0..run_count];
        std.sort.pdq(f64, scalar, {}, comptime std.sort.asc(f64));
        std.sort.pdq(f64, simd, {}, comptime std.sort.asc(f64));
        const scalar_median = scalar[run_count / 2];
        const simd_median = simd[run_count / 2];
        std.debug.print(
            "{s} {s} scalar: median={d:.3} MB/s min={d:.3} max={d:.3}\n",
            .{ spec.name, @tagName(grammar), scalar_median, scalar[0], scalar[run_count - 1] },
        );
        std.debug.print(
            "{s} {s} simd: median={d:.3} MB/s min={d:.3} max={d:.3} speedup={d:.3}x\n",
            .{
                spec.name,
                @tagName(grammar),
                simd_median,
                simd[0],
                simd[run_count - 1],
                simd_median / scalar_median,
            },
        );
    }
}
