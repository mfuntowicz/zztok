// Measures fresh-document cache value without reusing a warmed corpus cache.
// Run from the repository root:
//   zig run -OReleaseFast --dep zztok -Mroot=tools/bench_cache.zig -Mzztok=src/root.zig
const std = @import("std");
const zztok = @import("zztok");

const run_count: usize = 5;
const capacities = [_]usize{ 0, 256, 1024, 4096, 16384, 65536 };
const corpus_specs = [_]CorpusSpec{
    .{ .name = "english", .path = "fixtures/english.txt" },
    .{ .name = "chinese", .path = "fixtures/chinese.txt" },
    .{ .name = "math-latex", .path = "fixtures/math-latex.txt" },
};

const CorpusSpec = struct {
    name: []const u8,
    path: []const u8,
};

const Corpus = struct {
    name: []const u8,
    bytes: []const u8,
    space_left_retry: bool = false,
};

const Sample = struct {
    elapsed_ns: u64,
    stats: zztok.worker.CacheStats,
    ids_count: usize,
};

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("bench_cache: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn run(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var diagnostic_only = false;
    var sweep_only = false;
    var corpus_filter: ?[]const u8 = null;
    var capacity_filter: ?usize = null;
    var argument_index: usize = 1;
    while (argument_index < args.len) {
        const argument = args[argument_index];
        if (std.mem.eql(u8, argument, "--diagnostic-only")) {
            diagnostic_only = true;
            argument_index += 1;
        } else if (std.mem.eql(u8, argument, "--sweep-only")) {
            sweep_only = true;
            argument_index += 1;
        } else if (std.mem.eql(u8, argument, "--corpus")) {
            argument_index += 1;
            if (argument_index >= args.len) return error.InvalidArguments;
            corpus_filter = args[argument_index];
            argument_index += 1;
        } else if (std.mem.eql(u8, argument, "--capacity")) {
            argument_index += 1;
            if (argument_index >= args.len) return error.InvalidArguments;
            capacity_filter = std.fmt.parseInt(usize, args[argument_index], 10) catch {
                return error.InvalidArguments;
            };
            argument_index += 1;
        } else {
            return error.InvalidArguments;
        }
    }
    if (corpus_filter) |name| {
        var found = false;
        for (corpus_specs) |spec| {
            if (std.mem.eql(u8, name, spec.name)) found = true;
        }
        if (!found) return error.InvalidArguments;
    }
    if (capacity_filter) |capacity| {
        var found = false;
        for (capacities) |candidate| {
            if (capacity == candidate) found = true;
        }
        if (!found) return error.InvalidArguments;
    }
    const source = try std.Io.Dir.cwd().readFileAlloc(
        io,
        "models/qwen35-4b/tokenizer.json",
        gpa,
        .limited(32 * 1024 * 1024),
    );
    defer gpa.free(source);
    const model = try zztok.compile.compileFromJson(gpa, source);
    defer model.deinit();

    var corpora: [corpus_specs.len]Corpus = undefined;
    var corpus_count: usize = 0;
    defer for (corpora[0..corpus_count]) |corpus| gpa.free(corpus.bytes);
    for (corpus_specs, 0..) |spec, corpus_index| {
        corpora[corpus_index] = .{
            .name = spec.name,
            .bytes = try std.Io.Dir.cwd().readFileAlloc(
                io,
                spec.path,
                gpa,
                .limited(16 * 1024 * 1024),
            ),
        };
        corpus_count += 1;
    }

    const output = try gpa.alloc(u32, 6 * 1024 * 1024);
    defer gpa.free(output);
    std.debug.print(
        "fresh-corpus sweep: {d} timed runs/point, stats disabled while timing\n",
        .{run_count},
    );
    std.debug.print(
        "corpus capacity median_MBps min_MBps max_MBps tokens hit_pct hit_byte_pct bpe_bytes replacements\n",
        .{},
    );
    for (corpora) |corpus| {
        if (corpus_filter) |name| {
            if (!std.mem.eql(u8, name, corpus.name)) continue;
        }
        if (capacity_filter) |capacity| {
            const result = try measurePoint(io, model, corpus, capacity, output);
            try printResult(corpus, capacity, &result.samples);
        } else if (diagnostic_only) {
            const result = try measurePoint(io, model, corpus, 4096, output);
            try printResult(corpus, 4096, &result.samples);
        } else {
            for (capacities) |capacity| {
                const result = try measurePoint(io, model, corpus, capacity, output);
                try printResult(corpus, capacity, &result.samples);
            }
        }
    }
    if (sweep_only) return;

    const collision_bytes = try repeatedBytes(gpa, "ab cd ab ef cd ab ", 64 * 1024);
    defer gpa.free(collision_bytes);
    var oversized_pattern: [82]u8 = undefined;
    @memset(oversized_pattern[0..40], 'a');
    oversized_pattern[40] = ' ';
    @memset(oversized_pattern[41..81], 'b');
    oversized_pattern[81] = ' ';
    const oversized_bytes = try repeatedBytes(gpa, &oversized_pattern, 64 * 1024);
    defer gpa.free(oversized_bytes);
    const adversarial = [_]Corpus{
        .{ .name = "adversarial-collision", .bytes = collision_bytes },
        .{ .name = "adversarial-oversize", .bytes = oversized_bytes },
        .{
            .name = "adversarial-space-left",
            .bytes = collision_bytes,
            .space_left_retry = true,
        },
    };
    for (adversarial) |corpus| {
        for (capacities) |capacity| {
            const result = try measurePoint(io, model, corpus, capacity, output);
            try printResult(corpus, capacity, &result.samples);
        }
    }
    for (corpora) |corpus| {
        const samples = try measureWarmPoint(io, model, corpus, 4096, output);
        printWarmResult(corpus, 4096, &samples);
    }
    try measureLookupCosts(gpa, io);
}

fn repeatedBytes(
    gpa: std.mem.Allocator,
    pattern: []const u8,
    byte_count: usize,
) ![]u8 {
    std.debug.assert(pattern.len > 0);
    const bytes = try gpa.alloc(u8, byte_count);
    for (bytes, 0..) |*byte, index| byte.* = pattern[index % pattern.len];
    return bytes;
}

const PointResult = struct {
    samples: [run_count]Sample,
};

fn measurePoint(
    io: std.Io,
    model: *const zztok.Model,
    corpus: Corpus,
    capacity: usize,
    output: []u32,
) !PointResult {
    var result: PointResult = undefined;
    for (0..run_count) |run_index| {
        // This separate diagnostic encode leaves no warmed entries for timing.
        var diagnostic_worker = try zztok.Worker.init(
            model,
            .{ .cache_capacity = capacity },
        );
        defer diagnostic_worker.deinit();
        var diagnostic_stats: zztok.worker.CacheStats = .{};
        diagnostic_worker.setCacheStats(&diagnostic_stats);
        _ = try encodeMeasurement(&diagnostic_worker, corpus, output);

        var worker = try zztok.Worker.init(model, .{ .cache_capacity = capacity });
        defer worker.deinit();
        const started = std.Io.Clock.awake.now(io);
        const ids_count = try encodeMeasurement(&worker, corpus, output);
        const elapsed = started.untilNow(io, .awake).toNanoseconds();
        std.debug.assert(elapsed > 0);
        result.samples[run_index] = .{
            .elapsed_ns = @intCast(elapsed),
            .stats = diagnostic_stats,
            .ids_count = ids_count,
        };
    }
    return result;
}

fn encodeMeasurement(worker: *zztok.Worker, corpus: Corpus, output: []u32) !usize {
    if (corpus.space_left_retry) {
        switch (try worker.encodeSlice(corpus.bytes, &.{})) {
            .ok => return error.ExpectedSpaceLeft,
            .space_left => |required| std.debug.assert(required > 0),
        }
    }
    return switch (try worker.encodeSlice(corpus.bytes, output)) {
        .ok => |count| count,
        .space_left => return error.OutputTooSmall,
    };
}

fn measureWarmPoint(
    io: std.Io,
    model: *const zztok.Model,
    corpus: Corpus,
    capacity: usize,
    output: []u32,
) ![run_count]Sample {
    std.debug.assert(!corpus.space_left_retry);
    var samples: [run_count]Sample = undefined;
    for (0..run_count) |run_index| {
        var worker = try zztok.Worker.init(model, .{ .cache_capacity = capacity });
        defer worker.deinit();
        _ = try worker.encodeSlice(corpus.bytes, output);
        const started = std.Io.Clock.awake.now(io);
        const ids_count = try encodeMeasurement(&worker, corpus, output);
        const elapsed = started.untilNow(io, .awake).toNanoseconds();
        std.debug.assert(elapsed > 0);
        samples[run_index] = .{
            .elapsed_ns = @intCast(elapsed),
            .stats = .{},
            .ids_count = ids_count,
        };
    }
    return samples;
}

fn printWarmResult(
    corpus: Corpus,
    capacity: usize,
    samples: *const [run_count]Sample,
) void {
    var ordered = samples.*;
    std.mem.sort(Sample, &ordered, {}, sampleLessThan);
    std.debug.print("warm {s} {d} {d:.3} {d:.3} {d:.3} {d}\n", .{
        corpus.name,
        capacity,
        throughput(corpus.bytes.len, ordered[run_count / 2].elapsed_ns),
        throughput(corpus.bytes.len, ordered[run_count - 1].elapsed_ns),
        throughput(corpus.bytes.len, ordered[0].elapsed_ns),
        ordered[run_count / 2].ids_count,
    });
}

fn printResult(corpus: Corpus, capacity: usize, samples: *const [run_count]Sample) !void {
    var ordered = samples.*;
    std.mem.sort(Sample, &ordered, {}, sampleLessThan);
    const middle = ordered[run_count / 2];
    const stats = middle.stats;
    const hit_pct = ratio(stats.hits, stats.lookups);
    const hit_byte_pct = ratio(stats.hit_bytes, stats.lookup_bytes);
    const bpe_bytes = stats.lookup_bytes - stats.hit_bytes;
    if (capacity == 4096) {
        std.debug.print(
            "{s} lengths 1-2={d} 3-4={d} 5-8={d} 9-16={d} 17+={d} " ++
                "hash_reuse_pct={d:.1}\n",
            .{
                corpus.name,
                stats.length_histogram[0],
                stats.length_histogram[1],
                stats.length_histogram[2],
                stats.length_histogram[3],
                stats.length_histogram[4],
                ratio(stats.hash_reuses, stats.insertions),
            },
        );
    }
    std.debug.print(
        "{s} {d} {d:.3} {d:.3} {d:.3} {d} {d:.2} {d:.2} {d} {d}\n",
        .{
            corpus.name,
            capacity,
            throughput(corpus.bytes.len, middle.elapsed_ns),
            throughput(corpus.bytes.len, ordered[run_count - 1].elapsed_ns),
            throughput(corpus.bytes.len, ordered[0].elapsed_ns),
            middle.ids_count,
            hit_pct,
            hit_byte_pct,
            bpe_bytes,
            stats.replacements,
        },
    );
}

fn sampleLessThan(_: void, left: Sample, right: Sample) bool {
    return left.elapsed_ns < right.elapsed_ns;
}

fn throughput(byte_count: usize, elapsed_ns: u64) f64 {
    const bytes_per_second = @as(f64, @floatFromInt(byte_count)) *
        @as(f64, @floatFromInt(std.time.ns_per_s)) /
        @as(f64, @floatFromInt(elapsed_ns));
    return bytes_per_second / (1024.0 * 1024.0);
}

fn ratio(numerator: u64, denominator: u64) f64 {
    if (denominator == 0) return 0;
    return 100.0 * @as(f64, @floatFromInt(numerator)) /
        @as(f64, @floatFromInt(denominator));
}

fn measureLookupCosts(gpa: std.mem.Allocator, io: std.Io) !void {
    const key_lengths = [_]usize{ 2, 4, 8, 16 };
    std.debug.print("isolated warm-hit lookup: 1000000 probes/length, five repetitions\n", .{});
    std.debug.print("key_bytes median_ns min_ns max_ns\n", .{});
    for (key_lengths) |key_length| {
        var key: [32]u8 = undefined;
        for (key[0..key_length], 0..) |*byte, index| {
            byte.* = @intCast('a' + index % 26);
        }
        var cache = try zztok.worker.PieceCache.init(gpa, 4096);
        defer cache.deinit();
        try cache.put(key[0..key_length], &.{ 1, 2, 3 });
        var elapsed_samples: [run_count]u64 = undefined;
        var checksum: usize = 0;
        for (0..run_count) |run_index| {
            const started = std.Io.Clock.awake.now(io);
            for (0..1_000_000) |probe_index| {
                const ids = cache.get(key[0..key_length]).?;
                checksum +%= ids[probe_index % ids.len];
            }
            const elapsed = started.untilNow(io, .awake).toNanoseconds();
            std.debug.assert(elapsed > 0);
            elapsed_samples[run_index] = @intCast(elapsed);
        }
        std.mem.sort(u64, &elapsed_samples, {}, std.sort.asc(u64));
        std.debug.assert(checksum == 3_000_000);
        std.debug.print("{d} {d:.3} {d:.3} {d:.3}\n", .{
            key_length,
            @as(f64, @floatFromInt(elapsed_samples[run_count / 2])) / 1_000_000.0,
            @as(f64, @floatFromInt(elapsed_samples[0])) / 1_000_000.0,
            @as(f64, @floatFromInt(elapsed_samples[run_count - 1])) / 1_000_000.0,
        });
    }
}
