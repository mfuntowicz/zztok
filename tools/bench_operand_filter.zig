// Interleaved end-to-end A/B measurement for the operand-role hash filter.
// Run from the repository root (module-dependency pattern, like the other
// bench tools):
//   zig run -OReleaseFast --dep zztok -Mroot=tools/bench_operand_filter.zig -Mzztok=src/root.zig --runs 7
const std = @import("std");
const zztok = @import("zztok");
const bpe = zztok.bpe;

const runs_default: usize = 7;
const runs_max: usize = 15;
const benchmark_bytes_max: usize = 256 * 1024;
const configuration_count: usize = 2;
const configuration_names = [configuration_count][]const u8{
    "filter-off",
    "filter-on",
};

const ModelSpec = struct {
    name: []const u8,
    path: []const u8,
};

const model_specs = [_]ModelSpec{
    .{ .name = "qwen35-4b", .path = "models/qwen35-4b/tokenizer.json" },
    .{
        .name = "deepseek-v4",
        .path = "vendor/tokbench/data/models/deepseek-v4/tokenizer.json",
    },
};

const CorpusSpec = struct {
    name: []const u8,
    path: []const u8,
};

// Real English, Chinese, and agentic coding inputs exercise both ordinary text
// and punctuation-heavy merge traffic. A prefix cap bounds setup and run time.
const corpus_specs = [_]CorpusSpec{
    .{ .name = "english", .path = "fixtures/english.txt" },
    .{ .name = "chinese", .path = "fixtures/chinese.txt" },
    .{ .name = "agentic-swe", .path = "fixtures/agentic-swe.txt" },
};

const Options = struct {
    run_count: usize = runs_default,
};

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("bench_operand_filter: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn run(init: std.process.Init) !void {
    const options = try parseOptions(init);
    const gpa = init.gpa;
    const io = init.io;
    for (model_specs) |model_spec| {
        const source = try std.Io.Dir.cwd().readFileAlloc(
            io,
            model_spec.path,
            gpa,
            .limited(64 * 1024 * 1024),
        );
        defer gpa.free(source);
        const model = try zztok.compile.compileFromJson(gpa, source);
        defer model.deinit();
        try benchmarkModel(gpa, io, model, model_spec.name, options.run_count);
    }
}

fn parseOptions(init: std.process.Init) !Options {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var options: Options = .{};
    var argument_index: usize = 1;
    while (argument_index < args.len) {
        const argument = args[argument_index];
        if (std.mem.eql(u8, argument, "--")) {
            // zig run may pass the separator through as a program argument.
            argument_index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--runs")) {
            argument_index += 1;
            if (argument_index >= args.len) return error.InvalidArguments;
            options.run_count = std.fmt.parseInt(
                usize,
                args[argument_index],
                10,
            ) catch return error.InvalidArguments;
            if (options.run_count < 5) return error.InvalidArguments;
            if (options.run_count > runs_max) return error.InvalidArguments;
            if (options.run_count % 2 == 0) return error.InvalidArguments;
            argument_index += 1;
            continue;
        }
        return error.InvalidArguments;
    }
    return options;
}

fn benchmarkModel(
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *zztok.Model,
    model_name: []const u8,
    run_count: usize,
) !void {
    var worker = try zztok.Worker.init(model, .{
        .cache_capacity = 0,
        .backend = .scalar,
    });
    defer worker.deinit();
    const pair_rank: *zztok.index.PairRank = @constCast(model.pair_rank);
    std.debug.print(
        "operand-filter model={s} runs={d} bytes/corpus<={d} cache=0\n",
        .{ model_name, run_count, benchmark_bytes_max },
    );
    for (corpus_specs) |corpus_spec| {
        try benchmarkCorpus(
            gpa,
            io,
            &worker,
            pair_rank,
            model_name,
            corpus_spec,
            run_count,
        );
    }
    pair_rank.operand_filter_enabled = true;
}

fn benchmarkCorpus(
    gpa: std.mem.Allocator,
    io: std.Io,
    worker: *zztok.Worker,
    pair_rank: *zztok.index.PairRank,
    model_name: []const u8,
    corpus_spec: CorpusSpec,
    run_count: usize,
) !void {
    const source = try std.Io.Dir.cwd().readFileAlloc(
        io,
        corpus_spec.path,
        gpa,
        .limited(8 * 1024 * 1024),
    );
    defer gpa.free(source);
    var text_end = @min(source.len, benchmark_bytes_max);
    if (text_end < source.len) {
        while ((source[text_end] & 0xc0) == 0x80) text_end -= 1;
    }
    const text = source[0..text_end];
    const output = try gpa.alloc(u32, text.len);
    defer gpa.free(output);

    // Warm both configurations and retain the filter-off result as the exact
    // differential reference. Timed repetitions rotate which side runs first.
    pair_rank.operand_filter_enabled = false;
    worker.reset();
    const warm_count = try encodeOnce(worker, text, output);
    const expected_ids = try gpa.dupe(u32, output[0..warm_count]);
    defer gpa.free(expected_ids);
    pair_rank.operand_filter_enabled = true;
    worker.reset();
    const candidate_count = try encodeOnce(worker, text, output);
    try expectSameIds(output[0..candidate_count], expected_ids);

    var throughputs: [configuration_count][runs_max]f64 = undefined;
    var elapsed_samples_ns: [configuration_count][runs_max]u64 = undefined;
    var total_elapsed_ns: [configuration_count]u64 = @splat(0);
    for (0..run_count) |run_index| {
        for (0..configuration_count) |order_index| {
            const configuration_index = (order_index + run_index) % configuration_count;
            pair_rank.operand_filter_enabled = configuration_index == 1;
            worker.reset();
            const started = std.Io.Clock.awake.now(io).nanoseconds;
            const id_count = try encodeOnce(worker, text, output);
            const elapsed_ns = std.Io.Clock.awake.now(io).nanoseconds - started;
            if (elapsed_ns <= 0) return error.ClockUnavailable;
            const elapsed: u64 = @intCast(elapsed_ns);
            try expectSameIds(output[0..id_count], expected_ids);
            elapsed_samples_ns[configuration_index][run_index] = elapsed;
            total_elapsed_ns[configuration_index] += elapsed;
            const elapsed_seconds = @as(f64, @floatFromInt(elapsed)) / std.time.ns_per_s;
            throughputs[configuration_index][run_index] =
                @as(f64, @floatFromInt(text.len)) / elapsed_seconds / 1_000_000;
        }
    }

    for (configuration_names, 0..) |name, configuration_index| {
        printMeasurements(
            model_name,
            corpus_spec.name,
            name,
            expected_ids.len,
            throughputs[configuration_index][0..run_count],
            elapsed_samples_ns[configuration_index][0..run_count],
            total_elapsed_ns[configuration_index],
        );
    }

    // Counter passes are outside the timed samples. Since ranks and merge
    // choices are identical, the off/on probe difference is exactly the table
    // work avoided by role rejections.
    var stats: [configuration_count]bpe.Stats = @splat(.{});
    for (0..configuration_count) |configuration_index| {
        pair_rank.operand_filter_enabled = configuration_index == 1;
        worker.reset();
        worker.bpe_scratch.statistics = &stats[configuration_index];
        const id_count = try encodeOnce(worker, text, output);
        worker.bpe_scratch.statistics = null;
        try expectSameIds(output[0..id_count], expected_ids);
    }
    const baseline_lookups = hashLookupCount(&stats[0]);
    const candidate_lookups = hashLookupCount(&stats[1]);
    const baseline_probes = hashProbeCount(&stats[0]);
    const candidate_probes = hashProbeCount(&stats[1]);
    if (candidate_lookups > baseline_lookups) return error.VerificationFailed;
    if (candidate_probes > baseline_probes) return error.VerificationFailed;
    const lookups_saved = baseline_lookups - candidate_lookups;
    if (lookups_saved != stats[1].operand_filter_rejected_count) {
        return error.VerificationFailed;
    }
    std.debug.print(
        "{s}/{s} counters: operand_rejections={d} hash_lookups_saved={d} " ++
            "hash_probes_saved={d} filter_off[lookups={d},probes={d}] " ++
            "filter_on[lookups={d},probes={d}]\n",
        .{
            model_name,
            corpus_spec.name,
            stats[1].operand_filter_rejected_count,
            lookups_saved,
            baseline_probes - candidate_probes,
            baseline_lookups,
            baseline_probes,
            candidate_lookups,
            candidate_probes,
        },
    );
}

fn encodeOnce(worker: *zztok.Worker, text: []const u8, output: []u32) !usize {
    const outcome = try worker.encodeSlice(text, output);
    return switch (outcome) {
        .ok => |id_count| id_count,
        .space_left => error.OutputTooSmall,
    };
}

fn expectSameIds(actual: []const u32, expected: []const u32) !void {
    if (!std.mem.eql(u32, actual, expected)) return error.VerificationFailed;
}

fn hashLookupCount(stats: *const bpe.Stats) u64 {
    return stats.hash_hit_count + stats.hash_miss_count;
}

fn hashProbeCount(stats: *const bpe.Stats) u64 {
    return stats.hash_hit_probe_count + stats.hash_miss_probe_count;
}

fn printMeasurements(
    model_name: []const u8,
    corpus_name: []const u8,
    configuration_name: []const u8,
    id_count: usize,
    throughputs: []f64,
    elapsed_samples_ns: []u64,
    total_elapsed_ns: u64,
) void {
    std.sort.pdq(f64, throughputs, {}, comptime std.sort.asc(f64));
    std.sort.pdq(u64, elapsed_samples_ns, {}, comptime std.sort.asc(u64));
    const median_ns = elapsed_samples_ns[elapsed_samples_ns.len / 2];
    const median_ms = @as(f64, @floatFromInt(median_ns)) / std.time.ns_per_ms;
    const total_ms = @as(f64, @floatFromInt(total_elapsed_ns)) / std.time.ns_per_ms;
    std.debug.print(
        "{s}/{s} {s}: ids={d} median={d:.3} MB/s min={d:.3} max={d:.3} " ++
            "median_encode_ms={d:.3} total_encode_ms={d:.3} runs=",
        .{
            model_name,
            corpus_name,
            configuration_name,
            id_count,
            throughputs[throughputs.len / 2],
            throughputs[0],
            throughputs[throughputs.len - 1],
            median_ms,
            total_ms,
        },
    );
    for (throughputs) |throughput| std.debug.print("{d:.3},", .{throughput});
    std.debug.print("\n", .{});
}
