const std = @import("std");
const zztok = @import("zztok");
const compiler = zztok.compile;
const worker_module = zztok.worker;
const bpe = zztok.bpe;
const scanner = zztok.scanner;
const nfc = zztok.nfc;

const model_path = "models/qwen35-4b/tokenizer.json";
const corpus_paths = [_][]const u8{
    "fixtures/english.txt",
    "fixtures/chinese.txt",
    "fixtures/math-latex.txt",
};
const runs_default: usize = 7;
const runs_max: usize = 15;
// Review-#3 attribution: interleaved A/B of the geometry-carrying reference
// kernels (.incremental, .heap) against the geometry-free production kernels
// (.incremental_flat, .heap_flat), with .scan as the exhaustive floor and
// .adaptive_tiny as the production default dispatch.
const algorithms = [_]bpe.Algorithm{
    .scan,
    .incremental,
    .incremental_flat,
    .heap,
    .heap_flat,
    .adaptive_tiny,
};

const Options = struct {
    run_count: usize = runs_default,
    bpe_only: bool = false,
    model_info: bool = false,
    verify_edges: bool = false,
    scaling: bool = false,
};

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("bench_bpe: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn run(init: std.process.Init) !void {
    const options = try parseOptions(init);
    const gpa = init.gpa;
    const io = init.io;
    const source = try std.Io.Dir.cwd().readFileAlloc(
        io,
        model_path,
        gpa,
        .limited(32 * 1024 * 1024),
    );
    defer gpa.free(source);
    const model = try compiler.compileFromJson(gpa, source);
    defer model.deinit();
    var dense_rank_max: u32 = 0;
    var dense_entry_count: u64 = 0;
    for (model.dense_pair_rank.ranks) |rank| {
        if (rank != bpe.no_rank) {
            dense_rank_max = @max(dense_rank_max, rank);
            dense_entry_count += 1;
        }
    }
    const pair_table_bytes = if (model.pair_rank.packed_layout)
        model.pair_rank.entries.len * @sizeOf(u64)
    else
        model.pair_rank.keys.len * @sizeOf(u64) + model.pair_rank.ranks.len * @sizeOf(u32);
    std.debug.print(
        "dense_rank_max={d} dense_entries={d} dense_bytes={d} " ++
            "pair_packed={s} pair_table_bytes={d}\n",
        .{
            dense_rank_max,
            dense_entry_count,
            @sizeOf(@TypeOf(model.dense_pair_rank.ranks)),
            if (model.pair_rank.packed_layout) "true" else "false",
            pair_table_bytes,
        },
    );
    if (options.model_info) return;
    if (options.verify_edges) {
        try verifyEdges(gpa, io, model);
        return;
    }
    const baseline_model = try compiler.compileFromJson(gpa, source);
    defer baseline_model.deinit();
    const baseline_pair_rank = try zztok.index.PairRank.buildLegacy(gpa, baseline_model.merges);
    const replaced_pair_rank = baseline_model.pair_rank;
    baseline_model.pair_rank = baseline_pair_rank;
    @constCast(replaced_pair_rank).deinit();
    if (options.scaling) {
        try benchmarkScaling(gpa, io, model, baseline_model, options.run_count);
        return;
    }
    if (options.bpe_only) {
        std.debug.print(
            "model={s} stage=bpe-only cache=0 runs={d}\n",
            .{ model_path, options.run_count },
        );
        for (corpus_paths) |path| {
            try benchmarkBpeOnly(gpa, io, model, baseline_model, path, options.run_count);
        }
        return;
    }
    var worker = try worker_module.Worker.init(model, .{
        .cache_capacity = 0,
        .backend = .scalar,
    });
    defer worker.deinit();
    var baseline_worker = try worker_module.Worker.init(baseline_model, .{
        .cache_capacity = 0,
        .backend = .scalar,
    });
    defer baseline_worker.deinit();

    std.debug.print("model={s} cache=0 runs={d}\n", .{ model_path, options.run_count });
    for (corpus_paths) |path| {
        try benchmarkCorpus(gpa, io, &worker, &baseline_worker, path, options.run_count);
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
        if (std.mem.eql(u8, argument, "--bpe-only")) {
            options.bpe_only = true;
            argument_index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--model-info")) {
            options.model_info = true;
            argument_index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--verify-edges")) {
            options.verify_edges = true;
            argument_index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--scaling")) {
            options.scaling = true;
            argument_index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--runs")) {
            argument_index += 1;
            if (argument_index >= args.len) return error.InvalidArguments;
            options.run_count = std.fmt.parseInt(usize, args[argument_index], 10) catch {
                return error.InvalidArguments;
            };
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

fn benchmarkCorpus(
    gpa: std.mem.Allocator,
    io: std.Io,
    worker: *worker_module.Worker,
    baseline_worker: *worker_module.Worker,
    path: []const u8,
    run_count: usize,
) !void {
    const text = try std.Io.Dir.cwd().readFileAlloc(
        io,
        path,
        gpa,
        .limited(8 * 1024 * 1024),
    );
    defer gpa.free(text);
    const ids = try gpa.alloc(u32, text.len);
    defer gpa.free(ids);

    const warm_worker = workerForAlgorithm(worker, baseline_worker, algorithms[0]);
    warm_worker.bpe_scratch.algorithm = algorithms[0];
    const warm_count = try encodeOnce(warm_worker, text, ids);
    const expected_ids = try gpa.dupe(u32, ids[0..warm_count]);
    defer gpa.free(expected_ids);
    var algorithm_index: usize = 1;
    while (algorithm_index < algorithms.len) : (algorithm_index += 1) {
        const active_worker = workerForAlgorithm(
            worker,
            baseline_worker,
            algorithms[algorithm_index],
        );
        active_worker.bpe_scratch.algorithm = algorithms[algorithm_index];
        const id_count = try encodeOnce(active_worker, text, ids);
        try expectSameIds(ids[0..id_count], expected_ids);
    }

    var throughputs: [algorithms.len][runs_max]f64 = undefined;
    var run_index: usize = 0;
    while (run_index < run_count) : (run_index += 1) {
        var order_index: usize = 0;
        while (order_index < algorithms.len) : (order_index += 1) {
            algorithm_index = (order_index + run_index) % algorithms.len;
            const active_worker = workerForAlgorithm(
                worker,
                baseline_worker,
                algorithms[algorithm_index],
            );
            active_worker.bpe_scratch.algorithm = algorithms[algorithm_index];
            const start = std.Io.Clock.awake.now(io).nanoseconds;
            const id_count = try encodeOnce(active_worker, text, ids);
            const elapsed_ns = std.Io.Clock.awake.now(io).nanoseconds - start;
            try expectSameIds(ids[0..id_count], expected_ids);
            if (elapsed_ns <= 0) return error.ClockUnavailable;
            const elapsed_seconds = @as(f64, @floatFromInt(elapsed_ns)) / std.time.ns_per_s;
            throughputs[algorithm_index][run_index] =
                @as(f64, @floatFromInt(text.len)) / elapsed_seconds / 1_000_000;
        }
    }

    for (algorithms, 0..) |algorithm, result_index| {
        const measured = throughputs[result_index][0..run_count];
        std.sort.pdq(f64, measured, {}, comptime std.sort.asc(f64));
        const median = measured[run_count / 2];
        std.debug.print(
            "{s} {s}: bytes={d} ids={d} median={d:.3} MB/s min={d:.3} max={d:.3} runs=",
            .{
                path,
                @tagName(algorithm),
                text.len,
                expected_ids.len,
                median,
                measured[0],
                measured[run_count - 1],
            },
        );
        for (measured) |throughput| {
            std.debug.print("{d:.3},", .{throughput});
        }
        std.debug.print("\n", .{});

        var stats: bpe.Stats = .{};
        const active_worker = workerForAlgorithm(worker, baseline_worker, algorithm);
        active_worker.bpe_scratch.algorithm = algorithm;
        active_worker.bpe_scratch.statistics = &stats;
        const profile_count = try encodeOnce(active_worker, text, ids);
        active_worker.bpe_scratch.statistics = null;
        try expectSameIds(ids[0..profile_count], expected_ids);
        printStats(path, algorithm, &stats);
    }
}

fn workerForAlgorithm(
    optimized: *worker_module.Worker,
    baseline: *worker_module.Worker,
    algorithm: bpe.Algorithm,
) *worker_module.Worker {
    return if (algorithm == .scan) baseline else optimized;
}

fn modelForAlgorithm(
    optimized: *const zztok.Model,
    baseline: *const zztok.Model,
    algorithm: bpe.Algorithm,
) *const zztok.Model {
    return if (algorithm == .scan) baseline else optimized;
}

fn printStats(path: []const u8, algorithm: bpe.Algorithm, stats: *const bpe.Stats) void {
    const dense_count = stats.dense_hit_count + stats.dense_miss_count;
    const hash_count = stats.hash_hit_count + stats.hash_miss_count;
    std.debug.print(
        "{s} {s} counters: pretokens={d} max_pretoken={d} merges={d} candidates={d} " ++
            "bitmap_rejected={d} dense={d} (hit={d}) hash={d} (hit={d},miss={d}) " ++
            "hash_probes[hit={d},miss={d}] heap[push={d},pop={d},stale={d}] " ++
            "dense_ranks[0,1,2,3,4,5]=[{d},{d},{d},{d},{d},{d}] " ++
            "final_lengths[1,2,3,4,5-8,9-16,17+]=[{d},{d},{d},{d},{d},{d},{d}]\n",
        .{
            path,
            @tagName(algorithm),
            stats.pre_token_count,
            stats.pre_token_length_max,
            stats.merge_iteration_count,
            stats.pair_candidate_count,
            stats.bitmap_rejected_count,
            dense_count,
            stats.dense_hit_count,
            hash_count,
            stats.hash_hit_count,
            stats.hash_miss_count,
            stats.hash_hit_probe_count,
            stats.hash_miss_probe_count,
            stats.heap_push_count,
            stats.heap_pop_count,
            stats.heap_stale_pop_count,
            stats.dense_rank_buckets[0],
            stats.dense_rank_buckets[1],
            stats.dense_rank_buckets[2],
            stats.dense_rank_buckets[3],
            stats.dense_rank_buckets[4],
            stats.dense_rank_buckets[5],
            stats.final_piece_lengths[1],
            stats.final_piece_lengths[2],
            stats.final_piece_lengths[3],
            stats.final_piece_lengths[4],
            sumLengths(stats, 5, 9),
            sumLengths(stats, 9, 17),
            stats.final_piece_lengths[17],
        },
    );
}

fn sumLengths(stats: *const bpe.Stats, start: usize, end: usize) u64 {
    var sum: u64 = 0;
    for (stats.final_piece_lengths[start..end]) |count| sum += count;
    return sum;
}

fn benchmarkBpeOnly(
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *const zztok.Model,
    baseline_model: *const zztok.Model,
    path: []const u8,
    run_count: usize,
) !void {
    const text = try std.Io.Dir.cwd().readFileAlloc(
        io,
        path,
        gpa,
        .limited(8 * 1024 * 1024),
    );
    defer gpa.free(text);
    var normalized: std.ArrayList(u8) = .empty;
    defer normalized.deinit(gpa);
    if (nfc.isNfcQuickCheck(text)) {
        try normalized.appendSlice(gpa, text);
    } else {
        try nfc.nfc(gpa, text, &normalized);
    }
    var splits: std.ArrayList(scanner.Split) = .empty;
    defer splits.deinit(gpa);
    try scanner.split(gpa, normalized.items, &splits);
    var scratch: bpe.Scratch = .{};
    defer scratch.deinit(gpa);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);

    scratch.algorithm = algorithms[0];
    const warm_model = modelForAlgorithm(model, baseline_model, algorithms[0]);
    try encodeSplits(gpa, warm_model, &scratch, normalized.items, splits.items, &ids);
    const expected_ids = try gpa.dupe(u32, ids.items);
    defer gpa.free(expected_ids);
    var algorithm_index: usize = 1;
    while (algorithm_index < algorithms.len) : (algorithm_index += 1) {
        scratch.algorithm = algorithms[algorithm_index];
        const active_model = modelForAlgorithm(
            model,
            baseline_model,
            algorithms[algorithm_index],
        );
        try encodeSplits(gpa, active_model, &scratch, normalized.items, splits.items, &ids);
        try expectSameIds(ids.items, expected_ids);
    }

    var throughputs: [algorithms.len][runs_max]f64 = undefined;
    var run_index: usize = 0;
    while (run_index < run_count) : (run_index += 1) {
        var order_index: usize = 0;
        while (order_index < algorithms.len) : (order_index += 1) {
            algorithm_index = (order_index + run_index) % algorithms.len;
            scratch.algorithm = algorithms[algorithm_index];
            const active_model = modelForAlgorithm(
                model,
                baseline_model,
                algorithms[algorithm_index],
            );
            const start = std.Io.Clock.awake.now(io).nanoseconds;
            try encodeSplits(gpa, active_model, &scratch, normalized.items, splits.items, &ids);
            const elapsed_ns = std.Io.Clock.awake.now(io).nanoseconds - start;
            try expectSameIds(ids.items, expected_ids);
            if (elapsed_ns <= 0) return error.ClockUnavailable;
            const elapsed_seconds = @as(f64, @floatFromInt(elapsed_ns)) / std.time.ns_per_s;
            throughputs[algorithm_index][run_index] =
                @as(f64, @floatFromInt(normalized.items.len)) / elapsed_seconds / 1_000_000;
        }
    }

    for (algorithms, 0..) |algorithm, result_index| {
        const measured = throughputs[result_index][0..run_count];
        std.sort.pdq(f64, measured, {}, comptime std.sort.asc(f64));
        std.debug.print(
            "{s} bpe-only {s}: median={d:.3} MB/s min={d:.3} max={d:.3} runs=",
            .{
                path,
                @tagName(algorithm),
                measured[run_count / 2],
                measured[0],
                measured[run_count - 1],
            },
        );
        for (measured) |throughput| std.debug.print("{d:.3},", .{throughput});
        std.debug.print("\n", .{});
        var stats: bpe.Stats = .{};
        scratch.algorithm = algorithm;
        scratch.statistics = &stats;
        const active_model = modelForAlgorithm(model, baseline_model, algorithm);
        try encodeSplits(gpa, active_model, &scratch, normalized.items, splits.items, &ids);
        scratch.statistics = null;
        try expectSameIds(ids.items, expected_ids);
        printStats(path, algorithm, &stats);
    }
}

fn encodeSplits(
    gpa: std.mem.Allocator,
    model: *const zztok.Model,
    scratch: *bpe.Scratch,
    normalized: []const u8,
    splits: []const scanner.Split,
    ids: *std.ArrayList(u32),
) !void {
    ids.clearRetainingCapacity();
    for (splits) |range| {
        try bpe.encode(
            gpa,
            model,
            scratch,
            normalized[range.start..range.end],
            ids,
        );
    }
}

const ScalingPattern = enum {
    a,
    space,
    punctuation,
    alternating,
    cjk,
    base64,
};

fn benchmarkScaling(
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *zztok.Model,
    baseline_model: *zztok.Model,
    run_count: usize,
) !void {
    const buffer = try gpa.alloc(u8, 65536);
    defer gpa.free(buffer);
    std.debug.print("scaling: runs={d} baseline scan skipped above 1024-byte pretokens\n", .{
        run_count,
    });
    for (std.meta.tags(ScalingPattern)) |pattern| {
        var byte_count: usize = 16;
        while (byte_count <= buffer.len) : (byte_count *= 2) {
            try benchmarkScalingCase(
                gpa,
                io,
                model,
                baseline_model,
                pattern,
                buffer[0..byte_count],
                run_count,
            );
        }
    }
}

fn benchmarkScalingCase(
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *zztok.Model,
    baseline_model: *zztok.Model,
    pattern: ScalingPattern,
    buffer: []u8,
    run_count: usize,
) !void {
    const actual_count = fillScalingInput(pattern, buffer);
    const input = buffer[0..actual_count];
    var splits: std.ArrayList(scanner.Split) = .empty;
    defer splits.deinit(gpa);
    try scanner.split(gpa, input, &splits);
    var pretoken_length_max: usize = 0;
    for (splits.items) |range| {
        pretoken_length_max = @max(pretoken_length_max, range.end - range.start);
    }
    var enabled: [algorithms.len]bool = undefined;
    for (algorithms, 0..) |algorithm, algorithm_index| {
        enabled[algorithm_index] = algorithm != .scan or pretoken_length_max <= 1024;
    }
    const reference_index = algorithms.len - 1;
    std.debug.assert(enabled[reference_index]);

    var scratch: bpe.Scratch = .{};
    defer scratch.deinit(gpa);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    scratch.algorithm = algorithms[reference_index];
    const warm_model = modelForAlgorithm(model, baseline_model, algorithms[reference_index]);
    try encodeSplits(gpa, warm_model, &scratch, input, splits.items, &ids);
    const expected_ids = try gpa.dupe(u32, ids.items);
    defer gpa.free(expected_ids);
    for (algorithms, 0..) |algorithm, algorithm_index| {
        if (!enabled[algorithm_index]) continue;
        scratch.algorithm = algorithm;
        const active_model = modelForAlgorithm(model, baseline_model, algorithm);
        try encodeSplits(gpa, active_model, &scratch, input, splits.items, &ids);
        try expectSameIds(ids.items, expected_ids);
    }

    const repetition_count = @max(@as(usize, 1), 262144 / actual_count);
    var throughputs: [algorithms.len][runs_max]f64 = undefined;
    var run_index: usize = 0;
    while (run_index < run_count) : (run_index += 1) {
        var order_index: usize = 0;
        while (order_index < algorithms.len) : (order_index += 1) {
            const algorithm_index = (order_index + run_index) % algorithms.len;
            if (!enabled[algorithm_index]) continue;
            scratch.algorithm = algorithms[algorithm_index];
            const active_model = modelForAlgorithm(
                model,
                baseline_model,
                algorithms[algorithm_index],
            );
            const start = std.Io.Clock.awake.now(io).nanoseconds;
            var repetition_index: usize = 0;
            while (repetition_index < repetition_count) : (repetition_index += 1) {
                try encodeSplits(gpa, active_model, &scratch, input, splits.items, &ids);
            }
            const elapsed_ns = std.Io.Clock.awake.now(io).nanoseconds - start;
            try expectSameIds(ids.items, expected_ids);
            if (elapsed_ns <= 0) return error.ClockUnavailable;
            const elapsed_seconds = @as(f64, @floatFromInt(elapsed_ns)) / std.time.ns_per_s;
            const timed_bytes = actual_count * repetition_count;
            throughputs[algorithm_index][run_index] =
                @as(f64, @floatFromInt(timed_bytes)) / elapsed_seconds / 1_000_000;
        }
    }

    for (algorithms, 0..) |algorithm, algorithm_index| {
        if (!enabled[algorithm_index]) continue;
        const measured = throughputs[algorithm_index][0..run_count];
        std.sort.pdq(f64, measured, {}, comptime std.sort.asc(f64));
        const median = measured[run_count / 2];
        var stats: bpe.Stats = .{};
        scratch.algorithm = algorithm;
        scratch.statistics = &stats;
        const active_model = modelForAlgorithm(model, baseline_model, algorithm);
        try encodeSplits(gpa, active_model, &scratch, input, splits.items, &ids);
        scratch.statistics = null;
        try expectSameIds(ids.items, expected_ids);
        const dense_count = stats.dense_hit_count + stats.dense_miss_count;
        const hash_count = stats.hash_hit_count + stats.hash_miss_count;
        std.debug.print(
            "scale {s} bytes={d} splits={d} max={d} {s}: {d:.3} MB/s " ++
                "spread=[{d:.3},{d:.3}] ids={d} merges={d} candidates={d} " ++
                "dense={d} hash={d} heap=[{d},{d},{d}] scratch={d}\n",
            .{
                @tagName(pattern),
                actual_count,
                splits.items.len,
                pretoken_length_max,
                @tagName(algorithm),
                median,
                measured[0],
                measured[run_count - 1],
                expected_ids.len,
                stats.merge_iteration_count,
                stats.pair_candidate_count,
                dense_count,
                hash_count,
                stats.heap_push_count,
                stats.heap_pop_count,
                stats.heap_stale_pop_count,
                scratchCapacityBytes(&scratch),
            },
        );
    }
}

fn fillScalingInput(pattern: ScalingPattern, buffer: []u8) usize {
    switch (pattern) {
        .a => {
            @memset(buffer, 'a');
            return buffer.len;
        },
        .space => {
            @memset(buffer, ' ');
            return buffer.len;
        },
        .punctuation => {
            @memset(buffer, '!');
            return buffer.len;
        },
        .alternating => {
            for (buffer, 0..) |*byte, index| byte.* = if (index % 2 == 0) 'a' else 'b';
            return buffer.len;
        },
        .cjk => {
            const unit = "中";
            var offset: usize = 0;
            while (offset + unit.len <= buffer.len) : (offset += unit.len) {
                @memcpy(buffer[offset..][0..unit.len], unit);
            }
            return offset;
        },
        .base64 => {
            const alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            var state: u64 = 0x4d595df4d0f33173;
            for (buffer) |*byte| {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                state *%= 0x2545f4914f6cdd1d;
                byte.* = alphabet[state % alphabet.len];
            }
            return buffer.len;
        },
    }
}

fn scratchCapacityBytes(scratch: *const bpe.Scratch) usize {
    const word_capacity = scratch.previous.capacity + scratch.next.capacity +
        scratch.start.capacity + scratch.length.capacity + scratch.id.capacity +
        scratch.rank.capacity;
    return word_capacity * @sizeOf(u32) +
        scratch.candidates.capacity * @sizeOf(@TypeOf(scratch.candidates.items[0]));
}

const GoldenRecord = struct {
    input_hex: []const u8,
    ids: []const u32,
    note: []const u8 = "",
};

fn verifyEdges(gpa: std.mem.Allocator, io: std.Io, model: *zztok.Model) !void {
    try verifyModelIndexes(model);
    var worker = try worker_module.Worker.init(model, .{
        .cache_capacity = 0,
        .backend = .scalar,
    });
    defer worker.deinit();
    const worker_paths = [_][]const u8{
        "tests/fixtures/golden-edges/bpe_selection.jsonl",
        "tests/fixtures/golden-edges/scanner.jsonl",
        "tests/fixtures/golden-edges/normalization.jsonl",
        "tests/fixtures/golden-edges/normalization_gaps.jsonl",
    };
    var record_count: usize = 0;
    for (worker_paths) |path| {
        record_count += try verifyWorkerEdgeFile(gpa, io, &worker, path);
    }
    if (record_count != 96) return error.VerificationFailed;
    const direct_count = try verifyReachabilityEdges(gpa, io, model);
    if (direct_count != 201) return error.VerificationFailed;
    const golden_paths = [_][]const u8{
        "tests/fixtures/golden/core_grammar.jsonl",
        "tests/fixtures/golden/unicode.jsonl",
        "tests/fixtures/golden/added_tokens.jsonl",
        "tests/fixtures/golden/pathological.jsonl",
        "tests/fixtures/golden/vocab_sample.jsonl",
        "tests/fixtures/golden/corpus_sample.jsonl",
    };
    var golden_count: usize = 0;
    for (golden_paths) |path| {
        golden_count += try verifyWorkerEdgeFile(gpa, io, &worker, path);
    }
    if (golden_count != 6433) return error.VerificationFailed;
    std.debug.print(
        "golden: {d} base + {d} edge pipeline + {d} direct-BPE records OK\n",
        .{ golden_count, record_count, direct_count },
    );
}

fn verifyModelIndexes(model: *const zztok.Model) !void {
    for (model.merges, 0..) |merge, rank| {
        const left = model.vocabString(merge.left_id);
        const right = model.vocabString(merge.right_id);
        const result = model.vocabString(merge.result_id);
        if (!model.boundary_bitmap.mayMerge(left[left.len - 1], right[0])) {
            return error.VerificationFailed;
        }
        if (model.pair_rank.rank(merge.left_id, merge.right_id) != rank) {
            return error.VerificationFailed;
        }
        if (!zztok.index.eqlConcat(result, left, right)) return error.VerificationFailed;
    }
    for (0..256) |left_byte| {
        const left_id = model.byte_to_id[left_byte];
        const left = model.vocabString(left_id);
        if (left.len != 1) return error.VerificationFailed;
        if (left[0] != left_byte) return error.VerificationFailed;
        for (0..256) |right_byte| {
            const right_id = model.byte_to_id[right_byte];
            const expected = model.pair_rank.rank(left_id, right_id);
            const actual = model.dense_pair_rank.ranks[left_byte * 256 + right_byte];
            if (actual != expected) return error.VerificationFailed;
        }
    }
    std.debug.print("indexes: all merges, dense entries, and byte ids OK\n", .{});
}

fn verifyWorkerEdgeFile(
    gpa: std.mem.Allocator,
    io: std.Io,
    worker: *worker_module.Worker,
    path: []const u8,
) !usize {
    const contents = try std.Io.Dir.cwd().readFileAlloc(
        io,
        path,
        gpa,
        .limited(64 * 1024 * 1024),
    );
    defer gpa.free(contents);
    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(gpa);
    var actual_ids: std.ArrayList(u32) = .empty;
    defer actual_ids.deinit(gpa);
    var record_count: usize = 0;
    var lines = std.mem.splitScalar(u8, contents, '\n');
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        var parsed = try std.json.parseFromSlice(
            GoldenRecord,
            gpa,
            line,
            .{ .ignore_unknown_fields = true },
        );
        defer parsed.deinit();
        input.clearRetainingCapacity();
        actual_ids.clearRetainingCapacity();
        try appendHexDecoded(gpa, parsed.value.input_hex, &input);
        try worker.encodeAppend(input.items, &actual_ids);
        try expectSameIds(actual_ids.items, parsed.value.ids);
        record_count += 1;
    }
    return record_count;
}

fn verifyReachabilityEdges(gpa: std.mem.Allocator, io: std.Io, model: *zztok.Model) !usize {
    const path = "tests/fixtures/golden-edges/vocab_reachability.jsonl";
    const contents = try std.Io.Dir.cwd().readFileAlloc(
        io,
        path,
        gpa,
        .limited(8 * 1024 * 1024),
    );
    defer gpa.free(contents);
    var scratch: bpe.Scratch = .{};
    defer scratch.deinit(gpa);
    var actual_ids: std.ArrayList(u32) = .empty;
    defer actual_ids.deinit(gpa);
    var record_count: usize = 0;
    var lines = std.mem.splitScalar(u8, contents, '\n');
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        var parsed = try std.json.parseFromSlice(
            GoldenRecord,
            gpa,
            line,
            .{ .ignore_unknown_fields = true },
        );
        defer parsed.deinit();
        const id_marker = std.mem.indexOf(u8, parsed.value.note, "id=") orelse {
            return error.InvalidFixture;
        };
        const id_start = id_marker + 3;
        const id_end = std.mem.indexOfScalarPos(u8, parsed.value.note, id_start, ' ') orelse {
            return error.InvalidFixture;
        };
        const id = try std.fmt.parseInt(u32, parsed.value.note[id_start..id_end], 10);
        actual_ids.clearRetainingCapacity();
        try bpe.encode(gpa, model, &scratch, model.vocabString(id), &actual_ids);
        try expectSameIds(actual_ids.items, parsed.value.ids);
        record_count += 1;
    }
    return record_count;
}

fn appendHexDecoded(
    gpa: std.mem.Allocator,
    hex: []const u8,
    out: *std.ArrayList(u8),
) !void {
    if (hex.len % 2 != 0) return error.InvalidFixture;
    try out.ensureUnusedCapacity(gpa, hex.len / 2);
    var index: usize = 0;
    while (index < hex.len) : (index += 2) {
        const high = try hexNibble(hex[index]);
        const low = try hexNibble(hex[index + 1]);
        out.appendAssumeCapacity((high << 4) | low);
    }
}

fn hexNibble(byte: u8) !u8 {
    if (byte >= '0') {
        if (byte <= '9') return byte - '0';
    }
    if (byte >= 'a') {
        if (byte <= 'f') return byte - 'a' + 10;
    }
    if (byte >= 'A') {
        if (byte <= 'F') return byte - 'A' + 10;
    }
    return error.InvalidFixture;
}

fn expectSameIds(actual: []const u32, expected: []const u32) !void {
    if (!std.mem.eql(u32, actual, expected)) return error.VerificationFailed;
}

fn encodeOnce(
    worker: *worker_module.Worker,
    text: []const u8,
    ids: []u32,
) !usize {
    const outcome = try worker.encodeSlice(text, ids);
    return switch (outcome) {
        .ok => |id_count| id_count,
        .space_left => error.VerificationFailed,
    };
}
