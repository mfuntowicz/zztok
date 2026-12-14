// Stage-level instrumentation and end-to-end throughput for the real Worker path.
// Run from the repository root:
//   zig run -OReleaseFast --dep zztok -Mroot=tools/bench_pipeline.zig -Mzztok=src/root.zig
const std = @import("std");
const zztok = @import("zztok");

const runs_default: usize = 5;
const runs_max: usize = 15;
const model_path_default = "models/qwen35-4b/tokenizer.json";

const CorpusSpec = struct {
    name: []const u8,
    path: []const u8,
};

const corpus_specs = [_]CorpusSpec{
    .{ .name = "english", .path = "fixtures/english.txt" },
    .{ .name = "chinese", .path = "fixtures/chinese.txt" },
    .{ .name = "math-latex", .path = "fixtures/math-latex.txt" },
};

const AbMode = enum {
    cumulative,
    added,
    nfc,
    islands,
};

const Options = struct {
    model_path: []const u8 = model_path_default,
    run_count: usize = runs_default,
    cache_capacity: usize = 0,
    corpus_filter: ?[]const u8 = null,
    fine: bool = false,
    ab_mode: ?AbMode = null,
    profile_force_off: bool = false,
    verify_nfc: bool = false,
    p5_pair_lookup: zztok.worker.P5PairLookup = .auto,
    p5_dispatch_stats: bool = false,
};

const RunProfile = struct {
    stats: zztok.encode.ProfileStats,
    id_count: usize,
};

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("bench_pipeline: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn run(init: std.process.Init) !void {
    const options = try parseOptions(init);
    const gpa = init.gpa;
    const io = init.io;
    if (options.verify_nfc) {
        try verifyNfcIdentity(gpa);
        return;
    }
    const source = try std.Io.Dir.cwd().readFileAlloc(
        io,
        options.model_path,
        gpa,
        .limited(32 * 1024 * 1024),
    );
    defer gpa.free(source);
    const model = try zztok.compile.compileFromJson(gpa, source);
    defer model.deinit();

    std.debug.print(
        "pipeline model={s} cache={d} runs={d} clock_ns={d:.1}\n",
        .{ options.model_path, options.cache_capacity, options.run_count, try clockCostNs(io) },
    );
    for (corpus_specs) |spec| {
        if (options.corpus_filter) |name| {
            if (!std.mem.eql(u8, name, spec.name)) continue;
        }
        try benchmarkCorpus(gpa, io, model, spec, options);
    }
}

fn parseOptions(init: std.process.Init) !Options {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var options: Options = .{};
    var argument_index: usize = 1;
    while (argument_index < args.len) {
        const argument = args[argument_index];
        if (std.mem.eql(u8, argument, "--model")) {
            argument_index += 1;
            if (argument_index >= args.len) return error.InvalidArguments;
            options.model_path = args[argument_index];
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
        if (std.mem.eql(u8, argument, "--cache")) {
            argument_index += 1;
            if (argument_index >= args.len) return error.InvalidArguments;
            options.cache_capacity = std.fmt.parseInt(
                usize,
                args[argument_index],
                10,
            ) catch return error.InvalidArguments;
            argument_index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--corpus")) {
            argument_index += 1;
            if (argument_index >= args.len) return error.InvalidArguments;
            options.corpus_filter = args[argument_index];
            argument_index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--fine")) {
            options.fine = true;
            argument_index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--ab")) {
            options.ab_mode = .cumulative;
            argument_index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--ab-added")) {
            options.ab_mode = .added;
            argument_index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--ab-nfc")) {
            options.ab_mode = .nfc;
            argument_index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--ab-islands")) {
            options.ab_mode = .islands;
            argument_index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--profile-force-off")) {
            options.profile_force_off = true;
            argument_index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--verify-nfc")) {
            options.verify_nfc = true;
            argument_index += 1;
            continue;
        }
        if (std.mem.startsWith(u8, argument, "--p5-pair-lookup=")) {
            const value = argument["--p5-pair-lookup=".len..];
            if (std.mem.eql(u8, value, "generic")) {
                options.p5_pair_lookup = .generic;
            } else if (std.mem.eql(u8, value, "packed18-qwen")) {
                options.p5_pair_lookup = .packed18_qwen;
            } else if (std.mem.eql(u8, value, "packed18")) {
                options.p5_pair_lookup = .packed18;
            } else {
                return error.InvalidArguments;
            }
            argument_index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--p5-dispatch-stats")) {
            options.p5_dispatch_stats = true;
            argument_index += 1;
            continue;
        }
        return error.InvalidArguments;
    }
    if (options.corpus_filter) |name| {
        var found = false;
        for (corpus_specs) |spec| {
            if (std.mem.eql(u8, name, spec.name)) found = true;
        }
        if (!found) return error.InvalidArguments;
    }
    if (options.profile_force_off) {
        if (options.ab_mode == null) return error.InvalidArguments;
        if (options.ab_mode.? != .cumulative) return error.InvalidArguments;
    }
    return options;
}

fn benchmarkCorpus(
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *const zztok.Model,
    spec: CorpusSpec,
    options: Options,
) !void {
    const text = try std.Io.Dir.cwd().readFileAlloc(
        io,
        spec.path,
        gpa,
        .limited(8 * 1024 * 1024),
    );
    defer gpa.free(text);
    const output = try gpa.alloc(u32, text.len);
    defer gpa.free(output);
    var worker = try zztok.Worker.init(model, .{
        .cache_capacity = options.cache_capacity,
        .backend = .scalar,
        .p5_pair_lookup = options.p5_pair_lookup,
    });
    defer worker.deinit();
    var baseline_storage: ?zztok.Worker = if (options.ab_mode != null)
        try zztok.Worker.init(model, .{
            .cache_capacity = options.cache_capacity,
            .backend = .scalar,
            .p5_pair_lookup = options.p5_pair_lookup,
        })
    else
        null;
    defer if (baseline_storage) |*baseline| baseline.deinit();
    if (baseline_storage) |*baseline| {
        const mode = options.ab_mode.?;
        baseline.use_added_first_byte_skip = mode != .cumulative and mode != .added;
        baseline.use_nfc_identity_check = mode != .cumulative and mode != .nfc;
        baseline.use_nfc_islands = mode != .cumulative and mode != .islands;
    }

    const warm_count = try encodeOnce(&worker, text, output);
    const expected_ids = try gpa.dupe(u32, output[0..warm_count]);
    defer gpa.free(expected_ids);
    if (baseline_storage) |*baseline| {
        const baseline_count = try encodeOnce(baseline, text, output);
        try std.testing.expectEqualSlices(u32, expected_ids, output[0..baseline_count]);
    }
    const quick_verdict = zztok.nfc.isNfcQuickCheck(text);
    const normalized_len = worker.normalized.items.len;
    const split_count = worker.splits.items.len;
    const added_count = worker.added_events.items.len;
    try diagnoseNfc(spec.name, text);

    var throughputs: [2][runs_max]f64 = undefined;
    var profiles: [runs_max]RunProfile = undefined;
    const variant_count: usize = if (options.ab_mode != null) 2 else 1;
    for (0..options.run_count) |run_index| {
        for (0..variant_count) |order_index| {
            const variant_index = (order_index + run_index) % variant_count;
            const active = if (variant_index == 0)
                &worker
            else
                &baseline_storage.?;
            active.reset();
            const started = std.Io.Clock.awake.now(io).nanoseconds;
            const id_count = try encodeOnce(active, text, output);
            const elapsed_ns = std.Io.Clock.awake.now(io).nanoseconds - started;
            if (elapsed_ns <= 0) return error.ClockUnavailable;
            try std.testing.expectEqualSlices(u32, expected_ids, output[0..id_count]);
            const seconds = @as(f64, @floatFromInt(elapsed_ns)) / std.time.ns_per_s;
            throughputs[variant_index][run_index] =
                @as(f64, @floatFromInt(text.len)) / seconds / 1e6;
        }

        const profile_worker = if (options.profile_force_off)
            &baseline_storage.?
        else
            &worker;
        profile_worker.reset();
        var stats: zztok.encode.ProfileStats = .{};
        const profile_count = switch (try zztok.encode.encodeSliceProfiled(
            profile_worker,
            text,
            output,
            io,
            &stats,
            false,
            true,
        )) {
            .ok => |count| count,
            .space_left => return error.OutputTooSmall,
        };
        try std.testing.expectEqualSlices(u32, expected_ids, output[0..profile_count]);
        profiles[run_index] = .{ .stats = stats, .id_count = profile_count };
    }

    std.debug.print(
        "{s} shape: bytes={d} ids={d} normalized={d} splits={d} added={d} quick={s}\n",
        .{
            spec.name,
            text.len,
            expected_ids.len,
            normalized_len,
            split_count,
            added_count,
            if (quick_verdict) "true" else "false",
        },
    );
    printThroughput(
        spec.name,
        "optimized",
        text.len,
        expected_ids.len,
        throughputs[0][0..options.run_count],
    );
    if (options.ab_mode != null) {
        printThroughput(
            spec.name,
            "force-off",
            text.len,
            expected_ids.len,
            throughputs[1][0..options.run_count],
        );
    }
    try printCoarseProfile(spec.name, text.len, profiles[0..options.run_count]);

    if (options.fine) {
        worker.reset();
        var stats: zztok.encode.ProfileStats = .{};
        const profile_count = switch (try zztok.encode.encodeSliceProfiled(
            &worker,
            text,
            output,
            io,
            &stats,
            true,
            true,
        )) {
            .ok => |count| count,
            .space_left => return error.OutputTooSmall,
        };
        try std.testing.expectEqualSlices(u32, expected_ids, output[0..profile_count]);
        printFineProfile(spec.name, &stats);
    }

    worker.reset();
    var cache_stats: zztok.worker.CacheStats = .{};
    var bpe_stats: zztok.bpe.Stats = .{};
    worker.setCacheStats(&cache_stats);
    worker.bpe_scratch.statistics = &bpe_stats;
    const diagnostic_count = try encodeOnce(&worker, text, output);
    worker.setCacheStats(null);
    worker.bpe_scratch.statistics = null;
    try std.testing.expectEqualSlices(u32, expected_ids, output[0..diagnostic_count]);
    printCounters(spec.name, &cache_stats, &bpe_stats);
    if (options.p5_dispatch_stats) {
        const p5_stats: zztok.worker.P5DispatchStats = .{
            .pair_plan_selections = bpe_stats.pre_token_count,
            .sparse_rank_calls = bpe_stats.hash_hit_count + bpe_stats.hash_miss_count,
        };
        std.debug.print(
            "{s} p5 policies: pair_lookup={s}\n",
            .{ spec.name, @tagName(worker.pair_plan) },
        );
        std.debug.print(
            "{s} p5 dispatch: pair_plan_selections={d} sparse_rank_calls={d}\n",
            .{
                spec.name,
                p5_stats.pair_plan_selections,
                p5_stats.sparse_rank_calls,
            },
        );
    }
}

fn printThroughput(
    name: []const u8,
    variant: []const u8,
    byte_count: usize,
    id_count: usize,
    samples: []f64,
) void {
    std.sort.pdq(f64, samples, {}, comptime std.sort.asc(f64));
    const median = samples[samples.len / 2];
    std.debug.print(
        "{s} {s} end-to-end: bytes={d} ids={d} median={d:.3} MB/s " ++
            "min={d:.3} max={d:.3} runs=",
        .{
            name,
            variant,
            byte_count,
            id_count,
            median,
            samples[0],
            samples[samples.len - 1],
        },
    );
    for (samples) |throughput| std.debug.print("{d:.3},", .{throughput});
    std.debug.print("\n", .{});
}

fn encodeOnce(worker: *zztok.Worker, text: []const u8, output: []u32) !usize {
    return switch (try worker.encodeSlice(text, output)) {
        .ok => |count| count,
        .space_left => return error.OutputTooSmall,
    };
}

fn printCoarseProfile(
    name: []const u8,
    byte_count: usize,
    profiles: []const RunProfile,
) !void {
    const stages = [_]zztok.encode.ProfileStage{
        .validation,
        .added_scan,
        .nfc_verdict,
        .nfc_normalize,
        .scanner,
        .pre_tokens,
        .output_copy,
    };
    const total_ns = medianStage(profiles, .total);
    var stage_sum_ns: u64 = 0;
    std.debug.print("{s} coarse stage distribution (instrumented wall time):\n", .{name});
    for (stages) |stage| {
        const elapsed_ns = medianStage(profiles, stage);
        stage_sum_ns += elapsed_ns;
        std.debug.print(
            "  {s:14} {d:9.3} ms {d:6.2}% calls={d}\n",
            .{
                @tagName(stage),
                nanosecondsToMs(elapsed_ns),
                percentage(elapsed_ns, total_ns),
                medianCalls(profiles, stage),
            },
        );
    }
    const residual_ns = total_ns -| stage_sum_ns;
    std.debug.print(
        "  {s:14} {d:9.3} ms {d:6.2}%\n",
        .{ "glue+clocks", nanosecondsToMs(residual_ns), percentage(residual_ns, total_ns) },
    );
    std.debug.print(
        "  {s:14} {d:9.3} ms {d:6.2}% full_nfc_ms_per_MB={d:.3}\n",
        .{
            "total",
            nanosecondsToMs(total_ns),
            100.0,
            nanosecondsToMs(medianStage(profiles, .nfc_normalize)) *
                1_000_000.0 / @as(f64, @floatFromInt(byte_count)),
        },
    );
}

fn printFineProfile(name: []const u8, stats: *const zztok.encode.ProfileStats) void {
    std.debug.print(
        "{s} fine pre-token distribution (includes per-piece clock overhead):\n",
        .{name},
    );
    const stages = [_]zztok.encode.ProfileStage{
        .cache_lookup,
        .bpe,
        .cache_insert,
        .id_emit,
    };
    for (stages) |stage| {
        const stage_index = @backingInt(stage);
        std.debug.print(
            "  {s:14} {d:9.3} ms calls={d} ns_per_call={d:.1}\n",
            .{
                @tagName(stage),
                nanosecondsToMs(stats.elapsed_ns[stage_index]),
                stats.calls[stage_index],
                ratio(
                    stats.elapsed_ns[stage_index],
                    stats.calls[stage_index],
                ),
            },
        );
    }
}

fn printCounters(
    name: []const u8,
    cache_stats: *const zztok.worker.CacheStats,
    bpe_stats: *const zztok.bpe.Stats,
) void {
    std.debug.print(
        "{s} counters: pretokens={d} merges={d} pair_candidates={d} " ++
            "cache_lookups={d} cache_hits={d} hit_pct={d:.1} bpe_bytes={d}\n",
        .{
            name,
            bpe_stats.pre_token_count,
            bpe_stats.merge_iteration_count,
            bpe_stats.pair_candidate_count,
            cache_stats.lookups,
            cache_stats.hits,
            ratio(cache_stats.hits * 100, cache_stats.lookups),
            cache_stats.lookup_bytes - cache_stats.hit_bytes,
        },
    );
}

fn medianStage(profiles: []const RunProfile, stage: zztok.encode.ProfileStage) u64 {
    var values: [runs_max]u64 = undefined;
    const stage_index = @backingInt(stage);
    for (profiles, 0..) |profile, index| {
        values[index] = profile.stats.elapsed_ns[stage_index];
    }
    const measured = values[0..profiles.len];
    std.sort.pdq(u64, measured, {}, comptime std.sort.asc(u64));
    return measured[profiles.len / 2];
}

fn medianCalls(profiles: []const RunProfile, stage: zztok.encode.ProfileStage) u64 {
    var values: [runs_max]u64 = undefined;
    const stage_index = @backingInt(stage);
    for (profiles, 0..) |profile, index| {
        values[index] = profile.stats.calls[stage_index];
    }
    const measured = values[0..profiles.len];
    std.sort.pdq(u64, measured, {}, comptime std.sort.asc(u64));
    return measured[profiles.len / 2];
}

fn diagnoseNfc(name: []const u8, text: []const u8) !void {
    var byte_offset: usize = 0;
    var previous_start: ?usize = null;
    var previous_end: usize = 0;
    var previous_cp: u21 = 0;
    var non_ascii_count: u64 = 0;
    var decomposition_count: u64 = 0;
    var combining_count: u64 = 0;
    var hangul_count: u64 = 0;
    var composition_count: u64 = 0;
    var first_reported = false;
    while (byte_offset < text.len) {
        const start = byte_offset;
        const sequence_length = try std.unicode.utf8ByteSequenceLength(text[start]);
        const length: usize = sequence_length;
        if (length > text.len - start) return error.InvalidUtf8;
        const code_point = try std.unicode.utf8Decode(text[start..][0..length]);
        byte_offset += length;
        if (code_point < 0x80) {
            previous_start = start;
            previous_end = byte_offset;
            previous_cp = code_point;
            continue;
        }
        non_ascii_count += 1;
        var reason: ?[]const u8 = null;
        if (!zztok.nfc.isNfcQuickCheck(text[start..byte_offset])) {
            if (zztok.nfc_tables.canonicalDecomposition(code_point) != null) {
                reason = "canonical_decomposition";
                decomposition_count += 1;
            } else if (zztok.nfc_tables.combiningClass(code_point) != 0) {
                reason = "nonzero_combining_class";
                combining_count += 1;
            } else {
                reason = "hangul_syllable";
                hangul_count += 1;
            }
        } else if (previous_start) |prefix_start| {
            if (!zztok.nfc.isNfcQuickCheck(text[prefix_start..byte_offset])) {
                reason = "composition_pair";
                composition_count += 1;
            }
        }
        if (reason) |trigger| {
            if (!first_reported) {
                const combining_class = zztok.nfc_tables.combiningClass(code_point);
                std.debug.print(
                    "{s} NFC first trigger: byte={d} cp=U+{X:0>4} reason={s} " ++
                        "ccc={d} previous=U+{X:0>4} previous_bytes={d}..{d}\n",
                    .{
                        name,
                        start,
                        code_point,
                        trigger,
                        combining_class,
                        previous_cp,
                        previous_start orelse 0,
                        previous_end,
                    },
                );
                first_reported = true;
            }
        }
        previous_start = start;
        previous_end = byte_offset;
        previous_cp = code_point;
    }
    if (!first_reported) {
        std.debug.print("{s} NFC first trigger: none\n", .{name});
    }
    std.debug.print(
        "{s} NFC triggers: non_ascii={d} decomposition={d} combining={d} " ++
            "hangul={d} composition_pairs={d}\n",
        .{
            name,
            non_ascii_count,
            decomposition_count,
            combining_count,
            hangul_count,
            composition_count,
        },
    );
}

fn verifyNfcIdentity(gpa: std.mem.Allocator) !void {
    var forms: [5]std.ArrayList(u8) = @splat(.empty);
    defer for (&forms) |*form| form.deinit(gpa);
    var actual: std.ArrayList(u8) = .empty;
    defer actual.deinit(gpa);
    var input_count: u64 = 0;
    var accepted_count: u64 = 0;

    var lines = std.mem.splitScalar(u8, zztok.vectors.normalization_test_data, '\n');
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        for (&forms) |*form| form.clearRetainingCapacity();
        var columns = std.mem.splitScalar(u8, line, ';');
        for (&forms) |*form| {
            const field = columns.next() orelse return error.InvalidNormalizationTest;
            try appendCodePointField(gpa, field, form);
        }
        for (&forms) |*form| {
            try checkIdentityVerdict(gpa, form.items, &actual);
            input_count += 1;
            if (zztok.encode.isNfcIdentity(form.items)) accepted_count += 1;
        }
    }

    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(gpa);
    lines = std.mem.splitScalar(u8, zztok.vectors.nfc_qc_data, '\n');
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        var fields = std.mem.splitScalar(u8, line, ';');
        const range_text = std.mem.trim(
            u8,
            fields.next() orelse return error.InvalidNormalizationProperties,
            " \t",
        );
        _ = fields.next() orelse return error.InvalidNormalizationProperties;
        _ = fields.next() orelse return error.InvalidNormalizationProperties;
        const range = try parseCodePointRange(range_text);
        var code_point: u32 = range.start;
        while (code_point <= range.end) : (code_point += 1) {
            for (0..3) |context| {
                input.clearRetainingCapacity();
                if (context == 1) try input.append(gpa, 'A');
                try appendCodePoint(gpa, @intCast(code_point), &input);
                if (context == 2) try input.append(gpa, 'A');
                try checkIdentityVerdict(gpa, input.items, &actual);
                input_count += 1;
                if (zztok.encode.isNfcIdentity(input.items)) accepted_count += 1;
            }
        }
    }

    for (0..zztok.nfc_tables.L_COUNT) |leading_index| {
        for (0..zztok.nfc_tables.V_COUNT) |vowel_index| {
            const leading: u21 = @intCast(zztok.nfc_tables.L_BASE + leading_index);
            const vowel: u21 = @intCast(zztok.nfc_tables.V_BASE + vowel_index);
            const syllable_index = (leading_index * zztok.nfc_tables.V_COUNT + vowel_index) *
                zztok.nfc_tables.T_COUNT;
            const leading_vowel: u21 = @intCast(zztok.nfc_tables.S_BASE + syllable_index);
            input.clearRetainingCapacity();
            try appendCodePoint(gpa, leading, &input);
            try appendCodePoint(gpa, vowel, &input);
            try checkIdentityCounted(gpa, input.items, &actual, &input_count, &accepted_count);
            input.clearRetainingCapacity();
            try appendCodePoint(gpa, leading_vowel, &input);
            try checkIdentityCounted(gpa, input.items, &actual, &input_count, &accepted_count);
            for (1..zztok.nfc_tables.T_COUNT) |trailing_index| {
                const trailing: u21 = @intCast(zztok.nfc_tables.T_BASE + trailing_index);
                const syllable: u21 = @intCast(@as(u32, leading_vowel) + trailing_index);
                input.clearRetainingCapacity();
                try appendCodePoint(gpa, leading, &input);
                try appendCodePoint(gpa, vowel, &input);
                try appendCodePoint(gpa, trailing, &input);
                try checkIdentityCounted(gpa, input.items, &actual, &input_count, &accepted_count);
                input.clearRetainingCapacity();
                try appendCodePoint(gpa, leading_vowel, &input);
                try appendCodePoint(gpa, trailing, &input);
                try checkIdentityCounted(gpa, input.items, &actual, &input_count, &accepted_count);
                input.clearRetainingCapacity();
                try appendCodePoint(gpa, syllable, &input);
                try checkIdentityCounted(gpa, input.items, &actual, &input_count, &accepted_count);
            }
        }
    }

    for (zztok.nfc_tables.compositions) |composition| {
        const first: u21 = @intCast(composition.pair >> 32);
        const second: u21 = @intCast(composition.pair & 0xFFFFFFFF);
        input.clearRetainingCapacity();
        try appendCodePoint(gpa, first, &input);
        try appendCodePoint(gpa, second, &input);
        try checkIdentityCounted(gpa, input.items, &actual, &input_count, &accepted_count);
        input.clearRetainingCapacity();
        try appendCodePoint(gpa, composition.composite, &input);
        try checkIdentityCounted(gpa, input.items, &actual, &input_count, &accepted_count);
    }

    const marks = [_]u21{ 0x0301, 0x0300, 0x0323, 0x0315, 0x0305, 0x034F };
    for (0..3) |prefix_index| {
        for (marks) |first| {
            for (marks) |second| {
                for (marks) |third| {
                    input.clearRetainingCapacity();
                    if (prefix_index == 1) try input.append(gpa, 'A');
                    if (prefix_index == 2) try input.append(gpa, 'e');
                    try appendCodePoint(gpa, first, &input);
                    try appendCodePoint(gpa, second, &input);
                    try appendCodePoint(gpa, third, &input);
                    try checkIdentityCounted(
                        gpa,
                        input.items,
                        &actual,
                        &input_count,
                        &accepted_count,
                    );
                }
            }
        }
    }

    for (zztok.vectors.quick_check_vectors) |vector| {
        try checkIdentityVerdict(gpa, vector.input, &actual);
        input_count += 1;
        if (zztok.encode.isNfcIdentity(vector.input)) accepted_count += 1;
    }
    std.debug.print(
        "NFC identity proof: inputs={d} accepted={d} rejected={d} " ++
            "all_accepted_match_full_nfc=true\n",
        .{ input_count, accepted_count, input_count - accepted_count },
    );
}

fn checkIdentityCounted(
    gpa: std.mem.Allocator,
    input: []const u8,
    actual: *std.ArrayList(u8),
    input_count: *u64,
    accepted_count: *u64,
) !void {
    try checkIdentityVerdict(gpa, input, actual);
    input_count.* += 1;
    if (zztok.encode.isNfcIdentity(input)) accepted_count.* += 1;
}

fn checkIdentityVerdict(
    gpa: std.mem.Allocator,
    input: []const u8,
    actual: *std.ArrayList(u8),
) !void {
    if (!zztok.encode.isNfcIdentity(input)) return;
    actual.clearRetainingCapacity();
    try zztok.nfc.nfc(gpa, input, actual);
    try std.testing.expectEqualStrings(input, actual.items);
}

fn appendCodePointField(
    gpa: std.mem.Allocator,
    field: []const u8,
    out: *std.ArrayList(u8),
) !void {
    var code_points = std.mem.tokenizeScalar(u8, field, ' ');
    while (code_points.next()) |text| {
        const code_point = try std.fmt.parseInt(u21, text, 16);
        try appendCodePoint(gpa, code_point, out);
    }
}

fn appendCodePoint(
    gpa: std.mem.Allocator,
    code_point: u21,
    out: *std.ArrayList(u8),
) !void {
    var encoded: [4]u8 = undefined;
    const length = try std.unicode.utf8Encode(code_point, &encoded);
    try out.appendSlice(gpa, encoded[0..length]);
}

const CodePointRange = struct {
    start: u21,
    end: u21,
};

fn parseCodePointRange(text: []const u8) !CodePointRange {
    if (std.mem.find(u8, text, "..")) |separator| {
        return .{
            .start = try std.fmt.parseInt(u21, text[0..separator], 16),
            .end = try std.fmt.parseInt(u21, text[separator + 2 ..], 16),
        };
    }
    const code_point = try std.fmt.parseInt(u21, text, 16);
    return .{ .start = code_point, .end = code_point };
}

fn clockCostNs(io: std.Io) !f64 {
    const sample_count: usize = 10000;
    const started = std.Io.Clock.awake.now(io).nanoseconds;
    var latest = started;
    for (0..sample_count) |_| latest = std.Io.Clock.awake.now(io).nanoseconds;
    std.mem.doNotOptimizeAway(latest);
    const elapsed_ns = std.Io.Clock.awake.now(io).nanoseconds - started;
    if (elapsed_ns <= 0) return error.ClockUnavailable;
    return @as(f64, @floatFromInt(elapsed_ns)) / @as(f64, @floatFromInt(sample_count + 1));
}

fn nanosecondsToMs(elapsed_ns: u64) f64 {
    return @as(f64, @floatFromInt(elapsed_ns)) / std.time.ns_per_ms;
}

fn percentage(numerator: u64, denominator: u64) f64 {
    if (denominator == 0) return 0;
    return ratio(numerator * 100, denominator);
}

fn ratio(numerator: u64, denominator: u64) f64 {
    if (denominator == 0) return 0;
    return @as(f64, @floatFromInt(numerator)) / @as(f64, @floatFromInt(denominator));
}
