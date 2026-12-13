// Build once, then profile any engine family without enabling diagnostics:
//   zig build-exe -OReleaseFast -fno-strip -fno-omit-frame-pointer \
//     --dep zztok -Mroot=tools/perf_model_report.zig -Mzztok=src/root.zig \
//     -femit-bin=/tmp/perf_model_report
//   /tmp/perf_model_report --model vendor/tokbench/data/models/gpt2/tokenizer.json \
//     --corpus fixtures/english.txt --iterations 9 --label gpt2
// Add --diagnostics for separate, explicitly labelled cache/BPE/stage passes.
const std = @import("std");
const zztok = @import("zztok");

const warmup_iterations: usize = 2;
const iterations_max: usize = 10000;
const model_bytes_max: usize = 32 * 1024 * 1024;
const corpus_bytes_max: usize = 8 * 1024 * 1024;

const Options = struct {
    model_path: []const u8 = "",
    corpus_path: []const u8 = "",
    label: []const u8 = "",
    iterations: usize = 0,
    diagnostics: bool = false,
};

const BpeDiagnostics = struct {
    cache: zztok.worker.CacheStats = .{},
    bpe: zztok.bpe.Stats = .{},
    coarse: zztok.encode.ProfileStats = .{},
    fine: zztok.encode.ProfileStats = .{},
};

const coarse_stages = [_]zztok.encode.ProfileStage{
    .validation,
    .added_scan,
    .nfc_verdict,
    .nfc_normalize,
    .scanner,
    .pre_tokens,
    .output_copy,
};

const fine_stages = [_]zztok.encode.ProfileStage{
    .cache_lookup,
    .bpe,
    .cache_insert,
    .id_emit,
};

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("perf_model_report: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn run(init: std.process.Init) !void {
    const options = try parseOptions(init);
    const gpa = init.gpa;
    const io = init.io;

    const load_started = std.Io.Clock.awake.now(io).nanoseconds;
    const source = try std.Io.Dir.cwd().readFileAlloc(
        io,
        options.model_path,
        gpa,
        .limited(model_bytes_max),
    );
    defer gpa.free(source);
    const read_finished = std.Io.Clock.awake.now(io).nanoseconds;
    var engine = try zztok.engine.compile(gpa, source);
    defer zztok.engine.destroy(&engine);
    const compile_finished = std.Io.Clock.awake.now(io).nanoseconds;
    const load_finished = compile_finished;
    const read_elapsed_ns = read_finished - load_started;
    const compile_elapsed_ns = compile_finished - read_finished;
    const load_elapsed_ns = load_finished - load_started;
    if (load_elapsed_ns <= 0) return error.ClockUnavailable;

    const text = try std.Io.Dir.cwd().readFileAlloc(
        io,
        options.corpus_path,
        gpa,
        .limited(corpus_bytes_max),
    );
    defer gpa.free(text);
    const output_ids = try gpa.alloc(u32, text.len + 64);
    defer gpa.free(output_ids);

    var expected_id_count: usize = 0;
    for (0..warmup_iterations) |_| {
        zztok.engine.reset(&engine);
        expected_id_count = try encodeOnce(&engine, text, output_ids);
    }

    const throughputs = try gpa.alloc(f64, options.iterations);
    defer gpa.free(throughputs);
    for (0..options.iterations) |iteration_index| {
        // Each sample is an independent cold-piece-cache encode with retained scratch.
        zztok.engine.reset(&engine);
        const started = std.Io.Clock.awake.now(io).nanoseconds;
        const id_count = try encodeOnce(&engine, text, output_ids);
        const elapsed_ns = std.Io.Clock.awake.now(io).nanoseconds - started;
        if (elapsed_ns <= 0) return error.ClockUnavailable;
        if (id_count != expected_id_count) return error.InconsistentOutput;
        const seconds = @as(f64, @floatFromInt(elapsed_ns)) / std.time.ns_per_s;
        throughputs[iteration_index] = @as(f64, @floatFromInt(text.len)) / seconds / 1e6;
    }
    std.sort.pdq(f64, throughputs, {}, comptime std.sort.asc(f64));

    var bpe_diagnostics: BpeDiagnostics = .{};
    var have_bpe_diagnostics = false;
    if (options.diagnostics) {
        switch (engine) {
            .bpe_byte_level => {
                try collectBpeDiagnostics(
                    &engine,
                    text,
                    output_ids,
                    expected_id_count,
                    io,
                    &bpe_diagnostics,
                );
                have_bpe_diagnostics = true;
            },
            .wordpiece, .unigram_sentencepiece => {},
        }
    }

    var json: std.ArrayList(u8) = .empty;
    defer json.deinit(gpa);
    try emitJson(
        gpa,
        &json,
        options,
        &engine,
        text.len,
        expected_id_count,
        read_elapsed_ns,
        compile_elapsed_ns,
        load_elapsed_ns,
        throughputs,
        if (have_bpe_diagnostics) &bpe_diagnostics else null,
    );
    try json.append(gpa, '\n');
    try std.Io.File.stdout().writeStreamingAll(io, json.items);
}

fn parseOptions(init: std.process.Init) !Options {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var options: Options = .{};
    var argument_index: usize = 1;
    while (argument_index < args.len) {
        const argument = args[argument_index];
        if (std.mem.eql(u8, argument, "--diagnostics")) {
            options.diagnostics = true;
            argument_index += 1;
            continue;
        }
        if (argument_index + 1 >= args.len) return error.InvalidArguments;
        const value = args[argument_index + 1];
        if (std.mem.eql(u8, argument, "--model")) {
            options.model_path = value;
        } else if (std.mem.eql(u8, argument, "--corpus")) {
            options.corpus_path = value;
        } else if (std.mem.eql(u8, argument, "--iterations")) {
            options.iterations = std.fmt.parseInt(usize, value, 10) catch {
                return error.InvalidArguments;
            };
        } else if (std.mem.eql(u8, argument, "--label")) {
            options.label = value;
        } else {
            return error.InvalidArguments;
        }
        argument_index += 2;
    }
    if (options.model_path.len == 0) return error.InvalidArguments;
    if (options.corpus_path.len == 0) return error.InvalidArguments;
    if (options.label.len == 0) return error.InvalidArguments;
    if (options.iterations == 0) return error.InvalidArguments;
    if (options.iterations > iterations_max) return error.InvalidArguments;
    return options;
}

fn encodeOnce(
    engine: *zztok.Engine,
    text: []const u8,
    output_ids: []u32,
) !usize {
    return switch (try zztok.engine.encodeSlice(engine, text, output_ids)) {
        .ok => |count| count,
        .space_left => return error.OutputTooSmall,
    };
}

fn collectBpeDiagnostics(
    engine: *zztok.Engine,
    text: []const u8,
    output_ids: []u32,
    expected_id_count: usize,
    io: std.Io,
    diagnostics: *BpeDiagnostics,
) !void {
    const bpe = switch (engine.*) {
        .bpe_byte_level => |value| value,
        else => unreachable,
    };
    {
        bpe.worker.setCacheStats(&diagnostics.cache);
        bpe.worker.bpe_scratch.statistics = &diagnostics.bpe;
        defer {
            bpe.worker.setCacheStats(null);
            bpe.worker.bpe_scratch.statistics = null;
        }
        zztok.engine.reset(engine);
        const id_count = switch (try zztok.encode.encodeSliceProfiled(
            bpe.worker,
            text,
            output_ids,
            io,
            &diagnostics.coarse,
            false,
            true,
        )) {
            .ok => |count| count,
            .space_left => return error.OutputTooSmall,
        };
        if (id_count != expected_id_count) return error.InconsistentOutput;
    }

    // Fine mode adds per-piece clock calls, so it is never part of a perf run.
    zztok.engine.reset(engine);
    const fine_id_count = switch (try zztok.encode.encodeSliceProfiled(
        bpe.worker,
        text,
        output_ids,
        io,
        &diagnostics.fine,
        true,
        true,
    )) {
        .ok => |count| count,
        .space_left => return error.OutputTooSmall,
    };
    if (fine_id_count != expected_id_count) return error.InconsistentOutput;
}

fn emitJson(
    gpa: std.mem.Allocator,
    json: *std.ArrayList(u8),
    options: Options,
    engine: *const zztok.Engine,
    corpus_bytes: usize,
    id_count: usize,
    read_elapsed_ns: i128,
    compile_elapsed_ns: i128,
    load_elapsed_ns: i128,
    throughputs: []const f64,
    diagnostics: ?*const BpeDiagnostics,
) !void {
    const iterations_u64: u64 = @intCast(options.iterations);
    const total_bytes = @as(u64, @intCast(corpus_bytes)) * iterations_u64;
    const total_ids = @as(u64, @intCast(id_count)) * iterations_u64;
    const median_mb_s = median(throughputs);
    const median_ms = if (median_mb_s > 0)
        @as(f64, @floatFromInt(corpus_bytes)) / (median_mb_s * 1000.0)
    else
        0.0;

    try json.appendSlice(gpa, "{\n  \"label\": ");
    try appendJsonString(json, gpa, options.label);
    try json.appendSlice(gpa, ",\n  \"model_path\": ");
    try appendJsonString(json, gpa, options.model_path);
    try json.appendSlice(gpa, ",\n  \"corpus_path\": ");
    try appendJsonString(json, gpa, options.corpus_path);
    try json.appendSlice(gpa, ",\n  \"family\": ");
    try appendJsonString(json, gpa, @tagName(zztok.engine.kind(engine)));
    try json.print(gpa,
        ",\n  \"vocab_len\": {d},\n  \"merge_len\": {d},\n" ++
        "  \"iterations\": {d},\n  \"warmup_iterations\": {d},\n" ++
        "  \"corpus_bytes\": {d},\n  \"diagnostics_enabled\": {s},\n" ++
        "  \"load_ms\": {d:.6},\n  \"read_ms\": {d:.6},\n" ++
        "  \"compile_ms\": {d:.6},\n",
        .{
            zztok.engine.vocabLen(engine),
            zztok.engine.mergeLen(engine),
            options.iterations,
            warmup_iterations,
            corpus_bytes,
            if (options.diagnostics) "true" else "false",
            nanosecondsToMs(load_elapsed_ns),
            nanosecondsToMs(read_elapsed_ns),
            nanosecondsToMs(compile_elapsed_ns),
        },
    );
    try json.print(gpa,
        "  \"encode\": {{\n    \"median_mb_s\": {d:.6},\n" ++
        "    \"min_mb_s\": {d:.6},\n    \"max_mb_s\": {d:.6},\n" ++
        "    \"median_ms\": {d:.6},\n    \"ids_per_iteration\": {d},\n" ++
        "    \"total_ids\": {d},\n    \"total_bytes\": {d}\n  }},\n",
        .{
            median_mb_s,
            throughputs[0],
            throughputs[throughputs.len - 1],
            median_ms,
            id_count,
            total_ids,
            total_bytes,
        },
    );

    if (diagnostics) |value| {
        try emitCache(json, gpa, &value.cache);
        try json.appendSlice(gpa, ",\n  \"stage_attribution\": {\n");
        try json.appendSlice(gpa,
            "    \"scope\": \"one representative cold-cache pass per mode; " ++
            "separate from throughput and perf counters\",\n" ++
            "    \"coarse_note\": \"cache/BPE counters enabled; wall-clock instrumentation\",\n" ++
            "    \"fine_note\": \"per-piece clock overhead; counters disabled\",\n" ++
            "    \"coarse\": ");
        try emitProfile(json, gpa, &value.coarse, &coarse_stages);
        try json.appendSlice(gpa, ",\n    \"fine\": ");
        try emitProfile(json, gpa, &value.fine, &fine_stages);
        try json.appendSlice(gpa, "\n  },\n  \"bpe_counters\": ");
        try emitBpeCounters(json, gpa, &value.bpe);
        try json.appendSlice(gpa, "\n}");
        return;
    }

    const family = zztok.engine.kind(engine);
    try json.appendSlice(gpa, "  \"cache\": {\n    \"supported\": ");
    try json.appendSlice(gpa, if (family == .bpe_byte_level) "true" else "false");
    try json.appendSlice(gpa, ",\n    \"note\": ");
    if (family == .bpe_byte_level) {
        try appendJsonString(json, gpa,
            "diagnostics disabled for perf-measured run; no piece cache counters collected");
    } else {
        try appendJsonString(json, gpa, "no piece cache (family)");
    }
    try json.appendSlice(gpa,
        "\n  },\n  \"stage_attribution\": null,\n" ++
        "  \"bpe_counters\": null\n}");
}

fn emitCache(
    json: *std.ArrayList(u8),
    gpa: std.mem.Allocator,
    cache: *const zztok.worker.CacheStats,
) !void {
    try json.print(gpa,
        "  \"cache\": {{\n    \"supported\": true,\n" ++
        "    \"scope\": \"single cold-cache diagnostic pass\",\n" ++
        "    \"hit_pct\": {d:.6},\n    \"lookups\": {d},\n" ++
        "    \"lookup_bytes\": {d},\n    \"hits\": {d},\n" ++
        "    \"hit_bytes\": {d},\n    \"hit_ids\": {d},\n" ++
        "    \"insertions\": {d},\n    \"inserted_bytes\": {d},\n" ++
        "    \"replacements\": {d},\n    \"hash_reuses\": {d},\n" ++
        "    \"length_histogram\": [{d}, {d}, {d}, {d}, {d}]\n  }}",
        .{
            percentage(cache.hits, cache.lookups),
            cache.lookups,
            cache.lookup_bytes,
            cache.hits,
            cache.hit_bytes,
            cache.hit_ids,
            cache.insertions,
            cache.inserted_bytes,
            cache.replacements,
            cache.hash_reuses,
            cache.length_histogram[0],
            cache.length_histogram[1],
            cache.length_histogram[2],
            cache.length_histogram[3],
            cache.length_histogram[4],
        },
    );
}

fn emitProfile(
    json: *std.ArrayList(u8),
    gpa: std.mem.Allocator,
    profile: *const zztok.encode.ProfileStats,
    stages: []const zztok.encode.ProfileStage,
) !void {
    const total_ns = profile.elapsed_ns[@backingInt(zztok.encode.ProfileStage.total)];
    try json.print(gpa,
        "{{\n      \"total_ns\": {d},\n      \"stages\": {{\n",
        .{total_ns},
    );
    for (stages, 0..) |stage, stage_position| {
        const stage_index = @backingInt(stage);
        const elapsed_ns = profile.elapsed_ns[stage_index];
        const calls = profile.calls[stage_index];
        try json.appendSlice(gpa, "        ");
        try appendJsonString(json, gpa, @tagName(stage));
        try json.print(gpa,
            ": {{\"elapsed_ns\": {d}, \"pct_of_total\": {d:.6}, " ++
            "\"calls\": {d}, \"ns_per_call\": {d:.3}}}",
            .{
                elapsed_ns,
                percentage(elapsed_ns, total_ns),
                calls,
                ratio(elapsed_ns, calls),
            },
        );
        if (stage_position + 1 < stages.len) try json.append(gpa, ',');
        try json.append(gpa, '\n');
    }
    try json.appendSlice(gpa, "      }\n    }");
}

fn emitBpeCounters(
    json: *std.ArrayList(u8),
    gpa: std.mem.Allocator,
    bpe: *const zztok.bpe.Stats,
) !void {
    try json.print(gpa,
        "{{\n    \"pre_token_count\": {d},\n    \"input_byte_count\": {d},\n" ++
        "    \"pre_token_length_max\": {d},\n    \"merge_iteration_count\": {d},\n" ++
        "    \"pair_candidate_count\": {d},\n    \"bitmap_rejected_count\": {d},\n" ++
        "    \"operand_filter_rejected_count\": {d},\n    \"dense_hit_count\": {d},\n" ++
        "    \"dense_miss_count\": {d},\n    \"hash_hit_count\": {d},\n" ++
        "    \"hash_miss_count\": {d},\n    \"hash_hit_probe_count\": {d},\n" ++
        "    \"hash_miss_probe_count\": {d},\n    \"heap_push_count\": {d},\n" ++
        "    \"heap_pop_count\": {d},\n    \"heap_stale_pop_count\": {d}\n  }}",
        .{
            bpe.pre_token_count,
            bpe.input_byte_count,
            bpe.pre_token_length_max,
            bpe.merge_iteration_count,
            bpe.pair_candidate_count,
            bpe.bitmap_rejected_count,
            bpe.operand_filter_rejected_count,
            bpe.dense_hit_count,
            bpe.dense_miss_count,
            bpe.hash_hit_count,
            bpe.hash_miss_count,
            bpe.hash_hit_probe_count,
            bpe.hash_miss_probe_count,
            bpe.heap_push_count,
            bpe.heap_pop_count,
            bpe.heap_stale_pop_count,
        },
    );
}

fn appendJsonString(
    output: *std.ArrayList(u8),
    gpa: std.mem.Allocator,
    string: []const u8,
) !void {
    try output.append(gpa, '"');
    for (string) |char| {
        switch (char) {
            '"', '\\' => {
                try output.append(gpa, '\\');
                try output.append(gpa, char);
            },
            '\n' => try output.appendSlice(gpa, "\\n"),
            '\r' => try output.appendSlice(gpa, "\\r"),
            '\t' => try output.appendSlice(gpa, "\\t"),
            0...0x08, 0x0b...0x0c, 0x0e...0x1f => {
                try output.print(gpa, "\\u00{x:0>2}", .{char});
            },
            else => try output.append(gpa, char),
        }
    }
    try output.append(gpa, '"');
}

fn median(values: []const f64) f64 {
    std.debug.assert(values.len > 0);
    const middle = values.len / 2;
    if (values.len % 2 == 1) return values[middle];
    return (values[middle - 1] + values[middle]) / 2.0;
}

fn nanosecondsToMs(elapsed_ns: i128) f64 {
    return @as(f64, @floatFromInt(elapsed_ns)) / std.time.ns_per_ms;
}

fn percentage(numerator: u64, denominator: u64) f64 {
    return ratio(numerator, denominator) * 100.0;
}

fn ratio(numerator: u64, denominator: u64) f64 {
    if (denominator == 0) return 0;
    return @as(f64, @floatFromInt(numerator)) / @as(f64, @floatFromInt(denominator));
}
