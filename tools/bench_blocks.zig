// Native E8 delimiter-scanner measurements. Each JSON line is one timed run;
// verification and pool construction are outside the measured region.
const std = @import("std");
const blocks = @import("../src/experimental/blocks.zig");

const source_commit = "2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c";

const Options = struct {
    mode: blocks.Mode = .sequential,
    threads: usize = 1,
    block_bytes: u32 = 4096,
    input_bytes: usize = 1024 * 1024,
    runs: usize = 5,
    trial_offset: usize = 0,
    repair_budget: u32 = 2,
    convergence: bool = false,
    corpus: []const u8 = "english",
    cpu_index: usize = 0,
    use_env: bool = false,
    analyze_summaries: bool = false,
};

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("bench_blocks: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn parseMode(name: []const u8) !blocks.Mode {
    if (std.mem.eql(u8, name, "sequential")) return .sequential;
    if (std.mem.eql(u8, name, "exact_scan")) return .exact_scan;
    if (std.mem.eql(u8, name, "speculative")) return .speculative;
    if (std.mem.eql(u8, name, "independent")) return .independent;
    return error.InvalidArguments;
}

fn parseOptions(init: std.process.Init) !Options {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var options: Options = .{};
    var index: usize = 1;
    while (index < args.len) {
        const name = args[index];
        index += 1;
        if (std.mem.eql(u8, name, "--env")) {
            options.use_env = true;
            continue;
        }
        if (std.mem.eql(u8, name, "--analyze-summaries")) {
            options.analyze_summaries = true;
            continue;
        }
        if (index >= args.len) return error.InvalidArguments;
        const value = args[index];
        index += 1;
        if (std.mem.eql(u8, name, "--mode")) {
            options.mode = try parseMode(value);
        } else if (std.mem.eql(u8, name, "--threads")) {
            options.threads = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, name, "--block-bytes")) {
            options.block_bytes = try std.fmt.parseInt(u32, value, 10);
        } else if (std.mem.eql(u8, name, "--input-bytes")) {
            options.input_bytes = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, name, "--runs")) {
            options.runs = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, name, "--trial-offset")) {
            options.trial_offset = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, name, "--repair-budget")) {
            options.repair_budget = try std.fmt.parseInt(u32, value, 10);
        } else if (std.mem.eql(u8, name, "--convergence")) {
            options.convergence = try std.fmt.parseInt(u8, value, 10) != 0;
        } else if (std.mem.eql(u8, name, "--corpus")) {
            options.corpus = value;
        } else if (std.mem.eql(u8, name, "--cpu-index")) {
            options.cpu_index = try std.fmt.parseInt(usize, value, 10);
        } else {
            return error.InvalidArguments;
        }
    }
    if (options.threads < 1 or options.threads > 8) return error.InvalidArguments;
    if (options.block_bytes < 4) return error.InvalidArguments;
    if (options.runs < 1 or options.runs > 15) return error.InvalidArguments;
    return options;
}

fn cpuTimeNs(usage: std.posix.rusage) i128 {
    const user = @as(i128, usage.utime.sec) * std.time.ns_per_s +
        @as(i128, usage.utime.usec) * std.time.ns_per_us;
    const system = @as(i128, usage.stime.sec) * std.time.ns_per_s +
        @as(i128, usage.stime.usec) * std.time.ns_per_us;
    return user + system;
}

fn expectEqual(expected: blocks.Result, actual: blocks.Result) !void {
    if (expected.status != actual.status) return error.Mismatch;
    if (expected.error_offset != actual.error_offset) return error.Mismatch;
    std.testing.expectEqualSlices(
        blocks.Event,
        expected.events,
        actual.events,
    ) catch return error.Mismatch;
}

fn hexDigest(digest: *const [32]u8) [64]u8 {
    const alphabet = "0123456789abcdef";
    var result: [64]u8 = undefined;
    for (digest, 0..) |byte, index| {
        result[index * 2] = alphabet[byte >> 4];
        result[index * 2 + 1] = alphabet[byte & 0x0f];
    }
    return result;
}

fn run(init: std.process.Init) !void {
    const options = try parseOptions(init);
    const synthetic_long_word = std.mem.eql(u8, options.corpus, "long-word");
    const synthetic_punctuation = std.mem.eql(u8, options.corpus, "punctuation");
    const synthetic_crlf = std.mem.eql(u8, options.corpus, "crlf");
    const synthetic = synthetic_long_word or synthetic_punctuation or synthetic_crlf;
    const source = if (synthetic)
        try init.gpa.alloc(u8, options.input_bytes)
    else blk: {
        const path = try init.gpa.print("fixtures/{s}.txt", .{options.corpus});
        defer init.gpa.free(path);
        break :blk try std.Io.Dir.cwd().readFileAlloc(
            init.io,
            path,
            init.gpa,
            .limited(8 * 1024 * 1024),
        );
    };
    defer init.gpa.free(source);
    if (synthetic_long_word) {
        @memset(source, 'a');
    } else if (synthetic_punctuation) {
        @memset(source, '!');
    } else if (synthetic_crlf) {
        for (source, 0..) |*byte, index| byte.* = if (index % 2 == 0) '\r' else '\n';
    }
    var text_end = @min(source.len, options.input_bytes);
    if (!synthetic and text_end < source.len) {
        while (text_end > 0 and (source[text_end] & 0xc0) == 0x80) text_end -= 1;
    }
    const text = source[0..text_end];
    var corpus_digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(source, &corpus_digest, .{});
    var slice_digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(text, &slice_digest, .{});
    const corpus_hex = hexDigest(&corpus_digest);
    const slice_hex = hexDigest(&slice_digest);

    if (options.analyze_summaries) {
        const analysis_started = std.Io.Clock.awake.now(init.io);
        const partitions = try blocks.partitionBlocks(init.gpa, text, options.block_bytes);
        defer init.gpa.free(partitions);
        const summaries = try init.gpa.alloc(blocks.BlockSummary, partitions.len);
        defer init.gpa.free(summaries);
        var interner: blocks.Interner = .{};
        defer interner.deinit(init.gpa);
        for (partitions, summaries) |part, *summary| {
            summary.* = blocks.summarizeBlock(text, part, options.convergence);
            _ = try interner.put(init.gpa, summary.transform);
        }
        const packing = blocks.packingStats(summaries);
        const analysis_ns = std.Io.Clock.awake.now(init.io).nanoseconds -
            analysis_started.nanoseconds;
        std.debug.print(
            "{{\"experiment\":\"E8\",\"analysis\":\"summary_packing\",\"corpus\":\"{s}\",\"input_bytes\":{d},\"block_bytes\":{d},\"block_count\":{d},\"unique_summaries\":{d},\"direct_transform_bytes\":{d},\"interned_transform_bytes\":{d},\"direct_state_bytes\":{d},\"default_exception_bytes\":{d},\"equivalence_classes\":{d},\"elapsed_ns\":{d}}}\n",
            .{
                options.corpus,
                text.len,
                options.block_bytes,
                partitions.len,
                interner.values.items.len,
                partitions.len * @sizeOf(blocks.Transform),
                interner.values.items.len * @sizeOf(blocks.Transform) +
                    partitions.len * @sizeOf(u32),
                packing.direct_state_bytes,
                packing.default_exception_bytes,
                packing.equivalence_classes,
                analysis_ns,
            },
        );
        return;
    }

    var runner: blocks.Runner = .empty;
    try runner.init(init.gpa, options.threads);
    defer runner.deinit();
    var expected = try runner.scan(text, .{ .mode = .sequential });
    defer expected.deinit(init.gpa);
    const config: blocks.Config = .{
        .mode = options.mode,
        .block_bytes = options.block_bytes,
        .convergence = options.convergence,
        .repair_budget = options.repair_budget,
    };
    var warmup = if (options.use_env)
        try runner.scanEnv(text, config, init.environ_map)
    else
        try runner.scan(text, config);
    defer warmup.deinit(init.gpa);
    try expectEqual(expected, warmup);
    const resolved_mode = warmup.stats.mode;

    var dispatch_samples: [15]u64 = undefined;
    const dispatch_runs = 5;
    for (0..dispatch_runs) |index| {
        dispatch_samples[index] = runner.measureDispatch(options.threads);
    }
    const dispatch_slice = dispatch_samples[0..dispatch_runs];
    std.sort.pdq(u64, dispatch_slice, {}, comptime std.sort.asc(u64));
    const dispatch_ns = dispatch_slice[dispatch_runs / 2];

    for (0..options.runs) |trial| {
        const usage_before = std.posix.getrusage(std.posix.rusage.SELF);
        const started = std.Io.Clock.awake.now(init.io);
        var result = if (options.use_env)
            try runner.scanEnv(text, config, init.environ_map)
        else
            try runner.scan(text, config);
        const ended = std.Io.Clock.awake.now(init.io);
        const usage_after = std.posix.getrusage(std.posix.rusage.SELF);
        defer result.deinit(init.gpa);
        const elapsed_ns = ended.nanoseconds - started.nanoseconds;
        if (elapsed_ns <= 0) return error.ClockUnavailable;
        try expectEqual(expected, result);
        const cpu_ns = cpuTimeNs(usage_after) - cpuTimeNs(usage_before);
        const stats = result.stats;
        const variant = if (resolved_mode == .exact_scan and options.convergence)
            "exact_scan+convergence"
        else
            @tagName(resolved_mode);
        std.debug.print(
            "{{\"experiment\":\"E8\",\"variant\":\"{s}\",\"control\":\"sequential\",\"model\":\"delimiter-cr-word-v1\",\"model_sha256\":null,\"corpus\":\"{s}\",\"corpus_sha256\":\"{s}\",\"slice_manifest_sha256\":\"{s}\",\"source_commit\":\"{s}\",\"cpu_part\":\"Cortex-A725\",\"cpu_index\":{d},\"worker_count\":{d},\"trial\":{d},\"cache_policy\":\"off\",\"verified\":true,\"mismatches\":0,\"input_bytes\":{d},\"ids_emitted\":null,\"events_emitted\":{d},\"elapsed_ns\":{d},\"cpu_ns\":{d},\"cycles\":null,\"accepted_bytes\":{d},\"fallback_bytes\":{d},\"shared_table_bytes\":0,\"worker_peak_bytes\":{d},\"process_peak_bytes\":{d}",
            .{
                variant,
                options.corpus,
                &corpus_hex,
                &slice_hex,
                source_commit,
                options.cpu_index,
                options.threads,
                options.trial_offset + trial + 1,
                text.len,
                result.events.len,
                elapsed_ns,
                cpu_ns,
                text.len - stats.fallback_bytes,
                stats.fallback_bytes,
                stats.scratch_bytes,
                usage_after.maxrss * 1024,
            },
        );
        std.debug.print(
            ",\"block_bytes\":{d},\"block_count\":{d},\"repair_budget\":{d},\"simulated_steps\":{d},\"naive_steps\":{d},\"work_multiplier_milli\":{d},\"state_converged_blocks\":{d},\"exact_converged_blocks\":{d},\"non_converging_blocks\":{d},\"state_convergence_bytes_total\":{d},\"exact_convergence_bytes_total\":{d},\"speculative_accepted_blocks\":{d},\"prediction_accepted_bytes\":{d},\"wrong_predictions\":{d},\"repair_count\":{d},\"repair_bytes\":{d},\"wrong_prediction_chain_max\":{d},\"dispatch_ns\":{d},\"validation_ns\":{d},\"partition_ns\":{d},\"summary_ns\":{d},\"scan_ns\":{d},\"count_ns\":{d},\"replay_ns\":{d},\"status\":\"ok\"}}\n",
            .{
                stats.block_bytes,
                stats.block_count,
                options.repair_budget,
                stats.simulated_steps,
                stats.naive_steps,
                if (text.len == 0) 0 else @divTrunc(stats.simulated_steps * 1000, text.len),
                stats.state_converged_blocks,
                stats.exact_converged_blocks,
                stats.non_converging_blocks,
                stats.state_convergence_bytes,
                stats.exact_convergence_bytes,
                stats.speculative_accepted_blocks,
                stats.prediction_accepted_bytes,
                stats.wrong_predictions,
                stats.repair_count,
                stats.repair_bytes,
                stats.wrong_prediction_chain_max,
                dispatch_ns,
                stats.validation_ns,
                stats.partition_ns,
                stats.summary_ns,
                stats.scan_ns,
                stats.count_ns,
                stats.replay_ns,
            },
        );
    }
}
