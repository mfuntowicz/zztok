// Capture and replay production BPE-cache misses in their original order.
// Run from the repository root:
//   zig run -OReleaseFast --dep zztok -Mroot=tools/bench_bpe_kernels.zig \
//     -Mzztok=src/root.zig -- capture --trace fixtures/english.bpe-trace
//   zig run -OReleaseFast --dep zztok -Mroot=tools/bench_bpe_kernels.zig \
//     -Mzztok=src/root.zig -- replay --trace fixtures/english.bpe-trace
const std = @import("std");
const zztok = @import("zztok");

const bpe = zztok.bpe;
const compiler = zztok.compile;
const nfc = zztok.nfc;
const scanner = zztok.scanner;
const worker_module = zztok.worker;

const model_path_default = "models/qwen35-4b/tokenizer.json";
const corpus_path_default = "fixtures/english.txt";
const trace_path_default = "fixtures/english.bpe-trace";
const trace_magic = "ZZBPE001";
const trace_header_bytes = trace_magic.len + @sizeOf(u32);
const trace_bytes_max = 64 * 1024 * 1024;
const runs_default = 7;
const runs_max = 15;
const heap_thresholds = [_]u32{ 8, 12, 16, 24, 32, 64 };
const residual_pretokens_english = 77113;
const residual_merges_english = 361592;
const residual_candidates_english = 1964879;
const length_bucket_count = 10;

const Mode = enum {
    capture,
    replay,
};

const Options = struct {
    mode: Mode = .replay,
    model_path: []const u8 = model_path_default,
    corpus_path: []const u8 = corpus_path_default,
    trace_path: []const u8 = trace_path_default,
    run_count: usize = runs_default,
    kernels_only: bool = false,
    sweep_only: bool = false,
};

const TraceRecord = struct {
    start: u32,
    len: u32,
};

const Trace = struct {
    contents: []u8,
    records: []TraceRecord,

    fn deinit(self: *Trace, gpa: std.mem.Allocator) void {
        gpa.free(self.records);
        gpa.free(self.contents);
        self.* = undefined;
    }

    fn load(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !Trace {
        const contents = try std.Io.Dir.cwd().readFileAlloc(
            io,
            path,
            gpa,
            .limited(trace_bytes_max),
        );
        errdefer gpa.free(contents);
        if (contents.len < trace_header_bytes) return error.InvalidTrace;
        if (!std.mem.eql(u8, contents[0..trace_magic.len], trace_magic)) {
            return error.InvalidTrace;
        }
        const record_count = std.mem.readInt(
            u32,
            contents[trace_magic.len..][0..@sizeOf(u32)],
            .little,
        );
        if (@as(usize, record_count) > (contents.len - trace_header_bytes) / 4) {
            return error.InvalidTrace;
        }
        const records = try gpa.alloc(TraceRecord, @as(usize, record_count));
        errdefer gpa.free(records);

        var offset = trace_header_bytes;
        for (records) |*record| {
            if (contents.len - offset < @sizeOf(u32)) return error.InvalidTrace;
            const byte_count = std.mem.readInt(u32, contents[offset..][0..4], .little);
            offset += @sizeOf(u32);
            if (byte_count == 0) return error.InvalidTrace;
            if (@as(usize, byte_count) > contents.len - offset) {
                return error.InvalidTrace;
            }
            record.* = .{
                .start = @intCast(offset),
                .len = byte_count,
            };
            offset += byte_count;
        }
        if (offset != contents.len) return error.InvalidTrace;
        return .{ .contents = contents, .records = records };
    }

    fn bytes(self: *const Trace, record: TraceRecord) []const u8 {
        return self.contents[record.start..][0..record.len];
    }
};

const Config = struct {
    algorithm: bpe.Algorithm,
    heap_threshold: u32 = 16,
    tiny_cutoff: u32 = 24,
};

fn lengthBucket(byte_count: usize) usize {
    if (byte_count <= 4) return byte_count - 1;
    if (byte_count <= 8) return 4;
    if (byte_count <= 16) return 5;
    if (byte_count <= 24) return 6;
    if (byte_count <= 32) return 7;
    if (byte_count <= 64) return 8;
    return 9;
}

fn printLengthHistogram(label: []const u8, histogram: *const [length_bucket_count]u64) void {
    std.debug.print(
        "{s} lengths[1,2,3,4,5-8,9-16,17-24,25-32,33-64,65+]=" ++
            "[{d},{d},{d},{d},{d},{d},{d},{d},{d},{d}]\n",
        .{
            label,
            histogram[0],
            histogram[1],
            histogram[2],
            histogram[3],
            histogram[4],
            histogram[5],
            histogram[6],
            histogram[7],
            histogram[8],
            histogram[9],
        },
    );
}

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("bench_bpe_kernels: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn run(init: std.process.Init) !void {
    const options = try parseOptions(init);
    const gpa = init.gpa;
    const io = init.io;
    if (options.mode == .capture) {
        return captureTrace(gpa, io, options);
    }

    const source = try std.Io.Dir.cwd().readFileAlloc(
        io,
        options.model_path,
        gpa,
        .limited(32 * 1024 * 1024),
    );
    defer gpa.free(source);
    const model = try compiler.compileFromJson(gpa, source);
    defer model.deinit();
    var trace = try Trace.load(gpa, io, options.trace_path);
    defer trace.deinit(gpa);

    std.debug.print(
        "trace={s} pretokens={d} bytes={d} runs={d} order=original timed_stats=0\n",
        .{
            options.trace_path,
            trace.records.len,
            traceByteCount(&trace),
            options.run_count,
        },
    );
    try printTraceDiagnostics(gpa, model, &trace);
    if (!options.sweep_only) {
        const configs = [_]Config{
            .{ .algorithm = .incremental_flat },
            .{ .algorithm = .adaptive_tiny },
            .{ .algorithm = .heap },
            .{ .algorithm = .heap_flat },
            .{ .algorithm = .tiny_local, .tiny_cutoff = 16 },
            .{ .algorithm = .tiny_local, .tiny_cutoff = 24 },
            .{ .algorithm = .tiny_local_mask, .tiny_cutoff = 16 },
            .{ .algorithm = .tiny_local_mask, .tiny_cutoff = 24 },
        };
        try benchmarkConfigs(gpa, io, model, &trace, "kernels", &configs, options.run_count);
    }
    if (!options.kernels_only) {
        var configs: [heap_thresholds.len * 2]Config = undefined;
        var config_index: usize = 0;
        for (heap_thresholds) |threshold| {
            for (&[_]bpe.Algorithm{ .adaptive_tiny, .incremental_flat }) |algorithm| {
                configs[config_index] = .{
                    .algorithm = algorithm,
                    .heap_threshold = threshold,
                };
                config_index += 1;
            }
        }
        try benchmarkConfigs(gpa, io, model, &trace, "thresholds", &configs, options.run_count);
    }
}

fn parseOptions(init: std.process.Init) !Options {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var options: Options = .{};
    var argument_index: usize = 1;
    while (argument_index < args.len) {
        const argument = args[argument_index];
        if (std.mem.eql(u8, argument, "--")) {
            argument_index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "capture")) {
            options.mode = .capture;
            argument_index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "replay")) {
            options.mode = .replay;
            argument_index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--kernels-only")) {
            options.kernels_only = true;
            argument_index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--sweep-only")) {
            options.sweep_only = true;
            argument_index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--model")) {
            argument_index += 1;
            if (argument_index >= args.len) return error.InvalidArguments;
            options.model_path = args[argument_index];
            argument_index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--corpus")) {
            argument_index += 1;
            if (argument_index >= args.len) return error.InvalidArguments;
            options.corpus_path = args[argument_index];
            argument_index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--trace")) {
            argument_index += 1;
            if (argument_index >= args.len) return error.InvalidArguments;
            options.trace_path = args[argument_index];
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
    if (options.kernels_only and options.sweep_only) return error.InvalidArguments;
    return options;
}

fn captureTrace(gpa: std.mem.Allocator, io: std.Io, options: Options) !void {
    const source = try std.Io.Dir.cwd().readFileAlloc(
        io,
        options.model_path,
        gpa,
        .limited(32 * 1024 * 1024),
    );
    defer gpa.free(source);
    const model = try compiler.compileFromJson(gpa, source);
    defer model.deinit();
    const text = try std.Io.Dir.cwd().readFileAlloc(
        io,
        options.corpus_path,
        gpa,
        .limited(16 * 1024 * 1024),
    );
    defer gpa.free(text);

    // Run the real worker with caching disabled. BPE counters cover only the
    // BPE-bound subset, so reconcile the scanner stream with each direct-emission
    // path as well as recording that subset in original order.
    var worker = try worker_module.Worker.init(model, .{
        .cache_capacity = 0,
        .backend = .scalar,
    });
    defer worker.deinit();
    const output = try gpa.alloc(u32, @max(text.len, 1));
    defer gpa.free(output);
    var stats: bpe.Stats = .{};
    worker.bpe_scratch.statistics = &stats;
    const outcome = try worker.encodeSlice(text, output);
    worker.bpe_scratch.statistics = null;
    const id_count = switch (outcome) {
        .ok => |count| count,
        .space_left => return error.TraceCaptureMismatch,
    };

    var normalized: std.ArrayList(u8) = .empty;
    defer normalized.deinit(gpa);
    switch (model.normalizer) {
        .nfc => {
            if (nfc.isNfcQuickCheck(text)) {
                try normalized.appendSlice(gpa, text);
            } else {
                try nfc.nfc(gpa, text, &normalized);
            }
        },
        .none, .identity => try normalized.appendSlice(gpa, text),
    }
    var splits: std.ArrayList(scanner.Split) = .empty;
    defer splits.deinit(gpa);
    try scanner.splitWithGrammar(
        gpa,
        normalized.items,
        scannerGrammar(model),
        &splits,
    );

    var trace_data: std.ArrayList(u8) = .empty;
    defer trace_data.deinit(gpa);
    try trace_data.appendSlice(gpa, trace_magic);
    const count_offset = trace_data.items.len;
    try trace_data.appendSlice(gpa, &.{ 0, 0, 0, 0 });
    var record_count: u32 = 0;
    var byte_count: u64 = 0;
    var scanner_count: u64 = 0;
    var scanner_byte_count: u64 = 0;
    var single_byte_count: u64 = 0;
    var single_byte_bytes: u64 = 0;
    var direct_count: u64 = 0;
    var direct_byte_count: u64 = 0;
    var certified_count: u64 = 0;
    var certified_byte_count: u64 = 0;
    var uncertified_vocab_count: u64 = 0;
    var vocab_miss_count: u64 = 0;
    var residual_long_count: u64 = 0;
    var length_histogram: [length_bucket_count]u64 = @splat(0);
    for (splits.items) |range| {
        const bytes = normalized.items[range.start..range.end];
        scanner_count += 1;
        scanner_byte_count += bytes.len;
        if (model.ignore_merges) {
            if (model.bytes_to_id.get(bytes) != null) {
                direct_count += 1;
                direct_byte_count += bytes.len;
                continue;
            }
        } else if (bytes.len == 1) {
            if (worker.single_byte_ids[bytes[0]] != std.math.maxInt(u32)) {
                single_byte_count += 1;
                single_byte_bytes += 1;
                continue;
            }
        }
        if (!model.ignore_merges and bytes.len >= 2) {
            if (model.bytes_to_id.get(bytes)) |id| {
                if (model.certified.contains(id)) {
                    certified_count += 1;
                    certified_byte_count += bytes.len;
                    continue;
                }
                uncertified_vocab_count += 1;
            } else {
                vocab_miss_count += 1;
            }
        }
        if (bytes.len > 16) residual_long_count += 1;
        length_histogram[lengthBucket(bytes.len)] += 1;
        if (bytes.len > std.math.maxInt(u32)) return error.Unsupported;
        var stored_length: [4]u8 = undefined;
        std.mem.writeInt(u32, &stored_length, @intCast(bytes.len), .little);
        try trace_data.appendSlice(gpa, &stored_length);
        try trace_data.appendSlice(gpa, bytes);
        if (record_count == std.math.maxInt(u32)) return error.Unsupported;
        record_count += 1;
        byte_count += bytes.len;
    }
    if (stats.pre_token_count != record_count) return error.TraceCaptureMismatch;
    if (stats.input_byte_count != byte_count) return error.TraceCaptureMismatch;
    const bypassed_count = single_byte_count + direct_count + certified_count;
    if (stats.pre_token_count + bypassed_count != scanner_count) {
        return error.TraceCaptureMismatch;
    }
    const bypassed_bytes = single_byte_bytes + direct_byte_count + certified_byte_count;
    if (stats.input_byte_count + bypassed_bytes != scanner_byte_count) {
        return error.TraceCaptureMismatch;
    }
    const english_capture = std.mem.eql(u8, options.model_path, model_path_default) and
        std.mem.eql(u8, options.corpus_path, corpus_path_default);
    if (english_capture) {
        if (record_count != residual_pretokens_english) return error.TraceCaptureMismatch;
        if (stats.merge_iteration_count != residual_merges_english) {
            return error.TraceCaptureMismatch;
        }
        if (stats.pair_candidate_count != residual_candidates_english) {
            return error.TraceCaptureMismatch;
        }
    }
    std.mem.writeInt(
        u32,
        trace_data.items[count_offset..][0..4],
        record_count,
        .little,
    );
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = options.trace_path,
        .data = trace_data.items,
    });
    std.debug.print(
        "captured trace={s} corpus={s} cache=0 scanner_pretokens={d} " ++
            "bpe_pretokens={d} bpe_bytes={d} single_byte={d} certified={d} direct={d} " ++
            "uncertified_vocab={d} vocab_miss={d} residual_gt16={d} merges={d} " ++
            "pair_candidates={d} ids={d}\n",
        .{
            options.trace_path,
            options.corpus_path,
            scanner_count,
            record_count,
            byte_count,
            single_byte_count,
            certified_count,
            direct_count,
            uncertified_vocab_count,
            vocab_miss_count,
            residual_long_count,
            stats.merge_iteration_count,
            stats.pair_candidate_count,
            id_count,
        },
    );
    printLengthHistogram("capture", &length_histogram);
}

fn scannerGrammar(model: *const zztok.Model) scanner.Grammar {
    return switch (model.grammar) {
        .gpt2_split_byte_level => .qwen,
        .gpt2_plain_byte_level => .gpt2,
        .llama3_split_byte_level => .llama3,
        .deepseek_v4_triple_split => .deepseek_v4,
    };
}

fn traceByteCount(trace: *const Trace) u64 {
    var byte_count: u64 = 0;
    for (trace.records) |record| byte_count += record.len;
    return byte_count;
}

fn printTraceDiagnostics(
    gpa: std.mem.Allocator,
    model: *const zztok.Model,
    trace: *const Trace,
) !void {
    var histogram: [length_bucket_count]u64 = @splat(0);
    for (trace.records) |record| histogram[lengthBucket(record.len)] += 1;
    printLengthHistogram("residual", &histogram);

    var probe_history: std.AutoHashMap(u64, void) = .init(gpa);
    defer probe_history.deinit();
    var stats: bpe.Stats = .{ .hash_probe_history = &probe_history };
    var scratch: bpe.Scratch = .{ .statistics = &stats };
    defer scratch.deinit(gpa);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    try encodeTrace(gpa, model, &scratch, trace, &ids);
    if (stats.hash_probe_history_failed) return error.OutOfMemory;
    std.debug.print(
        "residual bpe_pretokens={d} bpe_bytes={d} merges={d} pair_candidates={d} " ++
            "dense_hit={d} dense_miss={d} hash_hit={d} hash_miss={d} " ++
            "bitmap_rejected={d} ids={d}\n",
        .{
            stats.pre_token_count,
            stats.input_byte_count,
            stats.merge_iteration_count,
            stats.pair_candidate_count,
            stats.dense_hit_count,
            stats.dense_miss_count,
            stats.hash_hit_count,
            stats.hash_miss_count,
            stats.bitmap_rejected_count,
            ids.items.len,
        },
    );
    const repeated = stats.hash_repeat_hit_count + stats.hash_repeat_miss_count;
    const hash_count = stats.hash_hit_count + stats.hash_miss_count;
    std.debug.print(
        "hash_probe_classes first={d} repeated_hit={d} repeated_miss={d} " ++
            "changed_adjacency={d} total={d} repeated={d} repeated_pct={d:.2}\n",
        .{
            stats.hash_first_occurrence_count,
            stats.hash_repeat_hit_count,
            stats.hash_repeat_miss_count,
            stats.hash_changed_adjacency_count,
            hash_count,
            repeated,
            100.0 * @as(f64, @floatFromInt(repeated)) /
                @as(f64, @floatFromInt(hash_count)),
        },
    );
}

fn benchmarkConfigs(
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *const zztok.Model,
    trace: *const Trace,
    label: []const u8,
    configs: []const Config,
    run_count: usize,
) !void {
    var scratch: bpe.Scratch = .{};
    defer scratch.deinit(gpa);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);

    scratch.algorithm = .scan;
    try encodeTrace(gpa, model, &scratch, trace, &ids);
    const expected_ids = try gpa.dupe(u32, ids.items);
    defer gpa.free(expected_ids);
    for (configs) |config| {
        applyConfig(&scratch, config);
        try encodeTrace(gpa, model, &scratch, trace, &ids);
        if (!std.mem.eql(u32, ids.items, expected_ids)) {
            std.debug.print(
                "differential failure: algorithm={s} heap_threshold={d} tiny_cutoff={d}\n",
                .{
                    @tagName(config.algorithm),
                    config.heap_threshold,
                    config.tiny_cutoff,
                },
            );
            return error.VerificationFailed;
        }
    }

    const samples = try gpa.alloc(i128, configs.len * run_count);
    defer gpa.free(samples);
    for (0..run_count) |run_index| {
        for (0..configs.len) |order_index| {
            const config_index = (order_index + run_index) % configs.len;
            applyConfig(&scratch, configs[config_index]);
            const start = std.Io.Clock.awake.now(io).nanoseconds;
            try encodeTrace(gpa, model, &scratch, trace, &ids);
            const elapsed_ns = std.Io.Clock.awake.now(io).nanoseconds - start;
            if (elapsed_ns <= 0) return error.ClockUnavailable;
            if (!std.mem.eql(u32, ids.items, expected_ids)) {
                return error.VerificationFailed;
            }
            samples[config_index * run_count + run_index] = elapsed_ns;
        }
    }

    for (configs, 0..) |config, config_index| {
        const measured = samples[config_index * run_count ..][0..run_count];
        std.sort.pdq(i128, measured, {}, comptime std.sort.asc(i128));
        std.debug.print(
            "{s} algorithm={s} heap_threshold={d} tiny_cutoff={d} " ++
                "median_ns={d} min_ns={d} max_ns={d} ids={d}\n",
            .{
                label,
                @tagName(config.algorithm),
                config.heap_threshold,
                config.tiny_cutoff,
                measured[run_count / 2],
                measured[0],
                measured[run_count - 1],
                expected_ids.len,
            },
        );
    }
}

fn applyConfig(scratch: *bpe.Scratch, config: Config) void {
    scratch.algorithm = config.algorithm;
    scratch.heap_threshold = config.heap_threshold;
    scratch.tiny_local_threshold = config.tiny_cutoff;
}

fn encodeTrace(
    gpa: std.mem.Allocator,
    model: *const zztok.Model,
    scratch: *bpe.Scratch,
    trace: *const Trace,
    ids: *std.ArrayList(u32),
) !void {
    ids.clearRetainingCapacity();
    for (trace.records) |record| {
        try bpe.encode(gpa, model, scratch, trace.bytes(record), ids);
    }
}
