// Low-overhead attribution for the production reserved-output pre-token path.
// The full, scanner, vocabulary, and BPE passes have one clock reading per
// corpus pass, avoiding the per-piece clock traffic in bench_pipeline --fine.
const std = @import("std");
const zztok = @import("zztok");

const run_count_default: usize = 5;
const run_count_max: usize = 31;

const Variant = enum {
    full,
    scanner,
    pre_tokens,
    vocabulary,
    bpe,
    output_copy,
};

const Options = struct {
    model_path: []const u8 = "models/qwen35-4b/tokenizer.json",
    corpus_path: []const u8 = "fixtures/english.txt",
    run_count: usize = run_count_default,
    only: ?Variant = null,
};

const Context = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *const zztok.Model,
    worker: *zztok.Worker,
    text: []const u8,
    normalized: []const u8,
    ranges: []const zztok.scanner.Split,
    bpe_ranges: []const zztok.scanner.Split,
    split_scratch: *std.ArrayList(zztok.scanner.Split),
    ids: *std.ArrayList(u32),
    output: []u32,
    expected_ids: []const u32,
};

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("stage02_profile: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn run(init: std.process.Init) !void {
    const options = try parseOptions(init);
    const gpa = init.gpa;
    const io = init.io;
    const source = try std.Io.Dir.cwd().readFileAlloc(
        io,
        options.model_path,
        gpa,
        .limited(32 * 1024 * 1024),
    );
    defer gpa.free(source);
    const model = try zztok.compile.compileFromJson(gpa, source);
    defer model.deinit();
    if (model.ignore_merges) return error.Unsupported;

    const text = try std.Io.Dir.cwd().readFileAlloc(
        io,
        options.corpus_path,
        gpa,
        .limited(8 * 1024 * 1024),
    );
    defer gpa.free(text);
    const output = try gpa.alloc(u32, text.len);
    defer gpa.free(output);

    var worker = try zztok.Worker.init(model, .{
        .cache_capacity = 0,
        .backend = .scalar,
    });
    defer worker.deinit();
    const warm_count = switch (try worker.encodeSlice(text, output)) {
        .ok => |count| count,
        .space_left => return error.OutputTooSmall,
    };
    const expected_ids = try gpa.dupe(u32, output[0..warm_count]);
    defer gpa.free(expected_ids);

    var normalized: std.ArrayList(u8) = .empty;
    defer normalized.deinit(gpa);
    try appendNormalized(gpa, model, text, &normalized);
    var ranges: std.ArrayList(zztok.scanner.Split) = .empty;
    defer ranges.deinit(gpa);
    try zztok.scanner.splitWithGrammar(
        gpa,
        normalized.items,
        scannerGrammar(model),
        &ranges,
    );
    var bpe_ranges: std.ArrayList(zztok.scanner.Split) = .empty;
    defer bpe_ranges.deinit(gpa);
    try collectBpeRanges(gpa, model, &worker, normalized.items, ranges.items, &bpe_ranges);

    var split_scratch: std.ArrayList(zztok.scanner.Split) = .empty;
    defer split_scratch.deinit(gpa);
    try split_scratch.ensureTotalCapacity(gpa, ranges.items.len);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    try ids.ensureTotalCapacity(gpa, text.len);

    var context: Context = .{
        .gpa = gpa,
        .io = io,
        .model = model,
        .worker = &worker,
        .text = text,
        .normalized = normalized.items,
        .ranges = ranges.items,
        .bpe_ranges = bpe_ranges.items,
        .split_scratch = &split_scratch,
        .ids = &ids,
        .output = output,
        .expected_ids = expected_ids,
    };
    try verifyHelperPaths(&context);
    if (options.only == null) try printBpeCounters(&context);
    std.debug.print(
        "stage02_profile model={s} corpus={s} runs={d} bytes={d} ids={d} " ++
            "ranges={d} bpe_ranges={d} merges={d} pair_packed={s} pair_mask={d}\n",
        .{
            options.model_path,
            options.corpus_path,
            options.run_count,
            text.len,
            expected_ids.len,
            ranges.items.len,
            bpe_ranges.items.len,
            model.merges.len,
            if (model.pair_rank.packed_layout) "true" else "false",
            model.pair_rank.mask,
        },
    );
    if (options.only) |variant| {
        const samples = try measureVariant(&context, variant, options.run_count);
        printSamples(variant, samples[0..options.run_count], null);
        return;
    }

    var samples: [std.meta.tags(Variant).len][run_count_max]i128 = undefined;
    for (0..options.run_count) |run_index| {
        for (0..std.meta.tags(Variant).len) |order_index| {
            const variant_index = (order_index + run_index) % std.meta.tags(Variant).len;
            const active = std.meta.tags(Variant)[variant_index];
            const measured = try measureOne(&context, active);
            samples[variant_index][run_index] = measured;
        }
    }
    var medians: [std.meta.tags(Variant).len]i128 = undefined;
    for (std.meta.tags(Variant), 0..) |variant, variant_index| {
        const measured = samples[variant_index][0..options.run_count];
        std.sort.pdq(i128, measured, {}, comptime std.sort.asc(i128));
        medians[variant_index] = measured[options.run_count / 2];
        printSamples(variant, measured, medians[@backingInt(Variant.full)]);
    }
    const pre_token_residual = medians[@backingInt(Variant.pre_tokens)] -
        medians[@backingInt(Variant.vocabulary)] - medians[@backingInt(Variant.bpe)];
    std.debug.print(
        "pre_token_residual_ns={d} vocabulary_plus_bpe_ns={d}\n",
        .{
            pre_token_residual,
            medians[@backingInt(Variant.vocabulary)] + medians[@backingInt(Variant.bpe)],
        },
    );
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
        } else if (std.mem.eql(u8, argument, "--corpus")) {
            argument_index += 1;
            if (argument_index >= args.len) return error.InvalidArguments;
            options.corpus_path = args[argument_index];
        } else if (std.mem.eql(u8, argument, "--runs")) {
            argument_index += 1;
            if (argument_index >= args.len) return error.InvalidArguments;
            options.run_count = std.fmt.parseInt(usize, args[argument_index], 10) catch {
                return error.InvalidArguments;
            };
            if (options.run_count < 5) return error.InvalidArguments;
            if (options.run_count > run_count_max) return error.InvalidArguments;
            if (options.run_count % 2 == 0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, argument, "--only")) {
            argument_index += 1;
            if (argument_index >= args.len) return error.InvalidArguments;
            options.only = std.meta.stringToEnum(Variant, args[argument_index]) orelse {
                return error.InvalidArguments;
            };
        } else {
            return error.InvalidArguments;
        }
        argument_index += 1;
    }
    return options;
}

fn appendNormalized(
    gpa: std.mem.Allocator,
    model: *const zztok.Model,
    text: []const u8,
    normalized: *std.ArrayList(u8),
) !void {
    switch (model.normalizer) {
        .nfc => {
            if (zztok.nfc.isNfcQuickCheck(text)) {
                try normalized.appendSlice(gpa, text);
            } else {
                try zztok.nfc.nfc(gpa, text, normalized);
            }
        },
        .none, .identity => try normalized.appendSlice(gpa, text),
    }
}

fn scannerGrammar(model: *const zztok.Model) zztok.scanner.Grammar {
    return switch (model.grammar) {
        .gpt2_split_byte_level => .qwen,
        .gpt2_plain_byte_level => .gpt2,
        .llama3_split_byte_level => .llama3,
        .deepseek_v4_triple_split => .deepseek_v4,
    };
}

fn collectBpeRanges(
    gpa: std.mem.Allocator,
    model: *const zztok.Model,
    worker: *const zztok.Worker,
    normalized: []const u8,
    ranges: []const zztok.scanner.Split,
    bpe_ranges: *std.ArrayList(zztok.scanner.Split),
) !void {
    for (ranges) |range| {
        const bytes = normalized[range.start..range.end];
        if (bytes.len == 1) {
            if (worker.single_byte_ids[bytes[0]] != std.math.maxInt(u32)) continue;
        }
        if (bytes.len >= 2) {
            if (model.bytes_to_id.get(bytes)) |id| {
                if (model.certified.contains(id)) continue;
            }
        }
        try bpe_ranges.append(gpa, range);
    }
}

fn verifyHelperPaths(context: *Context) !void {
    try runPreTokens(context);
    try std.testing.expectEqualSlices(u32, context.expected_ids, context.ids.items);
    context.split_scratch.clearRetainingCapacity();
    try runScanner(context);
    try std.testing.expectEqualSlices(
        zztok.scanner.Split,
        context.ranges,
        context.split_scratch.items,
    );
}

fn printBpeCounters(context: *Context) !void {
    var stats: zztok.bpe.Stats = .{};
    context.worker.bpe_scratch.statistics = &stats;
    try runPreTokens(context);
    context.worker.bpe_scratch.statistics = null;
    try std.testing.expectEqualSlices(u32, context.expected_ids, context.ids.items);
    std.debug.print(
        "bpe_counters merges={d} pair_candidates={d} bitmap_rejected={d} " ++
            "dense_hit={d} dense_miss={d} hash_hit={d} hash_miss={d} " ++
            "hash_hit_probes={d} hash_miss_probes={d} heap_push={d} " ++
            "heap_pop={d} heap_stale_pop={d}\n",
        .{
            stats.merge_iteration_count,
            stats.pair_candidate_count,
            stats.bitmap_rejected_count,
            stats.dense_hit_count,
            stats.dense_miss_count,
            stats.hash_hit_count,
            stats.hash_miss_count,
            stats.hash_hit_probe_count,
            stats.hash_miss_probe_count,
            stats.heap_push_count,
            stats.heap_pop_count,
            stats.heap_stale_pop_count,
        },
    );
}

fn measureVariant(
    context: *Context,
    variant: Variant,
    run_count: usize,
) ![run_count_max]i128 {
    var samples: [run_count_max]i128 = undefined;
    for (0..run_count) |run_index| {
        samples[run_index] = try measureOne(context, variant);
    }
    std.sort.pdq(i128, samples[0..run_count], {}, comptime std.sort.asc(i128));
    return samples;
}

fn measureOne(context: *Context, variant: Variant) !i128 {
    const started = std.Io.Clock.awake.now(context.io).nanoseconds;
    switch (variant) {
        .full => {
            context.worker.reset();
            const count = switch (try context.worker.encodeSlice(context.text, context.output)) {
                .ok => |value| value,
                .space_left => return error.OutputTooSmall,
            };
            std.debug.assert(count == context.expected_ids.len);
        },
        .scanner => try runScanner(context),
        .pre_tokens => try runPreTokens(context),
        .vocabulary => try runVocabulary(context),
        .bpe => try runBpe(context),
        .output_copy => {
            @memcpy(context.output[0..context.expected_ids.len], context.expected_ids);
            std.mem.doNotOptimizeAway(context.output);
        },
    }
    const elapsed_ns = std.Io.Clock.awake.now(context.io).nanoseconds - started;
    if (elapsed_ns <= 0) return error.ClockUnavailable;
    return elapsed_ns;
}

fn runScanner(context: *Context) !void {
    context.split_scratch.clearRetainingCapacity();
    try zztok.scanner.splitWithGrammar(
        context.gpa,
        context.normalized,
        scannerGrammar(context.model),
        context.split_scratch,
    );
    std.mem.doNotOptimizeAway(context.split_scratch.items);
}

fn runPreTokens(context: *Context) !void {
    context.ids.clearRetainingCapacity();
    for (context.ranges) |range| {
        const bytes = context.normalized[range.start..range.end];
        if (bytes.len == 1) {
            const id = context.worker.single_byte_ids[bytes[0]];
            if (id != std.math.maxInt(u32)) {
                context.ids.appendAssumeCapacity(id);
                continue;
            }
        }
        if (bytes.len >= 2) {
            if (context.model.bytes_to_id.get(bytes)) |id| {
                if (context.model.certified.contains(id)) {
                    context.ids.appendAssumeCapacity(id);
                    continue;
                }
            }
        }
        try zztok.bpe.encodeReserved(
            context.gpa,
            context.model,
            &context.worker.bpe_scratch,
            bytes,
            context.ids,
        );
    }
    std.mem.doNotOptimizeAway(context.ids.items);
}

fn runVocabulary(context: *Context) !void {
    context.ids.clearRetainingCapacity();
    for (context.ranges) |range| {
        const bytes = context.normalized[range.start..range.end];
        if (bytes.len == 1) {
            const id = context.worker.single_byte_ids[bytes[0]];
            if (id != std.math.maxInt(u32)) context.ids.appendAssumeCapacity(id);
            continue;
        }
        if (bytes.len >= 2) {
            if (context.model.bytes_to_id.get(bytes)) |id| {
                if (context.model.certified.contains(id)) {
                    context.ids.appendAssumeCapacity(id);
                }
            }
        }
    }
    std.mem.doNotOptimizeAway(context.ids.items);
}

fn runBpe(context: *Context) !void {
    context.ids.clearRetainingCapacity();
    for (context.bpe_ranges) |range| {
        const bytes = context.normalized[range.start..range.end];
        try zztok.bpe.encodeReserved(
            context.gpa,
            context.model,
            &context.worker.bpe_scratch,
            bytes,
            context.ids,
        );
    }
    std.mem.doNotOptimizeAway(context.ids.items);
}

fn printSamples(variant: Variant, samples: []const i128, full_median: ?i128) void {
    const median = samples[samples.len / 2];
    const milliseconds = @as(f64, @floatFromInt(median)) / std.time.ns_per_ms;
    std.debug.print("{s:12} {d:9.3} ms runs_ns=", .{ @tagName(variant), milliseconds });
    for (samples) |sample| std.debug.print("{d},", .{sample});
    if (full_median) |denominator| {
        const percent = 100.0 * @as(f64, @floatFromInt(median)) /
            @as(f64, @floatFromInt(denominator));
        std.debug.print(" full_pct={d:.2}", .{percent});
    }
    std.debug.print("\n", .{});
}
