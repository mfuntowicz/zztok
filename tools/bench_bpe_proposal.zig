// E4 finalized-piece differentials and paired native measurements.
// Link the SIMD tier objects as in tools/bench_bpe_kernels.zig.
const std = @import("std");
const zztok = @import("zztok");

const bpe = zztok.bpe;
const proposal_module = zztok.bpe_proposal;
const compiler = zztok.compile;
const worker_module = zztok.worker;
const scanner = zztok.scanner;
const nfc = zztok.nfc;

const model_path_default = "models/qwen35-4b/tokenizer.json";
const corpus_path_default = "fixtures/english.txt";
const trace_path_default = "fixtures/english.bpe-trace";
const runs_default = 5;
const trace_magic = "ZZBPE001";
const trace_bytes_max = 64 * 1024 * 1024;

const Command = enum {
    verify,
    bench,
    pipeline,
    env,
};

const Options = struct {
    command: Command,
    model_path: []const u8 = model_path_default,
    corpus_path: []const u8 = corpus_path_default,
    trace_path: []const u8 = trace_path_default,
    run_count: usize = runs_default,
};

const TraceRecord = struct {
    start: u32,
    len: u32,
};

const Trace = struct {
    contents: []u8,
    records: []TraceRecord,

    fn load(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !Trace {
        const contents = try std.Io.Dir.cwd().readFileAlloc(
            io,
            path,
            gpa,
            .limited(trace_bytes_max),
        );
        errdefer gpa.free(contents);
        if (contents.len < trace_magic.len + 8) return error.InvalidTrace;
        if (!std.mem.eql(u8, contents[0..trace_magic.len], trace_magic)) {
            return error.InvalidTrace;
        }
        const record_count = std.mem.readInt(
            u32,
            contents[trace_magic.len..][0..4],
            .little,
        );
        const records = try gpa.alloc(TraceRecord, @as(usize, record_count));
        errdefer gpa.free(records);
        var offset: usize = trace_magic.len + 4;
        for (records) |*record| {
            if (contents.len - offset < 4) return error.InvalidTrace;
            const len = std.mem.readInt(u32, contents[offset..][0..4], .little);
            offset += 4;
            if (len == 0 or len > contents.len - offset) return error.InvalidTrace;
            record.* = .{ .start = @intCast(offset), .len = len };
            offset += len;
        }
        if (offset != contents.len) return error.InvalidTrace;
        return .{ .contents = contents, .records = records };
    }

    fn deinit(self: *Trace, gpa: std.mem.Allocator) void {
        gpa.free(self.records);
        gpa.free(self.contents);
        self.* = undefined;
    }

    fn bytes(self: *const Trace, record: TraceRecord) []const u8 {
        return self.contents[record.start..][0..record.len];
    }
};

const Variant = enum {
    ranked,
    reencode,
    cached_cold,
    cached_warm,

    fn pairCheck(self: Variant) proposal_module.PairCheck {
        return switch (self) {
            .ranked, .cached_cold, .cached_warm => .cached,
            .reencode => .reencode,
        };
    }
};

const variants = [_]Variant{ .ranked, .reencode, .cached_cold, .cached_warm };

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("bench_bpe_proposal: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn run(init: std.process.Init) !void {
    worker_module.useProcessEnvironment();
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
    const model = try compiler.compileFromJson(gpa, source);
    defer model.deinit();
    switch (options.command) {
        .verify => try verifyCorpus(gpa, io, model, options.corpus_path),
        .bench => try benchmarkTrace(gpa, io, model, options),
        .pipeline => try benchmarkPipeline(gpa, io, model, options),
        .env => try checkEnvironment(model),
    }
}

fn parseOptions(init: std.process.Init) !Options {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) return error.InvalidArguments;
    var options: Options = .{ .command = undefined };
    if (std.mem.eql(u8, args[1], "verify")) {
        options.command = .verify;
    } else if (std.mem.eql(u8, args[1], "bench")) {
        options.command = .bench;
    } else if (std.mem.eql(u8, args[1], "pipeline")) {
        options.command = .pipeline;
    } else if (std.mem.eql(u8, args[1], "env")) {
        options.command = .env;
    } else {
        return error.InvalidArguments;
    }
    var index: usize = 2;
    while (index < args.len) {
        if (std.mem.eql(u8, args[index], "--")) {
            index += 1;
            continue;
        }
        if (index + 1 >= args.len) return error.InvalidArguments;
        const value = args[index + 1];
        if (std.mem.eql(u8, args[index], "--model")) {
            options.model_path = value;
        } else if (std.mem.eql(u8, args[index], "--corpus")) {
            options.corpus_path = value;
        } else if (std.mem.eql(u8, args[index], "--trace")) {
            options.trace_path = value;
        } else if (std.mem.eql(u8, args[index], "--runs")) {
            options.run_count = std.fmt.parseInt(usize, value, 10) catch {
                return error.InvalidArguments;
            };
            if (options.run_count < 5 or options.run_count > 15 or
                options.run_count % 2 == 0) return error.InvalidArguments;
        } else {
            return error.InvalidArguments;
        }
        index += 2;
    }
    return options;
}

fn checkEnvironment(model: *const zztok.Model) !void {
    var worker = try worker_module.Worker.init(model, .{ .cache_capacity = 0 });
    defer worker.deinit();
    std.debug.print(
        "resolved bpe_kernel={s} pair_check={s} proposal_built={} eligible={}\n",
        .{
            @tagName(worker.bpe_kernel),
            @tagName(worker.pair_check),
            worker.proposal != null,
            proposal_module.eligible(model),
        },
    );
}

fn scannerGrammar(model: *const zztok.Model) scanner.Grammar {
    return switch (model.grammar) {
        .gpt2_split_byte_level => .qwen,
        .gpt2_plain_byte_level => .gpt2,
        .llama3_split_byte_level => .llama3,
        .deepseek_v4_triple_split => .deepseek_v4,
    };
}

fn verifyCorpus(
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *const zztok.Model,
    corpus_path: []const u8,
) !void {
    const text = try std.Io.Dir.cwd().readFileAlloc(
        io,
        corpus_path,
        gpa,
        .limited(16 * 1024 * 1024),
    );
    defer gpa.free(text);
    var proposal = (try proposal_module.Proposal.build(gpa, model)) orelse {
        return error.IneligibleModel;
    };
    defer proposal.deinit();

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

    var oracle_scratch: bpe.Scratch = .{};
    defer oracle_scratch.deinit(gpa);
    var ranked_scratch: bpe.Scratch = .{};
    defer ranked_scratch.deinit(gpa);
    var reencode_scratch: proposal_module.Scratch = .{};
    defer reencode_scratch.deinit(gpa);
    var cached_scratch: proposal_module.Scratch = .{};
    defer cached_scratch.deinit(gpa);
    try cached_scratch.initCache(gpa, proposal_module.pair_cache_capacity_default);
    var reencode_stats: proposal_module.Stats = .{};
    var cached_stats: proposal_module.Stats = .{};
    reencode_scratch.statistics = &reencode_stats;
    cached_scratch.statistics = &cached_stats;
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(gpa);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(gpa);
    var reference: std.ArrayList(u32) = .empty;
    defer reference.deinit(gpa);
    var mismatch_count: u64 = 0;

    for (splits.items) |range| {
        const bytes = normalized.items[range.start..range.end];
        expected.clearRetainingCapacity();
        try bpe.encodeRanked(gpa, model, &oracle_scratch, bytes, &expected);
        try reference.appendSlice(gpa, expected.items);
        for ([_]proposal_module.PairCheck{ .reencode, .cached }) |pair_check| {
            const scratch = if (pair_check == .reencode)
                &reencode_scratch
            else
                &cached_scratch;
            actual.clearRetainingCapacity();
            _ = try proposal.encode(
                gpa,
                model,
                scratch,
                &ranked_scratch,
                bytes,
                &actual,
                pair_check,
                false,
            );
            if (!std.mem.eql(u32, expected.items, actual.items)) mismatch_count += 1;
        }
    }

    const adversarial = [_][]const u8{
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "ababababababababababababababababababababababababababababababab",
        "identifier_with_a_very_long_shared_prefix_and_a_final_difference_",
        "\xe4\xb8\xad\xe6\x96\x87\xe6\xb5\x8b\xe8\xaf\x95\xf0\x9f\x99\x82",
        "\x00\xff\x80\x00\xff\x80\x00\xff\x80",
    };
    for (adversarial) |bytes| {
        expected.clearRetainingCapacity();
        try bpe.encodeRanked(gpa, model, &oracle_scratch, bytes, &expected);
        for ([_]proposal_module.PairCheck{ .reencode, .cached }) |pair_check| {
            const scratch = if (pair_check == .reencode)
                &reencode_scratch
            else
                &cached_scratch;
            actual.clearRetainingCapacity();
            _ = try proposal.encode(
                gpa,
                model,
                scratch,
                &ranked_scratch,
                bytes,
                &actual,
                pair_check,
                false,
            );
            if (!std.mem.eql(u32, expected.items, actual.items)) mismatch_count += 1;
        }
    }

    try printStats("reencode", &reencode_stats);
    try printStats("cached", &cached_stats);
    std.debug.print(
        "verify corpus={s} splits={d} reference_ids={d} mismatches={d} " ++
            "canonical={d} nodes={d} edges={d} shared_table_bytes={d}\n",
        .{
            corpus_path,
            splits.items.len,
            reference.items.len,
            mismatch_count,
            proposal.canonical_count,
            proposal.nodes.len,
            proposal.edges.len,
            proposal.sharedByteCount(),
        },
    );
    if (mismatch_count != 0) return error.VerificationFailed;
    if (cached_stats.accepted_pieces == 0) return error.NoProposalCoverage;
}

fn printStats(label: []const u8, stats: *const proposal_module.Stats) !void {
    if (stats.attempted_pieces == 0) return error.NoProposalCoverage;
    const accepted_piece_pct = percentage(stats.accepted_pieces, stats.attempted_pieces);
    const accepted_byte_pct = percentage(stats.accepted_bytes, stats.attempted_bytes);
    const fallback_pct = percentage(stats.fallback_pieces, stats.attempted_pieces);
    const rejection_position = if (stats.fallback_pieces == 0)
        0.0
    else
        @as(f64, @floatFromInt(stats.rejection_byte_total)) /
            @as(f64, @floatFromInt(stats.fallback_pieces));
    std.debug.print(
        "stats mode={s} pieces={d} bytes={d} accepted_pieces={d} accepted_bytes={d} " ++
            "accepted_piece_pct={d:.4} accepted_byte_pct={d:.4} fallback_pieces={d} " ++
            "fallback_bytes={d} fallback_piece_pct={d:.4} ids={d} boundaries={d} " ++
            "trie_steps={d} v0={d} v0_valid={d} v0_invalid={d} v1_accept={d} " ++
            "v2_hit={d} v2_miss={d} no_terminal={d} incompatible={d} work_limit={d} " ++
            "mean_rejection_byte={d:.4} final_byte_rejections={d}\n",
        .{
            label,
            stats.attempted_pieces,
            stats.attempted_bytes,
            stats.accepted_pieces,
            stats.accepted_bytes,
            accepted_piece_pct,
            accepted_byte_pct,
            stats.fallback_pieces,
            stats.fallback_bytes,
            fallback_pct,
            stats.proposed_ids,
            stats.boundary_checks,
            stats.trie_steps,
            stats.v0_checks,
            stats.v0_valid,
            stats.v0_invalid,
            stats.v1_accepted,
            stats.v2_hits,
            stats.v2_misses,
            stats.no_terminal_rejections,
            stats.incompatible_pair_rejections,
            stats.work_limit_rejections,
            rejection_position,
            stats.final_byte_rejections,
        },
    );
}

fn percentage(numerator: u64, denominator: u64) f64 {
    if (denominator == 0) return 0.0;
    return 100.0 * @as(f64, @floatFromInt(numerator)) /
        @as(f64, @floatFromInt(denominator));
}

fn benchmarkTrace(gpa: std.mem.Allocator, io: std.Io, model: *const zztok.Model, options: Options) !void {
    var trace = try Trace.load(gpa, io, options.trace_path);
    defer trace.deinit(gpa);
    var proposal = (try proposal_module.Proposal.build(gpa, model)) orelse {
        return error.IneligibleModel;
    };
    defer proposal.deinit();
    var oracle_scratch: bpe.Scratch = .{};
    defer oracle_scratch.deinit(gpa);
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(gpa);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(gpa);
    for (trace.records) |record| {
        try bpe.encodeRanked(gpa, model, &oracle_scratch, trace.bytes(record), &expected);
    }

    var ranked_scratch: bpe.Scratch = .{};
    defer ranked_scratch.deinit(gpa);
    var proposal_scratch: proposal_module.Scratch = .{};
    defer proposal_scratch.deinit(gpa);
    try proposal_scratch.initCache(gpa, proposal_module.pair_cache_capacity_default);
    const samples = try gpa.alloc(i128, variants.len * options.run_count);
    defer gpa.free(samples);
    const statuses = try gpa.alloc(bool, trace.records.len);
    defer gpa.free(statuses);

    for (variants, 0..) |variant, variant_index| {
        try runTraceVariant(
            gpa,
            model,
            &proposal,
            &trace,
            &ranked_scratch,
            &proposal_scratch,
            &actual,
            variant,
        );
        if (!std.mem.eql(u32, expected.items, actual.items)) return error.VerificationFailed;
        _ = variant_index;
    }

    for (0..options.run_count) |run_index| {
        for (variants, 0..) |_, order_index| {
            const variant_index = (order_index + run_index) % variants.len;
            const variant = variants[variant_index];
            if (variant == .cached_cold) proposal_scratch.clearPairCache();
            if (variant == .cached_warm) {
                try runTraceVariant(
                    gpa,
                    model,
                    &proposal,
                    &trace,
                    &ranked_scratch,
                    &proposal_scratch,
                    &actual,
                    variant,
                );
            }
            const start = std.Io.Clock.awake.now(io).nanoseconds;
            try runTraceVariant(
                gpa,
                model,
                &proposal,
                &trace,
                &ranked_scratch,
                &proposal_scratch,
                &actual,
                variant,
            );
            const elapsed = std.Io.Clock.awake.now(io).nanoseconds - start;
            if (elapsed <= 0) return error.ClockUnavailable;
            if (!std.mem.eql(u32, expected.items, actual.items)) return error.VerificationFailed;
            samples[variant_index * options.run_count + run_index] = elapsed;
        }
    }

    var byte_count: u64 = 0;
    for (trace.records) |record| byte_count += record.len;
    for (variants, 0..) |variant, variant_index| {
        const measured = samples[variant_index * options.run_count ..][0..options.run_count];
        std.sort.pdq(i128, measured, {}, comptime std.sort.asc(i128));
        const median = measured[options.run_count / 2];
        const throughput = 1000.0 * @as(f64, @floatFromInt(byte_count)) /
            @as(f64, @floatFromInt(median));
        std.debug.print(
            "bench variant={s} pieces={d} bytes={d} ids={d} runs={d} " ++
                "median_ns={d} min_ns={d} max_ns={d} MB_per_s={d:.6}\n",
            .{
                @tagName(variant),
                trace.records.len,
                byte_count,
                expected.items.len,
                options.run_count,
                median,
                measured[0],
                measured[measured.len - 1],
                throughput,
            },
        );
    }

    for ([_]proposal_module.PairCheck{ .reencode, .cached }) |pair_check| {
        proposal_scratch.clearPairCache();
        proposal_scratch.statistics = null;
        var stats: proposal_module.Stats = .{};
        proposal_scratch.statistics = &stats;
        actual.clearRetainingCapacity();
        const pv_start = std.Io.Clock.awake.now(io).nanoseconds;
        for (trace.records, statuses) |record, *status| {
            status.* = try proposal.tryEncode(
                gpa,
                model,
                &proposal_scratch,
                trace.bytes(record),
                &actual,
                pair_check,
                false,
            );
        }
        const pv_ns = std.Io.Clock.awake.now(io).nanoseconds - pv_start;
        const fallback_start = std.Io.Clock.awake.now(io).nanoseconds;
        for (trace.records, statuses) |record, status| {
            if (!status) {
                try bpe.encode(
                    gpa,
                    model,
                    &ranked_scratch,
                    trace.bytes(record),
                    &actual,
                );
            }
        }
        const fallback_ns = std.Io.Clock.awake.now(io).nanoseconds - fallback_start;
        const observed_stats = stats;
        proposal_scratch.statistics = null;
        const diagnostic_variant: Variant = if (pair_check == .reencode)
            .reencode
        else
            .cached_warm;
        try runTraceVariant(
            gpa,
            model,
            &proposal,
            &trace,
            &ranked_scratch,
            &proposal_scratch,
            &actual,
            diagnostic_variant,
        );
        if (!std.mem.eql(u32, expected.items, actual.items)) return error.VerificationFailed;
        const piece_count: u64 = @intCast(trace.records.len);
        const pv_per_piece = @as(f64, @floatFromInt(pv_ns)) /
            @as(f64, @floatFromInt(piece_count));
        const fallback_probability = @as(f64, @floatFromInt(observed_stats.fallback_pieces)) /
            @as(f64, @floatFromInt(piece_count));
        const fallback_conditional = if (observed_stats.fallback_pieces == 0)
            0.0
        else
            @as(f64, @floatFromInt(fallback_ns)) /
                @as(f64, @floatFromInt(observed_stats.fallback_pieces));
        const expected_cost = pv_per_piece + fallback_probability * fallback_conditional;
        try printStats(
            if (pair_check == .reencode) "cost-reencode" else "cost-cached",
            &observed_stats,
        );
        std.debug.print(
            "cost mode={s} E_PV_ns={d:.6} Pr_F={d:.9} E_ranked_given_F_ns={d:.6} " ++
                "E_cost_ns_per_piece={d:.9} observed_total_ns={d} pv_ns={d} fallback_ns={d}\n",
            .{
                @tagName(pair_check),
                pv_per_piece,
                fallback_probability,
                fallback_conditional,
                expected_cost,
                pv_ns + fallback_ns,
                pv_ns,
                fallback_ns,
            },
        );
    }
    proposal_scratch.statistics = null;
    std.debug.print(
        "tables canonical={d} nodes={d} edges={d} shared_table_bytes={d} " ++
            "pair_cache_bytes={d}\n",
        .{
            proposal.canonical_count,
            proposal.nodes.len,
            proposal.edges.len,
            proposal.sharedByteCount(),
            proposal_scratch.pair_entries.len * 16,
        },
    );
}

fn runTraceVariant(
    gpa: std.mem.Allocator,
    model: *const zztok.Model,
    proposal: *const proposal_module.Proposal,
    trace: *const Trace,
    ranked_scratch: *bpe.Scratch,
    proposal_scratch: *proposal_module.Scratch,
    ids: *std.ArrayList(u32),
    variant: Variant,
) !void {
    ids.clearRetainingCapacity();
    for (trace.records) |record| {
        const bytes = trace.bytes(record);
        if (variant == .ranked) {
            try bpe.encode(gpa, model, ranked_scratch, bytes, ids);
        } else {
            _ = try proposal.encode(
                gpa,
                model,
                proposal_scratch,
                ranked_scratch,
                bytes,
                ids,
                variant.pairCheck(),
                false,
            );
        }
    }
}

fn benchmarkPipeline(gpa: std.mem.Allocator, io: std.Io, model: *const zztok.Model, options: Options) !void {
    const text = try std.Io.Dir.cwd().readFileAlloc(
        io,
        options.corpus_path,
        gpa,
        .limited(16 * 1024 * 1024),
    );
    defer gpa.free(text);
    const expected = try gpa.alloc(u32, @max(text.len, 1));
    defer gpa.free(expected);
    const actual = try gpa.alloc(u32, @max(text.len, 1));
    defer gpa.free(actual);
    var control = try worker_module.Worker.init(model, .{
        .cache_capacity = 0,
        .bpe_kernel = .ranked,
    });
    defer control.deinit();
    var candidate = try worker_module.Worker.init(model, .{
        .cache_capacity = 0,
        .bpe_kernel = .propose,
        .pair_check = .cached,
    });
    defer candidate.deinit();
    if (candidate.proposal == null) return error.IneligibleModel;
    const expected_count = switch (try control.encodeSlice(text, expected)) {
        .space_left => return error.VerificationFailed,
        .ok => |count| count,
    };
    const samples = try gpa.alloc(i128, variants.len * options.run_count);
    defer gpa.free(samples);

    for (variants, 0..) |variant, variant_index| {
        const count = try runPipelineVariant(&control, &candidate, text, actual, variant);
        if (count != expected_count) return error.VerificationFailed;
        if (!std.mem.eql(u32, expected[0..expected_count], actual[0..count])) {
            return error.VerificationFailed;
        }
        _ = variant_index;
    }
    for (0..options.run_count) |run_index| {
        for (variants, 0..) |_, order_index| {
            const variant_index = (order_index + run_index) % variants.len;
            const variant = variants[variant_index];
            if (variant == .cached_cold) candidate.proposal_scratch.clearPairCache();
            if (variant == .cached_warm) {
                const warm_count = try runPipelineVariant(
                    &control,
                    &candidate,
                    text,
                    actual,
                    variant,
                );
                if (warm_count != expected_count) return error.VerificationFailed;
            }
            const start = std.Io.Clock.awake.now(io).nanoseconds;
            const count = try runPipelineVariant(&control, &candidate, text, actual, variant);
            const elapsed = std.Io.Clock.awake.now(io).nanoseconds - start;
            if (elapsed <= 0) return error.ClockUnavailable;
            if (count != expected_count) return error.VerificationFailed;
            if (!std.mem.eql(u32, expected[0..expected_count], actual[0..count])) {
                return error.VerificationFailed;
            }
            samples[variant_index * options.run_count + run_index] = elapsed;
        }
    }
    for (variants, 0..) |variant, variant_index| {
        const measured = samples[variant_index * options.run_count ..][0..options.run_count];
        std.sort.pdq(i128, measured, {}, comptime std.sort.asc(i128));
        const median = measured[options.run_count / 2];
        const throughput = 1000.0 * @as(f64, @floatFromInt(text.len)) /
            @as(f64, @floatFromInt(median));
        std.debug.print(
            "pipeline variant={s} bytes={d} ids={d} runs={d} median_ns={d} " ++
                "min_ns={d} max_ns={d} MB_per_s={d:.6}\n",
            .{
                @tagName(variant),
                text.len,
                expected_count,
                options.run_count,
                median,
                measured[0],
                measured[measured.len - 1],
                throughput,
            },
        );
    }
}

fn runPipelineVariant(
    control: *worker_module.Worker,
    candidate: *worker_module.Worker,
    text: []const u8,
    output: []u32,
    variant: Variant,
) !usize {
    if (variant == .ranked) {
        return switch (try control.encodeSlice(text, output)) {
            .space_left => error.VerificationFailed,
            .ok => |count| count,
        };
    }
    candidate.pair_check = variant.pairCheck();
    return switch (try candidate.encodeSlice(text, output)) {
        .space_left => error.VerificationFailed,
        .ok => |count| count,
    };
}
