// Interleaved E7 current/AC, masked/compact, and runtime-guard measurements.
const std = @import("std");
const zztok = @import("zztok");

const runs_max = 15;
const model_path = "vendor/tokbench/data/models/t5-base/tokenizer.json";
const Variant = enum {
    current_off,
    current_certified,
    ac_off,
    ac_certified_masked,
    ac_certified_compact,
    current_guard,
    ac_guard,
};
const variants = [_]Variant{
    .current_off,
    .current_certified,
    .ac_off,
    .ac_certified_masked,
    .ac_certified_compact,
    .current_guard,
    .ac_guard,
};

const Options = struct {
    run_count: usize = 5,
    corpus_path: []const u8 = "fixtures/english.txt",
    all: bool = false,
    diagnostics: bool = false,
};

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("bench_e7: {s}\n", .{@errorName(err)});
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
    var model = try zztok.unigram.compileFromJson(gpa, source);
    defer model.deinit();
    try zztok.unigram.ensureDominanceAudit(&model);
    for (variants) |variant| try configure(&model, variant);
    printAudit(&model);
    if (options.diagnostics) {
        try runDiagnostics(gpa, io, &model, options.corpus_path);
        return;
    }
    if (options.all) {
        try runAll(gpa, io, &model, options);
        return;
    }

    const kernel = init.environ_map.get("unigram_kernel") orelse "current";
    const kernel_layout = init.environ_map.get("unigram_layout") orelse "full";
    const mode = init.environ_map.get("dominance") orelse "off";
    const matcher_layout = init.environ_map.get("dominance_layout") orelse "masked";
    const guard_name = init.environ_map.get("dominance_guard") orelse "off";
    const guard = if (std.mem.eql(u8, guard_name, "runtime"))
        true
    else if (std.mem.eql(u8, guard_name, "off"))
        false
    else
        return error.InvalidDominanceConfiguration;
    try zztok.unigram.selectKernel(&model, kernel, kernel_layout);
    try zztok.unigram.selectDominance(&model, mode, matcher_layout, guard);
    std.debug.print(
        "resolved unigram_kernel={s} unigram_layout={s} dominance={s} " ++
            "dominance_layout={s} dominance_guard={s}\n",
        .{ kernel, kernel_layout, mode, matcher_layout, guard_name },
    );
    try runSelected(
        gpa,
        io,
        &model,
        options,
        kernel,
        kernel_layout,
        mode,
        matcher_layout,
        guard,
    );
}

fn parseOptions(init: std.process.Init) !Options {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var options: Options = .{};
    var index: usize = 1;
    while (index < args.len) {
        const argument = args[index];
        if (std.mem.eql(u8, argument, "--runs")) {
            index += 1;
            if (index >= args.len) return error.InvalidArguments;
            options.run_count = std.fmt.parseInt(usize, args[index], 10) catch {
                return error.InvalidArguments;
            };
            if (options.run_count < 5 or options.run_count > runs_max) {
                return error.InvalidArguments;
            }
            if (options.run_count % 2 == 0) return error.InvalidArguments;
            index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--corpus")) {
            index += 1;
            if (index >= args.len) return error.InvalidArguments;
            options.corpus_path = args[index];
            index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--all")) {
            options.all = true;
            index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--diagnostics")) {
            options.diagnostics = true;
            index += 1;
            continue;
        }
        return error.InvalidArguments;
    }
    return options;
}

fn configure(model: *zztok.unigram.Model, variant: Variant) !void {
    switch (variant) {
        .current_off => {
            try zztok.unigram.selectKernel(model, "current", "full");
            try zztok.unigram.selectDominance(model, "off", "masked", false);
        },
        .current_certified => {
            try zztok.unigram.selectKernel(model, "current", "full");
            try zztok.unigram.selectDominance(model, "certified", "masked", false);
        },
        .ac_off => {
            try zztok.unigram.selectKernel(model, "ac_outputs", "full");
            try zztok.unigram.selectDominance(model, "off", "masked", false);
        },
        .ac_certified_masked => {
            try zztok.unigram.selectKernel(model, "ac_outputs", "full");
            try zztok.unigram.selectDominance(model, "certified", "masked", false);
        },
        .ac_certified_compact => {
            try zztok.unigram.selectKernel(model, "ac_outputs", "full");
            try zztok.unigram.selectDominance(model, "certified", "compact", false);
        },
        .current_guard => {
            try zztok.unigram.selectKernel(model, "current", "full");
            try zztok.unigram.selectDominance(model, "audit", "masked", true);
        },
        .ac_guard => {
            try zztok.unigram.selectKernel(model, "ac_outputs", "full");
            try zztok.unigram.selectDominance(model, "audit", "masked", true);
        },
    }
}

fn printAudit(model: *const zztok.unigram.Model) void {
    const audit = model.vocabulary.dominance_audit.?;
    const masked = model.vocabulary.acCompilationStats().?;
    const compact = model.vocabulary.acCompactCompilationStats().?;
    std.debug.print(
        "E7 ordinary={d} raw={d} eligible={d} proven={d} unsupported={d} " ++
            "audit_bytes={d} masked_states={d} masked_bytes={d} " ++
            "compact_states={d} compact_bytes={d}\n",
        .{
            audit.ordinary_count,
            audit.raw_count,
            audit.eligible_count,
            audit.proven_count,
            audit.unsupported_count,
            audit.staticBytes(),
            masked.states,
            masked.shared_bytes,
            compact.states,
            compact.shared_bytes,
        },
    );
}

fn runDiagnostics(
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *zztok.unigram.Model,
    corpus_path: []const u8,
) !void {
    const text = try std.Io.Dir.cwd().readFileAlloc(
        io,
        corpus_path,
        gpa,
        .limited(64 * 1024 * 1024),
    );
    defer gpa.free(text);
    var normalized: std.ArrayList(u8) = .empty;
    defer normalized.deinit(gpa);
    var packed_bytes: std.ArrayList(u8) = .empty;
    defer packed_bytes.deinit(gpa);
    var ranges: std.ArrayList(zztok.sentencepiece.pre_tokenizer.Range) = .empty;
    defer ranges.deinit(gpa);
    try model.chars_map.normalize(gpa, text, &normalized);
    try zztok.sentencepiece.pre_tokenizer.split(
        gpa,
        normalized.items,
        &packed_bytes,
        &ranges,
    );
    const variants_to_measure = [_]Variant{
        .ac_certified_masked,
        .ac_certified_compact,
        .ac_guard,
    };
    for (variants_to_measure) |variant| {
        try configure(model, variant);
        var stats: zztok.unigram.viterbi.EncodeStats = .{};
        var scratch: zztok.unigram.viterbi.Scratch = .empty;
        defer scratch.deinit(gpa);
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(gpa);
        for (ranges.items) |range| {
            ids.clearRetainingCapacity();
            try model.vocabulary.encodeAcDiagnostic(
                gpa,
                gpa,
                &scratch,
                packed_bytes.items[range.start..range.end],
                &ids,
                .ac_outputs,
                true,
                &stats,
            );
        }
        std.debug.print(
            "STATS variant={s} dp_calls={d} dp_bytes={d} candidate_edges={d} " ++
                "static_suppressed={d} guard_checks={d} guard_suppressed={d} " ++
                "domain_fallbacks={d}\n",
            .{
                @tagName(variant),
                stats.ac_calls,
                stats.ac_input_bytes,
                stats.ac_candidate_edges,
                stats.e7_static_suppressed,
                stats.e7_guard_checks,
                stats.e7_guard_suppressed,
                stats.e7_domain_fallbacks,
            },
        );
    }
}

fn readCorpus(
    gpa: std.mem.Allocator,
    io: std.Io,
    options: Options,
) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(
        io,
        options.corpus_path,
        gpa,
        .limited(64 * 1024 * 1024),
    );
}

fn runAll(
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *zztok.unigram.Model,
    options: Options,
) !void {
    const text = try readCorpus(gpa, io, options);
    defer gpa.free(text);
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(gpa);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    try configure(model, .current_off);
    try zztok.unigram.encode(model, text, &expected);
    var elapsed: [variants.len][runs_max]u64 = undefined;
    for (0..options.run_count) |run_index| {
        for (0..variants.len) |order_index| {
            const variant_index = (order_index + run_index) % variants.len;
            const variant = variants[variant_index];
            try configure(model, variant);
            ids.clearRetainingCapacity();
            const started = std.Io.Clock.awake.now(io).nanoseconds;
            try zztok.unigram.encode(model, text, &ids);
            const finished = std.Io.Clock.awake.now(io).nanoseconds;
            if (finished <= started) return error.ClockUnavailable;
            const elapsed_ns: u64 = @intCast(finished - started);
            try std.testing.expectEqualSlices(u32, expected.items, ids.items);
            elapsed[variant_index][run_index] = elapsed_ns;
            std.debug.print(
                "RESULT variant={s} trial={d} elapsed_ns={d} input_bytes={d} " ++
                    "ids_emitted={d} mbps={d:.6} mismatches=0\n",
                .{
                    @tagName(variant),
                    run_index + 1,
                    elapsed_ns,
                    text.len,
                    ids.items.len,
                    throughput(text.len, elapsed_ns),
                },
            );
        }
    }
    for (variants, 0..) |variant, variant_index| {
        printSummary(variant, text.len, elapsed[variant_index][0..options.run_count]);
    }
}

fn runSelected(
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *zztok.unigram.Model,
    options: Options,
    kernel_name: []const u8,
    kernel_layout: []const u8,
    mode_name: []const u8,
    matcher_layout: []const u8,
    guard: bool,
) !void {
    const text = try readCorpus(gpa, io, options);
    defer gpa.free(text);
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(gpa);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    try configure(model, .current_off);
    try zztok.unigram.encode(model, text, &expected);
    try zztok.unigram.selectKernel(model, kernel_name, kernel_layout);
    try zztok.unigram.selectDominance(model, mode_name, matcher_layout, guard);
    for (0..options.run_count) |run_index| {
        ids.clearRetainingCapacity();
        const started = std.Io.Clock.awake.now(io).nanoseconds;
        try zztok.unigram.encode(model, text, &ids);
        const finished = std.Io.Clock.awake.now(io).nanoseconds;
        if (finished <= started) return error.ClockUnavailable;
        const elapsed_ns: u64 = @intCast(finished - started);
        try std.testing.expectEqualSlices(u32, expected.items, ids.items);
        std.debug.print(
            "RESULT variant=selected trial={d} elapsed_ns={d} input_bytes={d} " ++
                "ids_emitted={d} mbps={d:.6} mismatches=0\n",
            .{
                run_index + 1,
                elapsed_ns,
                text.len,
                ids.items.len,
                throughput(text.len, elapsed_ns),
            },
        );
    }
}

fn throughput(input_bytes: usize, elapsed_ns: u64) f64 {
    const seconds = @as(f64, @floatFromInt(elapsed_ns)) / std.time.ns_per_s;
    return @as(f64, @floatFromInt(input_bytes)) / seconds / 1e6;
}

fn printSummary(variant: Variant, input_bytes: usize, samples: []u64) void {
    var throughputs: [runs_max]f64 = undefined;
    for (samples, 0..) |elapsed_ns, index| {
        throughputs[index] = throughput(input_bytes, elapsed_ns);
    }
    const values = throughputs[0..samples.len];
    std.sort.pdq(f64, values, {}, comptime std.sort.asc(f64));
    std.debug.print(
        "SUMMARY variant={s} iters={d} median_mbps={d:.6} min_mbps={d:.6} " ++
            "max_mbps={d:.6}\n",
        .{
            @tagName(variant),
            samples.len,
            values[values.len / 2],
            values[0],
            values[values.len - 1],
        },
    );
}
