// Interleaved E6 production/full/ring T5 encode measurements and diagnostics.
// Run through ../bench-lock.sh from the repository root.
const std = @import("std");
const zztok = @import("zztok");

const runs_max = 15;
const model_path = "vendor/tokbench/data/models/t5-base/tokenizer.json";
const Variant = enum {
    current,
    ac_full,
    ac_ring,
};
const variants = [_]Variant{ .current, .ac_full, .ac_ring };

const Options = struct {
    run_count: usize = 5,
    corpus_path: []const u8 = "fixtures/english.txt",
    all: bool = false,
    diagnostics: bool = false,
};

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("bench_e6: {s}\n", .{@errorName(err)});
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

    const kernel_name = init.environ_map.get("unigram_kernel") orelse "current";
    const layout_name = init.environ_map.get("unigram_layout") orelse "full";
    try zztok.unigram.selectKernel(&model, kernel_name, layout_name);
    if (!options.all) {
        std.debug.print("resolved unigram_kernel={s} unigram_layout={s} kernel={s}\n", .{
            kernel_name,
            layout_name,
            @tagName(model.vocabulary.kernel),
        });
    }
    // Compiling AC metadata is load-time work and stays outside every timer.
    try model.vocabulary.setKernel(.ac_outputs);
    printCompilation(&model);
    if (options.diagnostics) {
        try runDiagnostics(gpa, io, &model, options.corpus_path);
        try runCandidateBoundDiagnostics(gpa);
        return;
    }
    try runBenchmark(gpa, io, &model, options, kernel_name, layout_name);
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
            if (options.run_count < 5) return error.InvalidArguments;
            if (options.run_count > runs_max) return error.InvalidArguments;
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
        .current => try zztok.unigram.selectKernel(model, "current", "full"),
        .ac_full => try zztok.unigram.selectKernel(model, "ac_outputs", "full"),
        .ac_ring => try zztok.unigram.selectKernel(model, "ac_outputs", "ring"),
    }
}

fn printCompilation(model: *const zztok.unigram.Model) void {
    const stats = model.vocabulary.acCompilationStats().?;
    std.debug.print(
        "AC states={d} failure_links={d} output_links={d} " ++
            "flat_output_entries={d} max_output_list={d} shared_bytes={d}\n",
        .{
            stats.states,
            stats.failure_links,
            stats.output_links,
            stats.flat_output_entries,
            stats.max_output_list_length,
            stats.shared_bytes,
        },
    );
}

fn runBenchmark(
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *zztok.unigram.Model,
    options: Options,
    kernel_name: []const u8,
    layout_name: []const u8,
) !void {
    const text = try std.Io.Dir.cwd().readFileAlloc(
        io,
        options.corpus_path,
        gpa,
        .limited(64 * 1024 * 1024),
    );
    defer gpa.free(text);
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(gpa);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    try configure(model, .current);
    try zztok.unigram.encode(model, text, &expected);

    var elapsed: [variants.len][runs_max]u64 = undefined;
    if (options.all) {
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
                const mbps = throughput(text.len, elapsed_ns);
                std.debug.print(
                    "RESULT variant={s} trial={d} elapsed_ns={d} input_bytes={d} " ++
                        "ids_emitted={d} mbps={d:.6} mismatches=0\n",
                    .{
                        @tagName(variant),
                        run_index + 1,
                        elapsed_ns,
                        text.len,
                        ids.items.len,
                        mbps,
                    },
                );
            }
        }
        for (variants, 0..) |variant, variant_index| {
            printSummary(variant, text.len, elapsed[variant_index][0..options.run_count]);
        }
        return;
    }

    try zztok.unigram.selectKernel(model, kernel_name, layout_name);
    const selected: Variant = switch (model.vocabulary.kernel) {
        .current => .current,
        .ac_outputs => .ac_full,
        .ac_outputs_ring => .ac_ring,
    };
    for (0..options.run_count) |run_index| {
        ids.clearRetainingCapacity();
        const started = std.Io.Clock.awake.now(io).nanoseconds;
        try zztok.unigram.encode(model, text, &ids);
        const finished = std.Io.Clock.awake.now(io).nanoseconds;
        if (finished <= started) return error.ClockUnavailable;
        const elapsed_ns: u64 = @intCast(finished - started);
        try std.testing.expectEqualSlices(u32, expected.items, ids.items);
        std.debug.print(
            "RESULT variant={s} trial={d} elapsed_ns={d} input_bytes={d} " ++
                "ids_emitted={d} mbps={d:.6} mismatches=0\n",
            .{
                @tagName(selected),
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
    var longest: []const u8 = &.{};
    for (ranges.items) |range| {
        const piece = packed_bytes.items[range.start..range.end];
        if (piece.len > longest.len) longest = piece;
    }
    std.debug.print("DIAG corpus_bytes={d} normalized_bytes={d} pretokens={d}\n", .{
        text.len,
        normalized.items.len,
        ranges.items.len,
    });
    try measureRealScratch(model, longest);

    var aggregate: zztok.unigram.viterbi.EncodeStats = .{};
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
            &aggregate,
        );
    }
    printAcStats("english", &aggregate);
}

fn measureRealScratch(model: *zztok.unigram.Model, longest: []const u8) !void {
    const gpa = model.allocator;
    for (variants) |variant| {
        try configure(model, variant);
        var scratch: zztok.unigram.viterbi.Scratch = .empty;
        defer scratch.deinit(gpa);
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(gpa);
        switch (variant) {
            .current => try model.vocabulary.encodeWithScratch(
                gpa,
                gpa,
                &scratch,
                longest,
                &ids,
                .{ .use_certified = false, .stats = {} },
            ),
            .ac_full, .ac_ring => {
                var stats: zztok.unigram.viterbi.EncodeStats = .{};
                try model.vocabulary.encodeAcDiagnostic(
                    gpa,
                    gpa,
                    &scratch,
                    longest,
                    &ids,
                    if (variant == .ac_full) .ac_outputs else .ac_outputs_ring,
                    false,
                    &stats,
                );
            },
        }
        const byte_count = switch (variant) {
            .current => scratch.currentBytes(),
            .ac_full => scratch.acFullBytes(),
            .ac_ring => scratch.acRingBytes(),
        };
        std.debug.print("SCRATCH variant={s} piece_bytes={d} scratch_bytes={d}\n", .{
            @tagName(variant),
            longest.len,
            byte_count,
        });
    }
}

fn printAcStats(name: []const u8, stats: *const zztok.unigram.viterbi.EncodeStats) void {
    const ratio = if (stats.ac_input_bytes == 0)
        0.0
    else
        @as(f64, @floatFromInt(stats.ac_candidate_edges)) /
            @as(f64, @floatFromInt(stats.ac_input_bytes));
    std.debug.print(
        "STATS corpus={s} dp_calls={d} dp_bytes={d} candidate_edges={d} " ++
            "known_edges={d} unknown_edges={d} z_per_byte={d:.6} " ++
            "max_output_list={d} output_entries={d} bypasses={d} fallbacks={d}\n",
        .{
            name,
            stats.ac_calls,
            stats.ac_input_bytes,
            stats.ac_candidate_edges,
            stats.ac_known_edges,
            stats.ac_unknown_edges,
            ratio,
            stats.ac_max_output_list_length,
            stats.ac_output_entries,
            stats.ac_certified_bypasses,
            stats.ac_current_fallbacks,
        },
    );
}

fn runCandidateBoundDiagnostics(gpa: std.mem.Allocator) !void {
    var piece_bytes: [64][64]u8 = undefined;
    var entries: [65]zztok.unigram.viterbi.Entry = undefined;
    entries[0] = .{ .bytes = "<unk>", .score = 0 };
    for (1..65) |len| {
        @memset(piece_bytes[len - 1][0..len], 'a');
        entries[len] = .{
            .bytes = piece_bytes[len - 1][0..len],
            .score = -1,
        };
    }
    var vocabulary = try zztok.unigram.viterbi.Vocabulary.init(gpa, &entries, 0);
    defer vocabulary.deinit();
    try vocabulary.setKernel(.ac_outputs);
    const input: [256]u8 = @splat('a');
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(gpa);
    var scratch: zztok.unigram.viterbi.Scratch = .empty;
    defer scratch.deinit(gpa);
    try vocabulary.encodeWithScratch(
        gpa,
        gpa,
        &scratch,
        &input,
        &expected,
        .{ .use_certified = false, .stats = {} },
    );

    for ([_]zztok.unigram.Kernel{ .ac_outputs, .ac_outputs_ring }) |kernel| {
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(gpa);
        var stats: zztok.unigram.viterbi.EncodeStats = .{};
        try vocabulary.encodeAcDiagnostic(
            gpa,
            gpa,
            &scratch,
            &input,
            &ids,
            kernel,
            false,
            &stats,
        );
        try std.testing.expectEqualSlices(u32, expected.items, ids.items);
        printAcStats(if (kernel == .ac_outputs) "candidate-full" else "candidate-ring", &stats);
        std.debug.print("SCRATCH variant={s} piece_bytes={d} scratch_bytes={d}\n", .{
            @tagName(kernel),
            input.len,
            if (kernel == .ac_outputs) scratch.acFullBytes() else scratch.acRingBytes(),
        });
    }
}
