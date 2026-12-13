// Full-pretoken A/B/C/D replay for the one-byte bypass and BPE dispatch.
// Run from the repository root:
//   zig run -OReleaseFast --dep zztok -Mroot=tools/bench_pretoken_loop.zig \
//     -Mzztok=src/root.zig -- capture
//   zig run -OReleaseFast --dep zztok -Mroot=tools/bench_pretoken_loop.zig \
//     -Mzztok=src/root.zig -- replay
const std = @import("std");
const zztok = @import("zztok");

const bpe = zztok.bpe;
const compiler = zztok.compile;
const nfc = zztok.nfc;
const scanner = zztok.scanner;
const worker_module = zztok.worker;

const model_path = "models/qwen35-4b/tokenizer.json";
const corpus_path = "fixtures/english.txt";
const trace_path_default = "fixtures/english.pretoken-trace";
const trace_magic = "ZZPTL001";
const trace_header_bytes = trace_magic.len + @sizeOf(u32);
const trace_bytes_max = 64 * 1024 * 1024;
const expected_pretokens = 1087271;
const expected_merges = 4065393;
const expected_candidates = 14603000;
const expected_single_byte = 172311;
const expected_bpe_pretokens = 914960;
const expected_production_ids = 1182251;
const passes_per_variant = 8;
const abba_order = [_]Variant{ .a, .b, .c, .d, .d, .c, .b, .a };

const Mode = enum {
    capture,
    replay,
};

const Variant = enum {
    a,
    b,
    c,
    d,
};

const Options = struct {
    mode: Mode = .replay,
    trace_path: []const u8 = trace_path_default,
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
            record.* = .{ .start = @intCast(offset), .len = byte_count };
            offset += byte_count;
        }
        if (offset != contents.len) return error.InvalidTrace;
        return .{ .contents = contents, .records = records };
    }

    fn bytes(self: *const Trace, record: TraceRecord) []const u8 {
        return self.contents[record.start..][0..record.len];
    }
};

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("bench_pretoken_loop: {s}\n", .{@errorName(err)});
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
    const text = try std.Io.Dir.cwd().readFileAlloc(
        io,
        corpus_path,
        gpa,
        .limited(16 * 1024 * 1024),
    );
    defer gpa.free(text);
    if (options.mode == .capture) {
        return captureTrace(gpa, io, model, text, options.trace_path);
    }
    return replayTrace(gpa, io, model, text, options.trace_path);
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
        if (std.mem.eql(u8, argument, "--trace")) {
            argument_index += 1;
            if (argument_index >= args.len) return error.InvalidArguments;
            options.trace_path = args[argument_index];
            argument_index += 1;
            continue;
        }
        return error.InvalidArguments;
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
            if (nfc.isNfcQuickCheck(text)) {
                try normalized.appendSlice(gpa, text);
            } else {
                try nfc.nfc(gpa, text, normalized);
            }
        },
        .none, .identity => try normalized.appendSlice(gpa, text),
    }
}

fn scannerGrammar(model: *const zztok.Model) scanner.Grammar {
    return switch (model.grammar) {
        .gpt2_split_byte_level => .qwen,
        .gpt2_plain_byte_level => .gpt2,
        .llama3_split_byte_level => .llama3,
        .deepseek_v4_triple_split => .deepseek_v4,
    };
}

fn captureTrace(
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *zztok.Model,
    text: []const u8,
    trace_path: []const u8,
) !void {
    var worker = try worker_module.Worker.init(model, .{
        .cache_capacity = 0,
        .backend = .scalar,
    });
    defer worker.deinit();
    const output = try gpa.alloc(u32, @max(text.len, 1));
    defer gpa.free(output);
    worker.bpe_scratch.statistics = null;
    const outcome = try worker.encodeSlice(text, output);
    const id_count = switch (outcome) {
        .ok => |count| count,
        .space_left => return error.TraceCaptureMismatch,
    };

    var normalized: std.ArrayList(u8) = .empty;
    defer normalized.deinit(gpa);
    try appendNormalized(gpa, model, text, &normalized);
    var splits: std.ArrayList(scanner.Split) = .empty;
    defer splits.deinit(gpa);
    try scanner.splitWithGrammar(gpa, normalized.items, scannerGrammar(model), &splits);

    var trace_data: std.ArrayList(u8) = .empty;
    defer trace_data.deinit(gpa);
    try trace_data.appendSlice(gpa, trace_magic);
    const count_offset = trace_data.items.len;
    try trace_data.appendSlice(gpa, &.{ 0, 0, 0, 0 });
    var byte_count: u64 = 0;
    var single_byte_count: u64 = 0;
    var single_byte_bytes: u64 = 0;
    var direct_count: u64 = 0;
    var direct_byte_count: u64 = 0;
    // The factorial isolates wave-one switches. Later certified-vocabulary
    // shortcuts stay out of this reference pass so its BPE counters remain
    // directly comparable with the 914,960-piece production-miss baseline.
    var stats: bpe.Stats = .{};
    var stats_scratch: bpe.Scratch = .{ .statistics = &stats };
    defer stats_scratch.deinit(gpa);
    var stats_ids: std.ArrayList(u32) = .empty;
    defer stats_ids.deinit(gpa);
    for (splits.items) |range| {
        const bytes = normalized.items[range.start..range.end];
        var direct_emission = false;
        var single_byte_emission = false;
        if (model.ignore_merges) {
            if (model.bytes_to_id.get(bytes) != null) {
                direct_count += 1;
                direct_byte_count += bytes.len;
                direct_emission = true;
            }
        } else if (bytes.len == 1) {
            if (worker.single_byte_ids[bytes[0]] != std.math.maxInt(u32)) {
                single_byte_count += 1;
                single_byte_bytes += 1;
                single_byte_emission = true;
            }
        }
        if (!direct_emission and !single_byte_emission) {
            try bpe.encode(gpa, model, &stats_scratch, bytes, &stats_ids);
        }
        if (bytes.len > std.math.maxInt(u32)) return error.Unsupported;
        var stored_length: [4]u8 = undefined;
        std.mem.writeInt(u32, &stored_length, @intCast(bytes.len), .little);
        try trace_data.appendSlice(gpa, &stored_length);
        try trace_data.appendSlice(gpa, bytes);
        byte_count += bytes.len;
    }
    if (splits.items.len != expected_pretokens) return error.TraceCaptureMismatch;
    if (single_byte_count != expected_single_byte) return error.TraceCaptureMismatch;
    if (stats.pre_token_count != expected_bpe_pretokens) return error.TraceCaptureMismatch;
    if (stats.merge_iteration_count != expected_merges) return error.TraceCaptureMismatch;
    if (stats.pair_candidate_count != expected_candidates) return error.TraceCaptureMismatch;
    if (id_count != expected_production_ids) return error.TraceCaptureMismatch;
    if (stats.pre_token_count + single_byte_count + direct_count != splits.items.len) {
        return error.TraceCaptureMismatch;
    }
    if (stats.input_byte_count + single_byte_bytes + direct_byte_count != byte_count) {
        return error.TraceCaptureMismatch;
    }
    if (splits.items.len > std.math.maxInt(u32)) return error.Unsupported;
    std.mem.writeInt(
        u32,
        trace_data.items[count_offset..][0..4],
        @intCast(splits.items.len),
        .little,
    );
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = trace_path,
        .data = trace_data.items,
    });
    std.debug.print(
        "capture trace={s} pretokens={d} bytes={d} ids={d} bpe_pretokens={d} " ++
            "merges={d} pair_candidates={d} single_byte={d} direct={d}\n",
        .{
            trace_path,
            splits.items.len,
            byte_count,
            id_count,
            stats.pre_token_count,
            stats.merge_iteration_count,
            stats.pair_candidate_count,
            single_byte_count,
            direct_count,
        },
    );
}

const ReplayState = struct {
    scratch: Scratch = .{},
    ids: std.ArrayList(u32) = .empty,

    fn deinit(self: *ReplayState, gpa: std.mem.Allocator) void {
        self.scratch.deinit(gpa);
        self.ids.deinit(gpa);
    }
};

fn replayTrace(
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *zztok.Model,
    text: []const u8,
    trace_path: []const u8,
) !void {
    var trace = try Trace.load(gpa, io, trace_path);
    defer trace.deinit(gpa);
    var worker = try worker_module.Worker.init(model, .{
        .cache_capacity = 0,
        .backend = .scalar,
    });
    defer worker.deinit();
    const production_output = try gpa.alloc(u32, @max(text.len, 1));
    defer gpa.free(production_output);
    worker.bpe_scratch.statistics = null;
    const outcome = try worker.encodeSlice(text, production_output);
    const production_id_count = switch (outcome) {
        .ok => |count| count,
        .space_left => return error.TraceCaptureMismatch,
    };
    const expected_ids = try gpa.dupe(u32, production_output[0..production_id_count]);
    defer gpa.free(expected_ids);

    var byte_count: u64 = 0;
    var single_byte_count: u64 = 0;
    var single_byte_bytes: u64 = 0;
    var direct_count: u64 = 0;
    var direct_byte_count: u64 = 0;
    // The factorial isolates wave-one switches. Later certified-vocabulary
    // shortcuts stay out of this reference pass so its BPE counters remain
    // directly comparable with the 914,960-piece production-miss baseline.
    var stats: bpe.Stats = .{};
    var stats_scratch: bpe.Scratch = .{ .statistics = &stats };
    defer stats_scratch.deinit(gpa);
    var stats_ids: std.ArrayList(u32) = .empty;
    defer stats_ids.deinit(gpa);
    for (trace.records) |record| {
        const bytes = trace.bytes(record);
        byte_count += bytes.len;
        var direct_emission = false;
        var single_byte_emission = false;
        if (model.ignore_merges) {
            if (model.bytes_to_id.get(bytes) != null) {
                direct_count += 1;
                direct_byte_count += bytes.len;
                direct_emission = true;
            }
        } else if (bytes.len == 1) {
            if (worker.single_byte_ids[bytes[0]] != std.math.maxInt(u32)) {
                single_byte_count += 1;
                single_byte_bytes += 1;
                single_byte_emission = true;
            }
        }
        if (!direct_emission and !single_byte_emission) {
            try bpe.encode(gpa, model, &stats_scratch, bytes, &stats_ids);
        }
    }
    if (trace.records.len != expected_pretokens) return error.TraceCaptureMismatch;
    if (single_byte_count != expected_single_byte) return error.TraceCaptureMismatch;
    if (stats.pre_token_count != expected_bpe_pretokens) return error.TraceCaptureMismatch;
    if (stats.merge_iteration_count != expected_merges) return error.TraceCaptureMismatch;
    if (stats.pair_candidate_count != expected_candidates) return error.TraceCaptureMismatch;
    if (production_id_count != expected_production_ids) return error.TraceCaptureMismatch;
    if (stats.pre_token_count + single_byte_count + direct_count != trace.records.len) {
        return error.TraceCaptureMismatch;
    }
    if (stats.input_byte_count + single_byte_bytes + direct_byte_count != byte_count) {
        return error.TraceCaptureMismatch;
    }
    std.debug.print(
        "replay trace={s} pretokens={d} bytes={d} ids={d} bpe_pretokens={d} " ++
            "merges={d} pair_candidates={d} single_byte={d} direct={d}\n",
        .{
            trace_path,
            trace.records.len,
            byte_count,
            production_id_count,
            stats.pre_token_count,
            stats.merge_iteration_count,
            stats.pair_candidate_count,
            single_byte_count,
            direct_count,
        },
    );

    var states: [4]ReplayState = @splat(.{});
    defer for (&states) |*state| state.deinit(gpa);
    inline for (.{ Variant.a, Variant.b, Variant.c, Variant.d }) |variant| {
        const index = @backingInt(variant);
        try encodeVariant(variant, gpa, model, &worker, &trace, &states[index]);
        if (!std.mem.eql(u32, states[index].ids.items, expected_ids)) {
            return error.VerificationFailed;
        }
    }
    try normalizeWarmCapacities(gpa, &states, expected_ids.len);

    var samples: [4][passes_per_variant]i128 = undefined;
    var sample_counts: [4]usize = @splat(0);
    for (0..passes_per_variant / 2) |_| {
        for (abba_order) |variant| {
            const index = @backingInt(variant);
            const destination = sample_counts[index];
            std.debug.assert(destination < passes_per_variant);
            const start = std.Io.Clock.awake.now(io).nanoseconds;
            switch (variant) {
                inline else => |selected| try encodeVariant(
                    selected,
                    gpa,
                    model,
                    &worker,
                    &trace,
                    &states[index],
                ),
            }
            const elapsed_ns = std.Io.Clock.awake.now(io).nanoseconds - start;
            if (elapsed_ns <= 0) return error.ClockUnavailable;
            samples[index][destination] = elapsed_ns;
            sample_counts[index] = destination + 1;
            if (!std.mem.eql(u32, states[index].ids.items, expected_ids)) {
                return error.VerificationFailed;
            }
        }
    }
    for (std.meta.tags(Variant)) |variant| {
        const index = @backingInt(variant);
        if (sample_counts[index] != passes_per_variant) return error.VerificationFailed;
    }

    var medians: [4]i128 = undefined;
    for (std.meta.tags(Variant)) |variant| {
        const index = @backingInt(variant);
        const measured = samples[index][0..];
        std.sort.pdq(i128, measured, {}, comptime std.sort.asc(i128));
        medians[index] = measured[passes_per_variant / 2];
        const total_ms = nanosecondsToMilliseconds(medians[index]);
        const ns_per_pretoken = nanosecondsPerPretoken(medians[index], trace.records.len);
        std.debug.print(
            "variant={c} single_byte={s} dispatch={s} median_ns={d} total_ms={d:.3} " ++
                "ns_per_pretoken={d:.3} min_ns={d} max_ns={d}\n",
            .{
                variantLabel(variant),
                if (variantUsesBypass(variant)) "on" else "off",
                if (variantUsesSpecializedDispatch(variant)) "specialized" else "original",
                medians[index],
                total_ms,
                ns_per_pretoken,
                measured[0],
                measured[passes_per_variant - 1],
            },
        );
    }
    printDelta("A->B single-byte", medians[0], medians[1], trace.records.len);
    printDelta("C->D single-byte", medians[2], medians[3], trace.records.len);
    printDelta("A->C dispatch", medians[0], medians[2], trace.records.len);
    printDelta("B->D dispatch", medians[1], medians[3], trace.records.len);
    const bypass_ab = medians[1] - medians[0];
    const bypass_cd = medians[3] - medians[2];
    if (bypass_ab < 0 and bypass_cd < 0) {
        std.debug.print("verdict=one-byte bypass helps both modes; no real regression\n", .{});
    } else if (bypass_ab > 0 and bypass_cd > 0) {
        std.debug.print("verdict=one-byte bypass slows both modes; regression reproduced\n", .{});
    } else {
        std.debug.print("verdict=mixed bypass effect; host/clock variance dominates\n", .{});
    }
}

fn variantLabel(variant: Variant) u8 {
    return switch (variant) {
        .a => 'A',
        .b => 'B',
        .c => 'C',
        .d => 'D',
    };
}

fn variantUsesBypass(variant: Variant) bool {
    return variant == .b or variant == .d;
}

fn variantUsesSpecializedDispatch(variant: Variant) bool {
    return variant == .c or variant == .d;
}

fn nanosecondsToMilliseconds(elapsed_ns: i128) f64 {
    return @as(f64, @floatFromInt(elapsed_ns)) / std.time.ns_per_ms;
}

fn nanosecondsPerPretoken(elapsed_ns: i128, pretoken_count: usize) f64 {
    return @as(f64, @floatFromInt(elapsed_ns)) / @as(f64, @floatFromInt(pretoken_count));
}

fn printDelta(label: []const u8, before: i128, after: i128, pretoken_count: usize) void {
    const delta = after - before;
    std.debug.print(
        "delta {s}: total_ms={d:.3} ns_per_pretoken={d:.3}\n",
        .{
            label,
            nanosecondsToMilliseconds(delta),
            nanosecondsPerPretoken(delta, pretoken_count),
        },
    );
}

fn encodeVariant(
    comptime variant: Variant,
    gpa: std.mem.Allocator,
    model: *const zztok.Model,
    worker: *const worker_module.Worker,
    trace: *const Trace,
    state: *ReplayState,
) !void {
    return encodeLoop(
        variantUsesBypass(variant),
        variantUsesSpecializedDispatch(variant),
        gpa,
        model,
        worker,
        trace,
        state,
    );
}

fn encodeLoop(
    comptime single_byte_bypass: bool,
    comptime specialized_dispatch: bool,
    gpa: std.mem.Allocator,
    model: *const zztok.Model,
    worker: *const worker_module.Worker,
    trace: *const Trace,
    state: *ReplayState,
) !void {
    state.ids.clearRetainingCapacity();
    for (trace.records) |record| {
        const bytes = trace.bytes(record);
        if (model.ignore_merges) {
            if (model.bytes_to_id.get(bytes)) |id| {
                try state.ids.append(gpa, id);
                continue;
            }
        } else if (single_byte_bypass) {
            if (bytes.len == 1) {
                const id = worker.single_byte_ids[bytes[0]];
                if (id != std.math.maxInt(u32)) {
                    try state.ids.append(gpa, id);
                    continue;
                }
            }
        }
        if (specialized_dispatch) {
            try runSpecializedBpe(gpa, model, &state.scratch, bytes, &state.ids);
        } else {
            try runOriginalBpe(gpa, model, &state.scratch, bytes, &state.ids);
        }
    }
}

const ScratchCapacity = struct {
    previous: usize,
    next: usize,
    length: usize,
    id: usize,
    rank: usize,
    candidates: usize,
};

fn normalizeWarmCapacities(
    gpa: std.mem.Allocator,
    states: *[4]ReplayState,
    id_count: usize,
) !void {
    var maximum: ScratchCapacity = .{
        .previous = 0,
        .next = 0,
        .length = 0,
        .id = 0,
        .rank = 0,
        .candidates = 0,
    };
    for (states) |*state| {
        maximum.previous = @max(maximum.previous, state.scratch.previous.capacity);
        maximum.next = @max(maximum.next, state.scratch.next.capacity);
        maximum.length = @max(maximum.length, state.scratch.length.capacity);
        maximum.id = @max(maximum.id, state.scratch.id.capacity);
        maximum.rank = @max(maximum.rank, state.scratch.rank.capacity);
        maximum.candidates = @max(maximum.candidates, state.scratch.candidates.capacity);
    }
    for (states) |*state| {
        try state.ids.ensureTotalCapacity(gpa, id_count);
        try state.scratch.previous.ensureTotalCapacity(gpa, maximum.previous);
        try state.scratch.next.ensureTotalCapacity(gpa, maximum.next);
        try state.scratch.length.ensureTotalCapacity(gpa, maximum.length);
        try state.scratch.id.ensureTotalCapacity(gpa, maximum.id);
        try state.scratch.rank.ensureTotalCapacity(gpa, maximum.rank);
        try state.scratch.candidates.ensureTotalCapacity(gpa, maximum.candidates);
    }
}

// The following no-statistics kernels are copies of the production default BPE
// path. Keeping them here makes original and specialized dispatch comptime
// selectable without modifying the production modules under measurement.
const no_rank = bpe.no_rank;
const no_piece = std.math.maxInt(u32);
const bitmap_rejected_rank = no_rank - 1;
const small_piece_max = 16;

const Candidate = struct {
    rank: u32,
    left: u32,
    right: u32,
};

const Scratch = struct {
    previous: std.ArrayList(u32) = .empty,
    next: std.ArrayList(u32) = .empty,
    length: std.ArrayList(u32) = .empty,
    id: std.ArrayList(u32) = .empty,
    rank: std.ArrayList(u32) = .empty,
    candidates: std.ArrayList(Candidate) = .empty,
    head: u32 = no_piece,
    live_count: usize = 0,
    algorithm: bpe.Algorithm = .adaptive_tiny,
    heap_threshold: u32 = 16,
    statistics: ?*bpe.Stats = null,

    fn deinit(self: *Scratch, allocator: std.mem.Allocator) void {
        self.previous.deinit(allocator);
        self.next.deinit(allocator);
        self.length.deinit(allocator);
        self.id.deinit(allocator);
        self.rank.deinit(allocator);
        self.candidates.deinit(allocator);
        self.* = undefined;
    }
};

fn runOriginalBpe(
    allocator: std.mem.Allocator,
    model: *const zztok.Model,
    scratch: *Scratch,
    bytes: []const u8,
    out: *std.ArrayList(u32),
) !void {
    if (scratch.statistics != null) return error.Unsupported;
    switch (scratch.algorithm) {
        .adaptive_tiny => try runAdaptiveTiny(allocator, model, scratch, bytes, out),
        else => return error.Unsupported,
    }
}

fn runSpecializedBpe(
    allocator: std.mem.Allocator,
    model: *const zztok.Model,
    scratch: *Scratch,
    bytes: []const u8,
    out: *std.ArrayList(u32),
) !void {
    if (scratch.statistics == null) {
        if (scratch.algorithm == .adaptive_tiny) {
            return runAdaptiveTiny(allocator, model, scratch, bytes, out);
        }
    }
    return runOriginalBpe(allocator, model, scratch, bytes, out);
}

fn runAdaptiveTiny(
    allocator: std.mem.Allocator,
    model: *const zztok.Model,
    scratch: *Scratch,
    bytes: []const u8,
    out: *std.ArrayList(u32),
) !void {
    if (bytes.len <= 2) return runTiny(allocator, model, bytes, out);
    if (bytes.len <= small_piece_max) return runSmall(allocator, model, bytes, out);
    return runAdaptive(allocator, model, scratch, bytes, out);
}

fn runAdaptive(
    allocator: std.mem.Allocator,
    model: *const zztok.Model,
    scratch: *Scratch,
    bytes: []const u8,
    out: *std.ArrayList(u32),
) !void {
    if (bytes.len >= scratch.heap_threshold) {
        return runHeapFlat(allocator, model, scratch, bytes, out);
    }
    return runIncrementalFlat(allocator, model, scratch, bytes, out);
}

fn runTiny(
    allocator: std.mem.Allocator,
    model: *const zztok.Model,
    bytes: []const u8,
    out: *std.ArrayList(u32),
) !void {
    std.debug.assert(bytes.len <= 2);
    if (bytes.len == 0) return;
    try out.ensureUnusedCapacity(allocator, bytes.len);
    const left_id = model.byte_to_id[bytes[0]];
    if (bytes.len == 1) {
        out.appendAssumeCapacity(left_id);
        return;
    }
    const right_id = model.byte_to_id[bytes[1]];
    var rank: u32 = no_rank;
    if (model.boundary_bitmap.mayMerge(bytes[0], bytes[1])) {
        rank = model.dense_pair_rank.ranks[@as(usize, bytes[0]) * 256 + bytes[1]];
    }
    if (rank == no_rank) {
        out.appendAssumeCapacity(left_id);
        out.appendAssumeCapacity(right_id);
        return;
    }
    std.debug.assert(rank < model.merges.len);
    out.appendAssumeCapacity(model.merges[rank].result_id);
}

fn runSmall(
    allocator: std.mem.Allocator,
    model: *const zztok.Model,
    bytes: []const u8,
    out: *std.ArrayList(u32),
) !void {
    std.debug.assert(bytes.len > 0);
    std.debug.assert(bytes.len <= small_piece_max);
    var ids: [small_piece_max]u32 = undefined;
    var ranks: [small_piece_max]u32 = undefined;
    const live_count = try incrementalFlatCore(
        allocator,
        model,
        ids[0..bytes.len],
        ranks[0..bytes.len],
        bytes,
        out,
    );
    std.debug.assert(live_count > 0);
}

fn runIncrementalFlat(
    allocator: std.mem.Allocator,
    model: *const zztok.Model,
    scratch: *Scratch,
    bytes: []const u8,
    out: *std.ArrayList(u32),
) !void {
    if (bytes.len > std.math.maxInt(u32)) return error.Unsupported;
    try scratch.id.ensureTotalCapacity(allocator, bytes.len);
    try scratch.rank.ensureTotalCapacity(allocator, bytes.len);
    scratch.id.items.len = bytes.len;
    scratch.rank.items.len = bytes.len;
    if (bytes.len == 0) {
        scratch.head = no_piece;
        scratch.live_count = 0;
        return;
    }
    scratch.live_count = try incrementalFlatCore(
        allocator,
        model,
        scratch.id.items,
        scratch.rank.items,
        bytes,
        out,
    );
}

fn incrementalFlatCore(
    allocator: std.mem.Allocator,
    model: *const zztok.Model,
    ids: []u32,
    ranks: []u32,
    bytes: []const u8,
    out: *std.ArrayList(u32),
) !usize {
    if (model.pair_rank.operand_filter_enabled) {
        return incrementalFlatCoreImpl(allocator, model, ids, ranks, bytes, out, true);
    }
    return incrementalFlatCoreImpl(allocator, model, ids, ranks, bytes, out, false);
}

fn incrementalFlatCoreImpl(
    allocator: std.mem.Allocator,
    model: *const zztok.Model,
    ids: []u32,
    ranks: []u32,
    bytes: []const u8,
    out: *std.ArrayList(u32),
    comptime filter_operands: bool,
) !usize {
    std.debug.assert(bytes.len > 0);
    std.debug.assert(model.merges.len < no_rank);
    std.debug.assert(ids.len == bytes.len);
    std.debug.assert(ranks.len == bytes.len);
    for (bytes, 0..) |byte, piece_index| ids[piece_index] = model.byte_to_id[byte];
    var pair_index: usize = 0;
    while (pair_index + 1 < bytes.len) : (pair_index += 1) {
        ranks[pair_index] = lookupBytePairRank(model, bytes[pair_index], bytes[pair_index + 1]);
    }
    ranks[bytes.len - 1] = no_rank;
    var live_count = bytes.len;
    var merge_count: usize = 0;
    while (merge_count < bytes.len) {
        var best_rank: u32 = bitmap_rejected_rank;
        var best_index: usize = 0;
        var piece_index: usize = 0;
        while (piece_index + 1 < live_count) : (piece_index += 1) {
            const candidate_rank = ranks[piece_index];
            if (candidate_rank < best_rank) {
                best_rank = candidate_rank;
                best_index = piece_index;
            }
        }
        if (best_rank == bitmap_rejected_rank) break;
        std.debug.assert(best_rank < model.merges.len);
        std.debug.assert(best_index + 1 < live_count);
        const old_count = live_count;
        const left_rejected = if (best_index > 0)
            ranks[best_index - 1] == bitmap_rejected_rank
        else
            false;
        const right_rejected = if (best_index + 2 < old_count)
            ranks[best_index + 1] == bitmap_rejected_rank
        else
            false;
        const merge = model.merges[best_rank];
        std.debug.assert(merge.left_id == ids[best_index]);
        std.debug.assert(merge.right_id == ids[best_index + 1]);
        ids[best_index] = merge.result_id;
        const trailing_piece_count = old_count - best_index - 2;
        std.mem.copyForwards(
            u32,
            ids[best_index + 1 ..][0..trailing_piece_count],
            ids[best_index + 2 ..][0..trailing_piece_count],
        );
        const new_count = old_count - 1;
        live_count = new_count;
        if (best_index + 3 < old_count) {
            const trailing_rank_count = old_count - best_index - 3;
            std.mem.copyForwards(
                u32,
                ranks[best_index + 1 ..][0..trailing_rank_count],
                ranks[best_index + 2 ..][0..trailing_rank_count],
            );
        }
        ranks[new_count - 1] = no_rank;
        if (best_index > 0) {
            ranks[best_index - 1] = lookupMergedPairRank(
                model,
                ids[best_index - 1],
                ids[best_index],
                left_rejected,
                filter_operands,
            );
        }
        if (best_index + 1 < new_count) {
            ranks[best_index] = lookupMergedPairRank(
                model,
                ids[best_index],
                ids[best_index + 1],
                right_rejected,
                filter_operands,
            );
        }
        merge_count += 1;
        std.debug.assert(live_count + merge_count == bytes.len);
    }
    std.debug.assert(merge_count < bytes.len);
    std.debug.assert(live_count + merge_count == bytes.len);
    try out.appendSlice(allocator, ids[0..live_count]);
    return live_count;
}

fn lookupBytePairRank(model: *const zztok.Model, last_byte: u8, first_byte: u8) u32 {
    if (!model.boundary_bitmap.mayMerge(last_byte, first_byte)) return bitmap_rejected_rank;
    return model.dense_pair_rank.ranks[@as(usize, last_byte) * 256 + first_byte];
}

fn lookupMergedPairRank(
    model: *const zztok.Model,
    left_id: u32,
    right_id: u32,
    permanently_rejected: bool,
    comptime filter_operands: bool,
) u32 {
    if (permanently_rejected) return bitmap_rejected_rank;
    if (filter_operands) return model.pair_rank.rank(left_id, right_id);
    return model.pair_rank.rankUnfiltered(left_id, right_id);
}

fn lookupPairRankDataFlat(
    model: *const zztok.Model,
    lengths: []const u32,
    ids: []const u32,
    bytes: []const u8,
    left_index: usize,
    right_index: usize,
    comptime filter_operands: bool,
) u32 {
    std.debug.assert(lengths.len == ids.len);
    std.debug.assert(left_index < lengths.len);
    std.debug.assert(right_index < lengths.len);
    const left_start: u32 = @intCast(left_index);
    const right_start: u32 = @intCast(right_index);
    const left_length = lengths[left_index];
    std.debug.assert(left_start + left_length == right_start);
    const last_byte = bytes[left_start + left_length - 1];
    const first_byte = bytes[right_start];
    if (!model.boundary_bitmap.mayMerge(last_byte, first_byte)) return no_rank;
    if (left_length == 1) {
        if (lengths[right_index] == 1) {
            return model.dense_pair_rank.ranks[@as(usize, last_byte) * 256 + first_byte];
        }
    }
    if (filter_operands) {
        return model.pair_rank.rank(ids[left_index], ids[right_index]);
    }
    return model.pair_rank.rankUnfiltered(ids[left_index], ids[right_index]);
}

fn runHeapFlat(
    allocator: std.mem.Allocator,
    model: *const zztok.Model,
    scratch: *Scratch,
    bytes: []const u8,
    out: *std.ArrayList(u32),
) !void {
    if (model.pair_rank.operand_filter_enabled) {
        return runHeapFlatImpl(allocator, model, scratch, bytes, out, true);
    }
    return runHeapFlatImpl(allocator, model, scratch, bytes, out, false);
}

fn runHeapFlatImpl(
    allocator: std.mem.Allocator,
    model: *const zztok.Model,
    scratch: *Scratch,
    bytes: []const u8,
    out: *std.ArrayList(u32),
    comptime filter_operands: bool,
) !void {
    if (bytes.len > std.math.maxInt(u32)) return error.Unsupported;
    try scratch.previous.ensureTotalCapacity(allocator, bytes.len);
    try scratch.next.ensureTotalCapacity(allocator, bytes.len);
    try scratch.length.ensureTotalCapacity(allocator, bytes.len);
    try scratch.id.ensureTotalCapacity(allocator, bytes.len);
    scratch.previous.items.len = bytes.len;
    scratch.next.items.len = bytes.len;
    scratch.length.items.len = bytes.len;
    scratch.id.items.len = bytes.len;
    scratch.head = if (bytes.len == 0) no_piece else 0;
    scratch.live_count = bytes.len;
    if (bytes.len == 0) return;
    const candidate_capacity = std.math.mul(usize, bytes.len, 3) catch {
        return error.Unsupported;
    };
    try scratch.candidates.ensureTotalCapacity(allocator, candidate_capacity);
    scratch.candidates.items.len = 0;
    for (bytes, 0..) |byte, piece_index| {
        scratch.previous.items[piece_index] = if (piece_index == 0)
            no_piece
        else
            @intCast(piece_index - 1);
        scratch.next.items[piece_index] = if (piece_index + 1 == bytes.len)
            no_piece
        else
            @intCast(piece_index + 1);
        scratch.length.items[piece_index] = 1;
        scratch.id.items[piece_index] = model.byte_to_id[byte];
    }
    var left_index: usize = 0;
    while (left_index + 1 < bytes.len) : (left_index += 1) {
        const rank = lookupPairRankDataFlat(
            model,
            scratch.length.items,
            scratch.id.items,
            bytes,
            left_index,
            left_index + 1,
            filter_operands,
        );
        if (rank != no_rank) {
            heapPush(scratch, .{
                .rank = rank,
                .left = @intCast(left_index),
                .right = @intCast(left_index + 1),
            });
        }
    }
    var merge_count: usize = 0;
    while (merge_count < bytes.len) {
        const candidate = heapPop(scratch) orelse break;
        const left = candidate.left;
        const right = candidate.right;
        std.debug.assert(left < bytes.len);
        std.debug.assert(right < bytes.len);
        if (scratch.next.items[left] != right) continue;
        const merge = model.merges[candidate.rank];
        if (scratch.id.items[left] != merge.left_id) continue;
        if (scratch.id.items[right] != merge.right_id) continue;
        const previous = scratch.previous.items[left];
        const new_right = scratch.next.items[right];
        scratch.length.items[left] += scratch.length.items[right];
        scratch.id.items[left] = merge.result_id;
        scratch.next.items[left] = new_right;
        if (new_right != no_piece) scratch.previous.items[new_right] = left;
        scratch.previous.items[right] = no_piece;
        scratch.next.items[right] = no_piece;
        scratch.live_count -= 1;
        merge_count += 1;
        if (previous != no_piece) {
            const rank = lookupPairRankDataFlat(
                model,
                scratch.length.items,
                scratch.id.items,
                bytes,
                previous,
                left,
                filter_operands,
            );
            if (rank != no_rank) {
                heapPush(scratch, .{ .rank = rank, .left = previous, .right = left });
            }
        }
        if (new_right != no_piece) {
            const rank = lookupPairRankDataFlat(
                model,
                scratch.length.items,
                scratch.id.items,
                bytes,
                left,
                new_right,
                filter_operands,
            );
            if (rank != no_rank) {
                heapPush(scratch, .{ .rank = rank, .left = left, .right = new_right });
            }
        }
        std.debug.assert(scratch.live_count > 0);
        std.debug.assert(scratch.live_count + merge_count == bytes.len);
    }
    std.debug.assert(merge_count < bytes.len);
    std.debug.assert(scratch.live_count + merge_count == bytes.len);
    try out.ensureUnusedCapacity(allocator, scratch.live_count);
    var piece_index = scratch.head;
    var emitted_count: usize = 0;
    while (piece_index != no_piece) : (emitted_count += 1) {
        out.appendAssumeCapacity(scratch.id.items[piece_index]);
        piece_index = scratch.next.items[piece_index];
    }
    std.debug.assert(emitted_count == scratch.live_count);
}

fn candidateLess(left: Candidate, right: Candidate) bool {
    if (left.rank != right.rank) return left.rank < right.rank;
    return left.left < right.left;
}

fn heapPush(scratch: *Scratch, candidate: Candidate) void {
    std.debug.assert(scratch.candidates.items.len < scratch.candidates.capacity);
    var item_index = scratch.candidates.items.len;
    scratch.candidates.items.len += 1;
    while (item_index > 0) {
        const parent_index = (item_index - 1) / 2;
        const parent = scratch.candidates.items[parent_index];
        if (!candidateLess(candidate, parent)) break;
        scratch.candidates.items[item_index] = parent;
        item_index = parent_index;
    }
    scratch.candidates.items[item_index] = candidate;
}

fn heapPop(scratch: *Scratch) ?Candidate {
    if (scratch.candidates.items.len == 0) return null;
    const result = scratch.candidates.items[0];
    const new_count = scratch.candidates.items.len - 1;
    const candidate = scratch.candidates.items[new_count];
    scratch.candidates.items.len = new_count;
    if (new_count == 0) return result;
    var item_index: usize = 0;
    while (item_index < new_count) {
        const left_index = item_index * 2 + 1;
        if (left_index >= new_count) break;
        const right_index = left_index + 1;
        var child_index = left_index;
        if (right_index < new_count) {
            if (candidateLess(
                scratch.candidates.items[right_index],
                scratch.candidates.items[left_index],
            )) {
                child_index = right_index;
            }
        }
        if (!candidateLess(scratch.candidates.items[child_index], candidate)) break;
        scratch.candidates.items[item_index] = scratch.candidates.items[child_index];
        item_index = child_index;
    }
    scratch.candidates.items[item_index] = candidate;
    return result;
}
