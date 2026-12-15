//! Measures warm pretoken and proposal-pair caches over identical encode work.
//!
//! Run from the repository root after `zig build -Doptimize=ReleaseFast lib`:
//!   zig run -O ReleaseFast .cache_char_root.zig zig-out/lib/libzztok.a -- \
//!     --model /home/mfuntowicz/workspace/zztok/models/qwen35-4b/tokenizer.json \
//!     --corpus /home/mfuntowicz/workspace/zztok/fixtures/english.txt --iters 3

const std = @import("std");
const builtin = @import("builtin");
const engine_module = @import("../src/engine.zig");
const image = @import("../src/model/image.zig");
const worker_module = @import("../src/model/worker.zig");

/// Compile-time opt-in read by worker.zig. Other roots leave counters disabled.
pub const zztok_enable_cache_stats = true;

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("cache_char: {s}\n", .{@errorName(err)});
        std.process.exit(if (err == error.InvalidArguments) 2 else 1);
    };
}

const usage =
    "usage: cache_char --model <tokenizer.json|image> --corpus <path> --iters <n>\n";

const max_input_bytes: usize = 2 * 1024 * 1024 * 1024;
const cache_capacities = [_]usize{ 0, 64, 256, 1024, 4096, 16384, 65536 };
const cache_kinds = [_]CacheKind{ .pretoken, .pair };

const Options = struct {
    model_path: []const u8,
    corpus_path: []const u8,
    iterations: usize,
};

const CacheKind = enum {
    pretoken,
    pair,
};

const Case = struct {
    kind: CacheKind,
    capacity: usize,
};

const HardwareDelta = struct {
    cycles: f64,
    instructions: f64,
};

const Measurement = struct {
    case: Case,
    hits: u64,
    misses: u64,
    encoded_bytes: u64,
    elapsed_ns: u64,
    hardware: ?HardwareDelta,
};

const CounterSnapshot = extern struct {
    count: u64,
    time_enabled: u64,
    time_running: u64,
    values: [2]u64,
};

comptime {
    // Group read: count, enabled, running, leader cycles, member instructions.
    std.debug.assert(@sizeOf(CounterSnapshot) == 5 * @sizeOf(u64));
}

const HardwareCounters = struct {
    cycles_fd: std.posix.fd_t,
    instructions_fd: std.posix.fd_t,

    const perf_read_format: u64 = (1 << 0) | (1 << 1) | (1 << 3);

    fn init(io: std.Io) ?HardwareCounters {
        if (comptime builtin.target.os.tag == .linux) {
            return initLinux(io);
        } else {
            return null;
        }
    }

    fn initLinux(io: std.Io) ?HardwareCounters {
        var cycles_attr: std.os.linux.perf_event_attr = .{
            .type = .HARDWARE,
            .config = @backingInt(std.os.linux.PERF.COUNT.HW.CPU_CYCLES),
            .read_format = perf_read_format,
            .flags = .{
                .exclude_kernel = true,
                .exclude_hv = true,
            },
        };
        const cycles_fd = std.posix.perf_event_open(
            &cycles_attr,
            0,
            -1,
            -1,
            0,
        ) catch return null;

        var instructions_attr: std.os.linux.perf_event_attr = .{
            .type = .HARDWARE,
            .config = @backingInt(std.os.linux.PERF.COUNT.HW.INSTRUCTIONS),
            .read_format = perf_read_format,
            .flags = .{
                .exclude_kernel = true,
                .exclude_hv = true,
            },
        };
        const instructions_fd = std.posix.perf_event_open(
            &instructions_attr,
            0,
            -1,
            cycles_fd,
            0,
        ) catch {
            closeFd(io, cycles_fd);
            return null;
        };
        return .{
            .cycles_fd = cycles_fd,
            .instructions_fd = instructions_fd,
        };
    }

    fn deinit(self: *HardwareCounters, io: std.Io) void {
        closeFd(io, self.instructions_fd);
        closeFd(io, self.cycles_fd);
        self.* = undefined;
    }

    fn readSnapshot(self: *HardwareCounters) !CounterSnapshot {
        if (comptime builtin.target.os.tag == .linux) {
            return readSnapshotLinux(self);
        } else {
            return error.Unsupported;
        }
    }

    fn readSnapshotLinux(self: *HardwareCounters) !CounterSnapshot {
        var snapshot: CounterSnapshot = undefined;
        const bytes_read = try std.posix.read(
            self.cycles_fd,
            std.mem.asBytes(&snapshot),
        );
        if (bytes_read != @sizeOf(CounterSnapshot)) return error.ShortCounterRead;
        if (snapshot.count != 2) return error.InvalidCounterGroup;
        return snapshot;
    }
};

fn closeFd(io: std.Io, fd: std.posix.fd_t) void {
    const file: std.Io.File = .{
        .handle = fd,
        .flags = .{ .nonblocking = false },
    };
    file.close(io);
}

fn run(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len == 2) {
        if (std.mem.eql(u8, args[1], "--help") or
            std.mem.eql(u8, args[1], "-h"))
        {
            try std.Io.File.stdout().writeStreamingAll(io, usage);
            return;
        }
    }
    const options = try parseOptions(args);

    const model_source = try std.Io.Dir.cwd().readFileAlloc(
        io,
        options.model_path,
        gpa,
        .limited(max_input_bytes),
    );
    defer gpa.free(model_source);
    const corpus = try std.Io.Dir.cwd().readFileAlloc(
        io,
        options.corpus_path,
        gpa,
        .limited(max_input_bytes),
    );
    defer gpa.free(corpus);
    if (corpus.len == 0) return error.EmptyCorpus;

    var engine = try loadEngine(gpa, model_source);
    defer engine_module.destroy(&engine);
    switch (engine) {
        .bpe_byte_level => {},
        .wordpiece, .unigram_sentencepiece => return error.UnsupportedPipeline,
    }

    // One ranked, uncached encoding is the correctness oracle for every case.
    try configureCapacity(&engine, .{ .kind = .pretoken, .capacity = 0 });
    var reference_ids: std.ArrayList(u32) = .empty;
    defer reference_ids.deinit(gpa);
    try engine_module.encode(&engine, corpus, &reference_ids);

    for (cache_capacities) |capacity| {
        for (cache_kinds) |kind| {
            const measurement = try measureCapacity(
                gpa,
                io,
                &engine,
                corpus,
                reference_ids.items,
                options.iterations,
                .{ .kind = kind, .capacity = capacity },
            );
            try writeMeasurement(gpa, io, measurement);
        }
    }
}

fn parseOptions(args: []const [:0]const u8) !Options {
    var model_path: ?[]const u8 = null;
    var corpus_path: ?[]const u8 = null;
    var iterations: ?usize = null;

    var index: usize = 1;
    while (index < args.len) {
        const argument = args[index];
        if (std.mem.eql(u8, argument, "--model")) {
            if (model_path != null) return error.InvalidArguments;
            index += 1;
            if (index >= args.len) return error.InvalidArguments;
            model_path = args[index];
        } else if (std.mem.eql(u8, argument, "--corpus")) {
            if (corpus_path != null) return error.InvalidArguments;
            index += 1;
            if (index >= args.len) return error.InvalidArguments;
            corpus_path = args[index];
        } else if (std.mem.eql(u8, argument, "--iters")) {
            if (iterations != null) return error.InvalidArguments;
            index += 1;
            if (index >= args.len) return error.InvalidArguments;
            const parsed = std.fmt.parseInt(usize, args[index], 10) catch {
                return error.InvalidArguments;
            };
            if (parsed == 0) return error.InvalidArguments;
            iterations = parsed;
        } else {
            return error.InvalidArguments;
        }
        index += 1;
    }

    return .{
        .model_path = model_path orelse return error.InvalidArguments,
        .corpus_path = corpus_path orelse return error.InvalidArguments,
        .iterations = iterations orelse return error.InvalidArguments,
    };
}

fn loadEngine(
    gpa: std.mem.Allocator,
    source: []const u8,
) !engine_module.Engine {
    if (source.len >= image.image_magic.len) {
        const magic = source[0..image.image_magic.len];
        if (std.mem.eql(u8, magic, image.image_magic)) {
            const model = try image.loadFromSlice(gpa, source);
            errdefer model.deinit();
            return engine_module.fromBpeModel(gpa, model);
        }
    }
    return engine_module.compile(gpa, source);
}

fn configureCapacity(engine: *engine_module.Engine, case: Case) !void {
    const pretoken_bytes = switch (case.kind) {
        .pretoken => case.capacity * worker_module.cache_entry_bytes,
        .pair => 0,
    };
    const bpe_kernel: worker_module.BpeKernel = switch (case.kind) {
        .pretoken => .ranked,
        .pair => .propose,
    };
    const pair_check: worker_module.PairCheck = switch (case.kind) {
        .pretoken => .reencode,
        .pair => if (case.capacity == 0) .reencode else .cached,
    };
    const pair_capacity = switch (case.kind) {
        .pretoken => 0,
        .pair => case.capacity,
    };
    try engine_module.configureWorkerWithOptions(engine, .{
        .cache_bytes = pretoken_bytes,
        .backend = .scalar,
        .thread_count = 1,
        .decode_scratch_bytes_max = 0,
        .bpe_kernel = bpe_kernel,
        .pair_check = pair_check,
        .pair_cache_capacity = pair_capacity,
        .p5_pair_lookup = .auto,
    });
}

fn measureCapacity(
    gpa: std.mem.Allocator,
    io: std.Io,
    engine: *engine_module.Engine,
    corpus: []const u8,
    reference_ids: []const u32,
    iterations: usize,
    case: Case,
) !Measurement {
    try configureCapacity(engine, case);
    const worker = switch (engine.*) {
        .bpe_byte_level => |bpe| bpe.worker,
        .wordpiece, .unigram_sentencepiece => return error.UnsupportedPipeline,
    };
    var stats: worker_module.CacheStats = .{};
    worker.setCacheStats(&stats);
    defer worker.setCacheStats(null);

    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);

    // Warm the table and retained scratch before either diagnostic pass.
    try engine_module.encode(engine, corpus, &ids);
    if (!std.mem.eql(u32, ids.items, reference_ids)) return error.TokenMismatch;

    // Count the same steady-state work first, then detach the sinks so counter
    // writes do not contaminate the timed pass. The cache remains warm.
    stats = .{};
    for (0..iterations) |_| {
        ids.clearRetainingCapacity();
        try engine_module.encode(engine, corpus, &ids);
    }
    worker.setCacheStats(null);

    var hardware_counters = HardwareCounters.init(io);
    defer {
        if (hardware_counters) |*counters| counters.deinit(io);
    }
    const counter_before = if (hardware_counters) |*counters|
        try counters.readSnapshot()
    else
        null;

    const started = std.Io.Timestamp.now(io, .awake);
    for (0..iterations) |_| {
        ids.clearRetainingCapacity();
        try engine_module.encode(engine, corpus, &ids);
    }
    const finished = std.Io.Timestamp.now(io, .awake);
    const counter_after = if (hardware_counters) |*counters|
        try counters.readSnapshot()
    else
        null;
    if (!std.mem.eql(u32, ids.items, reference_ids)) return error.TokenMismatch;

    const elapsed_ns = finished.nanoseconds - started.nanoseconds;
    if (elapsed_ns <= 0) return error.TimerResolution;
    if (elapsed_ns > std.math.maxInt(u64)) return error.TimerOverflow;
    const encoded_bytes = try std.math.mul(u64, corpus.len, iterations);
    if (counter_before != null) std.debug.assert(counter_after != null);
    const hardware: ?HardwareDelta = if (counter_before) |before|
        hardwareDelta(before, counter_after.?)
    else
        null;

    const hits = switch (case.kind) {
        .pretoken => stats.hits,
        .pair => stats.pair.v2_hits,
    };
    const misses = switch (case.kind) {
        .pretoken => stats.misses,
        .pair => stats.pair.v2_misses,
    };
    return .{
        .case = case,
        .hits = hits,
        .misses = misses,
        .encoded_bytes = encoded_bytes,
        .elapsed_ns = @intCast(elapsed_ns),
        .hardware = hardware,
    };
}

fn hardwareDelta(before: CounterSnapshot, after: CounterSnapshot) ?HardwareDelta {
    std.debug.assert(after.time_enabled >= before.time_enabled);
    std.debug.assert(after.time_running >= before.time_running);
    std.debug.assert(after.values[0] >= before.values[0]);
    std.debug.assert(after.values[1] >= before.values[1]);
    const enabled = after.time_enabled - before.time_enabled;
    const running = after.time_running - before.time_running;
    if (running == 0) return null;
    std.debug.assert(enabled >= running);

    const scale = @as(f64, @floatFromInt(enabled)) /
        @as(f64, @floatFromInt(running));
    const raw_cycles = after.values[0] - before.values[0];
    const raw_instructions = after.values[1] - before.values[1];
    return .{
        .cycles = @as(f64, @floatFromInt(raw_cycles)) * scale,
        .instructions = @as(f64, @floatFromInt(raw_instructions)) * scale,
    };
}

fn writeMeasurement(
    gpa: std.mem.Allocator,
    io: std.Io,
    measurement: Measurement,
) !void {
    var output: std.ArrayList(u8) = .empty;
    defer output.deinit(gpa);
    const encoded_bytes: f64 = @floatFromInt(measurement.encoded_bytes);
    const elapsed_ns: f64 = @floatFromInt(measurement.elapsed_ns);
    const megabytes_per_second = encoded_bytes * 1000.0 / elapsed_ns;
    const lookups = measurement.hits + measurement.misses;

    try output.print(
        gpa,
        "{{\"cache\":\"{s}\",\"capacity\":{d},\"hits\":{d},\"misses\":{d},",
        .{
            @tagName(measurement.case.kind),
            measurement.case.capacity,
            measurement.hits,
            measurement.misses,
        },
    );
    if (lookups == 0) {
        try output.appendSlice(gpa, "\"hit_rate\":null,");
    } else {
        const hit_rate = @as(f64, @floatFromInt(measurement.hits)) /
            @as(f64, @floatFromInt(lookups));
        try output.print(gpa, "\"hit_rate\":{d},", .{hit_rate});
    }
    try output.print(
        gpa,
        "\"MB_per_s\":{d},\"encoded_bytes\":{d},\"elapsed_ns\":{d},",
        .{ megabytes_per_second, measurement.encoded_bytes, measurement.elapsed_ns },
    );
    if (measurement.hardware) |hardware| {
        try output.print(
            gpa,
            "\"cycles_per_byte\":{d},\"instructions_per_byte\":{d}}}\n",
            .{
                hardware.cycles / encoded_bytes,
                hardware.instructions / encoded_bytes,
            },
        );
    } else {
        try output.appendSlice(
            gpa,
            "\"cycles_per_byte\":null,\"instructions_per_byte\":null}\n",
        );
    }
    try std.Io.File.stdout().writeStreamingAll(io, output.items);
}
