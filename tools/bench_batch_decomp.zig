// Separating measurements for native batch scaling. No production timing or
// scheduling state is changed; the instrumented path mirrors encodeBatchIntoScratch.
// Run from the repository root:
//   zig run -OReleaseFast --dep zztok -Mroot=tools/bench_batch_decomp.zig -Mzztok=src/root.zig
const std = @import("std");
const zztok = @import("zztok");

const lane_count: usize = 8;
const independent_widths = [_]usize{ 8, 12, 16, 20 };
const independent_workers_max: usize = 20;
const measured_count: usize = 132;
const warm_count: usize = 22;
const chunk_count: usize = measured_count + warm_count;
const chunk_bytes: usize = 10 * 1024;
const runs_default: usize = 5;
const runs_max: usize = 15;
const replay_count: usize = 9;
const model_path = "models/qwen35-4b/tokenizer.json";
const corpus_path = "fixtures/english.txt";
const allocator = std.heap.page_allocator;

const Options = struct {
    run_count: usize = runs_default,
    independent_only: bool = false,
};

const Corpus = struct {
    measured: []const zztok.parallel.BatchText,
    warm: []const zztok.parallel.BatchText,
    byte_count: usize,
    expected_ids: []const u32,
};

const LaneTiming = struct {
    wall_ns: u64 = 0,
    cpu_ns: u64 = 0,
    start_delay_ns: u64 = 0,
    completion_ns: u64 = 0,
    job_count: usize = 0,
    id_count: usize = 0,
};

const IndependentSample = struct {
    wall_ns: u64,
    cpu_ns: u64,
    id_count: usize,
    lanes: [independent_workers_max]LaneTiming,
};

const FinishTiming = struct {
    prefix_ns: u64 = 0,
    growth_ns: u64 = 0,
    copy_ns: u64 = 0,
    growth_bytes: usize = 0,
    id_count: usize = 0,
};

const NativeSample = struct {
    total_ns: u64,
    pool_ns: u64,
    callback_ns: u64,
    callback_span_ns: u64,
    longest_lane_ns: u64,
    shortest_lane_ns: u64,
    finish: FinishTiming,
    replay_copy_ns: u64,
};

const PublicSample = struct {
    elapsed_ns: u64,
    id_count: usize,
};

const LifecycleSample = struct {
    model_create_ns: u64,
    model_destroy_ns: u64,
    worker_create_ns: u64,
    set_threads_ns: u64,
    first_batch_ns: u64,
    second_batch_ns: u64,
    reset_ns: u64,
    destroy_ns: u64,
};

const StartBarrier = struct {
    count: usize,
    ready: std.atomic.Value(usize) = .init(0),
    done: std.atomic.Value(usize) = .init(0),
    released: std.atomic.Value(bool),
    release_ns: i96 = 0,

    fn init(count: usize) StartBarrier {
        return .{ .count = count, .released = .init(count == 1) };
    }

    fn waitStart(self: *StartBarrier, io: std.Io) void {
        _ = io;
        _ = self.ready.fetchAdd(1, .release);
        while (!self.released.load(.acquire)) {}
    }

    fn release(self: *StartBarrier, io: std.Io) i96 {
        while (self.ready.load(.acquire) != self.count - 1) {}
        const started = clockNs(io);
        self.release_ns = started;
        self.released.store(true, .release);
        return started;
    }

    fn finish(self: *StartBarrier, io: std.Io) void {
        _ = io;
        _ = self.done.fetchAdd(1, .release);
    }

    fn waitDone(self: *StartBarrier, io: std.Io) i96 {
        while (self.done.load(.acquire) != self.count) {}
        return clockNs(io);
    }

    fn abort(self: *StartBarrier, io: std.Io) void {
        _ = io;
        self.released.store(true, .release);
    }
};

const IndependentContext = struct {
    io: std.Io,
    barrier: *StartBarrier,
    worker: *zztok.Worker,
    texts: []const zztok.parallel.BatchText,
    first_index: usize,
    index_step: usize,
    job_limit: usize,
    output: std.ArrayList(u32),
    timing: LaneTiming,
    failure: ?anyerror = null,
};

const CallbackTiming = struct {
    start_ns: i96,
    end_ns: i96,
};

const PoolContext = struct {
    io: std.Io,
    worker: *zztok.Worker,
    texts: []const zztok.parallel.BatchText,
    timings: *[measured_count]CallbackTiming,
};

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("bench_batch_decomp: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn run(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const options = try parseOptions(init);
    const run_count = options.run_count;
    const model_source = try std.Io.Dir.cwd().readFileAlloc(
        io,
        model_path,
        gpa,
        .limited(32 * 1024 * 1024),
    );
    defer gpa.free(model_source);
    const model = try zztok.compile.compileFromJson(allocator, model_source);
    defer model.deinit();
    const corpus_source = try std.Io.Dir.cwd().readFileAlloc(
        io,
        corpus_path,
        gpa,
        .limited(8 * 1024 * 1024),
    );
    defer gpa.free(corpus_source);
    const corpus = try prepareCorpus(gpa, model, corpus_source);
    defer gpa.free(corpus.expected_ids);
    defer gpa.free(corpus.measured.ptr[0..chunk_count]);

    std.debug.print(
        "batch-decomp runs={d} measured={d}x{d}B warm={d} disjoint texts " ++
            "bytes={d} ids={d} cache=4096 lanes={d}\n",
        .{
            run_count,
            measured_count,
            chunk_bytes,
            warm_count,
            corpus.byte_count,
            corpus.expected_ids.len,
            lane_count,
        },
    );
    std.debug.print(
        "driver boundary: construction, set_threads, and the disjoint warm batch " ++
            "precede t0; only encode_batch is timed (lib.rs time_native_threads).\n",
        .{},
    );
    std.debug.print(
        "clock_cost={d:.1}ns; Pool Job has no timing fields, so callbacks use " ++
            "external per-job timestamps and P8 brackets Pool.run.\n",
        .{try clockCostNs(io)},
    );

    try runIndependentExperiment(io, model, corpus, run_count);
    if (options.independent_only) return;
    try runDecomposition(io, model, corpus, run_count);
    try runLifecycle(io, model_source, model, corpus, run_count);
    try runCacheSweep(io, model, corpus, run_count);
}

fn parseOptions(init: std.process.Init) !Options {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var options: Options = .{};
    var argument_index: usize = 1;
    while (argument_index < args.len) {
        if (std.mem.eql(u8, args[argument_index], "--independent-only")) {
            options.independent_only = true;
            argument_index += 1;
            continue;
        }
        if (std.mem.eql(u8, args[argument_index], "--runs")) {
            argument_index += 1;
            if (argument_index >= args.len) return error.InvalidArguments;
            options.run_count = std.fmt.parseInt(usize, args[argument_index], 10) catch {
                return error.InvalidArguments;
            };
            if (options.run_count < 5 or
                options.run_count > runs_max or
                options.run_count % 2 == 0)
            {
                return error.InvalidArguments;
            }
            argument_index += 1;
            continue;
        }
        return error.InvalidArguments;
    }
    return options;
}

fn prepareCorpus(
    gpa: std.mem.Allocator,
    model: *const zztok.Model,
    source: []const u8,
) !Corpus {
    if (!std.unicode.utf8ValidateSlice(source)) return error.InvalidUtf8;
    const chunks = try gpa.alloc(zztok.parallel.BatchText, chunk_count);
    errdefer gpa.free(chunks);
    var start: usize = 0;
    for (chunks) |*chunk| {
        if (start >= source.len) return error.CorpusTooSmall;
        var end = @min(start + chunk_bytes, source.len);
        while (end < source.len and (source[end] & 0xc0) == 0x80) end += 1;
        chunk.* = .{ .bytes = source[start..end].ptr, .len = end - start };
        start = end;
    }
    const measured = chunks[0..measured_count];
    var byte_count: usize = 0;
    for (measured) |text| byte_count += text.len;

    var worker = try zztok.Worker.initWithAllocator(model, allocator, .{
        .cache_capacity = 4096,
        .backend = .scalar,
    });
    defer worker.deinit();
    var expected: std.ArrayList(u32) = .empty;
    errdefer expected.deinit(allocator);
    for (measured) |text| {
        try worker.encodeAppend(zztok.parallel.batchTextBytes(text), &expected);
    }
    return .{
        .measured = measured,
        .warm = chunks[measured_count..chunk_count],
        .byte_count = byte_count,
        .expected_ids = try expected.toOwnedSlice(allocator),
    };
}

fn runIndependentExperiment(
    io: std.Io,
    model: *const zztok.Model,
    corpus: Corpus,
    run_count: usize,
) !void {
    var baseline_samples: [runs_max]IndependentSample = undefined;
    var width_samples: [independent_widths.len][runs_max]IndependentSample = undefined;
    for (0..run_count) |run_index| {
        if (run_index % 2 == 0) {
            baseline_samples[run_index] = try runIndependent(io, model, corpus, 1);
        }
        for (0..independent_widths.len) |order_index| {
            const width_index = (order_index + run_index) % independent_widths.len;
            const worker_count = independent_widths[width_index];
            width_samples[width_index][run_index] = try runIndependent(
                io,
                model,
                corpus,
                worker_count,
            );
            if (width_samples[width_index][run_index].id_count != corpus.expected_ids.len) {
                return error.TokenCountMismatch;
            }
        }
        if (run_index % 2 == 1) {
            baseline_samples[run_index] = try runIndependent(io, model, corpus, 1);
        }
        if (baseline_samples[run_index].id_count != corpus.expected_ids.len) {
            return error.TokenCountMismatch;
        }
    }
    const baseline = baseline_samples[0..run_count];
    const baseline_wall = medianField(baseline, "wall_ns");
    const baseline_cpu = medianField(baseline, "cpu_ns");
    std.debug.print(
        "\n[1] independent serial Workers, shared Model, static interleaved splits, no pool/concat\n",
        .{},
    );
    std.debug.print(
        "1-worker wall={d:.3}ms cpu={d:.3}ms throughput={d:.3}MB/s\n",
        .{
            nanosecondsToMs(baseline_wall),
            nanosecondsToMs(baseline_cpu),
            throughput(corpus.byte_count, baseline_wall),
        },
    );
    for (independent_widths, 0..) |worker_count, width_index| {
        const parallel = width_samples[width_index][0..run_count];
        const parallel_wall = medianField(parallel, "wall_ns");
        const parallel_cpu = medianField(parallel, "cpu_ns");
        var throughput_values: [runs_max]f64 = undefined;
        for (parallel, 0..) |sample, run_index| {
            throughput_values[run_index] = throughput(corpus.byte_count, sample.wall_ns);
        }
        std.sort.pdq(
            f64,
            throughput_values[0..run_count],
            {},
            comptime std.sort.asc(f64),
        );
        const aggregate_mbps = throughput(corpus.byte_count, parallel_wall);
        std.debug.print(
            "workers={d} wall={d:.3}ms cpu_sum={d:.3}ms aggregate={d:.3}MB/s " ++
                "spread={d:.3}..{d:.3} per-lane={d:.3}MB/s speedup={d:.3}x " ++
                "cpu-work/serial={d:.3}x cpu/(N*wall)={d:.1}%\n",
            .{
                worker_count,
                nanosecondsToMs(parallel_wall),
                nanosecondsToMs(parallel_cpu),
                aggregate_mbps,
                throughput_values[0],
                throughput_values[run_count - 1],
                aggregate_mbps / @as(f64, @floatFromInt(worker_count)),
                ratio(baseline_wall, parallel_wall),
                ratio(parallel_cpu, baseline_cpu),
                100.0 * ratio(parallel_cpu, worker_count * parallel_wall),
            },
        );
    for (0..worker_count) |lane_index| {
        var wall_values: [runs_max]u64 = undefined;
        var cpu_values: [runs_max]u64 = undefined;
        var job_values: [runs_max]u64 = undefined;
        for (parallel, 0..) |sample, run_index| {
            wall_values[run_index] = sample.lanes[lane_index].wall_ns;
            cpu_values[run_index] = sample.lanes[lane_index].cpu_ns;
            job_values[run_index] = sample.lanes[lane_index].job_count;
        }
        const wall_ns = medianU64(wall_values[0..run_count]);
        const cpu_ns = medianU64(cpu_values[0..run_count]);
        std.debug.print(
            "  lane={d} jobs={d} start={d:.3}ms done={d:.3}ms " ++
                "wall={d:.3}ms cpu={d:.3}ms cpu/wall={d:.1}%\n",
            .{
                lane_index,
                medianU64(job_values[0..run_count]),
                nanosecondsToMs(medianLaneField(parallel, lane_index, "start_delay_ns")),
                nanosecondsToMs(medianLaneField(parallel, lane_index, "completion_ns")),
                nanosecondsToMs(wall_ns),
                nanosecondsToMs(cpu_ns),
                100.0 * ratio(cpu_ns, wall_ns),
            },
        );
    }
    }
}

fn runIndependent(
    io: std.Io,
    model: *const zztok.Model,
    corpus: Corpus,
    worker_count: usize,
) !IndependentSample {
    std.debug.assert(worker_count >= 1);
    std.debug.assert(worker_count <= independent_workers_max);
    var barrier: StartBarrier = .init(worker_count);
    var contexts: [independent_workers_max]IndependentContext = undefined;
    var initialized_count: usize = 0;
    defer {
        for (contexts[0..initialized_count]) |*context| {
            context.output.deinit(allocator);
            context.worker.deinit();
            allocator.destroy(context.worker);
        }
    }
    for (0..worker_count) |worker_index| {
        const worker = try allocator.create(zztok.Worker);
        worker.* = zztok.Worker.initWithAllocator(model, allocator, .{
            .cache_capacity = 4096,
            .backend = .scalar,
        }) catch |err| {
            allocator.destroy(worker);
            return err;
        };
        const job_limit = if (worker_index == 0)
            (measured_count + worker_count - 1) / worker_count
        else
            (measured_count - worker_index + worker_count - 1) / worker_count;
        contexts[worker_index] = .{
            .io = io,
            .barrier = &barrier,
            .worker = worker,
            .texts = corpus.measured,
            .first_index = worker_index,
            .index_step = worker_count,
            .job_limit = job_limit,
            .output = .empty,
            .timing = .{},
        };
        initialized_count += 1;
        for (corpus.warm) |text| {
            try worker.encodeAppend(zztok.parallel.batchTextBytes(text), &contexts[worker_index].output);
        }
        contexts[worker_index].output.clearRetainingCapacity();
    }

    var threads: [independent_workers_max]std.Thread = undefined;
    var spawned_count: usize = 0;
    if (worker_count != 1) {
        for (1..worker_count) |worker_index| {
            threads[worker_index - 1] = std.Thread.spawn(
                .{},
                independentWorkerMain,
                .{&contexts[worker_index]},
            ) catch |err| {
                barrier.abort(io);
                for (threads[0..spawned_count]) |thread| thread.join();
                return err;
            };
            spawned_count += 1;
        }
    }
    const started = if (worker_count != 1)
        barrier.release(io)
    else
        clockNs(io);
    if (worker_count == 1) barrier.release_ns = started;
    independentWorkerMain(&contexts[0]);
    const ended = if (worker_count != 1)
        barrier.waitDone(io)
    else
        clockNs(io);
    const elapsed_ns: u64 = @intCast(ended - started);
    for (threads[0..spawned_count]) |thread| thread.join();
    var result: IndependentSample = .{
        .wall_ns = elapsed_ns,
        .cpu_ns = 0,
        .id_count = 0,
        .lanes = @splat(.{}),
    };
    for (contexts[0..worker_count], 0..) |*context, worker_index| {
        if (context.failure) |failure| return failure;
        result.lanes[worker_index] = context.timing;
        result.cpu_ns += context.timing.cpu_ns;
        result.id_count += context.timing.id_count;
    }
    return result;
}

fn independentWorkerMain(context: *IndependentContext) void {
    context.barrier.waitStart(context.io);
    defer context.barrier.finish(context.io);
    const wall_started = clockNs(context.io);
    context.timing.start_delay_ns = @intCast(wall_started - context.barrier.release_ns);
    const cpu_started = threadCpuTimeNs() catch |err| {
        context.failure = err;
        return;
    };
    for (0..context.job_limit) |job_index| {
        const text_index = context.first_index + job_index * context.index_step;
        const text = context.texts[text_index];
        context.worker.encodeAppend(
            zztok.parallel.batchTextBytes(text),
            &context.output,
        ) catch |err| {
            context.failure = err;
            break;
        };
        context.timing.job_count += 1;
    }
    const cpu_ended = threadCpuTimeNs() catch |err| {
        context.failure = err;
        return;
    };
    context.timing.cpu_ns = cpu_ended - cpu_started;
    const wall_ended = clockNs(context.io);
    context.timing.wall_ns = @intCast(wall_ended - wall_started);
    context.timing.completion_ns = @intCast(wall_ended - context.barrier.release_ns);
    context.timing.id_count = context.output.items.len;
    std.mem.doNotOptimizeAway(context.output.items);
}

fn runDecomposition(
    io: std.Io,
    model: *const zztok.Model,
    corpus: Corpus,
    run_count: usize,
) !void {
    var serial_samples: [runs_max]NativeSample = undefined;
    var parallel_samples: [runs_max]NativeSample = undefined;
    var public_samples: [runs_max]PublicSample = undefined;
    for (0..run_count) |run_index| {
        if (run_index % 2 == 0) {
            serial_samples[run_index] = try runNativeSample(io, model, corpus, false);
            parallel_samples[run_index] = try runNativeSample(io, model, corpus, true);
            public_samples[run_index] = try runPublicBatchSample(io, model, corpus, 4096);
        } else {
            parallel_samples[run_index] = try runNativeSample(io, model, corpus, true);
            public_samples[run_index] = try runPublicBatchSample(io, model, corpus, 4096);
            serial_samples[run_index] = try runNativeSample(io, model, corpus, false);
        }
    }
    const serial = serial_samples[0..run_count];
    const parallel = parallel_samples[0..run_count];
    const t1 = medianField(serial, "total_ns");
    const w1 = medianField(serial, "callback_ns");
    const t8 = medianField(parallel, "total_ns");
    const p8 = medianField(parallel, "pool_ns");
    const w8 = medianField(parallel, "callback_ns");
    const relative_work = ratio(t1, w8);
    const occupancy = ratio(w8, lane_count * p8);
    const pool_share = ratio(p8, t8);
    const decomposition = relative_work * occupancy * pool_share;
    const work_inflation = ratio(w8, w1);
    const public_control_ns = medianField(public_samples[0..run_count], "elapsed_ns");
    std.debug.print("\n[2] native T8/P8/W8 decomposition (132 real jobs)\n", .{});
    std.debug.print(
        "T1={d:.3}ms W1={d:.3}ms T8={d:.3}ms P8={d:.3}ms W8={d:.3}ms\n",
        .{
            nanosecondsToMs(t1),
            nanosecondsToMs(w1),
            nanosecondsToMs(t8),
            nanosecondsToMs(p8),
            nanosecondsToMs(w8),
        },
    );
    std.debug.print(
        "E8=(T1/W8)*(W8/(8P8))*(P8/T8): {d:.4} x {d:.4} x {d:.4} = {d:.4}; " ++
            "T1/T8={d:.4}; W8/W1={d:.3}x; native8={d:.3}MB/s\n",
        .{
            relative_work,
            occupancy,
            pool_share,
            decomposition,
            ratio(t1, t8),
            work_inflation,
            throughput(corpus.byte_count, t8),
        },
    );
    std.debug.print(
        "interleaved uninstrumented public-path control={d:.3}ms ({d:.3}MB/s)\n",
        .{
            nanosecondsToMs(public_control_ns),
            throughput(corpus.byte_count, public_control_ns),
        },
    );
    std.debug.print(
        "callback span={d:.3}ms; longest/median lane={d:.3}ms; " ++
            "shortest/median lane={d:.3}ms; P8-W8/8 idle+claim+wake={d:.3}ms\n",
        .{
            nanosecondsToMs(medianField(parallel, "callback_span_ns")),
            nanosecondsToMs(medianField(parallel, "longest_lane_ns")),
            nanosecondsToMs(medianField(parallel, "shortest_lane_ns")),
            nanosecondsToMs(p8 -| w8 / lane_count),
        },
    );
    printFinishBreakdown(parallel);
}

fn runNativeSample(
    io: std.Io,
    model: *const zztok.Model,
    corpus: Corpus,
    use_pool: bool,
) !NativeSample {
    var worker = try zztok.Worker.initWithAllocator(model, allocator, .{
        .cache_capacity = 4096,
        .backend = .scalar,
        .thread_count = lane_count,
    });
    defer worker.deinit();
    _ = try runNativeBatchOnce(io, &worker, corpus.warm, use_pool, false);
    const sample = try runNativeBatchOnce(io, &worker, corpus.measured, use_pool, true);
    if (sample.finish.id_count != corpus.expected_ids.len) return error.TokenCountMismatch;
    try std.testing.expectEqualSlices(
        u32,
        corpus.expected_ids,
        worker.batch_ids_scratch.items,
    );
    return sample;
}

fn runNativeBatchOnce(
    io: std.Io,
    worker: *zztok.Worker,
    texts: []const zztok.parallel.BatchText,
    use_pool: bool,
    replay: bool,
) !NativeSample {
    std.debug.assert(texts.len <= measured_count);
    const total_started = clockNs(io);
    try prepareJobs(worker, texts);
    var callback_timings: [measured_count]CallbackTiming = undefined;
    var context: PoolContext = .{
        .io = io,
        .worker = worker,
        .texts = texts,
        .timings = &callback_timings,
    };
    var pool_ns: u64 = 0;
    if (use_pool) {
        const state = worker.parallel_state.?;
        const pool_started = clockNs(io);
        state.pool.run(@ptrCast(&context), texts.len, poolBatchCallback);
        pool_ns = @intCast(clockNs(io) - pool_started);
    } else {
        for (0..texts.len) |job_index| {
            poolBatchCallback(@ptrCast(&context), 0, job_index);
        }
    }
    const finish = try finishJobsTimed(io, worker, &worker.batch_ids_scratch);
    const total_ns: u64 = @intCast(clockNs(io) - total_started);
    var lane_work: [lane_count]u64 = @splat(0);
    var lane_first: [lane_count]i96 = @splat(std.math.maxInt(i96));
    var lane_last: [lane_count]i96 = @splat(0);
    var callback_ns: u64 = 0;
    for (texts, 0..) |_, job_index| {
        const job = worker.parallel_state.?.jobs.items[job_index];
        const timing = callback_timings[job_index];
        const elapsed_ns: u64 = @intCast(timing.end_ns - timing.start_ns);
        callback_ns += elapsed_ns;
        lane_work[job.lane_index] += elapsed_ns;
        lane_first[job.lane_index] = @min(lane_first[job.lane_index], timing.start_ns);
        lane_last[job.lane_index] = @max(lane_last[job.lane_index], timing.end_ns);
    }
    var first_start: i96 = std.math.maxInt(i96);
    var last_finish: i96 = 0;
    var longest_lane_ns: u64 = 0;
    var shortest_lane_ns: u64 = std.math.maxInt(u64);
    for (0..lane_count) |lane_index| {
        if (lane_first[lane_index] == std.math.maxInt(i96)) continue;
        first_start = @min(first_start, lane_first[lane_index]);
        last_finish = @max(last_finish, lane_last[lane_index]);
        longest_lane_ns = @max(longest_lane_ns, lane_work[lane_index]);
        shortest_lane_ns = @min(shortest_lane_ns, lane_work[lane_index]);
    }
    const replay_copy_ns = if (replay)
        try replayOrderedCopy(io, worker)
    else
        0;
    return .{
        .total_ns = total_ns,
        .pool_ns = pool_ns,
        .callback_ns = callback_ns,
        .callback_span_ns = @intCast(last_finish - first_start),
        .longest_lane_ns = longest_lane_ns,
        .shortest_lane_ns = shortest_lane_ns,
        .finish = finish,
        .replay_copy_ns = replay_copy_ns,
    };
}

fn prepareJobs(worker: *zztok.Worker, texts: []const zztok.parallel.BatchText) !void {
    const state = worker.parallel_state.?;
    state.jobs.clearRetainingCapacity();
    for (state.lanes) |*lane| lane.ids.clearRetainingCapacity();
    try state.jobs.ensureTotalCapacity(worker.gpa, texts.len);
    for (texts, 0..) |_, text_index| {
        state.jobs.appendAssumeCapacity(.{
            .piece_start = text_index,
            .piece_end = text_index + 1,
        });
    }
}

fn poolBatchCallback(raw: *anyopaque, lane_index: usize, job_index: usize) void {
    const context: *PoolContext = @ptrCast(@alignCast(raw));
    const timing = &context.timings[job_index];
    timing.start_ns = clockNs(context.io);
    defer timing.end_ns = clockNs(context.io);
    const worker = context.worker;
    const state = worker.parallel_state.?;
    const job = &state.jobs.items[job_index];
    const lane = &state.lanes[lane_index];
    job.lane_index = lane_index;
    job.id_start = lane.ids.items.len;
    job.id_count = 0;
    zztok.encode.encodeAppend(
        &lane.worker,
        zztok.parallel.batchTextBytes(context.texts[job.piece_start]),
        &lane.ids,
        true,
    ) catch |err| {
        job.failure = err;
        return;
    };
    job.id_count = lane.ids.items.len - job.id_start;
}

fn finishJobsTimed(
    io: std.Io,
    worker: *zztok.Worker,
    target_ids: *std.ArrayList(u32),
) !FinishTiming {
    const state = worker.parallel_state.?;
    var result: FinishTiming = .{};
    const prefix_started = clockNs(io);
    var required: usize = 0;
    for (state.jobs.items) |*job| {
        if (job.failure) |failure| return failure;
        job.output_offset = required;
        required = std.math.add(usize, required, job.id_count) catch {
            return error.Unsupported;
        };
    }
    result.prefix_ns = @intCast(clockNs(io) - prefix_started);
    const capacity_before = target_ids.capacity;
    const growth_started = clockNs(io);
    try target_ids.ensureTotalCapacity(worker.gpa, required);
    result.growth_ns = @intCast(clockNs(io) - growth_started);
    result.growth_bytes = (target_ids.capacity - capacity_before) * @sizeOf(u32);
    target_ids.items.len = required;
    result.copy_ns = try orderedCopyTimed(io, worker, target_ids);
    result.id_count = required;
    return result;
}

fn orderedCopyTimed(
    io: std.Io,
    worker: *zztok.Worker,
    target_ids: *std.ArrayList(u32),
) !u64 {
    const started = clockNs(io);
    copyJobs(worker, target_ids);
    const elapsed_ns: u64 = @intCast(clockNs(io) - started);
    std.mem.doNotOptimizeAway(target_ids.items);
    return elapsed_ns;
}

fn copyJobs(worker: *zztok.Worker, target_ids: *std.ArrayList(u32)) void {
    const state = worker.parallel_state.?;
    for (state.jobs.items) |job| {
        const lane = &state.lanes[job.lane_index];
        const source = lane.ids.items[job.id_start..][0..job.id_count];
        const target = target_ids.items[job.output_offset..][0..job.id_count];
        @memcpy(target, source);
    }
}

fn replayOrderedCopy(io: std.Io, worker: *zztok.Worker) !u64 {
    var samples: [replay_count]u64 = undefined;
    for (0..replay_count) |replay_index| {
        samples[replay_index] = try orderedCopyTimed(io, worker, &worker.batch_ids_scratch);
    }
    return medianU64(&samples);
}

fn printFinishBreakdown(samples: []const NativeSample) void {
    const prefix = medianNestedField(samples, "prefix_ns");
    const growth = medianNestedField(samples, "growth_ns");
    const copy = medianNestedField(samples, "copy_ns");
    const replay = medianField(samples, "replay_copy_ns");
    const growth_bytes = medianNestedField(samples, "growth_bytes");
    const id_count = medianNestedField(samples, "id_count");
    std.debug.print("\n[5] finishJobs on the same populated 132-job batches\n", .{});
    std.debug.print(
        "prefix={d:.3}ms capacity_growth={d:.3}ms ordered_copy={d:.3}ms " ++
            "finish_total={d:.3}ms\n",
        .{
            nanosecondsToMs(prefix),
            nanosecondsToMs(growth),
            nanosecondsToMs(copy),
            nanosecondsToMs(prefix + growth + copy),
        },
    );
    std.debug.print(
        "ids={d} id_bytes={d} new_capacity_bytes={d}; warm populated-buffer " ++
            "drain replay={d:.3}ms ({d:.1}MiB/s copied)\n",
        .{
            id_count,
            id_count * @sizeOf(u32),
            growth_bytes,
            nanosecondsToMs(replay),
            ratio(id_count * @sizeOf(u32), replay) * 1e9 / (1024.0 * 1024.0),
        },
    );
}

fn runLifecycle(
    io: std.Io,
    model_source: []const u8,
    model: *const zztok.Model,
    corpus: Corpus,
    run_count: usize,
) !void {
    const output = try allocator.alloc(u32, corpus.byte_count);
    defer allocator.free(output);
    var samples: [runs_max]LifecycleSample = undefined;
    for (0..run_count) |run_index| {
        var sample: LifecycleSample = undefined;
        var started = clockNs(io);
        const extra_model = try zztok.compile.compileFromJson(allocator, model_source);
        sample.model_create_ns = @intCast(clockNs(io) - started);
        started = clockNs(io);
        extra_model.deinit();
        sample.model_destroy_ns = @intCast(clockNs(io) - started);

        started = clockNs(io);
        var worker = try zztok.Worker.initWithAllocator(model, allocator, .{
            .cache_capacity = 4096,
            .backend = .scalar,
        });
        sample.worker_create_ns = @intCast(clockNs(io) - started);
        var worker_live = true;
        defer if (worker_live) worker.deinit();
        started = clockNs(io);
        try worker.setThreads(lane_count);
        sample.set_threads_ns = @intCast(clockNs(io) - started);
        started = clockNs(io);
        const first_count = try encodePublicBatch(&worker, corpus.measured, output);
        sample.first_batch_ns = @intCast(clockNs(io) - started);
        try std.testing.expectEqualSlices(u32, corpus.expected_ids, output[0..first_count]);
        started = clockNs(io);
        const second_count = try encodePublicBatch(&worker, corpus.measured, output);
        sample.second_batch_ns = @intCast(clockNs(io) - started);
        try std.testing.expectEqualSlices(u32, corpus.expected_ids, output[0..second_count]);
        started = clockNs(io);
        worker.reset();
        sample.reset_ns = @intCast(clockNs(io) - started);
        started = clockNs(io);
        worker.deinit();
        sample.destroy_ns = @intCast(clockNs(io) - started);
        worker_live = false;
        samples[run_index] = sample;
    }
    const active = samples[0..run_count];
    const first_ns = medianField(active, "first_batch_ns");
    const second_ns = medianField(active, "second_batch_ns");
    std.debug.print("\n[3] lifecycle, fresh instance per repetition\n", .{});
    std.debug.print(
        "model_compile={d:.3}ms model_destroy={d:.3}ms worker_create={d:.3}ms " ++
            "set_threads(8)={d:.3}ms\n",
        .{
            nanosecondsToMs(medianField(active, "model_create_ns")),
            nanosecondsToMs(medianField(active, "model_destroy_ns")),
            nanosecondsToMs(medianField(active, "worker_create_ns")),
            nanosecondsToMs(medianField(active, "set_threads_ns")),
        },
    );
    std.debug.print(
        "first_batch={d:.3}ms ({d:.3}MB/s) second_same_batch={d:.3}ms " ++
            "({d:.3}MB/s) reset={d:.3}ms worker_destroy={d:.3}ms\n",
        .{
            nanosecondsToMs(first_ns),
            throughput(corpus.byte_count, first_ns),
            nanosecondsToMs(second_ns),
            throughput(corpus.byte_count, second_ns),
            nanosecondsToMs(medianField(active, "reset_ns")),
            nanosecondsToMs(medianField(active, "destroy_ns")),
        },
    );
}

fn runCacheSweep(
    io: std.Io,
    model: *const zztok.Model,
    corpus: Corpus,
    run_count: usize,
) !void {
    const capacities = [_]usize{ 0, 256, 1024, 4096 };
    var samples: [capacities.len][runs_max]PublicSample = undefined;
    for (0..run_count) |run_index| {
        for (0..capacities.len) |order_index| {
            const capacity_index = (order_index + run_index) % capacities.len;
            const capacity = capacities[capacity_index];
            samples[capacity_index][run_index] = try runPublicBatchSample(
                io,
                model,
                corpus,
                capacity,
            );
        }
    }
    std.debug.print("\n[4] native 8-thread batch cache sweep (fresh worker + disjoint warm)\n", .{});
    for (capacities, 0..) |capacity, capacity_index| {
        var throughput_samples: [runs_max]f64 = undefined;
        var elapsed_samples: [runs_max]u64 = undefined;
        for (0..run_count) |run_index| {
            const sample = samples[capacity_index][run_index];
            throughput_samples[run_index] = throughput(corpus.byte_count, sample.elapsed_ns);
            elapsed_samples[run_index] = sample.elapsed_ns;
        }
        std.sort.pdq(f64, throughput_samples[0..run_count], {}, comptime std.sort.asc(f64));
        std.debug.print(
            "cache={d:4} elapsed={d:.3}ms MB/s median={d:.3} min={d:.3} max={d:.3}\n",
            .{
                capacity,
                nanosecondsToMs(medianU64(elapsed_samples[0..run_count])),
                throughput_samples[run_count / 2],
                throughput_samples[0],
                throughput_samples[run_count - 1],
            },
        );
    }
}

fn runPublicBatchSample(
    io: std.Io,
    model: *const zztok.Model,
    corpus: Corpus,
    cache_capacity: usize,
) !PublicSample {
    const output = try allocator.alloc(u32, corpus.byte_count);
    defer allocator.free(output);
    const warm_output = try allocator.alloc(u32, batchByteCount(corpus.warm));
    defer allocator.free(warm_output);
    var worker = try zztok.Worker.initWithAllocator(model, allocator, .{
        .cache_capacity = cache_capacity,
        .backend = .scalar,
        .thread_count = lane_count,
    });
    defer worker.deinit();
    _ = try encodePublicBatch(&worker, corpus.warm, warm_output);
    const started = clockNs(io);
    const id_count = try encodePublicBatch(&worker, corpus.measured, output);
    const elapsed_ns: u64 = @intCast(clockNs(io) - started);
    try std.testing.expectEqualSlices(u32, corpus.expected_ids, output[0..id_count]);
    return .{ .elapsed_ns = elapsed_ns, .id_count = id_count };
}

fn encodePublicBatch(
    worker: *zztok.Worker,
    texts: []const zztok.parallel.BatchText,
    output: []u32,
) !usize {
    return switch (try worker.encodeBatchSlice(texts, output)) {
        .ok => |count| count,
        .space_left => return error.OutputTooSmall,
    };
}

fn batchByteCount(texts: []const zztok.parallel.BatchText) usize {
    var byte_count: usize = 0;
    for (texts) |text| byte_count += text.len;
    return byte_count;
}

fn threadCpuTimeNs() !u64 {
    var timespec: std.posix.timespec = undefined;
    switch (std.posix.errno(std.posix.system.clock_gettime(.THREAD_CPUTIME_ID, &timespec))) {
        .SUCCESS => {},
        else => return error.CpuClockUnavailable,
    }
    const total_ns = @as(i128, timespec.sec) * std.time.ns_per_s + timespec.nsec;
    return @intCast(total_ns);
}

fn clockNs(io: std.Io) i96 {
    return std.Io.Clock.awake.now(io).nanoseconds;
}

fn clockCostNs(io: std.Io) !f64 {
    const sample_count: usize = 10000;
    const started = clockNs(io);
    var latest = started;
    for (0..sample_count) |_| latest = clockNs(io);
    std.mem.doNotOptimizeAway(latest);
    const elapsed_ns = clockNs(io) - started;
    if (elapsed_ns <= 0) return error.ClockUnavailable;
    return @as(f64, @floatFromInt(elapsed_ns)) /
        @as(f64, @floatFromInt(sample_count + 1));
}

fn medianField(samples: anytype, comptime field_name: []const u8) u64 {
    var values: [runs_max]u64 = undefined;
    for (samples, 0..) |sample, sample_index| {
        values[sample_index] = @intCast(@field(sample, field_name));
    }
    return medianU64(values[0..samples.len]);
}

fn medianLaneField(
    samples: []const IndependentSample,
    lane_index: usize,
    comptime field_name: []const u8,
) u64 {
    var values: [runs_max]u64 = undefined;
    for (samples, 0..) |sample, sample_index| {
        values[sample_index] = @intCast(@field(sample.lanes[lane_index], field_name));
    }
    return medianU64(values[0..samples.len]);
}

fn medianNestedField(samples: []const NativeSample, comptime field_name: []const u8) u64 {
    var values: [runs_max]u64 = undefined;
    for (samples, 0..) |sample, sample_index| {
        values[sample_index] = @intCast(@field(sample.finish, field_name));
    }
    return medianU64(values[0..samples.len]);
}

fn medianU64(values: []u64) u64 {
    std.debug.assert(values.len > 0);
    std.sort.pdq(u64, values, {}, comptime std.sort.asc(u64));
    return values[values.len / 2];
}

fn throughput(byte_count: usize, elapsed_ns: u64) f64 {
    return @as(f64, @floatFromInt(byte_count)) * 1e9 /
        @as(f64, @floatFromInt(elapsed_ns)) / 1e6;
}

fn nanosecondsToMs(elapsed_ns: u64) f64 {
    return @as(f64, @floatFromInt(elapsed_ns)) / 1e6;
}

fn ratio(numerator: anytype, denominator: anytype) f64 {
    return @as(f64, @floatFromInt(numerator)) / @as(f64, @floatFromInt(denominator));
}
