// Compares the original two-pass decoder with the current decodeSlice on the
// same engine-produced ids. Run from the repository root:
//   zig run -OReleaseFast --dep zztok -Mroot=tools/bench_decode.zig -Mzztok=src/root.zig
const std = @import("std");
const zztok = @import("zztok");

const runs_default: usize = 5;
const runs_max: usize = 15;
const chunk_bytes: usize = 10 * 1024;
const chunks_max: usize = 100;
const adapter_bytes_per_id: usize = 8;
const adapter_capacity_slack: usize = 64;
const model_path = "models/qwen35-4b/tokenizer.json";

const CorpusSpec = struct {
    name: []const u8,
    path: []const u8,
};

const corpus_specs = [_]CorpusSpec{
    .{ .name = "english", .path = "fixtures/english.txt" },
    .{ .name = "chinese", .path = "fixtures/chinese.txt" },
    .{ .name = "math-latex", .path = "fixtures/math-latex.txt" },
};

const Algorithm = enum {
    before,
    after,
};

const Options = struct {
    run_count: usize = runs_default,
    corpus_filter: ?[]const u8 = null,
    before_only: bool = false,
    after_only: bool = false,
};

const Chunk = struct {
    ids: []u32,
};

const Corpus = struct {
    chunks: std.ArrayList(Chunk) = .empty,
    id_count: usize = 0,
    byte_count: usize = 0,
    output_capacity: usize = 0,
    adapter_space_left: usize = 0,

    fn deinit(self: *Corpus, gpa: std.mem.Allocator) void {
        for (self.chunks.items) |chunk| gpa.free(chunk.ids);
        self.chunks.deinit(gpa);
        self.* = undefined;
    }
};

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("bench_decode: {s}\n", .{@errorName(err)});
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
    const model = try zztok.compile.compileFromJson(gpa, source);
    defer model.deinit();

    var worker = try zztok.Worker.init(model, .{ .cache_capacity = 4096 });
    defer worker.deinit();
    std.debug.print(
        "decode model={s} chunks<={d} chunk_bytes={d} interleaved_runs={d}\n",
        .{ model_path, chunks_max, chunk_bytes, options.run_count },
    );
    for (corpus_specs) |spec| {
        if (options.corpus_filter) |name| {
            if (!std.mem.eql(u8, name, spec.name)) continue;
        }
        try benchmarkCorpus(gpa, io, model, &worker, spec, options);
    }
}

fn parseOptions(init: std.process.Init) !Options {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var options: Options = .{};
    var argument_index: usize = 1;
    while (argument_index < args.len) {
        const argument = args[argument_index];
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
        if (std.mem.eql(u8, argument, "--corpus")) {
            argument_index += 1;
            if (argument_index >= args.len) return error.InvalidArguments;
            options.corpus_filter = args[argument_index];
            argument_index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--before")) {
            options.before_only = true;
            argument_index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--after")) {
            options.after_only = true;
            argument_index += 1;
            continue;
        }
        return error.InvalidArguments;
    }
    if (options.before_only and options.after_only) return error.InvalidArguments;
    if (options.corpus_filter) |name| {
        var found = false;
        for (corpus_specs) |spec| {
            if (std.mem.eql(u8, name, spec.name)) found = true;
        }
        if (!found) return error.InvalidArguments;
    }
    return options;
}

fn benchmarkCorpus(
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *const zztok.Model,
    worker: *zztok.Worker,
    spec: CorpusSpec,
    options: Options,
) !void {
    const text = try std.Io.Dir.cwd().readFileAlloc(
        io,
        spec.path,
        gpa,
        .limited(8 * 1024 * 1024),
    );
    defer gpa.free(text);
    var corpus = try referenceChunks(gpa, model, worker, text);
    defer corpus.deinit(gpa);
    if (corpus.chunks.items.len == 0) return error.EmptyCorpus;

    const output = try gpa.alloc(u8, corpus.output_capacity);
    defer gpa.free(output);
    const expected = try gpa.alloc(u8, corpus.output_capacity);
    defer gpa.free(expected);
    for (corpus.chunks.items) |chunk| {
        const before_count = try decodeBefore(model, chunk.ids, expected);
        const after_count = try decodeAfter(model, chunk.ids, output);
        try std.testing.expectEqual(before_count, after_count);
        try std.testing.expectEqualSlices(
            u8,
            expected[0..before_count],
            output[0..after_count],
        );
    }

    var elapsed_ns: [2][runs_max]u64 = undefined;
    for (0..options.run_count) |run_index| {
        for (0..2) |order_index| {
            const algorithm_index = (order_index + run_index) % 2;
            const algorithm: Algorithm = @fromBackingInt(@as(u1, @intCast(algorithm_index)));
            elapsed_ns[algorithm_index][run_index] = switch (algorithm) {
                .before => try measure(.before, io, model, &corpus, output),
                .after => try measure(.after, io, model, &corpus, output),
            };
        }
    }

    std.debug.print(
        "{s}: bytes={d} ids={d} chunks={d} adapter_{d}x_space_left={d}\n",
        .{
            spec.name,
            corpus.byte_count,
            corpus.id_count,
            corpus.chunks.items.len,
            adapter_bytes_per_id,
            corpus.adapter_space_left,
        },
    );
    if (!options.after_only) {
        printResult(
            spec.name,
            "before",
            &corpus,
            elapsed_ns[@backingInt(Algorithm.before)][0..options.run_count],
        );
    }
    if (!options.before_only) {
        printResult(
            spec.name,
            "after",
            &corpus,
            elapsed_ns[@backingInt(Algorithm.after)][0..options.run_count],
        );
    }
}

fn referenceChunks(
    gpa: std.mem.Allocator,
    model: *const zztok.Model,
    worker: *zztok.Worker,
    text: []const u8,
) !Corpus {
    var corpus: Corpus = .{};
    errdefer corpus.deinit(gpa);
    const encode_output = try gpa.alloc(u32, chunk_bytes + 4);
    defer gpa.free(encode_output);

    var source_offset: usize = 0;
    while (source_offset < text.len and corpus.chunks.items.len < chunks_max) {
        var source_end = @min(source_offset + chunk_bytes, text.len);
        while (source_end < text.len and (text[source_end] & 0xc0) == 0x80) {
            source_end += 1;
        }
        const source = text[source_offset..source_end];
        const id_count = switch (try worker.encodeSlice(source, encode_output)) {
            .ok => |count| count,
            .space_left => return error.OutputTooSmall,
        };
        const ids = try gpa.dupe(u32, encode_output[0..id_count]);
        errdefer gpa.free(ids);
        const decoded_bytes = try zztok.decode.countDecodeBytes(model, ids);
        try corpus.chunks.append(gpa, .{ .ids = ids });
        corpus.id_count += id_count;
        corpus.byte_count += decoded_bytes;
        corpus.output_capacity = @max(corpus.output_capacity, decoded_bytes);
        const adapter_capacity = id_count * adapter_bytes_per_id + adapter_capacity_slack;
        if (decoded_bytes > adapter_capacity) corpus.adapter_space_left += 1;
        source_offset = source_end;
    }
    return corpus;
}

fn decodeBefore(model: *const zztok.Model, ids: []const u32, out: []u8) !usize {
    const required_bytes = try zztok.decode.countDecodeBytes(model, ids);
    if (required_bytes > out.len) return error.OutputTooSmall;

    var target_offset: usize = 0;
    for (ids) |id| {
        const bytes = if (id < model.vocab_len)
            model.vocabString(id)
        else if (model.addedById(id)) |added|
            added.content
        else
            return error.InvalidId;
        @memcpy(out[target_offset..][0..bytes.len], bytes);
        target_offset += bytes.len;
    }
    std.debug.assert(target_offset == required_bytes);
    return target_offset;
}

fn decodeAfter(model: *const zztok.Model, ids: []const u32, out: []u8) !usize {
    return switch (try zztok.decode.decodeSlice(model, ids, out)) {
        .ok => |written| written,
        .space_left => error.OutputTooSmall,
    };
}

fn measure(
    comptime algorithm: Algorithm,
    io: std.Io,
    model: *const zztok.Model,
    corpus: *const Corpus,
    output: []u8,
) !u64 {
    const started = std.Io.Clock.awake.now(io).nanoseconds;
    for (corpus.chunks.items) |chunk| {
        const written = switch (algorithm) {
            .before => try decodeBefore(model, chunk.ids, output),
            .after => try decodeAfter(model, chunk.ids, output),
        };
        std.mem.doNotOptimizeAway(output[0..written]);
    }
    const elapsed_ns = std.Io.Clock.awake.now(io).nanoseconds - started;
    if (elapsed_ns <= 0) return error.ClockUnavailable;
    return @intCast(elapsed_ns);
}

fn printResult(
    corpus_name: []const u8,
    algorithm_name: []const u8,
    corpus: *const Corpus,
    elapsed_ns: []u64,
) void {
    std.sort.pdq(u64, elapsed_ns, {}, comptime std.sort.asc(u64));
    const median_ns = elapsed_ns[elapsed_ns.len / 2];
    const median_mbps = throughput(corpus.byte_count, median_ns);
    const minimum_mbps = throughput(corpus.byte_count, elapsed_ns[elapsed_ns.len - 1]);
    const maximum_mbps = throughput(corpus.byte_count, elapsed_ns[0]);
    std.debug.print(
        "{s} {s}: median={d:.2} MiB/s min={d:.2} max={d:.2} " ++
            "ns/token={d:.3} runs_ns=",
        .{
            corpus_name,
            algorithm_name,
            median_mbps,
            minimum_mbps,
            maximum_mbps,
            nanosecondsPerToken(corpus.id_count, median_ns),
        },
    );
    for (elapsed_ns) |sample| std.debug.print("{d},", .{sample});
    std.debug.print("\n", .{});
}

fn throughput(byte_count: usize, elapsed_ns: u64) f64 {
    const bytes = @as(f64, @floatFromInt(byte_count));
    const seconds = @as(f64, @floatFromInt(elapsed_ns)) / std.time.ns_per_s;
    return bytes / (1024.0 * 1024.0) / seconds;
}

fn nanosecondsPerToken(id_count: usize, elapsed_ns: u64) f64 {
    return @as(f64, @floatFromInt(elapsed_ns)) / @as(f64, @floatFromInt(id_count));
}
