// Interleaved production/filtered-matcher throughput and stage timings for T5.
// Run from the repository root:
//   zig run -OReleaseFast --dep zztok -Mroot=tools/bench_unigram.zig -Mzztok=src/root.zig
const std = @import("std");
const zztok = @import("zztok");

const runs_max: usize = 15;
const model_path = "vendor/tokbench/data/models/t5-base/tokenizer.json";

const Corpus = struct {
    name: []const u8,
    path: []const u8,
};

const corpora = [_]Corpus{
    .{ .name = "english", .path = "fixtures/english.txt" },
    .{ .name = "chinese", .path = "fixtures/chinese.txt" },
    .{ .name = "math-latex", .path = "fixtures/math-latex.txt" },
};

const Options = struct {
    run_count: usize = 5,
    corpus_filter: ?[]const u8 = null,
};

const Stage = enum {
    validation,
    added_scan,
    normalize,
    pretokenize,
    viterbi,
    total,
};

const Profile = struct {
    elapsed_ns: [6]u64 = @splat(0),
    normalized_bytes: usize = 0,
    pretoken_count: usize = 0,
};

const AddedMatch = struct {
    id: u32,
    end: usize,
};

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("bench_unigram: {s}\n", .{@errorName(err)});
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

    var tokens: [103]zztok.AddedToken = undefined;
    for (0..3) |id| {
        tokens[id] = .{
            .id = @intCast(id),
            .content = model.vocabulary.string(@intCast(id)),
            .special = true,
        };
    }
    for (0..100) |index| {
        const id: u32 = @intCast(32000 + index);
        tokens[index + 3] = .{
            .id = id,
            .content = model.vocabulary.string(id),
            .special = true,
        };
    }
    std.sort.pdq(zztok.AddedToken, &tokens, {}, tokenLessThan);
    var matcher = try zztok.added.Matcher.init(gpa, &tokens);
    defer matcher.deinit(gpa);

    std.debug.print("unigram model={s} runs={d}\n", .{ model_path, options.run_count });
    for (corpora) |corpus| {
        if (options.corpus_filter) |name| {
            if (!std.mem.eql(u8, name, corpus.name)) continue;
        }
        try benchmarkCorpus(gpa, io, &model, &matcher, corpus, options.run_count);
    }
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
            options.corpus_filter = args[index];
            index += 1;
            continue;
        }
        return error.InvalidArguments;
    }
    return options;
}

fn tokenLessThan(_: void, left: zztok.AddedToken, right: zztok.AddedToken) bool {
    if (left.content.len != right.content.len) {
        return left.content.len > right.content.len;
    }
    const order = std.mem.order(u8, left.content, right.content);
    if (order != .eq) return order == .lt;
    return left.id < right.id;
}

fn addedIdAt(index: usize) u32 {
    std.debug.assert(index < 103);
    if (index < 3) return @intCast(index);
    return @intCast(32000 + index - 3);
}

fn matchProductionAt(
    model: *const zztok.unigram.Model,
    text: []const u8,
    index: usize,
) ?AddedMatch {
    std.debug.assert(index < text.len);
    if (text[index] != '<') return null;
    var best: ?AddedMatch = null;
    for (0..103) |added_index| {
        const id = addedIdAt(added_index);
        const content = model.vocabulary.string(id);
        if (content.len > text.len - index) continue;
        if (!std.mem.eql(u8, content, text[index..][0..content.len])) continue;
        if (best) |current| {
            if (content.len + index <= current.end) continue;
        }
        best = .{ .id = id, .end = index + content.len };
    }
    return best;
}

fn productionMatchCount(model: *const zztok.unigram.Model, text: []const u8) usize {
    var match_count: usize = 0;
    var index: usize = 0;
    while (index < text.len) {
        if (matchProductionAt(model, text, index)) |match| {
            match_count += 1;
            index = match.end;
        } else {
            index += 1;
        }
    }
    return match_count;
}

fn encodeGapProfiled(
    model: *const zztok.unigram.Model,
    gap: []const u8,
    io: std.Io,
    out: *std.ArrayList(u32),
    profile: *Profile,
) !void {
    const allocator = model.allocator;
    var normalized: std.ArrayList(u8) = .empty;
    defer normalized.deinit(allocator);
    var pretoken_bytes: std.ArrayList(u8) = .empty;
    defer pretoken_bytes.deinit(allocator);
    var pretokens: std.ArrayList(zztok.sentencepiece.pre_tokenizer.Range) = .empty;
    defer pretokens.deinit(allocator);

    var started = std.Io.Clock.awake.now(io).nanoseconds;
    try model.chars_map.normalize(allocator, gap, &normalized);
    record(io, profile, .normalize, started);
    started = std.Io.Clock.awake.now(io).nanoseconds;
    try zztok.sentencepiece.pre_tokenizer.split(
        allocator,
        normalized.items,
        &pretoken_bytes,
        &pretokens,
    );
    record(io, profile, .pretokenize, started);
    started = std.Io.Clock.awake.now(io).nanoseconds;
    for (pretokens.items) |range| {
        try model.vocabulary.encode(
            allocator,
            pretoken_bytes.items[range.start..range.end],
            out,
        );
    }
    record(io, profile, .viterbi, started);
    profile.normalized_bytes = normalized.items.len;
    profile.pretoken_count = pretokens.items.len;
}

fn profileOnce(
    model: *const zztok.unigram.Model,
    matcher: *const zztok.added.Matcher,
    text: []const u8,
    use_filter: bool,
    io: std.Io,
    events: *std.ArrayList(zztok.added.Event),
    out: *std.ArrayList(u32),
) !Profile {
    var profile: Profile = .{};
    const total_started = std.Io.Clock.awake.now(io).nanoseconds;
    var started = std.Io.Clock.awake.now(io).nanoseconds;
    if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;
    record(io, &profile, .validation, started);

    started = std.Io.Clock.awake.now(io).nanoseconds;
    if (use_filter) {
        events.clearRetainingCapacity();
        try matcher.scan(model.allocator, text, events);
        if (events.items.len != 0) return error.ProfileHasAddedTokens;
    } else {
        if (productionMatchCount(model, text) != 0) return error.ProfileHasAddedTokens;
    }
    record(io, &profile, .added_scan, started);
    try encodeGapProfiled(model, text, io, out, &profile);
    record(io, &profile, .total, total_started);
    return profile;
}

fn benchmarkCorpus(
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *zztok.unigram.Model,
    matcher: *const zztok.added.Matcher,
    corpus: Corpus,
    run_count: usize,
) !void {
    const text = try std.Io.Dir.cwd().readFileAlloc(
        io,
        corpus.path,
        gpa,
        .limited(8 * 1024 * 1024),
    );
    defer gpa.free(text);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    var events: std.ArrayList(zztok.added.Event) = .empty;
    defer events.deinit(gpa);

    configureVariant(model, 0);
    try zztok.unigram.encode(model, text, &ids);
    const expected = try gpa.dupe(u32, ids.items);
    defer gpa.free(expected);
    ids.clearRetainingCapacity();
    configureVariant(model, 4);
    try zztok.unigram.encode(model, text, &ids);
    try std.testing.expectEqualSlices(u32, expected, ids.items);

    const variant_names = [_][]const u8{
        "legacy",
        "root",
        "root+reverse",
        "stack+root+reverse",
        "filtered",
    };
    var throughputs: [variant_names.len][runs_max]f64 = undefined;
    for (0..run_count) |run_index| {
        for (0..variant_names.len) |order_index| {
            const variant = (order_index + run_index) % variant_names.len;
            configureVariant(model, variant);
            ids.clearRetainingCapacity();
            const started = std.Io.Clock.awake.now(io).nanoseconds;
            try zztok.unigram.encode(model, text, &ids);
            const elapsed_ns = std.Io.Clock.awake.now(io).nanoseconds - started;
            if (elapsed_ns <= 0) return error.ClockUnavailable;
            try std.testing.expectEqualSlices(u32, expected, ids.items);
            const seconds = @as(f64, @floatFromInt(elapsed_ns)) / std.time.ns_per_s;
            throughputs[variant][run_index] =
                @as(f64, @floatFromInt(text.len)) / seconds / 1e6;
        }
    }
    for (variant_names, 0..) |name, variant| {
        printThroughput(corpus.name, name, throughputs[variant][0..run_count]);
    }

    var profiles: [variant_names.len][runs_max]Profile = undefined;
    for (0..run_count) |run_index| {
        for (0..variant_names.len) |variant| {
            configureVariant(model, variant);
            ids.clearRetainingCapacity();
            profiles[variant][run_index] = try profileOnce(
                model,
                matcher,
                text,
                variant == 4,
                io,
                &events,
                &ids,
            );
            try std.testing.expectEqualSlices(u32, expected, ids.items);
        }
    }
    for (variant_names, 0..) |name, variant| {
        printProfile(corpus.name, name, profiles[variant][0..run_count]);
    }
}

fn configureVariant(model: *zztok.unigram.Model, variant: usize) void {
    std.debug.assert(variant < 5);
    model.vocabulary.use_small_word_scratch = variant >= 3;
    model.vocabulary.use_root_index = variant >= 1;
    model.vocabulary.use_reverse_emit = variant >= 2;
    model.use_added_first_byte_skip = variant >= 4;
}

fn record(io: std.Io, profile: *Profile, stage: Stage, started_ns: i128) void {
    const elapsed_ns = std.Io.Clock.awake.now(io).nanoseconds - started_ns;
    std.debug.assert(elapsed_ns >= 0);
    profile.elapsed_ns[@backingInt(stage)] += @intCast(elapsed_ns);
}

fn printThroughput(name: []const u8, variant: []const u8, samples: []f64) void {
    std.sort.pdq(f64, samples, {}, comptime std.sort.asc(f64));
    std.debug.print(
        "{s} {s}: median={d:.3} MB/s min={d:.3} max={d:.3} runs=",
        .{ name, variant, samples[samples.len / 2], samples[0], samples[samples.len - 1] },
    );
    for (samples) |sample| std.debug.print("{d:.3},", .{sample});
    std.debug.print("\n", .{});
}

fn printProfile(name: []const u8, variant: []const u8, profiles: []Profile) void {
    std.debug.print(
        "{s} {s} stages: normalized={d} pretokens={d}\n",
        .{ name, variant, profiles[0].normalized_bytes, profiles[0].pretoken_count },
    );
    inline for (std.meta.tags(Stage)) |stage| {
        const elapsed_ns = medianStage(profiles, stage);
        const total_ns = medianStage(profiles, .total);
        const percentage = if (total_ns == 0)
            0.0
        else
            100.0 * @as(f64, @floatFromInt(elapsed_ns)) /
                @as(f64, @floatFromInt(total_ns));
        std.debug.print(
            "  {s:12} {d:9.3} ms {d:6.2}%\n",
            .{ @tagName(stage), toMs(elapsed_ns), percentage },
        );
    }
}

fn medianStage(profiles: []Profile, stage: Stage) u64 {
    var values: [runs_max]u64 = undefined;
    for (profiles, 0..) |profile, index| values[index] = profile.elapsed_ns[@backingInt(stage)];
    const measured = values[0..profiles.len];
    std.sort.pdq(u64, measured, {}, comptime std.sort.asc(u64));
    return measured[measured.len / 2];
}

fn toMs(elapsed_ns: u64) f64 {
    return @as(f64, @floatFromInt(elapsed_ns)) / std.time.ns_per_ms;
}
