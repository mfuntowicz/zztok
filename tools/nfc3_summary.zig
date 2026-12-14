// Reproduce N3 paired ratios and bootstrap summaries without Python.
//   zig run tools/nfc3_summary.zig -- nfc3-results.jsonl nfc3-summary.json

const std = @import("std");

const Allocator = std.mem.Allocator;
const bootstrap_count = 10000;
const bootstrap_seed = 20261214;
const variant_order = [_][]const u8{
    "R",
    "S_N2",
    "N3a_no_probe",
    "N3a_replay",
    "N3a",
    "N3b",
};

const Record = struct {
    trial_pair: u32,
    corpus: []const u8,
    variant: []const u8,
    raw_bytes: u64,
    output_ids: u64,
    elapsed_ns: u64,
    replayed_bytes: u64,
    reclassified_bytes: u64,
    repair_bytes: u64,
};

const Cell = struct {
    corpus: []const u8,
    variant: []const u8,
    ratios: []f64,
    median_ratio: f64,
    ratio_ci: [2]f64,
    variant_mbps: f64,
    baseline_mbps: f64,
    variant_mids: f64,
    baseline_mids: f64,
    replay_ratio: f64,
    reclassify_ratio: f64,
    repair_ratio: f64,
};

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("nfc3_summary: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn run(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const input_path = if (args.len > 1) args[1] else "nfc3-results.jsonl";
    const output_path = if (args.len > 2) args[2] else "nfc3-summary.json";
    const input = try std.Io.Dir.cwd().readFileAlloc(
        io,
        input_path,
        gpa,
        .limited(64 * 1024 * 1024),
    );
    defer gpa.free(input);

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const allocator = arena.allocator();
    var records: std.ArrayList(Record) = .empty;
    var corpora: std.ArrayList([]const u8) = .empty;
    var trials: std.ArrayList(u32) = .empty;
    var lines = std.mem.splitScalar(u8, input, '\n');
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, line, .{});
        defer parsed.deinit();
        const object = parsed.value.object;
        if (!object.get("parity").?.bool) return error.ParityFailure;
        const record: Record = .{
            .trial_pair = @intCast(try jsonInt(object, "trial_pair")),
            .corpus = try allocator.dupe(u8, object.get("corpus").?.string),
            .variant = try allocator.dupe(u8, object.get("variant").?.string),
            .raw_bytes = try jsonInt(object, "raw_bytes"),
            .output_ids = try jsonInt(object, "output_ids"),
            .elapsed_ns = try jsonInt(object, "elapsed_ns"),
            .replayed_bytes = try jsonInt(object, "replayed_bytes"),
            .reclassified_bytes = try jsonInt(object, "bytes_reclassified"),
            .repair_bytes = try jsonInt(object, "repair_interval_bytes"),
        };
        try records.append(allocator, record);
        if (!containsString(corpora.items, record.corpus)) {
            try corpora.append(allocator, record.corpus);
        }
        if (!containsInt(trials.items, record.trial_pair)) {
            try trials.append(allocator, record.trial_pair);
        }
    }
    if (records.items.len == 0) return error.EmptyInput;
    std.mem.sort([]const u8, corpora.items, {}, stringLessThan);
    std.mem.sort(u32, trials.items, {}, std.sort.asc(u32));
    for (corpora.items) |corpus| {
        for (variant_order) |variant| {
            for (trials.items) |trial| {
                _ = try findRecord(records.items, trial, corpus, variant);
            }
        }
    }

    var random: std.Random.DefaultPrng = .init(bootstrap_seed);
    var cells: std.ArrayList(Cell) = .empty;
    for (corpora.items) |corpus| {
        for (variant_order) |variant| {
            const cell = try summarizeCell(
                allocator,
                records.items,
                trials.items,
                corpus,
                variant,
                &random,
            );
            try cells.append(allocator, cell);
        }
    }

    var output: std.ArrayList(u8) = .empty;
    try output.appendSlice(gpa, "{\n  \"aggregation\": {\n" ++
        "    \"cell_ratio\": \"R_elapsed_ns / variant_elapsed_ns within one trial_pair and corpus\",\n" ++
        "    \"median_of_trial_geomeans\": \"median_trial exp(sum_corpus weight_corpus * ln(cell_ratio_trial_corpus))\",\n" ++
        "    \"geomean_of_median_ratios\": \"exp(sum_corpus weight_corpus * ln(median_trial(cell_ratio_corpus)))\",\n" ++
        "    \"weights\": \"1 / corpus_count\",\n" ++
        "    \"bootstrap_sampling_unit\": \"whole trial_pair including every corpus and control\",\n" ++
        "    \"bootstrap_samples\": 10000,\n" ++
        "    \"bootstrap_seed\": 20261214,\n" ++
        "    \"preliminary\": true\n  },\n");
    try output.print(gpa, "  \"trial_pairs\": {d},\n  \"cells\": [\n", .{trials.items.len});
    for (cells.items, 0..) |cell, cell_index| {
        if (cell_index > 0) try output.appendSlice(gpa, ",\n");
        try output.print(
            gpa,
            "    {{\"corpus\":\"{s}\",\"variant\":\"{s}\"," ++
                "\"median_raw_mb_s\":{d:.9},\"baseline_median_raw_mb_s\":{d:.9}," ++
                "\"median_m_ids_s\":{d:.9},\"baseline_median_m_ids_s\":{d:.9}," ++
                "\"median_ratio_to_R\":{d:.12},\"ratio_ci95\":[{d:.12},{d:.12}]," ++
                "\"replayed_bytes_per_raw_byte\":{d:.9}," ++
                "\"reclassified_bytes_per_raw_byte\":{d:.9}," ++
                "\"repair_bytes_per_raw_byte\":{d:.9},\"per_trial\":[",
            .{
                cell.corpus,
                cell.variant,
                cell.variant_mbps,
                cell.baseline_mbps,
                cell.variant_mids,
                cell.baseline_mids,
                cell.median_ratio,
                cell.ratio_ci[0],
                cell.ratio_ci[1],
                cell.replay_ratio,
                cell.reclassify_ratio,
                cell.repair_ratio,
            },
        );
        for (trials.items, 0..) |trial, trial_index| {
            if (trial_index > 0) try output.append(gpa, ',');
            const candidate = try findRecord(records.items, trial, cell.corpus, cell.variant);
            const baseline = try findRecord(records.items, trial, cell.corpus, "R");
            try output.print(
                gpa,
                "{{\"trial_pair\":{d},\"variant_elapsed_ns\":{d}," ++
                    "\"R_elapsed_ns\":{d},\"variant_raw_mb_s\":{d:.9}," ++
                    "\"R_raw_mb_s\":{d:.9},\"ratio_to_R\":{d:.12}}}",
                .{
                    trial,
                    candidate.elapsed_ns,
                    baseline.elapsed_ns,
                    mbps(candidate),
                    mbps(baseline),
                    ratio(candidate, baseline),
                },
            );
        }
        try output.appendSlice(gpa, "]}");
    }
    try output.appendSlice(gpa, "\n  ],\n  \"aggregate\": {\n");
    for (variant_order, 0..) |variant, variant_index| {
        if (variant_index > 0) try output.appendSlice(gpa, ",\n");
        const aggregate = try summarizeAggregate(
            allocator,
            records.items,
            trials.items,
            corpora.items,
            variant,
            &random,
        );
        try output.print(
            gpa,
            "    \"{s}\":{{\"median_of_trial_geomeans\":{d:.12}," ++
                "\"geomean_of_median_ratios\":{d:.12},\"ci95\":[{d:.12},{d:.12}]," ++
                "\"trial_geomeans\":[",
            .{ variant, aggregate.median, aggregate.geomean_of_medians, aggregate.ci[0], aggregate.ci[1] },
        );
        for (aggregate.trial_geomeans, 0..) |value, index| {
            if (index > 0) try output.append(gpa, ',');
            try output.print(gpa, "{d:.12}", .{value});
        }
        try output.appendSlice(gpa, "]}");
    }
    try output.appendSlice(gpa, "\n  }\n}\n");
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = output_path,
        .data = output.items,
    });
    std.debug.print("wrote {s}: {d} records, {d} cells\n", .{
        output_path,
        records.items.len,
        cells.items.len,
    });
}

const Aggregate = struct {
    median: f64,
    geomean_of_medians: f64,
    ci: [2]f64,
    trial_geomeans: []f64,
};

fn summarizeCell(
    allocator: Allocator,
    records: []const Record,
    trials: []const u32,
    corpus: []const u8,
    variant: []const u8,
    random: *std.Random.DefaultPrng,
) !Cell {
    const ratios = try allocator.alloc(f64, trials.len);
    const variant_rates = try allocator.alloc(f64, trials.len);
    const baseline_rates = try allocator.alloc(f64, trials.len);
    const variant_ids = try allocator.alloc(f64, trials.len);
    const baseline_ids = try allocator.alloc(f64, trials.len);
    const replay = try allocator.alloc(f64, trials.len);
    const reclassify = try allocator.alloc(f64, trials.len);
    const repair = try allocator.alloc(f64, trials.len);
    for (trials, 0..) |trial, index| {
        const candidate = try findRecord(records, trial, corpus, variant);
        const baseline = try findRecord(records, trial, corpus, "R");
        if (candidate.raw_bytes != baseline.raw_bytes or
            candidate.output_ids != baseline.output_ids) return error.MismatchedPair;
        ratios[index] = ratio(candidate, baseline);
        variant_rates[index] = mbps(candidate);
        baseline_rates[index] = mbps(baseline);
        variant_ids[index] = millionIds(candidate);
        baseline_ids[index] = millionIds(baseline);
        replay[index] = @as(f64, @floatFromInt(candidate.replayed_bytes)) /
            @as(f64, @floatFromInt(candidate.raw_bytes));
        reclassify[index] = @as(f64, @floatFromInt(candidate.reclassified_bytes)) /
            @as(f64, @floatFromInt(candidate.raw_bytes));
        repair[index] = @as(f64, @floatFromInt(candidate.repair_bytes)) /
            @as(f64, @floatFromInt(candidate.raw_bytes));
    }
    return .{
        .corpus = corpus,
        .variant = variant,
        .ratios = ratios,
        .median_ratio = try median(allocator, ratios),
        .ratio_ci = try bootstrapMedian(allocator, ratios, random),
        .variant_mbps = try median(allocator, variant_rates),
        .baseline_mbps = try median(allocator, baseline_rates),
        .variant_mids = try median(allocator, variant_ids),
        .baseline_mids = try median(allocator, baseline_ids),
        .replay_ratio = try median(allocator, replay),
        .reclassify_ratio = try median(allocator, reclassify),
        .repair_ratio = try median(allocator, repair),
    };
}

fn summarizeAggregate(
    allocator: Allocator,
    records: []const Record,
    trials: []const u32,
    corpora: []const []const u8,
    variant: []const u8,
    random: *std.Random.DefaultPrng,
) !Aggregate {
    const trial_geomeans = try allocator.alloc(f64, trials.len);
    const median_ratios = try allocator.alloc(f64, corpora.len);
    for (corpora, 0..) |corpus, corpus_index| {
        const corpus_ratios = try allocator.alloc(f64, trials.len);
        for (trials, 0..) |trial, trial_index| {
            const candidate = try findRecord(records, trial, corpus, variant);
            const baseline = try findRecord(records, trial, corpus, "R");
            corpus_ratios[trial_index] = ratio(candidate, baseline);
        }
        median_ratios[corpus_index] = try median(allocator, corpus_ratios);
    }
    for (trials, 0..) |trial, trial_index| {
        var log_sum: f64 = 0;
        for (corpora) |corpus| {
            const candidate = try findRecord(records, trial, corpus, variant);
            const baseline = try findRecord(records, trial, corpus, "R");
            log_sum += @log(ratio(candidate, baseline));
        }
        trial_geomeans[trial_index] = @exp(log_sum / @as(f64, @floatFromInt(corpora.len)));
    }
    const bootstrap = try allocator.alloc(f64, bootstrap_count);
    const sampled_trials = try allocator.alloc(u32, trials.len);
    for (bootstrap) |*value| {
        for (sampled_trials) |*trial| {
            trial.* = trials[random.random().uintLessThan(usize, trials.len)];
        }
        var corpus_log_sum: f64 = 0;
        for (corpora) |corpus| {
            var trial_log_sum: f64 = 0;
            for (sampled_trials) |trial| {
                const candidate = try findRecord(records, trial, corpus, variant);
                const baseline = try findRecord(records, trial, corpus, "R");
                trial_log_sum += @log(ratio(candidate, baseline));
            }
            corpus_log_sum += trial_log_sum / @as(f64, @floatFromInt(trials.len));
        }
        value.* = @exp(corpus_log_sum / @as(f64, @floatFromInt(corpora.len)));
    }
    std.mem.sort(f64, bootstrap, {}, std.sort.asc(f64));
    return .{
        .median = try median(allocator, trial_geomeans),
        .geomean_of_medians = geometricMean(median_ratios),
        .ci = .{ bootstrap[249], bootstrap[9749] },
        .trial_geomeans = trial_geomeans,
    };
}

fn bootstrapMedian(
    allocator: Allocator,
    values: []const f64,
    random: *std.Random.DefaultPrng,
) ![2]f64 {
    const bootstrap = try allocator.alloc(f64, bootstrap_count);
    const sample = try allocator.alloc(f64, values.len);
    for (bootstrap) |*value| {
        for (sample) |*entry| {
            entry.* = values[random.random().uintLessThan(usize, values.len)];
        }
        value.* = medianUnsorted(sample);
    }
    std.mem.sort(f64, bootstrap, {}, std.sort.asc(f64));
    return .{ bootstrap[249], bootstrap[9749] };
}

fn median(allocator: Allocator, values: []const f64) !f64 {
    const copy = try allocator.dupe(f64, values);
    return medianUnsorted(copy);
}

fn medianUnsorted(values: []f64) f64 {
    std.mem.sort(f64, values, {}, std.sort.asc(f64));
    if (values.len % 2 == 1) return values[values.len / 2];
    return (values[values.len / 2 - 1] + values[values.len / 2]) / 2;
}

fn geometricMean(values: []const f64) f64 {
    var log_sum: f64 = 0;
    for (values) |value| log_sum += @log(value);
    return @exp(log_sum / @as(f64, @floatFromInt(values.len)));
}

fn ratio(candidate: Record, baseline: Record) f64 {
    return @as(f64, @floatFromInt(baseline.elapsed_ns)) /
        @as(f64, @floatFromInt(candidate.elapsed_ns));
}

fn mbps(record: Record) f64 {
    return @as(f64, @floatFromInt(record.raw_bytes)) * 1000 /
        @as(f64, @floatFromInt(record.elapsed_ns));
}

fn millionIds(record: Record) f64 {
    return @as(f64, @floatFromInt(record.output_ids)) /
        @as(f64, @floatFromInt(record.elapsed_ns));
}

fn findRecord(
    records: []const Record,
    trial: u32,
    corpus: []const u8,
    variant: []const u8,
) !Record {
    for (records) |record| {
        if (record.trial_pair == trial and
            std.mem.eql(u8, record.corpus, corpus) and
            std.mem.eql(u8, record.variant, variant)) return record;
    }
    return error.MissingRecord;
}

fn jsonInt(object: std.json.ObjectMap, name: []const u8) !u64 {
    const value = object.get(name) orelse return error.MissingField;
    if (value != .integer or value.integer < 0) return error.InvalidField;
    return @intCast(value.integer);
}

fn containsString(values: []const []const u8, value: []const u8) bool {
    for (values) |candidate| {
        if (std.mem.eql(u8, candidate, value)) return true;
    }
    return false;
}

fn containsInt(values: []const u32, value: u32) bool {
    for (values) |candidate| {
        if (candidate == value) return true;
    }
    return false;
}

fn stringLessThan(_: void, left: []const u8, right: []const u8) bool {
    return std.mem.order(u8, left, right) == .lt;
}
