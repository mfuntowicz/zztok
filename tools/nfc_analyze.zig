// Paired NFC trial aggregation. Inner-loop repetitions are summed within one
// observation and are never bootstrap samples.
const std = @import("std");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Sha256 = std.crypto.hash.sha2.Sha256;

const TrialRow = struct {
    record_type: []const u8,
    status: []const u8,
    revision: []const u8,
    variant: []const u8,
    resolved_backend: []const u8,
    binary_digest: []const u8,
    build_role: []const u8 = "variant",
    ucd_digest: []const u8,
    fixture_digest: []const u8,
    manifest_digest: []const u8,
    warmup_manifest_digest: ?[]const u8 = null,
    trial_pair: u32,
    workload_id: []const u8,
    corpus: []const u8,
    size_class: []const u8,
    raw_bytes: ?u64,
    output_ids: ?u64,
    elapsed_ns: ?u64,
    first_elapsed_ns: ?u64 = null,
    parity: ?[]const u8,
    fallback_reason: ?[]const u8,
    exclusion_reason: ?[]const u8 = null,
    ranking: ?[]const u8 = null,
    inner_reps: ?usize = null,
};

const Options = struct {
    baseline: []const u8 = "R",
    candidate: []const u8 = "F",
    baseline_role: []const u8 = "any",
    candidate_role: []const u8 = "any",
    allow_revision_mismatch: bool = false,
    output_path: []const u8 = "/tmp/zztok-bench-runs/nfc-summary.json",
    size_class: ?[]const u8 = null,
    bootstrap_count: usize = 10000,
    seed: u64 = 20261214,
    corpora: ArrayList([]const u8) = .empty,
    inputs: ArrayList([]const u8) = .empty,

    fn deinit(self: *Options, gpa: Allocator) void {
        self.corpora.deinit(gpa);
        self.inputs.deinit(gpa);
    }
};

const Exclusion = struct {
    trial_pair: u32,
    workload_id: []const u8,
    corpus: []const u8,
    reason: []const u8,
};

const WorkloadPair = struct {
    trial_pair: u32,
    corpus: []const u8,
    size_class: []const u8,
    workload_id: []const u8,
    baseline_row: usize,
    candidate_row: usize,
};

const Aggregate = struct {
    trial_pair: u32,
    corpus: []const u8,
    size_class: []const u8,
    baseline_bytes: u64 = 0,
    candidate_bytes: u64 = 0,
    baseline_ns: u64 = 0,
    candidate_ns: u64 = 0,
    baseline_ids: u64 = 0,
    candidate_ids: u64 = 0,
    workload_pairs: ArrayList(usize) = .empty,

    fn ratio(self: Aggregate) f64 {
        return ratioOf(
            self.candidate_bytes,
            self.candidate_ns,
            self.baseline_bytes,
            self.baseline_ns,
        );
    }
};

const PairAggregate = struct {
    trial_pair: u32,
    geometric_mean: f64,
    corpus_ratios: []f64,
    aggregate_indices: []usize,
};

const InputDigest = struct {
    path: []const u8,
    digest: [64]u8,
};

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("nfc_analyze: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn run(init: std.process.Init) !void {
    const gpa = init.gpa;
    var options = try parseOptions(init);
    defer options.deinit(gpa);
    if (options.inputs.items.len == 0) return error.InvalidArguments;
    if (options.corpora.items.len == 0) return error.InvalidArguments;
    if (options.size_class == null) return error.SizeClassRequiredForFrozenCell;
    if (options.bootstrap_count < 10000) {
        std.debug.print("nfc_analyze: bootstrap count {d} is diagnostic only; final reports require 10000\n", .{options.bootstrap_count});
    }

    var rows: ArrayList(TrialRow) = .empty;
    defer rows.deinit(gpa);
    var contents: ArrayList([]u8) = .empty;
    defer {
        for (contents.items) |content| gpa.free(content);
        contents.deinit(gpa);
    }
    var input_digests: ArrayList(InputDigest) = .empty;
    defer input_digests.deinit(gpa);
    for (options.inputs.items) |path| {
        const content = try std.Io.Dir.cwd().readFileAlloc(
            init.io,
            path,
            gpa,
            .limited(1024 * 1024 * 1024),
        );
        try contents.append(gpa, content);
        var digest: [Sha256.digest_length]u8 = undefined;
        Sha256.hash(content, &digest, .{});
        try input_digests.append(gpa, .{
            .path = path,
            .digest = std.fmt.bytesToHex(digest, .lower),
        });
        var lines = std.mem.splitScalar(u8, content, '\n');
        while (lines.next()) |line| {
            if (line.len == 0) continue;
            if (!std.mem.startsWith(u8, line, "{\"record_type\":\"trial\"")) continue;
            var parsed = try std.json.parseFromSlice(TrialRow, gpa, line, .{
                .ignore_unknown_fields = true,
            });
            defer parsed.deinit();
            if (options.size_class) |size_class| {
                if (!std.mem.eql(u8, size_class, parsed.value.size_class)) continue;
            }
            try rows.append(gpa, parsed.value);
        }
    }

    var exclusions: ArrayList(Exclusion) = .empty;
    defer exclusions.deinit(gpa);
    var workload_pairs: ArrayList(WorkloadPair) = .empty;
    defer workload_pairs.deinit(gpa);
    try matchWorkloads(gpa, options, rows.items, &workload_pairs, &exclusions);
    var aggregates: ArrayList(Aggregate) = .empty;
    defer {
        for (aggregates.items) |*aggregate| aggregate.workload_pairs.deinit(gpa);
        aggregates.deinit(gpa);
    }
    try aggregateWorkloads(gpa, workload_pairs.items, rows.items, &aggregates);
    var pair_aggregates: ArrayList(PairAggregate) = .empty;
    defer {
        for (pair_aggregates.items) |pair| {
            gpa.free(pair.corpus_ratios);
            gpa.free(pair.aggregate_indices);
        }
        pair_aggregates.deinit(gpa);
    }
    try aggregatePairs(gpa, options, aggregates.items, &pair_aggregates, &exclusions);
    if (pair_aggregates.items.len == 0) return error.NoValidTrialPairs;
    std.sort.pdq(PairAggregate, pair_aggregates.items, {}, pairAggregateLessThan);
    try writeSummary(
        gpa,
        init.io,
        options,
        rows.items,
        aggregates.items,
        pair_aggregates.items,
        workload_pairs.items,
        exclusions.items,
        input_digests.items,
    );
}

fn parseOptions(init: std.process.Init) !Options {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var options: Options = .{};
    var index: usize = 1;
    while (index < args.len) {
        const argument = args[index];
        if (std.mem.eql(u8, argument, "--baseline")) {
            options.baseline = try nextValue(args, &index);
        } else if (std.mem.eql(u8, argument, "--candidate")) {
            options.candidate = try nextValue(args, &index);
        } else if (std.mem.eql(u8, argument, "--baseline-role")) {
            options.baseline_role = try nextValue(args, &index);
        } else if (std.mem.eql(u8, argument, "--candidate-role")) {
            options.candidate_role = try nextValue(args, &index);
        } else if (std.mem.eql(u8, argument, "--allow-revision-mismatch")) {
            options.allow_revision_mismatch = true;
            index += 1;
        } else if (std.mem.eql(u8, argument, "--output")) {
            options.output_path = try nextValue(args, &index);
        } else if (std.mem.eql(u8, argument, "--size-class")) {
            options.size_class = try nextValue(args, &index);
        } else if (std.mem.eql(u8, argument, "--bootstrap")) {
            options.bootstrap_count = try std.fmt.parseInt(usize, try nextValue(args, &index), 10);
        } else if (std.mem.eql(u8, argument, "--seed")) {
            options.seed = try std.fmt.parseInt(u64, try nextValue(args, &index), 10);
        } else if (std.mem.eql(u8, argument, "--corpus")) {
            const corpus = try nextValue(args, &index);
            try options.corpora.append(init.gpa, corpus);
        } else {
            try options.inputs.append(init.gpa, argument);
            index += 1;
        }
    }
    return options;
}

fn nextValue(args: []const []const u8, index: *usize) ![]const u8 {
    if (index.* + 1 >= args.len) return error.InvalidArguments;
    const value = args[index.* + 1];
    index.* += 2;
    return value;
}

fn matchWorkloads(
    gpa: Allocator,
    options: Options,
    rows: []const TrialRow,
    workload_pairs: *ArrayList(WorkloadPair),
    exclusions: *ArrayList(Exclusion),
) !void {
    var baseline: std.StringHashMap(usize) = .init(gpa);
    defer freeStringMap(gpa, &baseline);
    var candidate: std.StringHashMap(usize) = .init(gpa);
    defer freeStringMap(gpa, &candidate);
    for (rows, 0..) |row, row_index| {
        const variant_matches = std.mem.eql(u8, row.variant, options.baseline) or
            std.mem.eql(u8, row.variant, options.candidate);
        if (!variant_matches) continue;
        const baseline_variant = std.mem.eql(u8, row.variant, options.baseline);
        const candidate_variant = std.mem.eql(u8, row.variant, options.candidate);
        const baseline_role = std.mem.eql(u8, options.baseline_role, "any") or
            std.mem.eql(u8, row.build_role, options.baseline_role);
        const candidate_role = std.mem.eql(u8, options.candidate_role, "any") or
            std.mem.eql(u8, row.build_role, options.candidate_role);
        const is_baseline = baseline_variant and baseline_role;
        const is_candidate = candidate_variant and candidate_role;
        if (!is_baseline and !is_candidate) continue;
        if (is_baseline and is_candidate) return error.AmbiguousBaselineCandidateRoles;
        const key = try workloadKey(gpa, row);
        const map = if (is_baseline) &baseline else &candidate;
        if (map.contains(key)) {
            gpa.free(key);
            try exclusions.append(gpa, .{
                .trial_pair = row.trial_pair,
                .workload_id = row.workload_id,
                .corpus = row.corpus,
                .reason = "duplicate_variant_workload",
            });
            return error.DuplicateObservation;
        }
        try map.put(key, row_index);
    }
    var iterator = baseline.iterator();
    while (iterator.next()) |entry| {
        const baseline_index = entry.value_ptr.*;
        const candidate_index = candidate.get(entry.key_ptr.*) orelse {
            const row = rows[baseline_index];
            try exclusions.append(gpa, exclusion(row, "missing_candidate_twin"));
            continue;
        };
        const pair = WorkloadPair{
            .trial_pair = rows[baseline_index].trial_pair,
            .corpus = rows[baseline_index].corpus,
            .size_class = rows[baseline_index].size_class,
            .workload_id = rows[baseline_index].workload_id,
            .baseline_row = baseline_index,
            .candidate_row = candidate_index,
        };
        if (try pairInvalidReason(options, rows[baseline_index], rows[candidate_index])) |reason| {
            try exclusions.append(gpa, .{
                .trial_pair = pair.trial_pair,
                .workload_id = pair.workload_id,
                .corpus = pair.corpus,
                .reason = reason,
            });
            continue;
        }
        try workload_pairs.append(gpa, pair);
    }
    var candidate_iterator = candidate.iterator();
    while (candidate_iterator.next()) |entry| {
        if (!baseline.contains(entry.key_ptr.*)) {
            const row = rows[entry.value_ptr.*];
            try exclusions.append(gpa, exclusion(row, "missing_baseline_twin"));
        }
    }
}

fn exclusion(row: TrialRow, reason: []const u8) Exclusion {
    return .{
        .trial_pair = row.trial_pair,
        .workload_id = row.workload_id,
        .corpus = row.corpus,
        .reason = reason,
    };
}

fn workloadKey(gpa: Allocator, row: TrialRow) ![]u8 {
    return gpa.print("{d}|{s}|{s}", .{ row.trial_pair, row.manifest_digest, row.workload_id });
}

fn pairInvalidReason(
    options: Options,
    baseline: TrialRow,
    candidate: TrialRow,
) !?[]const u8 {
    if (std.mem.startsWith(u8, baseline.resolved_backend, "pending:")) {
        return "unresolved_baseline_backend";
    }
    if (std.mem.startsWith(u8, candidate.resolved_backend, "pending:")) {
        return "unresolved_candidate_backend";
    }
    if (std.mem.eql(u8, baseline.status, "pending")) return "pending_baseline_variant";
    if (std.mem.eql(u8, candidate.status, "pending")) return "pending_candidate_variant";
    if (!std.mem.eql(u8, baseline.status, "ok")) return baseline.exclusion_reason orelse "invalid_baseline_status";
    if (!std.mem.eql(u8, candidate.status, "ok")) return candidate.exclusion_reason orelse "invalid_candidate_status";
    if (baseline.parity == null or !std.mem.eql(u8, baseline.parity.?, "pass")) return "baseline_parity";
    if (candidate.parity == null or !std.mem.eql(u8, candidate.parity.?, "pass")) return "candidate_parity";
    if (baseline.exclusion_reason != null) return baseline.exclusion_reason.?;
    if (candidate.exclusion_reason != null) return candidate.exclusion_reason.?;
    if (!options.allow_revision_mismatch and
        !std.mem.eql(u8, baseline.revision, candidate.revision)) return "revision_mismatch";
    if (!std.mem.eql(u8, baseline.fixture_digest, candidate.fixture_digest)) return "fixture_mismatch";
    if (!std.mem.eql(u8, baseline.manifest_digest, candidate.manifest_digest)) return "manifest_mismatch";
    if (!std.mem.eql(u8, baseline.ucd_digest, candidate.ucd_digest)) return "ucd_mismatch";
    if (!optionalStringEqual(baseline.warmup_manifest_digest, candidate.warmup_manifest_digest)) {
        return "warmup_manifest_mismatch";
    }
    if (!std.mem.eql(u8, baseline.corpus, candidate.corpus)) return "corpus_mismatch";
    if (!std.mem.eql(u8, baseline.size_class, candidate.size_class)) return "size_class_mismatch";
    if (baseline.raw_bytes == null or candidate.raw_bytes == null) return "missing_raw_bytes";
    if (baseline.elapsed_ns == null or candidate.elapsed_ns == null) return "missing_elapsed_ns";
    if (baseline.output_ids == null or candidate.output_ids == null) return "missing_output_ids";
    if (baseline.raw_bytes.? == 0 or candidate.raw_bytes.? == 0) return "zero_raw_bytes";
    if (baseline.elapsed_ns.? == 0 or candidate.elapsed_ns.? == 0) return "nonpositive_elapsed_ns";
    if (baseline.raw_bytes.? != candidate.raw_bytes.?) return "raw_bytes_mismatch";
    if (baseline.output_ids.? != candidate.output_ids.?) return "output_ids_mismatch";
    if (baseline.inner_reps == null or candidate.inner_reps == null) return "missing_inner_reps";
    if (baseline.inner_reps.? != candidate.inner_reps.?) return "inner_reps_mismatch";
    if (candidate.ranking) |ranking| {
        if (!std.mem.eql(u8, ranking, "raw-input")) return "diagnostic_only_candidate";
    }
    return null;
}

fn optionalStringEqual(left: ?[]const u8, right: ?[]const u8) bool {
    if (left == null or right == null) return left == null and right == null;
    return std.mem.eql(u8, left.?, right.?);
}

fn aggregateWorkloads(
    gpa: Allocator,
    workload_pairs: []const WorkloadPair,
    rows: []const TrialRow,
    aggregates: *ArrayList(Aggregate),
) !void {
    var indices: std.StringHashMap(usize) = .init(gpa);
    defer freeStringMap(gpa, &indices);
    for (workload_pairs, 0..) |pair, pair_index| {
        const key = try gpa.print("{d}|{s}|{s}", .{ pair.trial_pair, pair.corpus, pair.size_class });
        const aggregate_index = if (indices.get(key)) |existing| blk: {
            gpa.free(key);
            break :blk existing;
        } else blk: {
            const new_index = aggregates.items.len;
            try aggregates.append(gpa, .{
                .trial_pair = pair.trial_pair,
                .corpus = pair.corpus,
                .size_class = pair.size_class,
            });
            try indices.put(key, new_index);
            break :blk new_index;
        };
        const aggregate = &aggregates.items[aggregate_index];
        const baseline = rows[pair.baseline_row];
        const candidate = rows[pair.candidate_row];
        aggregate.baseline_bytes += baseline.raw_bytes.?;
        aggregate.candidate_bytes += candidate.raw_bytes.?;
        aggregate.baseline_ns += baseline.elapsed_ns.?;
        aggregate.candidate_ns += candidate.elapsed_ns.?;
        aggregate.baseline_ids += baseline.output_ids.?;
        aggregate.candidate_ids += candidate.output_ids.?;
        try aggregate.workload_pairs.append(gpa, pair_index);
    }
}

fn aggregatePairs(
    gpa: Allocator,
    options: Options,
    aggregates: []const Aggregate,
    pairs: *ArrayList(PairAggregate),
    exclusions: *ArrayList(Exclusion),
) !void {
    var trial_pairs: std.AutoHashMap(u32, void) = .init(gpa);
    defer trial_pairs.deinit();
    for (aggregates) |aggregate| try trial_pairs.put(aggregate.trial_pair, {});
    var aggregate_indices: std.StringHashMap(usize) = .init(gpa);
    defer freeStringMap(gpa, &aggregate_indices);
    for (aggregates, 0..) |aggregate, index| {
        const key = try gpa.print("{d}|{s}|{s}", .{
            aggregate.trial_pair,
            aggregate.corpus,
            aggregate.size_class,
        });
        try aggregate_indices.put(key, index);
    }
    var pair_iterator = trial_pairs.keyIterator();
    while (pair_iterator.next()) |trial_pair| {
        const ratios = try gpa.alloc(f64, options.corpora.items.len);
        var ratio_count: usize = 0;
        errdefer gpa.free(ratios);
        const selected_aggregates = try gpa.alloc(usize, options.corpora.items.len);
        errdefer gpa.free(selected_aggregates);
        var missing_corpus: ?[]const u8 = null;
        for (options.corpora.items, 0..) |corpus, corpus_index| {
            var found = false;
            var aggregate_iterator = aggregate_indices.iterator();
            while (aggregate_iterator.next()) |entry| {
                const aggregate = aggregates[entry.value_ptr.*];
                if (aggregate.trial_pair != trial_pair.*) continue;
                if (!std.mem.eql(u8, aggregate.corpus, corpus)) continue;
                if (options.size_class) |size_class| {
                    if (!std.mem.eql(u8, aggregate.size_class, size_class)) continue;
                }
                ratios[corpus_index] = aggregate.ratio();
                selected_aggregates[corpus_index] = entry.value_ptr.*;
                ratio_count += 1;
                found = true;
                break;
            }
            if (!found) {
                missing_corpus = corpus;
                break;
            }
        }
        if (missing_corpus) |corpus| {
            gpa.free(ratios);
            gpa.free(selected_aggregates);
            try exclusions.append(gpa, .{
                .trial_pair = trial_pair.*,
                .workload_id = "whole-trial-pair",
                .corpus = corpus,
                .reason = "missing_frozen_corpus",
            });
            continue;
        }
        std.debug.assert(ratio_count == options.corpora.items.len);
        var log_sum: f64 = 0;
        for (ratios) |ratio| {
            if (!(ratio > 0) or !std.math.isFinite(ratio)) return error.InvalidThroughputRatio;
            log_sum += @log(ratio);
        }
        const geometric_mean = @exp(log_sum / @as(f64, @floatFromInt(ratios.len)));
        try pairs.append(gpa, .{
            .trial_pair = trial_pair.*,
            .geometric_mean = geometric_mean,
            .corpus_ratios = ratios,
            .aggregate_indices = selected_aggregates,
        });
    }
}

fn pairAggregateLessThan(_: void, left: PairAggregate, right: PairAggregate) bool {
    return left.trial_pair < right.trial_pair;
}

fn writeSummary(
    gpa: Allocator,
    io: std.Io,
    options: Options,
    rows: []const TrialRow,
    aggregates: []const Aggregate,
    pairs: []const PairAggregate,
    workload_pairs: []const WorkloadPair,
    exclusions: []const Exclusion,
    input_digests: []const InputDigest,
) !void {
    var output: ArrayList(u8) = .empty;
    defer output.deinit(gpa);
    const pair_values = try gpa.alloc(f64, pairs.len);
    defer gpa.free(pair_values);
    for (pairs, 0..) |pair, index| pair_values[index] = pair.geometric_mean;
    const interval = try bootstrapMedian(gpa, pair_values, options.bootstrap_count, options.seed);
    const sorted_pairs = try gpa.dupe(f64, pair_values);
    defer gpa.free(sorted_pairs);
    std.sort.pdq(f64, sorted_pairs, {}, comptime std.sort.asc(f64));
    const median_ratio = medianSorted(sorted_pairs);
    try output.print(
        gpa,
        "{{\"schema\":\"nfc-paired-summary-v1\",\"baseline\":\"{s}\"," ++
            "\"baseline_role\":\"{s}\",\"candidate\":\"{s}\",\"candidate_role\":\"{s}\"," ++
            "\"size_class\":",
        .{ options.baseline, options.baseline_role, options.candidate, options.candidate_role },
    );
    try appendOptionalString(gpa, &output, options.size_class);
    try output.print(
        gpa,
        ",\"paired_trial_count\":{d},\"screening_sufficient\":{},\"final_sufficient\":{}," ++
            "\"bootstrap_resamples\":{d},\"bootstrap_unit\":\"whole_trial_pair\"," ++
            "\"median_geometric_mean_ratio\":{d:.17},\"paired_95_ci\":[{d:.17},{d:.17}]," ++
            "\"aggregation\":\"per-corpus summed throughput ratio; equal-weight geometric mean; median of pairs\"," ++
            "\"promotion_gate\":{{\"median_min\":1.05,\"ci_lower_min_exclusive\":1.0," ++
            "\"per_corpus_min\":0.95,\"p99_max_ratio\":1.10}},\"raw_inputs\":[",
        .{
            pairs.len,
            pairs.len >= 5,
            pairs.len >= 15,
            options.bootstrap_count,
            median_ratio,
            interval.lower,
            interval.upper,
        },
    );
    for (input_digests, 0..) |input, index| {
        if (index > 0) try output.append(gpa, ',');
        try output.print(
            gpa,
            "{{\"path\":\"{s}\",\"sha256\":\"{s}\"}}",
            .{ input.path, input.digest },
        );
    }
    try output.appendSlice(gpa, "],\"corpora\":[");
    for (options.corpora.items, 0..) |corpus, corpus_index| {
        if (corpus_index > 0) try output.append(gpa, ',');
        const values = try gpa.alloc(f64, pairs.len);
        defer gpa.free(values);
        for (pairs, 0..) |pair, pair_index| values[pair_index] = pair.corpus_ratios[corpus_index];
        const sorted = try gpa.dupe(f64, values);
        defer gpa.free(sorted);
        std.sort.pdq(f64, sorted, {}, comptime std.sort.asc(f64));
        const corpus_interval = try bootstrapMedian(gpa, values, options.bootstrap_count, options.seed ^ @as(u64, @intCast(corpus_index + 1)));
        try output.print(
            gpa,
            "{{\"corpus\":\"{s}\",\"median_paired_ratio\":{d:.17}," ++
                "\"paired_95_ci\":[{d:.17},{d:.17}],\"retains_95_percent\":{}}}",
            .{
                corpus,
                medianSorted(sorted),
                corpus_interval.lower,
                corpus_interval.upper,
                medianSorted(sorted) >= 0.95,
            },
        );
    }
    try output.appendSlice(gpa, "],\"cells\":[");
    for (aggregates, 0..) |aggregate, index| {
        if (index > 0) try output.append(gpa, ',');
        try output.print(
            gpa,
            "{{\"trial_pair\":{d},\"corpus\":\"{s}\",\"size_class\":\"{s}\"," ++
                "\"baseline_raw_mbps\":{d:.9},\"candidate_raw_mbps\":{d:.9}," ++
                "\"baseline_million_ids_per_s\":{d:.9},\"candidate_million_ids_per_s\":{d:.9}," ++
                "\"baseline_ns_per_byte\":{d:.9},\"candidate_ns_per_byte\":{d:.9}," ++
                "\"paired_ratio\":{d:.17},\"workload_count\":{d}}}",
            .{
                aggregate.trial_pair,
                aggregate.corpus,
                aggregate.size_class,
                mbps(aggregate.baseline_bytes, aggregate.baseline_ns),
                mbps(aggregate.candidate_bytes, aggregate.candidate_ns),
                millionIdsPerSecond(aggregate.baseline_ids, aggregate.baseline_ns),
                millionIdsPerSecond(aggregate.candidate_ids, aggregate.candidate_ns),
                nsPerByte(aggregate.baseline_ns, aggregate.baseline_bytes),
                nsPerByte(aggregate.candidate_ns, aggregate.candidate_bytes),
                aggregate.ratio(),
                aggregate.workload_pairs.items.len,
            },
        );
    }
    try output.appendSlice(gpa, "],\"latency\":");
    try appendLatency(gpa, &output, options, rows, pairs, aggregates, workload_pairs);
    try output.appendSlice(gpa, ",\"exclusions\":[");
    for (exclusions, 0..) |excluded, index| {
        if (index > 0) try output.append(gpa, ',');
        try output.print(
            gpa,
            "{{\"trial_pair\":{d},\"workload_id\":\"{s}\",\"corpus\":\"{s}\",\"reason\":\"{s}\"}}",
            .{ excluded.trial_pair, excluded.workload_id, excluded.corpus, excluded.reason },
        );
    }
    try output.print(
        gpa,
        "],\"raw_observation_files_retained\":{d}}}\n",
        .{input_digests.len},
    );
    const file = try std.Io.Dir.cwd().createFile(io, options.output_path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, output.items);
    try std.Io.File.stdout().writeStreamingAll(io, output.items);
}

const Interval = struct {
    lower: f64,
    upper: f64,
};

fn bootstrapMedian(
    gpa: Allocator,
    values: []const f64,
    resample_count: usize,
    seed: u64,
) !Interval {
    std.debug.assert(values.len > 0);
    const estimates = try gpa.alloc(f64, resample_count);
    defer gpa.free(estimates);
    const sample = try gpa.alloc(f64, values.len);
    defer gpa.free(sample);
    var prng: std.Random.DefaultPrng = .init(seed);
    const random = prng.random();
    for (0..resample_count) |resample_index| {
        for (sample) |*value| value.* = values[random.uintLessThan(usize, values.len)];
        std.sort.pdq(f64, sample, {}, comptime std.sort.asc(f64));
        estimates[resample_index] = medianSorted(sample);
    }
    std.sort.pdq(f64, estimates, {}, comptime std.sort.asc(f64));
    return .{
        .lower = percentileSortedFloat(estimates, 0.025),
        .upper = percentileSortedFloat(estimates, 0.975),
    };
}

fn medianSorted(values: []const f64) f64 {
    std.debug.assert(values.len > 0);
    if (values.len % 2 == 1) return values[values.len / 2];
    return (values[values.len / 2 - 1] + values[values.len / 2]) / 2.0;
}

fn percentileSorted(values: []const u64, fraction: f64) u64 {
    std.debug.assert(values.len > 0);
    const rank: usize = @max(1, @as(usize, @intFromFloat(@ceil(fraction * @as(f64, @floatFromInt(values.len))))));
    return values[rank - 1];
}

fn percentileSortedFloat(values: []const f64, fraction: f64) f64 {
    std.debug.assert(values.len > 0);
    const rank: usize = @max(1, @as(usize, @intFromFloat(@ceil(fraction * @as(f64, @floatFromInt(values.len))))));
    return values[rank - 1];
}

fn ratioOf(candidate_bytes: u64, candidate_ns: u64, baseline_bytes: u64, baseline_ns: u64) f64 {
    return (@as(f64, @floatFromInt(candidate_bytes)) * @as(f64, @floatFromInt(baseline_ns))) /
        (@as(f64, @floatFromInt(candidate_ns)) * @as(f64, @floatFromInt(baseline_bytes)));
}

fn mbps(bytes: u64, elapsed_ns: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) * 1000.0 / @as(f64, @floatFromInt(elapsed_ns));
}

fn millionIdsPerSecond(ids: u64, elapsed_ns: u64) f64 {
    return @as(f64, @floatFromInt(ids)) * 1000.0 / @as(f64, @floatFromInt(elapsed_ns));
}

fn nsPerByte(elapsed_ns: u64, bytes: u64) f64 {
    return @as(f64, @floatFromInt(elapsed_ns)) / @as(f64, @floatFromInt(bytes));
}

fn appendOptionalString(gpa: Allocator, output: *ArrayList(u8), value: ?[]const u8) !void {
    if (value) |text| {
        try output.print(gpa, "\"{s}\"", .{text});
    } else {
        try output.appendSlice(gpa, "null");
    }
}

fn appendLatency(
    gpa: Allocator,
    output: *ArrayList(u8),
    options: Options,
    rows: []const TrialRow,
    pairs: []const PairAggregate,
    aggregates: []const Aggregate,
    workload_pairs: []const WorkloadPair,
) !void {
    _ = aggregates;
    _ = pairs;
    _ = options;
    var baseline_samples: std.StringHashMap(ArrayList(u64)) = .init(gpa);
    defer {
        var iterator = baseline_samples.iterator();
        while (iterator.next()) |entry| {
            entry.value_ptr.deinit(gpa);
            gpa.free(entry.key_ptr.*);
        }
        baseline_samples.deinit();
    }
    var candidate_samples: std.StringHashMap(ArrayList(u64)) = .init(gpa);
    defer {
        var iterator = candidate_samples.iterator();
        while (iterator.next()) |entry| {
            entry.value_ptr.deinit(gpa);
            gpa.free(entry.key_ptr.*);
        }
        candidate_samples.deinit();
    }
    var independent: std.StringHashMap(void) = .init(gpa);
    defer {
        var iterator = independent.keyIterator();
        while (iterator.next()) |key| gpa.free(key.*);
        independent.deinit();
    }
    for (workload_pairs) |pair| {
        const baseline = rows[pair.baseline_row];
        const candidate = rows[pair.candidate_row];
        if (baseline.first_elapsed_ns) |elapsed| {
            try appendLatencySample(gpa, &baseline_samples, pair.size_class, elapsed);
        }
        if (candidate.first_elapsed_ns) |elapsed| {
            try appendLatencySample(gpa, &candidate_samples, pair.size_class, elapsed);
        }
        if (!independent.contains(pair.workload_id)) {
            const key = try gpa.dupe(u8, pair.workload_id);
            try independent.put(key, {});
        }
    }
    try output.appendSlice(gpa, "{\"independent_workload_ids\":");
    try output.print(gpa, "{d}", .{independent.count()});
    try output.appendSlice(gpa, ",\"baseline\":");
    try appendLatencyMap(gpa, output, &baseline_samples, workload_pairs);
    try output.appendSlice(gpa, ",\"candidate\":");
    try appendLatencyMap(gpa, output, &candidate_samples, workload_pairs);
    try output.appendSlice(gpa, "}");
}

fn appendLatencySample(
    gpa: Allocator,
    map: *std.StringHashMap(ArrayList(u64)),
    size_class: []const u8,
    elapsed: u64,
) !void {
    const result = try map.getOrPut(size_class);
    if (!result.found_existing) {
        result.key_ptr.* = try gpa.dupe(u8, size_class);
        result.value_ptr.* = .empty;
    }
    try result.value_ptr.append(gpa, elapsed);
}

fn appendLatencyMap(
    gpa: Allocator,
    output: *ArrayList(u8),
    map: *std.StringHashMap(ArrayList(u64)),
    workload_pairs: []const WorkloadPair,
) !void {
    try output.append(gpa, '{');
    var iterator = map.iterator();
    var index: usize = 0;
    while (iterator.next()) |entry| : (index += 1) {
        if (index > 0) try output.append(gpa, ',');
        const samples = entry.value_ptr.items;
        std.sort.pdq(u64, samples, {}, comptime std.sort.asc(u64));
        const independent_count = try independentCount(gpa, workload_pairs, entry.key_ptr.*);
        const is_short = std.mem.eql(u8, entry.key_ptr.*, "16-128B") or
            std.mem.eql(u8, entry.key_ptr.*, "512B");
        try output.print(
            gpa,
            "\"{s}\":{{\"samples\":{d},\"independent_workload_ids\":{d}," ++
                "\"short_gate\":\"{s}\",\"p50_ns\":{d},\"p95_ns\":{d},\"p99_ns\":{d}}}",
            .{
                entry.key_ptr.*,
                samples.len,
                independent_count,
                if (!is_short) "not-short" else if (independent_count >= 10000) "adequate" else "preliminary",
                percentileSorted(samples, 0.50),
                percentileSorted(samples, 0.95),
                percentileSorted(samples, 0.99),
            },
        );
    }
    try output.append(gpa, '}');
}

fn independentCount(
    gpa: Allocator,
    workload_pairs: []const WorkloadPair,
    size_class: []const u8,
) !usize {
    var identities: std.StringHashMap(void) = .init(gpa);
    defer identities.deinit();
    for (workload_pairs) |pair| {
        if (!std.mem.eql(u8, pair.size_class, size_class)) continue;
        try identities.put(pair.workload_id, {});
    }
    return identities.count();
}

fn freeStringMap(gpa: Allocator, map: *std.StringHashMap(usize)) void {
    var iterator = map.keyIterator();
    while (iterator.next()) |key| gpa.free(key.*);
    map.deinit();
}

test "paired ratio uses aggregate byte and time denominators" {
    const ratio = ratioOf(2000, 150, 1000, 100);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0 / 3.0), ratio, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 20000.0), mbps(2000, 100), 1e-12);
}

test "median and nearest rank latency percentiles" {
    var values = [_]f64{ 4, 1, 3, 2 };
    std.sort.pdq(f64, &values, {}, comptime std.sort.asc(f64));
    try std.testing.expectEqual(@as(f64, 2.5), medianSorted(&values));
    const latencies = [_]u64{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    try std.testing.expectEqual(@as(u64, 5), percentileSorted(&latencies, 0.50));
    try std.testing.expectEqual(@as(u64, 10), percentileSorted(&latencies, 0.95));
}

test "paired bootstrap resamples whole observations deterministically" {
    const allocator = std.testing.allocator;
    const values = [_]f64{ 1.0, 1.1, 1.2, 0.95, 1.05 };
    const first = try bootstrapMedian(allocator, &values, 1000, 42);
    const second = try bootstrapMedian(allocator, &values, 1000, 42);
    try std.testing.expectEqual(first, second);
    try std.testing.expect(first.lower >= 0.95);
    try std.testing.expect(first.upper <= 1.2);
}

fn validTestRow(variant: []const u8) TrialRow {
    return .{
        .record_type = "trial",
        .status = "ok",
        .revision = "revision",
        .variant = variant,
        .resolved_backend = "verified-test-backend",
        .binary_digest = "binary",
        .build_role = "variant",
        .ucd_digest = "ucd",
        .fixture_digest = "fixture",
        .manifest_digest = "manifest",
        .warmup_manifest_digest = "warmup",
        .trial_pair = 1,
        .workload_id = "workload",
        .corpus = "english",
        .size_class = "512B",
        .raw_bytes = 512,
        .output_ids = 100,
        .elapsed_ns = 1000,
        .first_elapsed_ns = 1000,
        .parity = "pass",
        .fallback_reason = null,
        .exclusion_reason = null,
        .ranking = "raw-input",
        .inner_reps = 1,
    };
}

fn expectRejectedPair(rows: []const TrialRow, candidate: []const u8) !void {
    const allocator = std.testing.allocator;
    var options: Options = .{ .candidate = candidate };
    defer options.deinit(allocator);
    var pairs: ArrayList(WorkloadPair) = .empty;
    defer pairs.deinit(allocator);
    var exclusions: ArrayList(Exclusion) = .empty;
    defer exclusions.deinit(allocator);
    try matchWorkloads(allocator, options, rows, &pairs, &exclusions);
    try std.testing.expectEqual(@as(usize, 0), pairs.items.len);
    try std.testing.expect(exclusions.items.len > 0);
}

test "reject incomplete and mismatched trial pairs" {
    const missing = validTestRow("R");
    try expectRejectedPair(&.{missing}, "F");
    const baseline = validTestRow("R");
    var candidate = validTestRow("F");
    candidate.raw_bytes = baseline.raw_bytes.? + 1;
    try expectRejectedPair(&.{ baseline, candidate }, "F");
    candidate = validTestRow("F");
    candidate.manifest_digest = "different";
    try expectRejectedPair(&.{ baseline, candidate }, "F");
}

test "reject duplicate observations" {
    const baseline = validTestRow("R");
    const duplicate = validTestRow("R");
    const candidate = validTestRow("F");
    const allocator = std.testing.allocator;
    var options: Options = .{ .candidate = "F" };
    defer options.deinit(allocator);
    var pairs: ArrayList(WorkloadPair) = .empty;
    defer pairs.deinit(allocator);
    var exclusions: ArrayList(Exclusion) = .empty;
    defer exclusions.deinit(allocator);
    try std.testing.expectError(
        error.DuplicateObservation,
        matchWorkloads(allocator, options, &.{ baseline, duplicate, candidate }, &pairs, &exclusions),
    );
    try std.testing.expectEqual(@as(usize, 1), exclusions.items.len);
}

test "reject failed parity and unresolved backends" {
    const baseline = validTestRow("R");
    var candidate = validTestRow("F");
    candidate.parity = "fail";
    try expectRejectedPair(&.{ baseline, candidate }, "F");
    candidate = validTestRow("F");
    candidate.resolved_backend = "pending:nfc_scan.neon";
    try expectRejectedPair(&.{ baseline, candidate }, "F");
    candidate.status = "pending";
    candidate.resolved_backend = "nfc_scan.neon";
    try expectRejectedPair(&.{ baseline, candidate }, "F");
}

test "reject diagnostic-only P rows from ranked analysis" {
    const baseline = validTestRow("R");
    var candidate = validTestRow("P");
    candidate.ranking = "diagnostic-only";
    try expectRejectedPair(&.{ baseline, candidate }, "P");
}
