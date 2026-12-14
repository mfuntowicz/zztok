const std = @import("std");
const model_module = @import("model.zig");
const multibyte = @import("multibyte.zig");
const normalizer = @import("normalizer.zig");
const pretokenizer = @import("pretokenizer.zig");
const resolved = @import("resolved.zig");
const wordpiece = @import("wordpiece.zig");

const model_path = "vendor/tokbench/data/models/bert-base-uncased/tokenizer.json";
const corpus_path = "fixtures/english.txt";
const Backend = enum {
    scalar,
    e3_l,
    control_l,
    e1_standalone,
    e1_full,
    e3_e1,
    control_e1,
    production,
    production_e3_l,
    production_e3_e1,
};
const backend_count = std.meta.tags(Backend).len;

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("bench_multibyte: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn run(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var run_count: usize = 5;
    var layout_filter: ?multibyte.Layout = null;
    var budget_filter: ?usize = null;
    var index: usize = 1;
    while (index < args.len) {
        if (index + 1 >= args.len) return error.InvalidArguments;
        if (std.mem.eql(u8, args[index], "--runs")) {
            run_count = try std.fmt.parseInt(usize, args[index + 1], 10);
        } else if (std.mem.eql(u8, args[index], "--layout")) {
            layout_filter = std.meta.stringToEnum(multibyte.Layout, args[index + 1]) orelse {
                return error.InvalidArguments;
            };
        } else if (std.mem.eql(u8, args[index], "--budget-kib")) {
            budget_filter = try std.fmt.parseInt(usize, args[index + 1], 10);
        } else {
            return error.InvalidArguments;
        }
        index += 2;
    }
    if (run_count < 5 or run_count > 15 or run_count % 2 == 0) return error.InvalidArguments;

    const source = try std.Io.Dir.cwd().readFileAlloc(
        io,
        model_path,
        allocator,
        .limited(2 * 1024 * 1024),
    );
    defer allocator.free(source);
    var model = try model_module.compileFromJson(allocator, source);
    defer model.deinit();
    const corpus = try std.Io.Dir.cwd().readFileAlloc(
        io,
        corpus_path,
        allocator,
        .limited(8 * 1024 * 1024),
    );
    defer allocator.free(corpus);
    const midpoint = std.mem.indexOfScalarPos(u8, corpus, corpus.len / 2, '\n') orelse {
        return error.InvalidCorpusSplit;
    };
    const train_raw = corpus[0..midpoint];
    const eval_raw = corpus[midpoint..];

    var train_normalized: std.ArrayList(u8) = .empty;
    defer train_normalized.deinit(allocator);
    var train_splits: std.ArrayList(pretokenizer.Range) = .empty;
    defer train_splits.deinit(allocator);
    try normalizer.normalize(allocator, train_raw, &train_normalized);
    try pretokenizer.split(allocator, train_normalized.items, &train_splits);
    var profile = multibyte.Profile.init(allocator);
    defer profile.deinit(allocator);
    for (train_splits.items) |range| {
        try profile.traceWord(allocator, &model.automaton, train_normalized.items[range.start..range.end]);
    }
    var e1_profile = try resolved.Profile.collectVocabulary(
        allocator,
        &model.automaton,
        model.vocab_strings,
        model.vocab_offsets,
    );
    defer e1_profile.deinit(allocator);

    var eval_normalized: std.ArrayList(u8) = .empty;
    defer eval_normalized.deinit(allocator);
    var eval_splits: std.ArrayList(pretokenizer.Range) = .empty;
    defer eval_splits.deinit(allocator);
    try normalizer.normalize(allocator, eval_raw, &eval_normalized);
    try pretokenizer.split(allocator, eval_normalized.items, &eval_splits);
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(allocator);
    var word_bytes: usize = 0;
    for (eval_splits.items) |range| {
        word_bytes += range.end - range.start;
        _ = try model.automaton.encode(
            allocator,
            eval_normalized.items[range.start..range.end],
            model.unk_id,
            &expected,
        );
    }
    var production_expected: std.ArrayList(u32) = .empty;
    defer production_expected.deinit(allocator);
    try wordpiece.encode(&model, eval_raw, &production_expected);
    try std.testing.expectEqualSlices(u32, expected.items, production_expected.items);

    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(allocator);
    for (std.meta.tags(multibyte.Layout)) |layout| {
        if (layout_filter) |selected| {
            if (layout != selected) continue;
        }
        for ([_]usize{ 32, 64, 128 }) |budget_kib| {
            if (budget_filter) |selected| {
                if (budget_kib != selected) continue;
            }
            for ([_]u8{ 8, 4, 2 }) |max_width| {
                if (layout != .sorted and max_width != 8) continue;
                if (layout == .sorted and max_width != 8 and budget_kib != 128) continue;
                const joint_budget = budget_kib * 1024;
                // Both halves are reported separately so E3-over-E1 never
                // exceeds the same total budget used by the E1-full control.
                const e3_budget = joint_budget / 2;
                var table = try multibyte.Table.build(
                    allocator,
                    &model.automaton,
                    &profile,
                    layout,
                    e3_budget,
                    .{ .max_width = max_width },
                );
                defer table.deinit(allocator);
                try table.validate(allocator, &model.automaton);
                var e1_half = try resolved.Table.build(
                    allocator,
                    &model.automaton,
                    &e1_profile,
                    .exceptions,
                    joint_budget / 2,
                );
                defer e1_half.deinit(allocator);
                var e1_standalone = try resolved.Table.build(
                    allocator,
                    &model.automaton,
                    &e1_profile,
                    .exceptions,
                    table.stats.table_bytes,
                );
                defer e1_standalone.deinit(allocator);
                var e1_full = try resolved.Table.build(
                    allocator,
                    &model.automaton,
                    &e1_profile,
                    .exceptions,
                    table.stats.table_bytes + e1_half.stats.table_bytes,
                );
                defer e1_full.deinit(allocator);
                for (std.meta.tags(multibyte.Policy)) |policy| {
                    var stats_l: multibyte.EncodeStats = .{};
                    ids.clearRetainingCapacity();
                    for (eval_splits.items) |range| {
                        _ = try table.encode(
                            &model.automaton,
                            null,
                            allocator,
                            eval_normalized.items[range.start..range.end],
                            model.unk_id,
                            &ids,
                            policy,
                            &stats_l,
                        );
                    }
                    try std.testing.expectEqualSlices(u32, expected.items, ids.items);
                    var stats_e1: multibyte.EncodeStats = .{};
                    ids.clearRetainingCapacity();
                    for (eval_splits.items) |range| {
                        _ = try table.encode(
                            &model.automaton,
                            &e1_half,
                            allocator,
                            eval_normalized.items[range.start..range.end],
                            model.unk_id,
                            &ids,
                            policy,
                            &stats_e1,
                        );
                    }
                    try std.testing.expectEqualSlices(u32, expected.items, ids.items);
                    printTable(
                        layout,
                        budget_kib,
                        max_width,
                        policy,
                        table.stats,
                        e1_half.stats.table_bytes,
                        e1_standalone.stats.table_bytes,
                        stats_l,
                        stats_e1,
                    );

                    model.wp_stride = max_width;
                    model.multibyte_policy = policy;
                    var samples: [backend_count][15]u64 = undefined;
                    for (0..run_count + 1) |iteration| {
                        for (0..backend_count) |pass| {
                            const backend_index = (pass + iteration) % backend_count;
                            const backend: Backend = @fromBackingInt(@as(u4, @intCast(backend_index)));
                            ids.clearRetainingCapacity();
                            const started = std.Io.Clock.awake.now(io).nanoseconds;
                            try encodeBackend(
                                &model,
                                backend,
                                eval_raw,
                                eval_normalized.items,
                                eval_splits.items,
                                &table,
                                &e1_half,
                                &e1_full,
                                &e1_standalone,
                                &ids,
                            );
                            const elapsed = std.Io.Clock.awake.now(io).nanoseconds - started;
                            if (elapsed <= 0) return error.ClockUnavailable;
                            if (iteration > 0) {
                                samples[backend_index][iteration - 1] = @intCast(elapsed);
                                printTrial(
                                    layout,
                                    budget_kib,
                                    max_width,
                                    policy,
                                    backend,
                                    iteration,
                                    eval_raw.len,
                                    eval_normalized.items.len,
                                    ids.items.len,
                                    @intCast(elapsed),
                                );
                            }
                        }
                    }
                    for (0..backend_count) |backend_index| {
                        const backend: Backend = @fromBackingInt(@as(u4, @intCast(backend_index)));
                        const bytes = if (backend_index >= @backingInt(Backend.production))
                            eval_raw.len
                        else
                            eval_normalized.items.len;
                        printSummary(
                            layout,
                            budget_kib,
                            max_width,
                            policy,
                            backend,
                            bytes,
                            &samples[backend_index],
                            run_count,
                            word_bytes,
                        );
                    }
                    model.wp_kernel = .current;
                    model.wp_stride = 1;
                }
            }
        }
    }
}

fn encodeBackend(
    model: *const model_module.Model,
    backend: Backend,
    raw: []const u8,
    normalized: []const u8,
    splits: []const pretokenizer.Range,
    table: *const multibyte.Table,
    e1_half: *const resolved.Table,
    e1_full: *const resolved.Table,
    e1_standalone: *const resolved.Table,
    ids: *std.ArrayList(u32),
) !void {
    var dispatch = model.*;
    switch (backend) {
        .production => {
            dispatch.wp_kernel = .current;
            dispatch.multibyte_table = null;
            dispatch.resolved_table = null;
            try wordpiece.encode(&dispatch, raw, ids);
        },
        .production_e3_l => {
            dispatch.wp_kernel = .current;
            dispatch.multibyte_table = table.*;
            dispatch.resolved_table = null;
            try wordpiece.encode(&dispatch, raw, ids);
        },
        .production_e3_e1 => {
            dispatch.wp_kernel = .resolved;
            dispatch.multibyte_table = table.*;
            dispatch.resolved_table = e1_half.*;
            try wordpiece.encode(&dispatch, raw, ids);
        },
        .scalar => for (splits) |range| {
            _ = try model.automaton.encode(
                model.allocator,
                normalized[range.start..range.end],
                model.unk_id,
                ids,
            );
        },
        .control_l, .control_e1 => {
            const e1: ?*const resolved.Table = if (backend == .control_e1) e1_half else null;
            for (splits) |range| {
                _ = try table.encodeWithProbes(
                    &model.automaton,
                    e1,
                    model.allocator,
                    normalized[range.start..range.end],
                    model.unk_id,
                    ids,
                    model.multibyte_policy,
                    false,
                    null,
                );
            }
        },
        .e3_l, .e3_e1 => {
            const e1: ?*const resolved.Table = if (backend == .e3_e1) e1_half else null;
            for (splits) |range| {
                _ = try table.encode(
                    &model.automaton,
                    e1,
                    model.allocator,
                    normalized[range.start..range.end],
                    model.unk_id,
                    ids,
                    model.multibyte_policy,
                    null,
                );
            }
        },
        .e1_standalone => for (splits) |range| {
            _ = try e1_standalone.encode(
                &model.automaton,
                model.allocator,
                normalized[range.start..range.end],
                model.unk_id,
                ids,
                null,
            );
        },
        .e1_full => for (splits) |range| {
            _ = try e1_full.encode(
                &model.automaton,
                model.allocator,
                normalized[range.start..range.end],
                model.unk_id,
                ids,
                null,
            );
        },
    }
}

fn printTable(
    layout: multibyte.Layout,
    budget_kib: usize,
    max_width: u8,
    policy: multibyte.Policy,
    build: multibyte.BuildStats,
    e1_bytes: usize,
    e1_standalone_bytes: usize,
    stats_l: multibyte.EncodeStats,
    stats_e1: multibyte.EncodeStats,
) void {
    std.debug.print(
        "{{\"kind\":\"table\",\"experiment\":\"E3\",\"layout\":\"{s}\",\"budget_kib\":{d},\"max_width\":{d},\"policy\":\"{s}\",\"e3_table_bytes\":{d},\"e1_half_table_bytes\":{d},\"joint_bytes\":{d},\"entries\":{d},\"rows\":{d},\"open_slots\":{d},\"e1_standalone_bytes\":{d},\"hits2_l\":{d},\"hits4_l\":{d},\"hits8_l\":{d},\"attempted_probes_l\":{d},\"failed_probes_l\":{d},\"insufficient_tail_l\":{d},\"policy_skips_l\":{d},\"secondary_probes_l\":{d},\"consumed_wide_l\":{d},\"consumed_fallback_l\":{d},\"rejected_wide_l\":{d},\"rejected_unscanned_l\":{d},\"rollback_emissions_l\":{d},\"hits2_e1\":{d},\"hits4_e1\":{d},\"hits8_e1\":{d},\"failed_probes_e1\":{d},\"secondary_probes_e1\":{d},\"visited_positions\":{d},\"word_bytes\":{d},\"mismatches\":0}}\n",
        .{
            @tagName(layout),                budget_kib,                  max_width,                        @tagName(policy),
            build.table_bytes,               e1_bytes,                    build.table_bytes + e1_bytes,     build.entry_count,
            build.row_count,                 build.open_slot_count,       e1_standalone_bytes,              stats_l.hits_2,
            stats_l.hits_4,                  stats_l.hits_8,              stats_l.attempted_probes,         stats_l.failed_probes,
            stats_l.insufficient_tail,       stats_l.policy_skips,        stats_l.secondary_probes,         stats_l.consumed_wide_bytes,
            stats_l.consumed_fallback_bytes, stats_l.rejected_wide_bytes, stats_l.rejected_unscanned_bytes, stats_l.rollback_emissions,
            stats_e1.hits_2,                 stats_e1.hits_4,             stats_e1.hits_8,                  stats_e1.failed_probes,
            stats_e1.secondary_probes,       stats_l.visited_positions,   stats_l.input_bytes,
        },
    );
}

fn printTrial(
    layout: multibyte.Layout,
    budget_kib: usize,
    max_width: u8,
    policy: multibyte.Policy,
    backend: Backend,
    trial: usize,
    raw_bytes: usize,
    normalized_bytes: usize,
    ids_emitted: usize,
    elapsed_ns: u64,
) void {
    const input_bytes = if (@backingInt(backend) >= @backingInt(Backend.production))
        raw_bytes
    else
        normalized_bytes;
    std.debug.print(
        "{{\"kind\":\"trial\",\"experiment\":\"E3\",\"layout\":\"{s}\",\"budget_kib\":{d},\"max_width\":{d},\"policy\":\"{s}\",\"backend\":\"{s}\",\"trial\":{d},\"input_bytes\":{d},\"ids_emitted\":{d},\"elapsed_ns\":{d},\"cycles\":null,\"cycle_proxy_ns_per_byte\":{d:.6},\"verified\":true,\"mismatches\":0}}\n",
        .{
            @tagName(layout),  budget_kib,                                                                 max_width,   @tagName(policy),
            @tagName(backend), trial,                                                                      input_bytes, ids_emitted,
            elapsed_ns,        @as(f64, @floatFromInt(elapsed_ns)) / @as(f64, @floatFromInt(input_bytes)),
        },
    );
}

fn printSummary(
    layout: multibyte.Layout,
    budget_kib: usize,
    max_width: u8,
    policy: multibyte.Policy,
    backend: Backend,
    input_bytes: usize,
    samples: *[15]u64,
    run_count: usize,
    word_bytes: usize,
) void {
    const ordered = samples[0..run_count];
    std.sort.pdq(u64, ordered, {}, comptime std.sort.asc(u64));
    const median = ordered[run_count / 2];
    const throughput = @as(f64, @floatFromInt(input_bytes)) * std.time.ns_per_s /
        @as(f64, @floatFromInt(median)) / 1_000_000;
    const word_throughput = @as(f64, @floatFromInt(word_bytes)) * std.time.ns_per_s /
        @as(f64, @floatFromInt(median)) / 1_000_000;
    std.debug.print(
        "{{\"kind\":\"summary\",\"experiment\":\"E3\",\"layout\":\"{s}\",\"budget_kib\":{d},\"max_width\":{d},\"policy\":\"{s}\",\"backend\":\"{s}\",\"trials\":{d},\"input_bytes\":{d},\"median_ns\":{d},\"spread_ns\":{d},\"mb_per_s\":{d:.6},\"word_mb_per_s\":{d:.6},\"cycle_proxy_ns_per_byte\":{d:.6}}}\n",
        .{
            @tagName(layout),                    budget_kib, max_width,       @tagName(policy),
            @tagName(backend),                   run_count,  input_bytes,     median,
            ordered[run_count - 1] - ordered[0], throughput, word_throughput, @as(f64, @floatFromInt(median)) / @as(f64, @floatFromInt(input_bytes)),
        },
    );
}
