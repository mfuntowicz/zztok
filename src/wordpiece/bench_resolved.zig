const std = @import("std");
const model_module = @import("model.zig");
const normalizer = @import("normalizer.zig");
const pretokenizer = @import("pretokenizer.zig");
const resolved = @import("resolved.zig");
const wordpiece = @import("wordpiece.zig");

const model_path = "vendor/tokbench/data/models/bert-base-uncased/tokenizer.json";
const corpus_path = "fixtures/english.txt";
const model_sha256 = "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98";
const corpus_sha256 = "dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196";
const source_commit = "2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c";
const Mode = enum {
    lin,
    resolved,
    production,
    production_resolved,
};
const mode_count = std.meta.tags(Mode).len;

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("bench_wordpiece_resolved: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn run(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var run_count: usize = 5;
    var layout_filter: ?resolved.Layout = null;
    var budget_filter: ?usize = null;
    var argument_index: usize = 1;
    while (argument_index < args.len) {
        const argument = args[argument_index];
        if (argument_index + 1 >= args.len) return error.InvalidArguments;
        const value = args[argument_index + 1];
        if (std.mem.eql(u8, argument, "--runs")) {
            run_count = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, argument, "--layout")) {
            layout_filter = std.meta.stringToEnum(resolved.Layout, value) orelse {
                return error.InvalidArguments;
            };
        } else if (std.mem.eql(u8, argument, "--budget-kib")) {
            budget_filter = try std.fmt.parseInt(usize, value, 10);
        } else {
            return error.InvalidArguments;
        }
        argument_index += 2;
    }
    if (run_count < 5 or run_count > 15 or run_count % 2 == 0) {
        return error.InvalidArguments;
    }

    const source = try std.Io.Dir.cwd().readFileAlloc(
        io,
        model_path,
        allocator,
        .limited(2 * 1024 * 1024),
    );
    defer allocator.free(source);
    var model = try model_module.compileFromJson(allocator, source);
    defer model.deinit();
    std.debug.assert(model.wp_kernel == .current);
    std.debug.assert(model.resolved_table == null);
    const corpus = try std.Io.Dir.cwd().readFileAlloc(
        io,
        corpus_path,
        allocator,
        .limited(8 * 1024 * 1024),
    );
    defer allocator.free(corpus);

    var normalized: std.ArrayList(u8) = .empty;
    defer normalized.deinit(allocator);
    var splits: std.ArrayList(pretokenizer.Range) = .empty;
    defer splits.deinit(allocator);
    try normalizer.normalize(allocator, corpus, &normalized);
    try pretokenizer.split(allocator, normalized.items, &splits);
    var profile = try resolved.Profile.collectVocabulary(
        allocator,
        &model.automaton,
        model.vocab_strings,
        model.vocab_offsets,
    );
    defer profile.deinit(allocator);

    var lin_expected: std.ArrayList(u32) = .empty;
    defer lin_expected.deinit(allocator);
    for (splits.items) |range| {
        _ = try model.automaton.encode(
            allocator,
            normalized.items[range.start..range.end],
            model.unk_id,
            &lin_expected,
        );
    }
    var production_expected: std.ArrayList(u32) = .empty;
    defer production_expected.deinit(allocator);
    try wordpiece.encode(&model, corpus, &production_expected);
    try std.testing.expectEqualSlices(u32, production_expected.items, lin_expected.items);

    const budgets = [_]usize{ 32, 64, 128, 256, 1024 };
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(allocator);
    for (std.meta.tags(resolved.Layout)) |layout| {
        if (layout_filter) |selected| {
            if (layout != selected) continue;
        }
        for (budgets) |budget_kib| {
            if (budget_filter) |selected| {
                if (budget_kib != selected) continue;
            }
            const budget_bytes = budget_kib * 1024;
            var table = try resolved.Table.build(
                allocator,
                &model.automaton,
                &profile,
                layout,
                budget_bytes,
            );
            std.debug.assert(table.stats.table_bytes <= budget_bytes);
            try table.validate(allocator, &model.automaton);
            var encode_stats: resolved.EncodeStats = .{};
            ids.clearRetainingCapacity();
            for (splits.items) |range| {
                _ = try table.encode(
                    &model.automaton,
                    allocator,
                    normalized.items[range.start..range.end],
                    model.unk_id,
                    &ids,
                    &encode_stats,
                );
            }
            try std.testing.expectEqualSlices(u32, lin_expected.items, ids.items);
            printTableRow(layout, budget_kib, table.stats, encode_stats);

            // Move ownership into the model so the exact public dispatch path is
            // measured in addition to the isolated normalized-word kernel.
            model.resolved_table = table;
            model.wp_kernel = .resolved;
            var samples: [mode_count][15]u64 = undefined;
            var id_counts: [mode_count]usize = @splat(0);
            for (0..run_count + 1) |iteration| {
                for (0..mode_count) |pass| {
                    const mode_index = (pass + iteration) % mode_count;
                    const mode: Mode = @fromBackingInt(@as(u2, @intCast(mode_index)));
                    ids.clearRetainingCapacity();
                    const started = std.Io.Clock.awake.now(io).nanoseconds;
                    try encodeMode(&model, mode, corpus, normalized.items, splits.items, &ids);
                    const elapsed_ns = std.Io.Clock.awake.now(io).nanoseconds - started;
                    if (elapsed_ns <= 0) return error.ClockUnavailable;
                    id_counts[mode_index] = ids.items.len;
                    if (iteration > 0) {
                        samples[mode_index][iteration - 1] = @intCast(elapsed_ns);
                        printTimingRow(
                            layout,
                            budget_kib,
                            mode,
                            iteration,
                            corpus.len,
                            normalized.items.len,
                            ids.items.len,
                            @intCast(elapsed_ns),
                            table.stats.table_bytes,
                            encode_stats.fallback_word_bytes,
                        );
                    }
                }
            }
            for (0..mode_count) |mode_index| {
                if (id_counts[mode_index] != production_expected.items.len) {
                    return error.DifferentialMismatch;
                }
                const mode: Mode = @fromBackingInt(@as(u2, @intCast(mode_index)));
                const ordered = samples[mode_index][0..run_count];
                std.sort.pdq(u64, ordered, {}, comptime std.sort.asc(u64));
                printSummaryRow(
                    layout,
                    budget_kib,
                    mode,
                    corpus.len,
                    normalized.items.len,
                    id_counts[mode_index],
                    ordered,
                    table.stats.table_bytes,
                );
            }
            if (model.resolved_table) |*owned_table| owned_table.deinit(allocator);
            model.resolved_table = null;
            model.wp_kernel = .current;
        }
    }
}

fn encodeMode(
    model: *const model_module.Model,
    mode: Mode,
    corpus: []const u8,
    normalized: []const u8,
    splits: []const pretokenizer.Range,
    ids: *std.ArrayList(u32),
) !void {
    switch (mode) {
        .production, .production_resolved => try wordpiece.encode(model, corpus, ids),
        .lin => for (splits) |range| {
            _ = try model.automaton.encode(
                model.allocator,
                normalized[range.start..range.end],
                model.unk_id,
                ids,
            );
        },
        .resolved => {
            const table = if (model.resolved_table) |*table| table else unreachable;
            for (splits) |range| {
                _ = try table.encode(
                    &model.automaton,
                    model.allocator,
                    normalized[range.start..range.end],
                    model.unk_id,
                    ids,
                    null,
                );
            }
        },
    }
}

fn modeBytes(mode: Mode, raw_bytes: usize, normalized_bytes: usize) usize {
    return switch (mode) {
        .lin, .resolved => normalized_bytes,
        .production, .production_resolved => raw_bytes,
    };
}

fn printTableRow(
    layout: resolved.Layout,
    budget_kib: usize,
    build: resolved.BuildStats,
    encode: resolved.EncodeStats,
) void {
    const total_word_bytes = encode.resolved_word_bytes + encode.fallback_word_bytes;
    const resolved_fraction = @as(f64, @floatFromInt(encode.resolved_word_bytes)) /
        @as(f64, @floatFromInt(total_word_bytes));
    const total_actions = encode.resolved_actions + encode.fallback_actions;
    const action_fraction = @as(f64, @floatFromInt(encode.resolved_actions)) /
        @as(f64, @floatFromInt(total_actions));
    std.debug.print(
        "{{\"kind\":\"table\",\"experiment\":\"E1\",\"variant\":\"resolved-{s}-{d}KiB\",\"layout\":\"{s}\",\"budget_kib\":{d},\"table_bytes\":{d},\"row_map_bytes\":{d},\"exception_metadata_bytes\":{d},\"action_bytes\":{d},\"emitted_sequence_bytes\":{d},\"stored_actions\":{d},\"represented_actions\":{d},\"end_actions\":{d},\"selected_states\":{d},\"unique_rows\":{d},\"unique_sequences\":{d},\"emitted_ids\":{d},\"resolved_word_fraction\":{d:.6},\"resolved_action_fraction\":{d:.6}",
        .{
            @tagName(layout),             budget_kib,                @tagName(layout),               budget_kib,
            build.table_bytes,            build.row_map_bytes,       build.exception_metadata_bytes, build.action_bytes,
            build.emitted_sequence_bytes, build.stored_action_count, build.represented_action_count, build.end_action_count,
            build.selected_state_count,   build.unique_row_count,    build.unique_sequence_count,    build.emitted_id_count,
            resolved_fraction,            action_fraction,
        },
    );
    std.debug.print(
        ",\"failure_steps_avoided\":{d},\"fallback_failure_steps\":{d},\"direct_dat_hits\":{d},\"resolved_step_actions\":{d},\"resolved_end_actions\":{d},\"resolved_reject_actions\":{d},\"fallback_step_actions\":{d},\"fallback_end_actions\":{d},\"fallback_reject_actions\":{d},\"consumed_bytes\":{d},\"unscanned_bytes\":{d},\"total_word_bytes\":{d},\"single_emission_actions\":{d},\"multi_emission_actions\":{d},\"resolved_word_bytes\":{d},\"fallback_word_bytes\":{d}}}\n",
        .{
            encode.failure_steps_avoided,   encode.fallback_failure_steps,
            encode.direct_transitions,      encode.resolved_step_actions,
            encode.resolved_end_actions,    encode.resolved_reject_actions,
            encode.fallback_step_actions,   encode.fallback_end_actions,
            encode.fallback_reject_actions, encode.consumed_bytes,
            encode.unscanned_bytes,         encode.total_word_bytes,
            encode.single_emission_actions, encode.multi_emission_actions,
            encode.resolved_word_bytes,     encode.fallback_word_bytes,
        },
    );
}

fn printTimingRow(
    layout: resolved.Layout,
    budget_kib: usize,
    mode: Mode,
    trial: usize,
    raw_bytes: usize,
    normalized_bytes: usize,
    ids_emitted: usize,
    elapsed_ns: u64,
    table_bytes: usize,
    fallback_bytes: u64,
) void {
    const input_bytes = modeBytes(mode, raw_bytes, normalized_bytes);
    const cycle_proxy = @as(f64, @floatFromInt(elapsed_ns)) /
        @as(f64, @floatFromInt(input_bytes));
    std.debug.print(
        "{{\"kind\":\"trial\",\"experiment\":\"E1\",\"variant\":\"{s}-{s}-{d}KiB\",\"control\":\"{s}\",\"model_sha256\":\"{s}\",\"corpus_sha256\":\"{s}\",\"slice_manifest_sha256\":null,\"source_commit\":\"{s}\",\"cpu_part\":\"Cortex-A725\",\"cpu_index\":0,\"worker_count\":1,\"trial\":{d},\"cache_policy\":\"warm-code-repeated-corpus\",\"verified\":true,\"mismatches\":0,\"input_bytes\":{d},\"ids_emitted\":{d},\"elapsed_ns\":{d},\"cycles\":null,\"cycle_proxy_ns_per_byte\":{d:.6},\"accepted_bytes\":{d},\"fallback_bytes\":{d},\"shared_table_bytes\":{d},\"worker_peak_bytes\":null,\"status\":\"measured\"}}\n",
        .{
            @tagName(mode), @tagName(layout),                                            budget_kib,
            switch (mode) {
                .lin, .production => "pre-change-and-current-control",
                .resolved => "lin",
                .production_resolved => "production",
            },
            model_sha256,   corpus_sha256,                                               source_commit,
            trial,          input_bytes,                                                 ids_emitted,
            elapsed_ns,     cycle_proxy,                                                 input_bytes,
            fallback_bytes, if (mode == .lin or mode == .production) 0 else table_bytes,
        },
    );
}

fn printSummaryRow(
    layout: resolved.Layout,
    budget_kib: usize,
    mode: Mode,
    raw_bytes: usize,
    normalized_bytes: usize,
    ids_emitted: usize,
    ordered_samples: []const u64,
    table_bytes: usize,
) void {
    const input_bytes = modeBytes(mode, raw_bytes, normalized_bytes);
    const median_ns = ordered_samples[ordered_samples.len / 2];
    const spread_ns = ordered_samples[ordered_samples.len - 1] - ordered_samples[0];
    const throughput = @as(f64, @floatFromInt(input_bytes)) * std.time.ns_per_s /
        @as(f64, @floatFromInt(median_ns)) / 1_000_000;
    const cycle_proxy = @as(f64, @floatFromInt(median_ns)) /
        @as(f64, @floatFromInt(input_bytes));
    std.debug.print(
        "{{\"kind\":\"summary\",\"experiment\":\"E1\",\"variant\":\"{s}-{s}-{d}KiB\",\"trials\":{d},\"median_ns\":{d},\"spread_ns\":{d},\"mb_per_s\":{d:.6},\"cycle_proxy_ns_per_byte\":{d:.6},\"input_bytes\":{d},\"ids_emitted\":{d},\"shared_table_bytes\":{d}}}\n",
        .{
            @tagName(mode), @tagName(layout), budget_kib,                                                  ordered_samples.len,
            median_ns,      spread_ns,        throughput,                                                  cycle_proxy,
            input_bytes,    ids_emitted,      if (mode == .lin or mode == .production) 0 else table_bytes,
        },
    );
}
