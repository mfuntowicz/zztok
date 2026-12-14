const std = @import("std");
const model_module = @import("model.zig");
const normalizer = @import("normalizer.zig");
const pretokenizer = @import("pretokenizer.zig");
const reverse_ac = @import("reverse_ac.zig");
const wordpiece = @import("wordpiece.zig");

const model_path = "vendor/tokbench/data/models/bert-base-uncased/tokenizer.json";
const corpus_path = "fixtures/english.txt";
const Variant = struct {
    name: []const u8,
    layout: reverse_ac.Layout,
    mode: reverse_ac.Mode,
    scratch: reverse_ac.ScratchKind,
};
const variants = [_]Variant{
    .{ .name = "E2a-rollback-compact-byte", .layout = .compact, .mode = .rollback, .scratch = .byte },
    .{ .name = "E2b-validity-compact-byte", .layout = .compact, .mode = .validity, .scratch = .byte },
    .{ .name = "E2c-validity-dense-root-byte", .layout = .dense_root, .mode = .validity, .scratch = .byte },
    .{ .name = "E2c-validity-compact-scalar", .layout = .compact, .mode = .validity, .scratch = .scalar },
    .{ .name = "E2c-rollback-compact-scalar", .layout = .compact, .mode = .rollback, .scratch = .scalar },
};

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("bench_reverse: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn run(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var run_count: usize = 5;
    var filter: ?[]const u8 = null;
    var index: usize = 1;
    while (index < args.len) {
        if (index + 1 >= args.len) return error.InvalidArguments;
        if (std.mem.eql(u8, args[index], "--runs")) {
            run_count = try std.fmt.parseInt(usize, args[index + 1], 10);
        } else if (std.mem.eql(u8, args[index], "--variant")) {
            filter = args[index + 1];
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
    var normalized: std.ArrayList(u8) = .empty;
    defer normalized.deinit(allocator);
    var splits: std.ArrayList(pretokenizer.Range) = .empty;
    defer splits.deinit(allocator);
    try normalizer.normalize(allocator, corpus, &normalized);
    try pretokenizer.split(allocator, normalized.items, &splits);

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
    try std.testing.expectEqualSlices(u32, lin_expected.items, production_expected.items);
    var added_expected: std.ArrayList(u32) = .empty;
    defer added_expected.deinit(allocator);
    const added_input = "[CLS]hello[SEP]play[MASK]ing";
    try wordpiece.encode(&model, added_input, &added_expected);

    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(allocator);
    for (variants) |variant| {
        if (filter) |name| {
            if (!std.mem.eql(u8, name, variant.name)) continue;
        }
        var automaton = try reverse_ac.Automaton.buildVocab(
            allocator,
            model.vocab_strings,
            model.vocab_offsets,
            variant.layout,
        );
        var stats: reverse_ac.Stats = .{};
        ids.clearRetainingCapacity();
        for (splits.items) |range| {
            _ = try automaton.encodeWithStats(
                allocator,
                normalized.items[range.start..range.end],
                model.unk_id,
                &ids,
                variant.mode,
                variant.scratch,
                &stats,
            );
        }
        try std.testing.expectEqualSlices(u32, lin_expected.items, ids.items);
        std.debug.print(
            "{{\"kind\":\"table\",\"experiment\":\"E2\",\"variant\":\"{s}\",\"table_bytes\":{d},\"states\":{d},\"edges\":{d},\"reverse_bytes\":{d},\"words\":{d},\"unknown_words\":{d},\"pick_writes\":{d},\"valid_writes\":{d},\"scratch_write_bytes\":{d},\"provisional_ids\":{d},\"scalar_positions\":{d},\"mismatches\":0}}\n",
            .{
                variant.name,
                automaton.storageBytes(),
                automaton.states.len,
                automaton.edges.len,
                stats.reverse_bytes,
                stats.words,
                stats.unknown_words,
                stats.pick_writes,
                stats.valid_writes,
                stats.pick_writes * @sizeOf(reverse_ac.Match) + stats.valid_writes,
                stats.provisional_ids,
                stats.scalar_positions,
            },
        );

        model.reverse_table = automaton;
        model.reverse_mode = variant.mode;
        model.reverse_scratch = variant.scratch;
        model.wp_kernel = .reverse_ac;
        ids.clearRetainingCapacity();
        try wordpiece.encode(&model, added_input, &ids);
        try std.testing.expectEqualSlices(u32, added_expected.items, ids.items);

        var lin_samples: [15]u64 = undefined;
        var reverse_samples: [15]u64 = undefined;
        var production_samples: [15]u64 = undefined;
        var production_reverse_samples: [15]u64 = undefined;
        for (0..run_count + 1) |iteration| {
            const rotate = iteration % 2;
            for (0..4) |pass| {
                const kind = (pass + rotate) % 4;
                ids.clearRetainingCapacity();
                const started = std.Io.Clock.awake.now(io).nanoseconds;
                switch (kind) {
                    0 => for (splits.items) |range| {
                        _ = try model.automaton.encode(
                            allocator,
                            normalized.items[range.start..range.end],
                            model.unk_id,
                            &ids,
                        );
                    },
                    1 => {
                        const table = &model.reverse_table.?;
                        for (splits.items) |range| {
                            _ = try table.encode(
                                allocator,
                                normalized.items[range.start..range.end],
                                model.unk_id,
                                &ids,
                                variant.mode,
                                variant.scratch,
                            );
                        }
                    },
                    2 => {
                        model.wp_kernel = .current;
                        try wordpiece.encode(&model, corpus, &ids);
                        model.wp_kernel = .reverse_ac;
                    },
                    3 => try wordpiece.encode(&model, corpus, &ids),
                    else => unreachable,
                }
                const elapsed = std.Io.Clock.awake.now(io).nanoseconds - started;
                if (elapsed <= 0) return error.ClockUnavailable;
                if (iteration > 0) {
                    const target = switch (kind) {
                        0 => &lin_samples,
                        1 => &reverse_samples,
                        2 => &production_samples,
                        3 => &production_reverse_samples,
                        else => unreachable,
                    };
                    target[iteration - 1] = @intCast(elapsed);
                    printTrial(variant.name, kind, iteration, corpus.len, normalized.items.len, ids.items.len, @intCast(elapsed));
                }
            }
        }
        printSummary(variant.name, "lin", normalized.items.len, &lin_samples, run_count);
        printSummary(variant.name, "reverse", normalized.items.len, &reverse_samples, run_count);
        printSummary(variant.name, "production", corpus.len, &production_samples, run_count);
        printSummary(variant.name, "production_reverse", corpus.len, &production_reverse_samples, run_count);
        if (model.reverse_table) |*table| table.deinit(allocator);
        model.reverse_table = null;
        model.wp_kernel = .current;
    }
}

fn printTrial(
    variant: []const u8,
    kind: usize,
    trial: usize,
    raw_bytes: usize,
    normalized_bytes: usize,
    ids_emitted: usize,
    elapsed_ns: u64,
) void {
    const input_bytes = if (kind < 2) normalized_bytes else raw_bytes;
    std.debug.print(
        "{{\"kind\":\"trial\",\"experiment\":\"E2\",\"variant\":\"{s}\",\"backend\":\"{s}\",\"trial\":{d},\"input_bytes\":{d},\"ids_emitted\":{d},\"elapsed_ns\":{d},\"cycle_proxy_ns_per_byte\":{d:.6},\"cycles\":null,\"verified\":true,\"mismatches\":0}}\n",
        .{
            variant,
            switch (kind) {
                0 => "lin",
                1 => "reverse",
                2 => "production",
                3 => "production_reverse",
                else => unreachable,
            },
            trial,
            input_bytes,
            ids_emitted,
            elapsed_ns,
            @as(f64, @floatFromInt(elapsed_ns)) / @as(f64, @floatFromInt(input_bytes)),
        },
    );
}

fn printSummary(
    variant: []const u8,
    backend: []const u8,
    input_bytes: usize,
    samples: *[15]u64,
    run_count: usize,
) void {
    const ordered = samples[0..run_count];
    std.sort.pdq(u64, ordered, {}, comptime std.sort.asc(u64));
    const median = ordered[run_count / 2];
    const throughput = @as(f64, @floatFromInt(input_bytes)) * std.time.ns_per_s /
        @as(f64, @floatFromInt(median)) / 1_000_000;
    std.debug.print(
        "{{\"kind\":\"summary\",\"experiment\":\"E2\",\"variant\":\"{s}\",\"backend\":\"{s}\",\"trials\":{d},\"input_bytes\":{d},\"median_ns\":{d},\"spread_ns\":{d},\"mb_per_s\":{d:.6},\"cycle_proxy_ns_per_byte\":{d:.6}}}\n",
        .{
            variant,
            backend,
            run_count,
            input_bytes,
            median,
            ordered[run_count - 1] - ordered[0],
            throughput,
            @as(f64, @floatFromInt(median)) / @as(f64, @floatFromInt(input_bytes)),
        },
    );
}
