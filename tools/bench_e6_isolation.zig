// Isolates E6 optional dispatch from the direct current-kernel entry.
const std = @import("std");
const zztok = @import("zztok");

const runs_max = 15;
const repetitions = 1024;
const Variant = enum { dispatch, isolated };

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("bench_e6_isolation: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn run(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const source = try std.Io.Dir.cwd().readFileAlloc(
        io,
        "vendor/tokbench/data/models/t5-base/tokenizer.json",
        gpa,
        .limited(32 * 1024 * 1024),
    );
    defer gpa.free(source);
    var model = try zztok.unigram.compileFromJson(gpa, source);
    defer model.deinit();
    try zztok.unigram.selectKernel(&model, "current", "full");
    try zztok.unigram.selectDominance(&model, "off", "masked", false);
    try std.testing.expect(model.vocabulary.ac_matcher == null);
    try std.testing.expect(model.vocabulary.ac_compact_matcher == null);
    try std.testing.expect(model.vocabulary.dominance_audit == null);
    std.debug.print("ISOLATION ac_matcher_allocated=false ac_compact_allocated=false audit_allocated=false\n", .{});

    const text = try std.Io.Dir.cwd().readFileAlloc(
        io,
        "fixtures/english.txt",
        gpa,
        .limited(64 * 1024 * 1024),
    );
    defer gpa.free(text);
    const input = text[0 .. 16 * 1024];
    var normalized: std.ArrayList(u8) = .empty;
    defer normalized.deinit(gpa);
    var packed_bytes: std.ArrayList(u8) = .empty;
    defer packed_bytes.deinit(gpa);
    var ranges: std.ArrayList(zztok.sentencepiece.pre_tokenizer.Range) = .empty;
    defer ranges.deinit(gpa);
    try model.chars_map.normalize(gpa, input, &normalized);
    try zztok.sentencepiece.pre_tokenizer.split(
        gpa,
        normalized.items,
        &packed_bytes,
        &ranges,
    );
    var scratch: zztok.unigram.viterbi.Scratch = .empty;
    defer scratch.deinit(gpa);
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(gpa);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    for (ranges.items) |range| {
        const piece = packed_bytes.items[range.start..range.end];
        try model.vocabulary.encodeCurrentIsolated(
            gpa,
            gpa,
            &scratch,
            piece,
            &expected,
            .{ .use_certified = true, .stats = {} },
        );
        try model.vocabulary.encodeWithScratch(
            gpa,
            gpa,
            &scratch,
            piece,
            &ids,
            .{ .use_certified = true, .stats = {} },
        );
    }
    try std.testing.expectEqualSlices(u32, expected.items, ids.items);

    var elapsed: [2][runs_max]u64 = undefined;
    for (0..runs_max) |run_index| {
        for (0..2) |order_index| {
            const variant_index = (order_index + run_index) % 2;
            const variant: Variant = if (variant_index == 0) .dispatch else .isolated;
            const started = std.Io.Clock.awake.now(io).nanoseconds;
            for (0..repetitions) |_| {
                ids.clearRetainingCapacity();
                for (ranges.items) |range| {
                    const piece = packed_bytes.items[range.start..range.end];
                    if (variant == .dispatch) {
                        try model.vocabulary.encodeWithScratch(
                            gpa,
                            gpa,
                            &scratch,
                            piece,
                            &ids,
                            .{ .use_certified = true, .stats = {} },
                        );
                    } else {
                        try model.vocabulary.encodeCurrentIsolated(
                            gpa,
                            gpa,
                            &scratch,
                            piece,
                            &ids,
                            .{ .use_certified = true, .stats = {} },
                        );
                    }
                }
            }
            const finished = std.Io.Clock.awake.now(io).nanoseconds;
            if (finished <= started) return error.ClockUnavailable;
            const elapsed_ns: u64 = @intCast(finished - started);
            elapsed[variant_index][run_index] = elapsed_ns;
            try std.testing.expectEqualSlices(u32, expected.items, ids.items);
            std.debug.print(
                "RESULT variant={s} trial={d} elapsed_ns={d} input_bytes={d} " ++
                    "ids_emitted={d} mbps={d:.6} mismatches=0\n",
                .{
                    @tagName(variant),
                    run_index + 1,
                    elapsed_ns,
                    input.len * repetitions,
                    ids.items.len,
                    throughput(input.len * repetitions, elapsed_ns),
                },
            );
        }
    }
    try std.testing.expect(model.vocabulary.ac_matcher == null);
    try std.testing.expect(model.vocabulary.ac_compact_matcher == null);
    for ([_]Variant{ .dispatch, .isolated }, 0..) |variant, variant_index| {
        var values: [runs_max]f64 = undefined;
        for (elapsed[variant_index], 0..) |elapsed_ns, index| {
            values[index] = throughput(input.len * repetitions, elapsed_ns);
        }
        std.sort.pdq(f64, &values, {}, comptime std.sort.asc(f64));
        std.debug.print(
            "SUMMARY variant={s} iters={d} median_mbps={d:.6} min_mbps={d:.6} max_mbps={d:.6}\n",
            .{
                @tagName(variant),
                runs_max,
                values[runs_max / 2],
                values[0],
                values[runs_max - 1],
            },
        );
    }
}

fn throughput(input_bytes: usize, elapsed_ns: u64) f64 {
    const seconds = @as(f64, @floatFromInt(elapsed_ns)) / std.time.ns_per_s;
    return @as(f64, @floatFromInt(input_bytes)) / seconds / 1e6;
}
