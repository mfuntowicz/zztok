// Production-load environment smoke: default, AC, and certified T5 paths.
const std = @import("std");
const zztok = @import("zztok");

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("smoke_unigram_env: {s}\n", .{@errorName(err)});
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
    var empty = std.process.Environ.Map.init(gpa);
    defer empty.deinit();
    var control = try zztok.unigram.compileFromJsonWithEnvironment(gpa, source, &empty);
    defer control.deinit();
    var candidate = try zztok.unigram.compileFromJson(gpa, source);
    defer candidate.deinit();
    try std.testing.expectEqual(zztok.unigram.Kernel.current, control.vocabulary.kernel);
    try std.testing.expectEqual(zztok.unigram.dominance.Mode.off, control.vocabulary.dominance_mode);
    try std.testing.expect(control.vocabulary.ac_matcher == null);
    try std.testing.expect(control.vocabulary.dominance_audit == null);

    const input = "hello ▁Its ▁mes 🤖";
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(gpa);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(gpa);
    try zztok.unigram.encode(&control, input, &expected);
    try zztok.unigram.encode(&candidate, input, &actual);
    try std.testing.expectEqualSlices(u32, expected.items, actual.items);

    const report = candidate.backendReport();
    if (candidate.vocabulary.kernel == .current) {
        try std.testing.expect(candidate.vocabulary.ac_matcher == null);
        try std.testing.expect(candidate.vocabulary.ac_compact_matcher == null);
    } else {
        try std.testing.expect(candidate.vocabulary.ac_matcher != null);
        try std.testing.expectEqual(@as(u64, input.len), report.ac_input_bytes);
        try std.testing.expectEqual(@as(?f64, 1.0), report.ac_fraction);
    }
    if (candidate.vocabulary.dominance_mode == .off) {
        try std.testing.expect(candidate.vocabulary.dominance_audit == null);
    }
    if (candidate.vocabulary.dominance_mode == .certified) {
        const audit = candidate.vocabulary.dominance_audit.?;
        try std.testing.expect(audit.isStaticallySuppressed(6385));
        try std.testing.expect(audit.isStaticallySuppressed(8853));
        try std.testing.expectEqual(@as(u64, input.len), report.certified_input_bytes);
        try std.testing.expectEqual(@as(?f64, 1.0), report.certified_fraction);
        var scratch: zztok.unigram.viterbi.Scratch = .empty;
        defer scratch.deinit(gpa);
        var trace: zztok.unigram.viterbi.Trace = .empty;
        defer trace.deinit(gpa);
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(gpa);
        try candidate.vocabulary.traceAcLattice(
            gpa,
            gpa,
            &scratch,
            "▁Its",
            &ids,
            .ac_outputs,
            &trace,
        );
        for (trace.edges.items) |edge| {
            if (edge.id == 6385 and edge.kind == .known) return error.SuppressedTerminalPresent;
        }
    }
    std.debug.print(
        "SMOKE kernel={s} dominance={s} ids_equal=true " ++
            "input_bytes={d} ac_input_bytes={d} certified_input_bytes={d}\n",
        .{
            @tagName(report.kernel),
            @tagName(report.dominance),
            report.input_bytes,
            report.ac_input_bytes,
            report.certified_input_bytes,
        },
    );
}
