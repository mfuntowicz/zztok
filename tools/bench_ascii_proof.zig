// Item 7 isolated A/B (ASCII proof on vs off) on real corpora.
// Run from the repo root:
//   zig run -OReleaseFast --dep zztok -Mroot=tools/bench_ascii_proof.zig -Mzztok=src/root.zig
// Order is alternating per run (on-first / off-first) so no variant is
// systematically measured second; validation and NFC stages run per text
// regardless of pretoken-cache state, so the warm cache does not mask the
// proof's effect.
const std = @import("std");
const zztok = @import("zztok");
const worker_module = zztok.worker;
const encode_pipeline = zztok.encode;
const compile = zztok.compile;

const runs: usize = 5;

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("proof_bench: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn elapsedNs(io: std.Io, started: i128) u64 {
    const elapsed = std.Io.Clock.awake.now(io).nanoseconds - started;
    if (elapsed <= 0) return 1;
    return @intCast(elapsed);
}

fn median(sorted: *const [runs]u64) u64 {
    return sorted[runs / 2];
}

fn run(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const source = try std.Io.Dir.cwd().readFileAlloc(
        io,
        "models/qwen35-4b/tokenizer.json",
        gpa,
        .limited(32 * 1024 * 1024),
    );
    defer gpa.free(source);
    const model = try compile.compileFromJson(gpa, source);
    defer model.deinit();

    const corpus_paths = [_][]const u8{
        "fixtures/english.txt",
        "fixtures/chinese.txt",
        "fixtures/math-latex.txt",
        "fixtures/agentic-swe.txt",
    };
    for (corpus_paths) |path| {
        const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(8 * 1024 * 1024));
        defer gpa.free(text);
        var worker = try worker_module.Worker.init(model, .{ .cache_capacity = 4096 });
        defer worker.deinit();
        var out_on: std.ArrayList(u32) = .empty;
        defer out_on.deinit(gpa);
        var out_off: std.ArrayList(u32) = .empty;
        defer out_off.deinit(gpa);
        var ns_on: [runs]u64 = @splat(0);
        var ns_off: [runs]u64 = @splat(0);
        var r: usize = 0;
        while (r < runs) : (r += 1) {
            const on_first = (r % 2) == 0;
            var started = std.Io.Clock.awake.now(io).nanoseconds;
            if (on_first) {
                out_on.clearRetainingCapacity();
                try encode_pipeline.encodeAppend(&worker, text, &out_on, true);
                ns_on[r] = elapsedNs(io, started);
                started = std.Io.Clock.awake.now(io).nanoseconds;
                out_off.clearRetainingCapacity();
                try encode_pipeline.encodeAppend(&worker, text, &out_off, false);
                ns_off[r] = elapsedNs(io, started);
            } else {
                out_off.clearRetainingCapacity();
                try encode_pipeline.encodeAppend(&worker, text, &out_off, false);
                ns_off[r] = elapsedNs(io, started);
                started = std.Io.Clock.awake.now(io).nanoseconds;
                out_on.clearRetainingCapacity();
                try encode_pipeline.encodeAppend(&worker, text, &out_on, true);
                ns_on[r] = elapsedNs(io, started);
            }
        }
        if (!std.mem.eql(u32, out_on.items, out_off.items)) {
            std.debug.print("MISMATCH: proof on/off outputs differ on {s}\n", .{path});
            std.process.exit(1);
        }
        std.mem.sort(u64, &ns_on, {}, std.sort.asc(u64));
        std.mem.sort(u64, &ns_off, {}, std.sort.asc(u64));
        const gb_on = @as(f64, @floatFromInt(median(&ns_on))) / 1e9;
        const gb_off = @as(f64, @floatFromInt(median(&ns_off))) / 1e9;
        const mb_on = @as(f64, @floatFromInt(text.len)) / gb_on / 1e6;
        const mb_off = @as(f64, @floatFromInt(text.len)) / gb_off / 1e6;
        std.debug.print("{s}: proof-on {d:.2} MB/s | proof-off {d:.2} MB/s | delta {d:.1}% (ids identical)\n", .{
            path, mb_on, mb_off, (mb_on / mb_off - 1.0) * 100.0,
        });
    }
}