// Item 1 ceiling-crossing benchmark (review pass required it before closing
// the performance review; both policies pinned explicitly). Run:
//   zig run -OReleaseFast --dep zztok -Mroot=tools/bench_ceiling.zig -Mzztok=src/root.zig
//
// Compares the historical staging policy (decode_scratch_bytes_max = 0:
// <=16 KiB stack scratch, then two-pass) against EXPLICIT 1 MiB retention at
// decoded-output sizes just below / just above the ceiling and at 2 MiB.
// Both policies are pinned explicitly (review pass requirement: after the
// default reversed to 0, an unpinned 'current' side would silently compare
// identical configurations). The production default is 0 = historical. The regression mechanism under test: a decode just
// above 1 MiB stages ~1 MiB into retained scratch, discards it, and restarts
// via two-pass — versus discarding only ~16 KiB historically. Item 4 (inline
// vocab) is held constant: same model, same ids, only the ceiling varies.
const std = @import("std");
const zztok = @import("zztok");
const worker_module = zztok.worker;
const compile = zztok.compile;
const decode = zztok.decode;

const runs: usize = 5;
const mib: usize = 1024 * 1024;

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("ceiling_bench: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn elapsedNs(io: std.Io, started: i128) u64 {
    const elapsed = std.Io.Clock.awake.now(io).nanoseconds - started;
    if (elapsed <= 0) return 1;
    return @intCast(elapsed);
}

fn median(sorted: *[runs]u64) u64 {
    std.mem.sort(u64, sorted, {}, std.sort.asc(u64));
    return sorted[runs / 2];
}

/// Largest id prefix whose decoded size fits `target` (binary search over
/// prefix length using the public exact-size counter).
fn prefixForTarget(
    model: *const zztok.model.Model,
    all_ids: []const u32,
    target: usize,
) []const u32 {
    var lo: usize = 0;
    var hi: usize = all_ids.len;
    while (lo < hi) {
        const mid = lo + (hi - lo + 1) / 2;
        const size = decode.countDecodeBytes(model, all_ids[0..mid]) catch 0;
        if (size <= target) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return all_ids[0..lo];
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

    const text = try std.Io.Dir.cwd().readFileAlloc(io, "fixtures/english.txt", gpa, .limited(8 * mib));
    defer gpa.free(text);
    var ref_worker = try worker_module.Worker.init(model, .{});
    defer ref_worker.deinit();
    var all_ids: std.ArrayList(u32) = .empty;
    defer all_ids.deinit(gpa);
    try zztok.encode.encodeAppend(&ref_worker, text, &all_ids, true);

    const targets = [_]usize{ mib - 4096, mib + 4096, 2 * mib };
    const out = try gpa.alloc(u8, 2 * mib + 64);
    defer gpa.free(out);

    for (targets) |target| {
        const ids = prefixForTarget(model, all_ids.items, target);
        var w_hist = try worker_module.Worker.init(model, .{ .decode_scratch_bytes_max = 0 });
        defer w_hist.deinit();
        var w_cur = try worker_module.Worker.init(model, .{ .decode_scratch_bytes_max = mib });
        defer w_cur.deinit();
        var t_hist: [runs]u64 = @splat(0);
        var t_cur: [runs]u64 = @splat(0);
        var i: usize = 0;
        while (i < runs) : (i += 1) {
            const hist_first = (i % 2) == 0;
            var started = std.Io.Clock.awake.now(io).nanoseconds;
            if (hist_first) {
                _ = try w_hist.decodeSlice(ids, out);
                t_hist[i] = elapsedNs(io, started);
                started = std.Io.Clock.awake.now(io).nanoseconds;
                _ = try w_cur.decodeSlice(ids, out);
                t_cur[i] = elapsedNs(io, started);
            } else {
                _ = try w_cur.decodeSlice(ids, out);
                t_cur[i] = elapsedNs(io, started);
                started = std.Io.Clock.awake.now(io).nanoseconds;
                _ = try w_hist.decodeSlice(ids, out);
                t_hist[i] = elapsedNs(io, started);
            }
        }
        const mh = median(&t_hist);
        const mc = median(&t_cur);
        const mbh = @as(f64, @floatFromInt(target)) / (@as(f64, @floatFromInt(mh)) / 1e9) / 1e6;
        const mbc = @as(f64, @floatFromInt(target)) / (@as(f64, @floatFromInt(mc)) / 1e9) / 1e6;
        std.debug.print("target {d} B (ids={d}): historical(default 0) {d:.1} MB/s | retention(1MiB explicit) {d:.1} MB/s | delta {d:.1}%\n", .{
            target, ids.len, mbh, mbc, (mbc / mbh - 1.0) * 100.0,
        });
    }
}