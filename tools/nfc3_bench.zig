// Test-only N3 end-to-end benchmark using the independent UCD stub.
// Run through tools/nfc3_bench_runner.zig so standalone SIMD tier symbols are linked.

const std = @import("std");
const zztok = @import("zztok");

const Truth = zztok.nfc_test_truth.Truth;
const Candidate = zztok.nfc_test_truth.Candidate;
const Workspace = zztok.nfc_repair.Workspace(Candidate, Truth);
const Mode = zztok.nfc_repair.Mode;
const Variant = enum { R, N3a, N3b };

const fixture_digest = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42";
const ucd_digest = "bcb61c0db3d3fc2de5d72f7b011c9deb809d0f16b06a46179196603890aaebe6";

const Options = struct {
    revision: []const u8 = "11d521646f53acdb1b70ba53964e8041f80c48c99e745fbb1e5045886ea225ed-dirty",
    corpus_path: []const u8 = "fixtures/english.txt",
    trial_pair: u32 = 0,
    quick: bool = false,
};

const N3Encoder = struct {
    worker: *zztok.worker.Worker,
    workspace: Workspace,
    stats: zztok.nfc_repair.Stats = .{},

    fn init(
        worker: *zztok.worker.Worker,
        candidate: *const Candidate,
        truth: *const Truth,
    ) N3Encoder {
        return .{
            .worker = worker,
            .workspace = Workspace.init(candidate, truth),
        };
    }

    fn deinit(self: *N3Encoder, allocator: std.mem.Allocator) void {
        self.workspace.deinit(allocator);
    }

    fn encode(
        self: *N3Encoder,
        allocator: std.mem.Allocator,
        text: []const u8,
        mode: Mode,
    ) !usize {
        self.stats = .{};
        self.worker.ids_scratch.clearRetainingCapacity();
        _ = try zztok.scanner.validateUtf8WithAsciiProof(text, true);
        self.worker.added_events.clearRetainingCapacity();
        try self.worker.added_matcher.scan(
            allocator,
            text,
            &self.worker.added_events,
        );
        var gap_start: usize = 0;
        for (self.worker.added_events.items) |event| {
            if (event.start > gap_start) {
                try self.encodeGap(allocator, text[gap_start..event.start], mode);
            }
            try self.worker.ids_scratch.append(allocator, event.id);
            gap_start = event.end;
        }
        if (gap_start < text.len) try self.encodeGap(allocator, text[gap_start..], mode);
        return self.worker.ids_scratch.items.len;
    }

    fn encodeGap(
        self: *N3Encoder,
        allocator: std.mem.Allocator,
        gap: []const u8,
        mode: Mode,
    ) !void {
        const result = try self.workspace.split(allocator, gap, mode, .{
            .input_validated = true,
        });
        self.stats.add(result.stats);
        // The result's repaired storage remains alive until the established BPE
        // consumer has materialized every ID.
        try zztok.encode.encodeFusedRanges(
            self.worker,
            result.bytes,
            result.splits,
        );
    }
};

const Workload = struct {
    name: []const u8,
    size_class: []const u8,
    bytes: []const u8,
    repetitions: usize,
};

const RunResult = struct {
    elapsed_ns: u64,
    output_ids: u64,
    stats: zztok.nfc_repair.Stats,
};

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("nfc3_bench: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn run(init: std.process.Init) !void {
    const options = try parseOptions(init);
    const allocator = init.gpa;
    const io = init.io;
    const source = try std.Io.Dir.cwd().readFileAlloc(
        io,
        "models/qwen35-4b/tokenizer.json",
        allocator,
        .limited(32 * 1024 * 1024),
    );
    defer allocator.free(source);
    const model = try zztok.compile.compileFromJson(allocator, source);
    defer model.deinit();
    var truth = try Truth.initWithIo(allocator, io);
    defer truth.deinit(allocator);
    const candidate = Candidate.init(&truth);

    var reference_worker = try zztok.worker.Worker.init(model, .{ .cache_capacity = 0 });
    defer reference_worker.deinit();
    var n3a_worker = try zztok.worker.Worker.init(model, .{ .cache_capacity = 0 });
    defer n3a_worker.deinit();
    var n3b_worker = try zztok.worker.Worker.init(model, .{ .cache_capacity = 0 });
    defer n3b_worker.deinit();
    var n3a = N3Encoder.init(&n3a_worker, &candidate, &truth);
    defer n3a.deinit(allocator);
    var n3b = N3Encoder.init(&n3b_worker, &candidate, &truth);
    defer n3b.deinit(allocator);

    var verification_worker = try zztok.worker.Worker.init(model, .{ .cache_capacity = 0 });
    defer verification_worker.deinit();
    var verification_n3a_worker = try zztok.worker.Worker.init(model, .{ .cache_capacity = 0 });
    defer verification_n3a_worker.deinit();
    var verification_n3b_worker = try zztok.worker.Worker.init(model, .{ .cache_capacity = 0 });
    defer verification_n3b_worker.deinit();
    var verification_n3a = N3Encoder.init(&verification_n3a_worker, &candidate, &truth);
    defer verification_n3a.deinit(allocator);
    var verification_n3b = N3Encoder.init(&verification_n3b_worker, &candidate, &truth);
    defer verification_n3b.deinit(allocator);

    const english = try std.Io.Dir.cwd().readFileAlloc(
        io,
        options.corpus_path,
        allocator,
        .limited(64 * 1024 * 1024),
    );
    defer allocator.free(english);
    const late_begin = try makeSeries3(allocator, 64 * 1024, 17);
    defer allocator.free(late_begin);
    const late_middle = try makeSeries3(allocator, 64 * 1024, 32 * 1024 + 15);
    defer allocator.free(late_middle);
    const late_end = try makeSeries3(allocator, 64 * 1024, 64 * 1024 - 19);
    defer allocator.free(late_end);
    const transitions = try makeSeries4Transitions(allocator, 64 * 1024);
    defer allocator.free(transitions);
    const adversarial = try makeAdversarial(allocator, if (options.quick)
        64 * 1024
    else
        1024 * 1024);
    defer allocator.free(adversarial);

    const english_len = if (options.quick) @min(english.len, 512 * 1024) else english.len;
    const series3_repetitions: usize = if (options.quick) 1 else 8;
    const workloads = [_]Workload{
        .{
            .name = "qwen35-english",
            .size_class = if (options.quick) "512KiB" else "complete-document",
            .bytes = validPrefix(english[0..english_len]),
            .repetitions = 1,
        },
        .{ .name = "series3-begin", .size_class = "64KiB", .bytes = late_begin, .repetitions = series3_repetitions },
        .{ .name = "series3-middle", .size_class = "64KiB", .bytes = late_middle, .repetitions = series3_repetitions },
        .{ .name = "series3-end", .size_class = "64KiB", .bytes = late_end, .repetitions = series3_repetitions },
        .{
            .name = "series4-transitions",
            .size_class = "64KiB",
            .bytes = transitions,
            .repetitions = if (options.quick) 1 else 4,
        },
        .{
            .name = "series4-adversarial",
            .size_class = if (options.quick) "64KiB" else "1MiB",
            .bytes = adversarial,
            .repetitions = 1,
        },
    };

    const variants = [_]Variant{ .R, .N3a, .N3b };
    for (workloads) |workload| {
        // Verification uses fresh scratch and is outside every timed region.
        const expected_ids = try encodeReference(&verification_worker, workload.bytes);
        const expected_copy = try allocator.dupe(
            u32,
            verification_worker.ids_scratch.items[0..expected_ids],
        );
        defer allocator.free(expected_copy);
        const n3a_ids = try verification_n3a.encode(allocator, workload.bytes, .n3a);
        try std.testing.expectEqualSlices(
            u32,
            expected_copy,
            verification_n3a_worker.ids_scratch.items[0..n3a_ids],
        );
        const n3b_ids = try verification_n3b.encode(allocator, workload.bytes, .n3b);
        try std.testing.expectEqualSlices(
            u32,
            expected_copy,
            verification_n3b_worker.ids_scratch.items[0..n3b_ids],
        );

        // Warm each timed worker only on disjoint data.
        const warmup = "disjoint warmup e\u{0301} \u{2713} <|im_start|>";
        _ = try encodeReference(&reference_worker, warmup);
        _ = try n3a.encode(allocator, warmup, .n3a);
        _ = try n3b.encode(allocator, warmup, .n3b);

        const rotation = options.trial_pair % variants.len;
        for (0..variants.len) |offset| {
            const variant = variants[(rotation + offset) % variants.len];
            const started_ns = std.Io.Clock.awake.now(io).nanoseconds;
            var output_ids: u64 = 0;
            var stats: zztok.nfc_repair.Stats = .{};
            for (0..workload.repetitions) |_| {
                const id_count = switch (variant) {
                    .R => try encodeReference(&reference_worker, workload.bytes),
                    .N3a => blk: {
                        const count = try n3a.encode(allocator, workload.bytes, .n3a);
                        stats.add(n3a.stats);
                        break :blk count;
                    },
                    .N3b => blk: {
                        const count = try n3b.encode(allocator, workload.bytes, .n3b);
                        stats.add(n3b.stats);
                        break :blk count;
                    },
                };
                output_ids += id_count;
                const output_pointer = switch (variant) {
                    .R => reference_worker.ids_scratch.items.ptr,
                    .N3a => n3a_worker.ids_scratch.items.ptr,
                    .N3b => n3b_worker.ids_scratch.items.ptr,
                };
                std.mem.doNotOptimizeAway(output_pointer);
            }
            const ended_ns = std.Io.Clock.awake.now(io).nanoseconds;
            std.debug.assert(ended_ns >= started_ns);
            const result: RunResult = .{
                .elapsed_ns = @intCast(ended_ns - started_ns),
                .output_ids = output_ids,
                .stats = stats,
            };
            try printRecord(options, workload, variant, result);
        }
    }
}

fn validPrefix(bytes: []const u8) []const u8 {
    var len = bytes.len;
    while (len > 0) {
        zztok.scanner.validateUtf8(bytes[0..len]) catch {
            len -= 1;
            continue;
        };
        break;
    }
    return bytes[0..len];
}

fn encodeReference(worker: *zztok.worker.Worker, text: []const u8) !usize {
    worker.ids_scratch.clearRetainingCapacity();
    try zztok.encode.encodeAppendToScratch(worker, text, true);
    return worker.ids_scratch.items.len;
}

fn printRecord(
    options: Options,
    workload: Workload,
    variant: Variant,
    result: RunResult,
) !void {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(workload.bytes, &digest, .{});
    var manifest_hex: [64]u8 = undefined;
    hexLower(&digest, &manifest_hex);
    const raw_bytes = workload.bytes.len * workload.repetitions;
    const mb_s = @as(f64, @floatFromInt(raw_bytes)) * 1_000_000_000.0 /
        @as(f64, @floatFromInt(result.elapsed_ns)) / 1_000_000.0;
    const backend = switch (variant) {
        .R => "production-localized-nfc",
        .N3a, .N3b => "test-truth-scalar-nibble+fused-qwen-scanner",
    };
    const fallback = switch (variant) {
        .R => "none",
        .N3a => if (result.stats.staged_switches != 0) "unit-start-exact-replay" else "none",
        .N3b => if (result.stats.dense_fallbacks != 0)
            "dense-attention-exact"
        else if (result.stats.scanner_fallbacks != 0)
            "scanner-window-certificate"
        else
            "none",
    };
    std.debug.print(
        "{{\"revision\":\"{s}\",\"variant\":\"{s}\",\"resolved_backend\":\"{s}\"," ++
            "\"ucd_digest\":\"{s}\",\"fixture_digest\":\"{s}\",\"manifest_digest\":\"{s}\"," ++
            "\"cpu\":\"Cortex-A725\",\"vector_bytes\":16,\"cache_policy\":\"disabled\"," ++
            "\"trial_pair\":{d},\"corpus\":\"{s}\",\"size_class\":\"{s}\"," ++
            "\"raw_bytes\":{d},\"output_ids\":{d},\"elapsed_ns\":{d},\"raw_mb_s\":{d:.6}," ++
            "\"parity\":true,\"fallback_reason\":\"{s}\",\"masks_reused\":{d}," ++
            "\"blocks_replayed\":{d},\"replayed_bytes\":{d},\"bytes_reclassified\":{d}," ++
            "\"normalized_output_bytes_written\":{d},\"scalar_decodes_avoided\":{d}," ++
            "\"repair_interval_bytes\":{d},\"repair_window_count\":{d}}}\n",
        .{
            options.revision,
            @tagName(variant),
            backend,
            ucd_digest,
            fixture_digest,
            &manifest_hex,
            options.trial_pair,
            workload.name,
            workload.size_class,
            raw_bytes,
            result.output_ids,
            result.elapsed_ns,
            mb_s,
            fallback,
            result.stats.masks_reused,
            result.stats.blocks_replayed,
            result.stats.replayed_bytes,
            result.stats.bytes_reclassified,
            result.stats.normalized_output_bytes_written,
            result.stats.scalar_decodes_avoided,
            result.stats.repair_interval_bytes,
            result.stats.repair_window_count,
        },
    );
}

fn parseOptions(init: std.process.Init) !Options {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var options: Options = .{};
    var index: usize = 1;
    while (index < args.len) {
        const argument = args[index];
        if (std.mem.eql(u8, argument, "--quick")) {
            options.quick = true;
            index += 1;
            continue;
        }
        if (index + 1 >= args.len) return error.InvalidArguments;
        const value = args[index + 1];
        if (std.mem.eql(u8, argument, "--revision")) {
            options.revision = value;
        } else if (std.mem.eql(u8, argument, "--corpus")) {
            options.corpus_path = value;
        } else if (std.mem.eql(u8, argument, "--trial")) {
            options.trial_pair = try std.fmt.parseInt(u32, value, 10);
        } else {
            return error.InvalidArguments;
        }
        index += 2;
    }
    return options;
}

fn makeSeries3(allocator: std.mem.Allocator, len: usize, edit_at: usize) ![]u8 {
    var input: std.ArrayList(u8) = .empty;
    errdefer input.deinit(allocator);
    try input.ensureTotalCapacity(allocator, len + 16);
    while (input.items.len < len) {
        try input.appendSlice(allocator, "ordinary english words with punctuation, digits 12345 and spaces. ");
    }
    input.items.len = len;
    // Replace three ASCII bytes so the resulting size stays exact and the edit is
    // surrounded by a certified clear prefix and suffix.
    const at = @min(edit_at, len - 4);
    input.items[at] = 'e';
    input.items[at + 1] = 0xCC;
    input.items[at + 2] = 0x81;
    return input.toOwnedSlice(allocator);
}

fn makeSeries4Transitions(allocator: std.mem.Allocator, target: usize) ![]u8 {
    var input: std.ArrayList(u8) = .empty;
    errdefer input.deinit(allocator);
    while (input.items.len < target) {
        try input.appendSlice(allocator, "clean ascii words and \u{2713}\u{1F600} ");
        try input.appendSlice(allocator, "e\u{0301} x\u{0315}\u{0300} ");
        try input.appendSlice(allocator, "\u{1100}\u{1161}\u{11A8} A\u{0305}\u{030A} ");
        for (0..32) |_| try input.appendSlice(allocator, "\u{0301}");
    }
    return input.toOwnedSlice(allocator);
}

fn makeAdversarial(allocator: std.mem.Allocator, target: usize) ![]u8 {
    var input: std.ArrayList(u8) = .empty;
    errdefer input.deinit(allocator);
    var chunk_scalars: usize = 2;
    while (input.items.len + chunk_scalars + 8 < target) : (chunk_scalars *= 2) {
        for (0..chunk_scalars - 1) |_| try input.append(allocator, 'a');
        try input.appendSlice(allocator, " \u{0305}");
    }
    while (input.items.len + 5 < target) try input.append(allocator, 'z');
    try input.appendSlice(allocator, " e\u{0301}");
    return input.toOwnedSlice(allocator);
}

fn hexLower(digest: *const [32]u8, out: *[64]u8) void {
    const digits = "0123456789abcdef";
    for (digest, 0..) |byte, index| {
        out[index * 2] = digits[byte >> 4];
        out[index * 2 + 1] = digits[byte & 15];
    }
}
