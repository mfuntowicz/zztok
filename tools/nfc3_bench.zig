// Research-only N3 end-to-end benchmark using production N1/N2 kernels.
// Run through tools/nfc3_bench_runner.zig so standalone SIMD tier symbols are linked.

const std = @import("std");
const zztok = @import("zztok");

const Candidate = zztok.nfc_repair.FusedCandidate;
const Attention = zztok.nfc_repair.FusedAttention;
const Workspace = zztok.nfc_repair.Workspace(Candidate, Attention);
const Mode = zztok.nfc_repair.Mode;
const Variant = enum { R, S_N2, N3a_no_probe, N3a_replay, N3a, N3b };

const fixture_digest = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42";
const ucd_digest = "bcb61c0db3d3fc2de5d72f7b011c9deb809d0f16b06a46179196603890aaebe6";

const Options = struct {
    revision: []const u8 = "067fa37c36a89f6121b5151895b27ff54e77a4abd0e5196f969acac7d81f5966-dirty",
    corpus_path: []const u8 = "fixtures/english.txt",
    manifest_path: ?[]const u8 = null,
    warmup_manifest_path: ?[]const u8 = null,
    size_class: ?[]const u8 = null,
    split: []const u8 = "held-out",
    repetitions: usize = 1,
    binary_digest: []const u8 = "unknown",
    hardware_topology: []const u8 = "unknown",
    manifest_digest: [64]u8 = @splat(0),
    warmup_manifest_digest: [64]u8 = @splat(0),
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
        attention: *const Attention,
    ) N3Encoder {
        return .{
            .worker = worker,
            .workspace = Workspace.init(candidate, attention),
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
        return self.encodeOptions(allocator, text, mode, .{});
    }

    fn encodeOptions(
        self: *N3Encoder,
        allocator: std.mem.Allocator,
        text: []const u8,
        mode: Mode,
        options: zztok.nfc_repair.Options,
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
                try self.encodeGap(allocator, text[gap_start..event.start], mode, options);
            }
            try self.worker.ids_scratch.append(allocator, event.id);
            gap_start = event.end;
        }
        if (gap_start < text.len) try self.encodeGap(allocator, text[gap_start..], mode, options);
        return self.worker.ids_scratch.items.len;
    }

    fn encodeGap(
        self: *N3Encoder,
        allocator: std.mem.Allocator,
        gap: []const u8,
        mode: Mode,
        options: zztok.nfc_repair.Options,
    ) !void {
        var gap_options = options;
        gap_options.input_validated = true;
        const result = try self.workspace.split(allocator, gap, mode, gap_options);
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

const StagedEncoder = struct {
    worker: *zztok.worker.Worker,
    candidate: *const Candidate,
    attention: *const Attention,
    normalized: std.ArrayList(u8) = .empty,
    splits: std.ArrayList(zztok.scanner.Split) = .empty,

    fn init(
        worker: *zztok.worker.Worker,
        candidate: *const Candidate,
        attention: *const Attention,
    ) StagedEncoder {
        return .{ .worker = worker, .candidate = candidate, .attention = attention };
    }

    fn deinit(self: *StagedEncoder, allocator: std.mem.Allocator) void {
        self.splits.deinit(allocator);
        self.normalized.deinit(allocator);
    }

    fn encode(self: *StagedEncoder, allocator: std.mem.Allocator, text: []const u8) !usize {
        self.worker.ids_scratch.clearRetainingCapacity();
        _ = try zztok.scanner.validateUtf8WithAsciiProof(text, true);
        self.worker.added_events.clearRetainingCapacity();
        try self.worker.added_matcher.scan(allocator, text, &self.worker.added_events);
        var gap_start: usize = 0;
        for (self.worker.added_events.items) |event| {
            if (event.start > gap_start) {
                try self.encodeGap(allocator, text[gap_start..event.start]);
            }
            try self.worker.ids_scratch.append(allocator, event.id);
            gap_start = event.end;
        }
        if (gap_start < text.len) try self.encodeGap(allocator, text[gap_start..]);
        return self.worker.ids_scratch.items.len;
    }

    fn encodeGap(self: *StagedEncoder, allocator: std.mem.Allocator, gap: []const u8) !void {
        self.normalized.clearRetainingCapacity();
        self.splits.clearRetainingCapacity();
        var attention_found = false;
        var cursor: usize = 0;
        while (self.candidate.nextCandidate(gap, cursor)) |offset| {
            const scalar = try zztok.nfc_pages.decodeAt(gap, offset);
            if (self.attention.contains(scalar)) {
                attention_found = true;
                break;
            }
            cursor = offset + 1;
        }
        if (attention_found) {
            try zztok.nfc.nfc(allocator, gap, &self.normalized);
        } else {
            try self.normalized.appendSlice(allocator, gap);
        }
        try zztok.scanner.splitWithGrammarOptions(
            allocator,
            self.normalized.items,
            .qwen,
            &self.splits,
            .{ .use_simd = true },
        );
        try zztok.encode.encodeFusedRanges(
            self.worker,
            self.normalized.items,
            self.splits.items,
        );
    }
};

const Workload = struct {
    id: []const u8,
    name: []const u8,
    size_class: []const u8,
    bytes: []const u8,
    warmup_bytes: ?[]const u8 = null,
    repetitions: usize,
};

const WarmupRecord = struct {
    corpus: []const u8,
    bytes: []const u8,
};

const RunResult = struct {
    elapsed_ns: u64,
    first_elapsed_ns: u64,
    output_ids: u64,
    cpu_start: usize,
    cpu_end: usize,
    stats: zztok.nfc_repair.Stats,
};

fn verificationResult(workload: Workload, stage: []const u8, result: anytype) !usize {
    return result catch |err| {
        std.debug.print("verification workload={s} stage={s} error={s}\n", .{
            workload.name,
            stage,
            @errorName(err),
        });
        return err;
    };
}

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("nfc3_bench: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn run(init: std.process.Init) !void {
    var options = try parseOptions(init);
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
    const candidate = Candidate.auto();
    const attention: Attention = .{};
    try attention.validate();

    var reference_worker = try zztok.worker.Worker.init(model, .{ .cache_capacity = 0 });
    defer reference_worker.deinit();
    var n3a_worker = try zztok.worker.Worker.init(model, .{ .cache_capacity = 0 });
    defer n3a_worker.deinit();
    var n3b_worker = try zztok.worker.Worker.init(model, .{ .cache_capacity = 0 });
    defer n3b_worker.deinit();
    var n3a = N3Encoder.init(&n3a_worker, &candidate, &attention);
    defer n3a.deinit(allocator);
    var n3b = N3Encoder.init(&n3b_worker, &candidate, &attention);
    defer n3b.deinit(allocator);
    var staged_worker = try zztok.worker.Worker.init(model, .{ .cache_capacity = 0 });
    defer staged_worker.deinit();
    var staged = StagedEncoder.init(&staged_worker, &candidate, &attention);
    defer staged.deinit(allocator);
    var no_probe_worker = try zztok.worker.Worker.init(model, .{ .cache_capacity = 0 });
    defer no_probe_worker.deinit();
    var no_probe = N3Encoder.init(&no_probe_worker, &candidate, &attention);
    defer no_probe.deinit(allocator);
    var replay_worker = try zztok.worker.Worker.init(model, .{ .cache_capacity = 0 });
    defer replay_worker.deinit();
    var replay = N3Encoder.init(&replay_worker, &candidate, &attention);
    defer replay.deinit(allocator);

    var verification_worker = try zztok.worker.Worker.init(model, .{ .cache_capacity = 0 });
    defer verification_worker.deinit();
    var verification_n3a_worker = try zztok.worker.Worker.init(model, .{ .cache_capacity = 0 });
    defer verification_n3a_worker.deinit();
    var verification_n3b_worker = try zztok.worker.Worker.init(model, .{ .cache_capacity = 0 });
    defer verification_n3b_worker.deinit();
    var verification_n3a = N3Encoder.init(&verification_n3a_worker, &candidate, &attention);
    defer verification_n3a.deinit(allocator);
    var verification_n3b = N3Encoder.init(&verification_n3b_worker, &candidate, &attention);
    defer verification_n3b.deinit(allocator);
    var verification_staged_worker = try zztok.worker.Worker.init(model, .{ .cache_capacity = 0 });
    defer verification_staged_worker.deinit();
    var verification_staged = StagedEncoder.init(&verification_staged_worker, &candidate, &attention);
    defer verification_staged.deinit(allocator);
    var verification_no_probe_worker = try zztok.worker.Worker.init(model, .{ .cache_capacity = 0 });
    defer verification_no_probe_worker.deinit();
    var verification_no_probe = N3Encoder.init(&verification_no_probe_worker, &candidate, &attention);
    defer verification_no_probe.deinit(allocator);
    var verification_replay_worker = try zztok.worker.Worker.init(model, .{ .cache_capacity = 0 });
    defer verification_replay_worker.deinit();
    var verification_replay = N3Encoder.init(&verification_replay_worker, &candidate, &attention);
    defer verification_replay.deinit(allocator);

    var workload_storage: std.ArrayList(Workload) = .empty;
    defer workload_storage.deinit(init.arena.allocator());
    var warmup_storage: std.ArrayList(WarmupRecord) = .empty;
    defer warmup_storage.deinit(init.arena.allocator());
    if (options.manifest_path) |manifest_path| {
        const manifest_contents = try std.Io.Dir.cwd().readFileAlloc(
            io,
            manifest_path,
            allocator,
            .limited(1024 * 1024 * 1024),
        );
        defer allocator.free(manifest_contents);
        options.manifest_digest = digestHex(manifest_contents);
        try appendManifestWorkloads(init.arena.allocator(), manifest_contents, options, &workload_storage);
        const warmup_path = options.warmup_manifest_path orelse return error.MissingWarmupManifest;
        const warmup_contents = try std.Io.Dir.cwd().readFileAlloc(
            io,
            warmup_path,
            allocator,
            .limited(1024 * 1024 * 1024),
        );
        defer allocator.free(warmup_contents);
        options.warmup_manifest_digest = digestHex(warmup_contents);
        try appendWarmupRecords(init.arena.allocator(), warmup_contents, &warmup_storage);
        for (workload_storage.items) |*workload| {
            workload.warmup_bytes = findWarmup(warmup_storage.items, workload.name) orelse
                return error.NoDisjointWarmupWorkload;
        }
    } else {
        // Quick and manifest inputs must outlive workload construction and all timed calls.
        const quick_allocator = init.arena.allocator();
        const english = try std.Io.Dir.cwd().readFileAlloc(
            io,
            options.corpus_path,
            quick_allocator,
            .limited(64 * 1024 * 1024),
        );
        const late_begin = try makeSeries3(quick_allocator, 64 * 1024, 17);
        const late_middle = try makeSeries3(quick_allocator, 64 * 1024, 32 * 1024 + 15);
        const late_end = try makeSeries3(quick_allocator, 64 * 1024, 64 * 1024 - 19);
        const transitions = try makeSeries4Transitions(quick_allocator, 64 * 1024);
        const adversarial = try makeAdversarial(quick_allocator, if (options.quick)
            64 * 1024
        else
            1024 * 1024);

        const english_len = if (options.quick) @min(english.len, 512 * 1024) else english.len;
        const english_repetitions: usize = if (options.quick) 4 else 1;
        const series3_repetitions: usize = if (options.quick) 16 else 8;
        const adversarial_repetitions: usize = if (options.quick) 8 else 1;
        const quick_workloads = [_]Workload{
            .{
                .id = "qwen35-english",
                .name = "qwen35-english",
                .size_class = if (options.quick) "512KiB" else "complete-document",
                .bytes = validPrefix(english[0..english_len]),
                .repetitions = english_repetitions,
            },
            .{ .id = "series3-begin", .name = "series3-begin", .size_class = "64KiB", .bytes = late_begin, .repetitions = series3_repetitions },
            .{ .id = "series3-middle", .name = "series3-middle", .size_class = "64KiB", .bytes = late_middle, .repetitions = series3_repetitions },
            .{ .id = "series3-end", .name = "series3-end", .size_class = "64KiB", .bytes = late_end, .repetitions = series3_repetitions },
            .{
                .id = "series4-transitions",
                .name = "series4-transitions",
                .size_class = "64KiB",
                .bytes = transitions,
                .repetitions = if (options.quick) 8 else 4,
            },
            .{
                .id = "series4-adversarial",
                .name = "series4-adversarial",
                .size_class = if (options.quick) "64KiB" else "1MiB",
                .bytes = adversarial,
                .repetitions = adversarial_repetitions,
            },
        };
        try workload_storage.appendSlice(allocator, &quick_workloads);
    }
    const workloads = workload_storage.items;
    if (workloads.len == 0) return error.NoMatchingWorkload;

    const variants = [_]Variant{ .R, .S_N2, .N3a_no_probe, .N3a_replay, .N3a, .N3b };
    const no_probe_options: zztok.nfc_repair.Options = .{
        .probe_enabled = false,
        .force_replay = true,
    };
    const replay_options: zztok.nfc_repair.Options = .{ .replay_only = true };
    for (workloads) |workload| {
        // Verification uses fresh scratch and is outside every timed region.
        const expected_ids = try verificationResult(workload, "R", encodeReference(&verification_worker, workload.bytes));
        const expected_copy = try allocator.dupe(
            u32,
            verification_worker.ids_scratch.items[0..expected_ids],
        );
        defer allocator.free(expected_copy);
        const n3a_ids = try verificationResult(workload, "N3a", verification_n3a.encode(allocator, workload.bytes, .n3a));
        try std.testing.expectEqualSlices(
            u32,
            expected_copy,
            verification_n3a_worker.ids_scratch.items[0..n3a_ids],
        );
        const n3b_ids = try verificationResult(workload, "N3b", verification_n3b.encode(allocator, workload.bytes, .n3b));
        try std.testing.expectEqualSlices(
            u32,
            expected_copy,
            verification_n3b_worker.ids_scratch.items[0..n3b_ids],
        );
        const staged_ids = try verificationResult(workload, "S_N2", verification_staged.encode(allocator, workload.bytes));
        try std.testing.expectEqualSlices(
            u32,
            expected_copy,
            verification_staged_worker.ids_scratch.items[0..staged_ids],
        );
        const no_probe_ids = try verificationResult(workload, "N3a_no_probe", verification_no_probe.encodeOptions(
            allocator,
            workload.bytes,
            .n3a,
            no_probe_options,
        ));
        try std.testing.expectEqualSlices(
            u32,
            expected_copy,
            verification_no_probe_worker.ids_scratch.items[0..no_probe_ids],
        );
        const replay_ids = try verificationResult(workload, "N3a_replay", verification_replay.encodeOptions(
            allocator,
            workload.bytes,
            .n3a,
            replay_options,
        ));
        try std.testing.expectEqualSlices(
            u32,
            expected_copy,
            verification_replay_worker.ids_scratch.items[0..replay_ids],
        );

        // Warm each timed worker only on disjoint data.
        const warmup = workload.warmup_bytes orelse "disjoint warmup e\u{0301} \u{2713} <|im_start|>";
        _ = try encodeReference(&reference_worker, warmup);
        _ = try n3a.encode(allocator, warmup, .n3a);
        _ = try n3b.encode(allocator, warmup, .n3b);
        _ = try staged.encode(allocator, warmup);
        _ = try no_probe.encodeOptions(allocator, warmup, .n3a, no_probe_options);
        _ = try replay.encodeOptions(allocator, warmup, .n3a, replay_options);

            const rotation = options.trial_pair % variants.len;
        for (0..variants.len) |offset| {
            const variant = variants[(rotation + offset) % variants.len];
            const cpu_start = currentCpu();
            const started_ns = std.Io.Clock.awake.now(io).nanoseconds;
            var output_ids: u64 = 0;
            var first_elapsed_ns: u64 = 0;
            var stats: zztok.nfc_repair.Stats = .{};
            for (0..workload.repetitions) |rep_index| {
                const rep_started_ns = std.Io.Clock.awake.now(io).nanoseconds;
                const id_count = switch (variant) {
                    .R => try encodeReference(&reference_worker, workload.bytes),
                    .S_N2 => try staged.encode(allocator, workload.bytes),
                    .N3a_no_probe => blk: {
                        const count = try no_probe.encodeOptions(
                            allocator,
                            workload.bytes,
                            .n3a,
                            no_probe_options,
                        );
                        stats.add(no_probe.stats);
                        break :blk count;
                    },
                    .N3a_replay => blk: {
                        const count = try replay.encodeOptions(
                            allocator,
                            workload.bytes,
                            .n3a,
                            replay_options,
                        );
                        stats.add(replay.stats);
                        break :blk count;
                    },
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
                if (rep_index == 0) {
                    first_elapsed_ns = @intCast(std.Io.Clock.awake.now(io).nanoseconds - rep_started_ns);
                }
                output_ids += id_count;
                const output_pointer = switch (variant) {
                    .R => reference_worker.ids_scratch.items.ptr,
                    .S_N2 => staged_worker.ids_scratch.items.ptr,
                    .N3a_no_probe => no_probe_worker.ids_scratch.items.ptr,
                    .N3a_replay => replay_worker.ids_scratch.items.ptr,
                    .N3a => n3a_worker.ids_scratch.items.ptr,
                    .N3b => n3b_worker.ids_scratch.items.ptr,
                };
                std.mem.doNotOptimizeAway(output_pointer);
            }
            const ended_ns = std.Io.Clock.awake.now(io).nanoseconds;
            std.debug.assert(ended_ns >= started_ns);
            const result: RunResult = .{
                .elapsed_ns = @intCast(ended_ns - started_ns),
                .first_elapsed_ns = first_elapsed_ns,
                .output_ids = output_ids,
                .cpu_start = cpu_start,
                .cpu_end = currentCpu(),
                .stats = stats,
            };
            if (options.manifest_path != null) {
                try printMatrixRecord(options, workload, variant, result, candidate);
            } else {
                try printRecord(options, workload, variant, result, candidate);
            }
        }
    }
}

const ManifestRecord = struct {
    record_type: []const u8,
    id: []const u8,
    corpus: []const u8,
    size_class: []const u8,
    split: []const u8,
    original_bytes_hex: []const u8,
};

fn appendManifestWorkloads(
    allocator: std.mem.Allocator,
    contents: []const u8,
    options: Options,
    output: *std.ArrayList(Workload),
) !void {
    const size_class = options.size_class orelse return error.MissingSizeClass;
    var lines = std.mem.splitScalar(u8, contents, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "{\"record_type\":\"slice\"")) continue;
        var parsed = try std.json.parseFromSlice(ManifestRecord, allocator, line, .{
            .ignore_unknown_fields = true,
        });
        defer parsed.deinit();
        const record = parsed.value;
        if (!std.mem.eql(u8, record.split, options.split)) continue;
        if (!std.mem.eql(u8, record.size_class, size_class)) continue;
        try output.append(allocator, .{
            .id = try allocator.dupe(u8, record.id),
            .name = try allocator.dupe(u8, record.corpus),
            .size_class = try allocator.dupe(u8, record.size_class),
            .bytes = try decodeHexAlloc(allocator, record.original_bytes_hex),
            .repetitions = options.repetitions,
        });
    }
}

fn appendWarmupRecords(
    allocator: std.mem.Allocator,
    contents: []const u8,
    output: *std.ArrayList(WarmupRecord),
) !void {
    var lines = std.mem.splitScalar(u8, contents, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "{\"record_type\":\"slice\"")) continue;
        var parsed = try std.json.parseFromSlice(ManifestRecord, allocator, line, .{
            .ignore_unknown_fields = true,
        });
        defer parsed.deinit();
        const record = parsed.value;
        if (!std.mem.eql(u8, record.split, "warmup")) continue;
        try output.append(allocator, .{
            .corpus = try allocator.dupe(u8, record.corpus),
            .bytes = try decodeHexAlloc(allocator, record.original_bytes_hex),
        });
    }
}

fn findWarmup(records: []const WarmupRecord, corpus: []const u8) ?[]const u8 {
    for (records) |record| {
        if (std.mem.eql(u8, record.corpus, corpus)) return record.bytes;
    }
    return null;
}

fn decodeHexAlloc(allocator: std.mem.Allocator, text: []const u8) ![]u8 {
    if (text.len % 2 != 0) return error.InvalidHex;
    const output = try allocator.alloc(u8, text.len / 2);
    for (output, 0..) |*byte, index| {
        const high = try hexNibble(text[index * 2]);
        const low = try hexNibble(text[index * 2 + 1]);
        byte.* = (high << 4) | low;
    }
    return output;
}

fn hexNibble(byte: u8) !u8 {
    return switch (byte) {
        '0'...'9' => byte - '0',
        'a'...'f' => byte - 'a' + 10,
        'A'...'F' => byte - 'A' + 10,
        else => error.InvalidHex,
    };
}

fn digestHex(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    var output: [64]u8 = undefined;
    hexLower(&digest, &output);
    return output;
}

fn currentCpu() usize {
    if (@import("builtin").target.os.tag != .linux) return 0;
    var cpu: usize = 0;
    const result = std.os.linux.getcpu(&cpu, null);
    if (std.posix.errno(result) != .SUCCESS) return std.math.maxInt(usize);
    return cpu;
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

fn printMatrixRecord(
    options: Options,
    workload: Workload,
    variant: Variant,
    result: RunResult,
    candidate: Candidate,
) !void {
    const raw_bytes = workload.bytes.len * workload.repetitions;
    const backend = switch (variant) {
        .R => "production-localized-nfc",
        .S_N2 => "production-nfc_scan+nfc_pages+staged-exact-nfc",
        .N3a_no_probe => "observed-scanner-no-probe+forced-exact-replay",
        .N3a_replay => "replay-only-exact-nfc+ordinary-scanner",
        .N3a, .N3b => "production-nfc_scan+nfc_pages+fused-qwen-scanner",
    };
    const fallback = switch (variant) {
        .R, .S_N2 => "none",
        .N3a_no_probe => "probe-disabled-forced-replay",
        .N3a_replay => "replay-only",
        .N3a => if (result.stats.staged_switches != 0) "unit-start-exact-replay" else "none",
        .N3b => if (result.stats.dense_fallbacks != 0)
            "dense-attention-exact"
        else if (result.stats.scanner_fallbacks != 0)
            "scanner-window-certificate"
        else
            "none",
    };
    const cpu_valid = result.cpu_start == 0 and result.cpu_end == 0;
    const mb_s = @as(f64, @floatFromInt(raw_bytes)) * 1000.0 /
        @as(f64, @floatFromInt(result.elapsed_ns));
    const short_gate = if (std.mem.eql(u8, workload.size_class, "16-128B") or
        std.mem.eql(u8, workload.size_class, "512B")) "preliminary" else "not-short";
    std.debug.print(
        "{{\"record_type\":\"trial\",\"schema\":\"8.2\",\"revision\":\"{s}\"," ++
            "\"variant\":\"{s}\",\"resolved_backend\":\"{s}\",\"ucd_digest\":\"{s}\"," ++
            "\"fixture_digest\":\"{s}\",\"manifest_digest\":\"{s}\"," ++
            "\"warmup_manifest_digest\":\"{s}\",\"binary_digest\":\"{s}\"," ++
            "\"build_role\":\"variant\",\"cpu\":\"0/Cortex-A725/0x00000000410fd871\"," ++
            "\"vector_bytes\":{d},\"nfc_scan_backend\":\"{s}\",\"cache_policy\":\"off\"," ++
            "\"hardware_topology\":\"{s}\",\"trial_pair\":{d},\"workload_id\":\"{s}\"," ++
            "\"corpus\":\"{s}\",\"size_class\":\"{s}\",\"split\":\"held-out\"," ++
            "\"raw_bytes_per_request\":{d},\"status\":\"{s}\",\"raw_bytes\":{d}," ++
            "\"source_raw_bytes\":{d},\"output_ids\":{d},\"elapsed_ns\":{d}," ++
            "\"first_elapsed_ns\":{d},\"request_count\":{d},\"independent_requests\":1," ++
            "\"inner_reps\":{d},",
        .{
            options.revision,
            @tagName(variant),
            backend,
            ucd_digest,
            fixture_digest,
            options.manifest_digest,
            options.warmup_manifest_digest,
            options.binary_digest,
            candidate.kernel.vector_bytes,
            @tagName(candidate.kernel.backend),
            options.hardware_topology,
            options.trial_pair,
            workload.id,
            workload.name,
            workload.size_class,
            workload.bytes.len,
            if (cpu_valid) "ok" else "invalid",
            raw_bytes,
            raw_bytes,
            result.output_ids,
            result.elapsed_ns,
            result.first_elapsed_ns,
            workload.repetitions,
            workload.repetitions,
        },
    );
    std.debug.print(
        "\"mbps\":{d:.9},\"parity\":\"pass\"," ++
            "\"parity_controls\":\"R+S_N2+N3a+N3b+replay-controls\"," ++
            "\"integration\":\"fused-production-kernels\",\"ranking\":\"raw-input\"," ++
            "\"fallback_reason\":\"{s}\",\"cpu_start\":{d},\"cpu_end\":{d}," ++
            "\"short_gate\":\"{s}\",\"exclusion_reason\":{s},\"replayed_bytes\":{d}," ++
            "\"bytes_reclassified\":{d},\"repair_interval_bytes\":{d}," ++
            "\"repair_window_count\":{d},\"rescan_attempts\":{d},\"rescan_failures\":{d}," ++
            "\"arena_bytes_high_water\":{d},\"scratch_bytes_high_water\":{d}}}\n",
        .{
            mb_s,
            fallback,
            result.cpu_start,
            result.cpu_end,
            short_gate,
            if (cpu_valid) "null" else "\"cpu_affinity_mismatch\"",
            result.stats.replayed_bytes,
            result.stats.bytes_reclassified,
            result.stats.repair_interval_bytes,
            result.stats.repair_window_count,
            result.stats.rescan_attempts,
            result.stats.rescan_failures,
            result.stats.arena_bytes_high_water,
            result.stats.scratch_bytes_high_water,
        },
    );
}

fn printRecord(
    options: Options,
    workload: Workload,
    variant: Variant,
    result: RunResult,
    candidate: Candidate,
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
        .S_N2 => "production-nfc_scan+nfc_pages+staged-exact-nfc",
        .N3a_no_probe => "observed-scanner-no-probe+forced-exact-replay",
        .N3a_replay => "replay-only-exact-nfc+ordinary-scanner",
        .N3a, .N3b => "production-nfc_scan+nfc_pages+fused-qwen-scanner",
    };
    const fallback = switch (variant) {
        .R, .S_N2 => "none",
        .N3a_no_probe => "probe-disabled-forced-replay",
        .N3a_replay => "replay-only",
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
            "\"cpu\":\"Cortex-A725\",\"vector_bytes\":{d},\"nfc_scan_backend\":\"{s}\"," ++
            "\"cache_policy\":\"disabled\"," ++
            "\"trial_pair\":{d},\"corpus\":\"{s}\",\"size_class\":\"{s}\"," ++
            "\"raw_bytes\":{d},\"output_ids\":{d},\"elapsed_ns\":{d},\"raw_mb_s\":{d:.6}," ++
            "\"parity\":true,\"fallback_reason\":\"{s}\",\"masks_reused\":{d}," ++
            "\"blocks_replayed\":{d},\"replayed_bytes\":{d},\"bytes_reclassified\":{d}," ++
            "\"normalized_output_bytes_written\":{d},\"scalar_decodes_avoided\":{d}," ++
            "\"repair_interval_bytes\":{d},\"repair_window_count\":{d}," ++
            "\"rescan_attempts\":{d},\"rescan_failures\":{d}," ++
            "\"backward_scalar_inspections\":{d},\"fallback_traversals\":{d}," ++
            "\"fallback_traversal_bytes\":{d},\"arena_bytes_high_water\":{d}," ++
            "\"scratch_bytes_high_water\":{d}}}\n",
        .{
            options.revision,
            @tagName(variant),
            backend,
            ucd_digest,
            fixture_digest,
            &manifest_hex,
            candidate.kernel.vector_bytes,
            @tagName(candidate.kernel.backend),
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
            result.stats.rescan_attempts,
            result.stats.rescan_failures,
            result.stats.backward_scalar_inspections,
            result.stats.fallback_traversals,
            result.stats.fallback_traversal_bytes,
            result.stats.arena_bytes_high_water,
            result.stats.scratch_bytes_high_water,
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
        } else if (std.mem.eql(u8, argument, "--manifest")) {
            options.manifest_path = value;
        } else if (std.mem.eql(u8, argument, "--warmup-manifest")) {
            options.warmup_manifest_path = value;
        } else if (std.mem.eql(u8, argument, "--size-class")) {
            options.size_class = value;
        } else if (std.mem.eql(u8, argument, "--split")) {
            options.split = value;
        } else if (std.mem.eql(u8, argument, "--reps")) {
            options.repetitions = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, argument, "--binary-digest")) {
            options.binary_digest = value;
        } else if (std.mem.eql(u8, argument, "--hardware-topology")) {
            options.hardware_topology = value;
        } else if (std.mem.eql(u8, argument, "--trial")) {
            options.trial_pair = try std.fmt.parseInt(u32, value, 10);
        } else {
            return error.InvalidArguments;
        }
        index += 2;
    }
    if (options.repetitions == 0) return error.InvalidArguments;
    if (options.manifest_path != null and options.quick) return error.InvalidArguments;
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

test "quick synthetic workloads are valid UTF-8" {
    const allocator = std.testing.allocator;
    for ([_]usize{ 17, 32 * 1024 + 15, 64 * 1024 - 19 }) |offset| {
        const input = try makeSeries3(allocator, 64 * 1024, offset);
        defer allocator.free(input);
        try zztok.scanner.validateUtf8(input);
    }
    const transitions = try makeSeries4Transitions(allocator, 64 * 1024);
    defer allocator.free(transitions);
    try zztok.scanner.validateUtf8(transitions);
    const adversarial = try makeAdversarial(allocator, 64 * 1024);
    defer allocator.free(adversarial);
    try zztok.scanner.validateUtf8(adversarial);
}
