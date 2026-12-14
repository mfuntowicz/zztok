const std = @import("std");
const zztok = @import("zztok");

const bpe = zztok.bpe;
const prefix_module = zztok.bpe_prefix;
const session_module = zztok.session;
const worker_module = zztok.worker;
const compiler = zztok.compile;
const scanner = zztok.scanner;
const nfc = zztok.nfc;

const model_path_default = "models/qwen35-4b/tokenizer.json";
const corpus_path_default = "fixtures/english.txt";
const verify_pieces_default = 4096;
const prefix_bench_bytes = 2048;

const Command = enum { verify, prefix_bench, session_bench };
const Options = struct {
    command: Command,
    corpus_path: []const u8 = corpus_path_default,
    verify_pieces: usize = verify_pieces_default,
};

pub fn main(init: std.process.Init) void {
    runMain(init) catch |err| {
        std.debug.print("bench_bpe_session: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn runMain(init: std.process.Init) !void {
    const options = try parseOptions(init);
    const gpa = init.gpa;
    const io = init.io;
    const source = try std.Io.Dir.cwd().readFileAlloc(
        io,
        model_path_default,
        gpa,
        .limited(32 * 1024 * 1024),
    );
    defer gpa.free(source);
    const model = try compiler.compileFromJson(gpa, source);
    defer model.deinit();
    switch (options.command) {
        .verify => try verify(gpa, io, model, options),
        .prefix_bench => try prefixBench(gpa, io, model, options),
        .session_bench => try sessionBench(gpa, io, model, options),
    }
}

fn parseOptions(init: std.process.Init) !Options {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) return error.InvalidArguments;
    var options: Options = .{ .command = undefined };
    if (std.mem.eql(u8, args[1], "verify")) {
        options.command = .verify;
    } else if (std.mem.eql(u8, args[1], "prefix-bench")) {
        options.command = .prefix_bench;
    } else if (std.mem.eql(u8, args[1], "session-bench")) {
        options.command = .session_bench;
    } else {
        return error.InvalidArguments;
    }
    var index: usize = 2;
    while (index < args.len) {
        if (index + 1 >= args.len) return error.InvalidArguments;
        if (std.mem.eql(u8, args[index], "--corpus")) {
            options.corpus_path = args[index + 1];
        } else if (std.mem.eql(u8, args[index], "--pieces")) {
            options.verify_pieces = std.fmt.parseInt(usize, args[index + 1], 10) catch {
                return error.InvalidArguments;
            };
        } else {
            return error.InvalidArguments;
        }
        index += 2;
    }
    return options;
}

fn scannerGrammar(model: *const zztok.Model) scanner.Grammar {
    return switch (model.grammar) {
        .gpt2_split_byte_level => .qwen,
        .gpt2_plain_byte_level => .gpt2,
        .llama3_split_byte_level => .llama3,
        .deepseek_v4_triple_split => .deepseek_v4,
    };
}

fn verify(gpa: std.mem.Allocator, io: std.Io, model: *const zztok.Model, options: Options) !void {
    const text = try std.Io.Dir.cwd().readFileAlloc(
        io,
        options.corpus_path,
        gpa,
        .limited(16 * 1024 * 1024),
    );
    defer gpa.free(text);
    var automaton = (try prefix_module.Automaton.build(gpa, model)) orelse {
        return error.IneligibleModel;
    };
    defer automaton.deinit();
    var normalized: std.ArrayList(u8) = .empty;
    defer normalized.deinit(gpa);
    if (nfc.isNfcQuickCheck(text)) {
        try normalized.appendSlice(gpa, text);
    } else {
        try nfc.nfc(gpa, text, &normalized);
    }
    var splits: std.ArrayList(scanner.Split) = .empty;
    defer splits.deinit(gpa);
    try scanner.splitWithGrammar(gpa, normalized.items, scannerGrammar(model), &splits);

    var index = try prefix_module.PrefixIndex.init(gpa, model, &automaton, .reencode);
    defer index.deinit();
    index.assert_unique = true;
    var stats: prefix_module.Stats = .{};
    index.statistics = &stats;
    var oracle_scratch: bpe.Scratch = .{};
    defer oracle_scratch.deinit(gpa);
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(gpa);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(gpa);
    var committed: std.ArrayList(u32) = .empty;
    defer committed.deinit(gpa);
    var prefix_count: u64 = 0;
    var mismatch_count: u64 = 0;
    var stable_mismatch_count: u64 = 0;
    const piece_limit = @min(options.verify_pieces, splits.items.len);
    var committed_total: u64 = 0;
    var processed_pieces: u64 = 0;
    var extra_long_pieces: u64 = 0;
    var endpoints_over_t: u64 = 0;
    var endpoints_over_t_stable: u64 = 0;
    var stable_ids_over_t: u64 = 0;
    var stable_nonempty_endpoints: u64 = 0;

    for (splits.items, 0..) |range, split_index| {
        const bytes = normalized.items[range.start..range.end];
        const extra_long = split_index >= piece_limit and
            bytes.len > automaton.max_terminal_len and extra_long_pieces < 128;
        if (split_index >= piece_limit and !extra_long) continue;
        if (extra_long) extra_long_pieces += 1;
        processed_pieces += 1;
        index.reset();
        committed.clearRetainingCapacity();
        for (bytes, 0..) |byte, byte_index| {
            try index.append(&.{byte});
            prefix_count += 1;
            expected.clearRetainingCapacity();
            try bpe.encodeRanked(
                gpa,
                model,
                &oracle_scratch,
                bytes[0 .. byte_index + 1],
                &expected,
            );
            try index.materialize(byte_index + 1, &actual);
            if (!std.mem.eql(u32, expected.items, actual.items)) mismatch_count += 1;
            const fast = try index.stableCount(byte_index + 1);
            const slow = try index.stableCountSlow(byte_index + 1);
            if (slow != fast) stable_mismatch_count += 1;
            if (fast != 0) stable_nonempty_endpoints += 1;
            if (byte_index + 1 > automaton.max_terminal_len) {
                endpoints_over_t += 1;
                if (fast != 0) {
                    endpoints_over_t_stable += 1;
                    stable_ids_over_t += fast;
                }
            }
            const result = try index.appendStable("", &committed);
            if (result.stable_token_count != fast) stable_mismatch_count += 1;
            if (expected.items.len < committed.items.len) {
                stable_mismatch_count += 1;
            } else if (!std.mem.eql(u32, committed.items, expected.items[0..committed.items.len])) {
                stable_mismatch_count += 1;
            }
        }
        try index.finish(&committed);
        committed_total += committed.items.len;
        expected.clearRetainingCapacity();
        try bpe.encodeRanked(gpa, model, &oracle_scratch, bytes, &expected);
        if (!std.mem.eql(u32, expected.items, committed.items)) mismatch_count += 1;
    }

    const adversarial = [_][]const u8{
        "\xe4",                             "\xe4\xb8", "\xe4\xb8\xad", "\x00\xff\x80", "abcd", "abcde",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    };
    for (adversarial) |bytes| {
        index.reset();
        committed.clearRetainingCapacity();
        for (bytes, 0..) |byte, byte_index| {
            try index.append(&.{byte});
            prefix_count += 1;
            expected.clearRetainingCapacity();
            try bpe.encodeRanked(gpa, model, &oracle_scratch, bytes[0 .. byte_index + 1], &expected);
            try index.materialize(byte_index + 1, &actual);
            if (!std.mem.eql(u32, expected.items, actual.items)) mismatch_count += 1;
            if (try index.stableCount(byte_index + 1) != try index.stableCountSlow(byte_index + 1)) {
                stable_mismatch_count += 1;
            }
        }
        try index.finish(&committed);
        expected.clearRetainingCapacity();
        try bpe.encodeRanked(gpa, model, &oracle_scratch, bytes, &expected);
        if (!std.mem.eql(u32, expected.items, committed.items)) mismatch_count += 1;
    }

    var long_bytes: [384]u8 = undefined;
    for (&long_bytes, 0..) |*byte, byte_index| byte.* = "abcd"[byte_index % 4];
    var long_over_t_endpoints: u64 = 0;
    var long_over_t_stable: u64 = 0;
    index.reset();
    committed.clearRetainingCapacity();
    for (long_bytes, 0..) |byte, byte_index| {
        try index.append(&.{byte});
        prefix_count += 1;
        expected.clearRetainingCapacity();
        try bpe.encodeRanked(gpa, model, &oracle_scratch, long_bytes[0 .. byte_index + 1], &expected);
        try index.materialize(byte_index + 1, &actual);
        if (!std.mem.eql(u32, expected.items, actual.items)) mismatch_count += 1;
        const fast = try index.stableCount(byte_index + 1);
        const slow = try index.stableCountSlow(byte_index + 1);
        if (fast != slow) stable_mismatch_count += 1;
        const result = try index.appendStable("", &committed);
        if (result.stable_token_count != fast) stable_mismatch_count += 1;
        if (byte_index + 1 > automaton.max_terminal_len) {
            long_over_t_endpoints += 1;
            if (fast != 0) long_over_t_stable += 1;
        }
        const probe = switch (byte_index + 1) {
            127, 128, 129, 191, 255, 256, 383, 384 => true,
            else => false,
        };
        if (probe) {
            var future: std.ArrayList(u8) = .empty;
            defer future.deinit(gpa);
            try future.appendSlice(gpa, long_bytes[0 .. byte_index + 1]);
            try future.appendNTimes(gpa, 'a', 128);
            try future.appendNTimes(gpa, 'e', 64);
            expected.clearRetainingCapacity();
            try bpe.encodeRanked(gpa, model, &oracle_scratch, future.items, &expected);
            if (expected.items.len < committed.items.len) {
                stable_mismatch_count += 1;
            } else if (!std.mem.eql(u32, committed.items, expected.items[0..committed.items.len])) {
                stable_mismatch_count += 1;
            }
        }
    }
    try index.finish(&committed);
    expected.clearRetainingCapacity();
    try bpe.encodeRanked(gpa, model, &oracle_scratch, &long_bytes, &expected);
    if (!std.mem.eql(u32, expected.items, committed.items)) mismatch_count += 1;

    if (stats.output_states_visited != stats.terminal_candidates + stats.nonterminal_output_states) {
        return error.CounterMismatch;
    }
    if (stats.terminal_candidates != stats.selected_candidates +
        stats.candidates_skipped + stats.parent_invalid_candidates)
    {
        return error.CounterMismatch;
    }
    if (stats.exact_fallbacks == 0 and stats.selected_candidates != prefix_count) {
        return error.CounterMismatch;
    }

    const session_mismatches = try verifyRealSession(gpa, model);
    std.debug.print(
        "verify corpus={s} pieces={d} prefixes={d} mismatches={d} stable_mismatches={d} " ++
            "nonunique={d} exact_fallbacks={d} terminals={d} skipped={d} pair_checks={d} " ++
            "stable_queries={d} lca_steps={d} slow_comparisons={d} committed_ids={d} " ++
            "session_mismatches={d} terminal_candidates={d} nonterminal_states={d} " ++
            "selected={d} parent_invalid={d} over_t_endpoints={d} over_t_stable={d} " ++
            "over_t_stable_ids={d} stable_nonempty={d} long_over_t={d} long_stable={d} " ++
            "max_terminal_len={d} automaton_bytes={d}\n",
        .{
            options.corpus_path,
            processed_pieces + adversarial.len + 1,
            prefix_count,
            mismatch_count,
            stable_mismatch_count,
            stats.nonunique_candidates,
            stats.exact_fallbacks,
            stats.output_states_visited,
            stats.candidates_skipped,
            stats.compatibility_checks,
            stats.stable_queries,
            stats.lca_steps,
            stats.slow_path_comparisons,
            committed_total,
            session_mismatches,
            stats.terminal_candidates,
            stats.nonterminal_output_states,
            stats.selected_candidates,
            stats.parent_invalid_candidates,
            endpoints_over_t,
            endpoints_over_t_stable,
            stable_ids_over_t,
            stable_nonempty_endpoints,
            long_over_t_endpoints,
            long_over_t_stable,
            automaton.max_terminal_len,
            automaton.byteCount(),
        },
    );
    if (mismatch_count != 0 or stable_mismatch_count != 0 or session_mismatches != 0) {
        return error.VerificationFailed;
    }
    if (stats.nonunique_candidates != 0) return error.NonUniqueCandidate;
}

fn verifyRealSession(gpa: std.mem.Allocator, model: *const zztok.Model) !u64 {
    const text = "Hello<|im_start|>world<|im_end|>e\xcc\x81 \xe4\xb8\xad";
    var control = try worker_module.Worker.init(model, .{
        .cache_capacity = 0,
        .bpe_kernel = .ranked,
    });
    defer control.deinit();
    var session = try session_module.Session.init(gpa, model, 64);
    defer session.deinit();
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(gpa);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(gpa);
    var committed: std.ArrayList(u32) = .empty;
    defer committed.deinit(gpa);
    var mismatches: u64 = 0;
    for (0..text.len + 1) |prefix_len| {
        if (prefix_len != 0) {
            _ = try session.append(text[prefix_len - 1 .. prefix_len], &committed);
        }
        if (!std.unicode.utf8ValidateSlice(text[0..prefix_len])) continue;
        expected.clearRetainingCapacity();
        try control.encodeAppend(text[0..prefix_len], &expected);
        try session.snapshot(&actual);
        if (!std.mem.eql(u32, expected.items, actual.items)) mismatches += 1;
        if (actual.items.len < committed.items.len) {
            mismatches += 1;
        } else if (!std.mem.eql(u32, committed.items, actual.items[0..committed.items.len])) {
            mismatches += 1;
        }
    }
    try session.finish(&actual);
    if (!std.mem.eql(u32, expected.items, actual.items)) mismatches += 1;
    return mismatches;
}

fn prefixBench(gpa: std.mem.Allocator, io: std.Io, model: *const zztok.Model, options: Options) !void {
    const full_text = try std.Io.Dir.cwd().readFileAlloc(
        io,
        options.corpus_path,
        gpa,
        .limited(16 * 1024 * 1024),
    );
    defer gpa.free(full_text);
    if (full_text.len < prefix_bench_bytes) return error.InsufficientInput;
    const text = full_text[0..prefix_bench_bytes];
    var automaton = (try prefix_module.Automaton.build(gpa, model)) orelse {
        return error.IneligibleModel;
    };
    defer automaton.deinit();
    var index = try prefix_module.PrefixIndex.init(gpa, model, &automaton, .cached);
    defer index.deinit();
    var stats: prefix_module.Stats = .{};
    index.statistics = &stats;
    var oracle_scratch: bpe.Scratch = .{};
    defer oracle_scratch.deinit(gpa);
    var candidate_ids: std.ArrayList(u32) = .empty;
    defer candidate_ids.deinit(gpa);
    var control_ids: std.ArrayList(u32) = .empty;
    defer control_ids.deinit(gpa);
    const candidate_samples = try gpa.alloc(i128, text.len);
    defer gpa.free(candidate_samples);
    const control_samples = try gpa.alloc(i128, text.len);
    defer gpa.free(control_samples);
    const delays = try gpa.alloc(u32, text.len);
    defer gpa.free(delays);
    var first_stable_byte: ?usize = null;
    var committed_total: usize = 0;

    for (text, 0..) |byte, byte_index| {
        const start = std.Io.Clock.awake.now(io).nanoseconds;
        const result = try index.appendStable(&.{byte}, &candidate_ids);
        const elapsed = std.Io.Clock.awake.now(io).nanoseconds - start;
        candidate_samples[byte_index] = elapsed;
        delays[byte_index] = result.pending_byte_count;
        if (result.newly_stable_count != 0 and first_stable_byte == null) {
            first_stable_byte = byte_index + 1;
        }
        committed_total += result.newly_stable_count;
    }
    for (text, 0..) |_, byte_index| {
        control_ids.clearRetainingCapacity();
        const start = std.Io.Clock.awake.now(io).nanoseconds;
        try bpe.encodeRanked(
            gpa,
            model,
            &oracle_scratch,
            text[0 .. byte_index + 1],
            &control_ids,
        );
        control_samples[byte_index] = std.Io.Clock.awake.now(io).nanoseconds - start;
        // Prefix timings are independent runs. Stable IDs are validated at the
        // finalized boundary below and per-prefix in the verify command.
    }
    try index.finish(&candidate_ids);
    control_ids.clearRetainingCapacity();
    try bpe.encodeRanked(gpa, model, &oracle_scratch, text, &control_ids);
    if (!std.mem.eql(u32, candidate_ids.items, control_ids.items)) {
        std.debug.print("final prefix mismatch: candidate={d} control={d}\n", .{ candidate_ids.items.len, control_ids.items.len });
        return error.VerificationFailed;
    }

    std.sort.pdq(i128, candidate_samples, {}, comptime std.sort.asc(i128));
    std.sort.pdq(i128, control_samples, {}, comptime std.sort.asc(i128));
    std.sort.pdq(u32, delays, {}, comptime std.sort.asc(u32));
    const snapshot_samples = try gpa.alloc(i128, 30);
    defer gpa.free(snapshot_samples);
    for (0..15) |run| {
        for (0..2) |kind| {
            const start = std.Io.Clock.awake.now(io).nanoseconds;
            if (kind == 0) {
                try index.materialize(text.len, &candidate_ids);
            } else {
                control_ids.clearRetainingCapacity();
                try bpe.encodeRanked(gpa, model, &oracle_scratch, text, &control_ids);
            }
            snapshot_samples[run * 2 + kind] = std.Io.Clock.awake.now(io).nanoseconds - start;
        }
    }
    var materialize_samples: [15]i128 = undefined;
    var full_samples: [15]i128 = undefined;
    for (0..15) |run| {
        materialize_samples[run] = snapshot_samples[run * 2];
        full_samples[run] = snapshot_samples[run * 2 + 1];
    }
    std.sort.pdq(i128, &materialize_samples, {}, comptime std.sort.asc(i128));
    std.sort.pdq(i128, &full_samples, {}, comptime std.sort.asc(i128));
    std.debug.print(
        "prefix_bench bytes={d} final_ids={d} append_p50_ns={d} append_p99_ns={d} " ++
            "reencode_append_p50_ns={d} reencode_append_p99_ns={d} delay_p50_bytes={d} " ++
            "delay_p99_bytes={d} delay_max_bytes={d} first_stable_byte={?d} committed_ids={d} " ++
            "snapshot_copy_median_ns={d} snapshot_reencode_median_ns={d} terminals={d} " ++
            "skipped={d} pair_checks={d} fallbacks={d} lca_steps={d} automaton_bytes={d}\n",
        .{
            text.len,
            control_ids.items.len,
            percentile(candidate_samples, 50),
            percentile(candidate_samples, 99),
            percentile(control_samples, 50),
            percentile(control_samples, 99),
            percentileU32(delays, 50),
            percentileU32(delays, 99),
            delays[delays.len - 1],
            first_stable_byte,
            committed_total,
            materialize_samples[7],
            full_samples[7],
            stats.output_states_visited,
            stats.candidates_skipped,
            stats.compatibility_checks,
            stats.exact_fallbacks,
            stats.lca_steps,
            automaton.byteCount(),
        },
    );
}

fn percentile(values: []const i128, percent: usize) i128 {
    std.debug.assert(values.len > 0);
    const rank = @min(values.len - 1, (values.len * percent + 99) / 100);
    return values[rank];
}

fn percentileU32(values: []const u32, percent: usize) u32 {
    std.debug.assert(values.len > 0);
    const rank = @min(values.len - 1, (values.len * percent + 99) / 100);
    return values[rank];
}

fn sessionBench(gpa: std.mem.Allocator, io: std.Io, model: *const zztok.Model, options: Options) !void {
    const english = try std.Io.Dir.cwd().readFileAlloc(
        io,
        options.corpus_path,
        gpa,
        .limited(16 * 1024 * 1024),
    );
    defer gpa.free(english);
    var control = try worker_module.Worker.init(model, .{
        .cache_capacity = 0,
        .bpe_kernel = .ranked,
    });
    defer control.deinit();
    var base_text: std.ArrayList(u8) = .empty;
    defer base_text.deinit(gpa);
    while (try control.count(base_text.items) < 131072) {
        try base_text.appendSlice(gpa, english[0..@min(english.len, 16384)]);
    }
    try base_text.appendSlice(gpa, "<|im_end|>");
    var base_ids: std.ArrayList(u32) = .empty;
    defer base_ids.deinit(gpa);
    try control.encodeAppend(base_text.items, &base_ids);
    var turn_text: std.ArrayList(u8) = .empty;
    defer turn_text.deinit(gpa);
    while (try control.count(turn_text.items) < 2048) {
        try turn_text.appendSlice(gpa, english[0..@min(english.len, 4096)]);
    }
    var turn_ids: std.ArrayList(u32) = .empty;
    defer turn_ids.deinit(gpa);
    try control.encodeAppend(turn_text.items, &turn_ids);
    var full_text: std.ArrayList(u8) = .empty;
    defer full_text.deinit(gpa);
    try full_text.appendSlice(gpa, base_text.items);
    try full_text.appendSlice(gpa, turn_text.items);
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(gpa);
    try control.encodeAppend(full_text.items, &expected);
    std.debug.print(
        "session_context base_bytes={d} base_ids={d} turn_bytes={d} turn_ids={d} total_ids={d}\n",
        .{ base_text.items.len, base_ids.items.len, turn_text.items.len, turn_ids.items.len, expected.items.len },
    );

    for ([_]u32{ 64, 256, 1024 }) |chunk_size| {
        var base_history: session_module.History = .init(gpa, chunk_size);
        defer base_history.deinit();
        try base_history.appendSlice(base_ids.items);
        for ([_]usize{ 0, 50, 90, 99 }) |ratio| {
            if (chunk_size != 256 and ratio != 90) continue;
            const shared_count = base_ids.items.len * ratio / 100;
            var shared = try base_history.prefix(shared_count);
            defer shared.deinit();
            var private = try shared.clone();
            defer private.deinit();
            try private.appendSlice(base_ids.items[shared_count..]);
            var session = try session_module.Session.init(gpa, model, chunk_size);
            defer session.deinit();
            session.history.deinit();
            session.history = try private.clone();
            session.committed_raw_bytes = @intCast(base_text.items.len);
            session.input_bytes = @intCast(base_text.items.len);
            var committed: std.ArrayList(u32) = .empty;
            defer committed.deinit(gpa);
            const append_samples = try gpa.alloc(i128, turn_text.items.len);
            defer gpa.free(append_samples);
            var sample_count: usize = 0;
            var first_commit_byte: ?u64 = null;
            var offset: usize = 0;
            while (offset < turn_text.items.len) {
                const next = @min(turn_text.items.len, offset + 256);
                const start = std.Io.Clock.awake.now(io).nanoseconds;
                const result = try session.append(turn_text.items[offset..next], &committed);
                append_samples[sample_count] = std.Io.Clock.awake.now(io).nanoseconds - start;
                sample_count += 1;
                if (result.newly_committed_count != 0 and first_commit_byte == null) {
                    first_commit_byte = session.input_bytes;
                }
                offset = next;
            }
            var actual: std.ArrayList(u32) = .empty;
            defer actual.deinit(gpa);
            try session.snapshot(&actual);
            if (!std.mem.eql(u32, expected.items, actual.items)) return error.VerificationFailed;
            const samples = append_samples[0..sample_count];
            var append_total_ns: i128 = 0;
            for (samples) |elapsed| append_total_ns += elapsed;
            std.sort.pdq(i128, samples, {}, comptime std.sort.asc(i128));
            const timings = try gpa.alloc(i128, 45);
            defer gpa.free(timings);
            for (0..15) |run| {
                for (0..3) |kind| {
                    const start = std.Io.Clock.awake.now(io).nanoseconds;
                    if (kind == 0) {
                        try session.snapshot(&actual);
                    } else if (kind == 1) {
                        actual.clearRetainingCapacity();
                        try control.encodeAppend(full_text.items, &actual);
                    } else {
                        // Control for persistence itself: reuse a flat cached ID
                        // history and encode only the turn, without chunk walks.
                        actual.clearRetainingCapacity();
                        try actual.appendSlice(gpa, base_ids.items);
                        try control.encodeAppend(turn_text.items, &actual);
                    }
                    timings[run * 3 + kind] = std.Io.Clock.awake.now(io).nanoseconds - start;
                }
                if (!std.mem.eql(u32, expected.items, actual.items)) return error.VerificationFailed;
            }
            var snapshot_samples: [15]i128 = undefined;
            var reencode_samples: [15]i128 = undefined;
            var history_turn_samples: [15]i128 = undefined;
            for (0..15) |run| {
                snapshot_samples[run] = timings[run * 3];
                reencode_samples[run] = timings[run * 3 + 1];
                history_turn_samples[run] = timings[run * 3 + 2];
            }
            std.sort.pdq(i128, &snapshot_samples, {}, comptime std.sort.asc(i128));
            std.sort.pdq(i128, &reencode_samples, {}, comptime std.sort.asc(i128));
            std.sort.pdq(i128, &history_turn_samples, {}, comptime std.sort.asc(i128));
            const shared_bytes = base_history.sharedByteCount(&session.history);
            const incremental_total_ns = append_total_ns + snapshot_samples[7];
            std.debug.print(
                "session_bench chunk_size={d} shared_pct={d} requested_shared_ids={d} " ++
                    "physical_shared_ids={d} shared_chunks={d} private_ids={d} append_samples={d} " ++
                    "append_p50_ns={d} append_p99_ns={d} first_commit_byte={?d} " ++
                    "append_total_ns={d} snapshot_median_ns={d} incremental_total_ns={d} " ++
                    "reencode_median_ns={d} history_turn_median_ns={d} retained_storage_bytes={d} " ++
                    "shared_bytes={d} private_history_bytes={d} pending_bytes={d}\n",
                .{
                    chunk_size,
                    ratio,
                    shared_count,
                    session.history.sharedPhysicalIdCount(&base_history),
                    session.history.sharedChunkCount(&base_history),
                    base_ids.items.len - shared_count,
                    sample_count,
                    percentile(samples, 50),
                    percentile(samples, 99),
                    first_commit_byte,
                    append_total_ns,
                    snapshot_samples[7],
                    incremental_total_ns,
                    reencode_samples[7],
                    history_turn_samples[7],
                    session.retainedByteCount(),
                    shared_bytes,
                    session.history.retainedByteCount() - shared_bytes,
                    session.raw_pending.items.len,
                },
            );
        }
    }
}
