const std = @import("std");
const scanner = @import("scanner.zig");
const added = @import("added.zig");
const bpe = @import("bpe.zig");
const encode_pipeline = @import("encode.zig");

/// ASCII pretokens below this size stay on the serial path unless a test
/// overrides the per-worker threshold. Parallelizing the harness's 10 KiB
/// chunks measured slower than serial execution, so the cutoff remains coarse.
pub const min_input_bytes: usize = 128 * 1024;
pub const jobs_per_thread_default: usize = 4;

pub const BatchText = extern struct {
    bytes: ?[*]const u8,
    len: usize,
};

pub fn batchTextBytes(text: BatchText) []const u8 {
    if (text.len == 0) return "";
    return text.bytes.?[0..text.len];
}

/// A range is raw input unless added_id is present. Absolute offsets keep job
/// storage independent of scanner scratch, which the coordinator reuses per gap.
pub const Piece = struct {
    start: u32,
    end: u32,
    added_id: ?u32 = null,
};

/// Result metadata is written once by the claiming lane and published by the
/// pool join. ID storage remains in that lane's persistent contiguous scratch.
pub const Job = struct {
    piece_start: usize,
    piece_end: usize,
    lane_index: usize = 0,
    id_start: usize = 0,
    id_count: usize = 0,
    output_offset: usize = 0,
    failure: ?anyerror = null,
};

/// Stage 1 validates and scans serially, then dispatches byte-balanced coarse
/// jobs. Null selects the existing serial path for non-ASCII input; ASCII gaps
/// need no normalization under every supported normalizer.
pub fn encodeIntoScratch(worker: anytype, text: []const u8) !?usize {
    const state = worker.parallel_state orelse return null;
    if (text.len > std.math.maxInt(u32)) return error.Unsupported;
    const text_is_ascii = try scanner.validateUtf8WithAsciiProof(text, true);
    if (!text_is_ascii) return null;

    worker.added_events.clearRetainingCapacity();
    worker.ids_scratch.clearRetainingCapacity();
    state.pieces.clearRetainingCapacity();
    state.jobs.clearRetainingCapacity();
    for (state.lanes) |*lane| lane.ids.clearRetainingCapacity();

    if (worker.use_added_first_byte_skip) {
        try worker.added_matcher.scan(worker.gpa, text, &worker.added_events);
    } else {
        try added.scan(worker.gpa, worker.model.added, text, &worker.added_events);
    }

    var gap_start: usize = 0;
    for (worker.added_events.items) |event| {
        std.debug.assert(event.start >= gap_start);
        std.debug.assert(event.end > event.start);
        std.debug.assert(event.end <= text.len);
        if (event.start > gap_start) {
            try appendGapPieces(worker, text, gap_start, event.start);
        }
        try state.pieces.append(worker.gpa, .{
            .start = event.start,
            .end = event.end,
            .added_id = event.id,
        });
        gap_start = event.end;
    }
    if (gap_start < text.len) try appendGapPieces(worker, text, gap_start, text.len);
    if (state.pieces.items.len == 0) return 0;

    try partitionJobs(worker);
    const Context = struct {
        worker: @TypeOf(worker),
        text: []const u8,
    };
    var context: Context = .{ .worker = worker, .text = text };
    const Dispatch = struct {
        fn encode(raw: *anyopaque, lane_index: usize, job_index: usize) void {
            const run_context: *Context = @ptrCast(@alignCast(raw));
            encodeJob(run_context.worker, run_context.text, lane_index, job_index);
        }
    };
    state.pool.run(@ptrCast(&context), state.jobs.items.len, Dispatch.encode);
    const required = try finishJobs(worker, &worker.ids_scratch);
    return required;
}

/// Fan out immutable whole texts through each lane's full serial worker. Lane
/// result storage persists until the ordered prefix-sum join completes.
pub fn encodeBatchIntoScratch(
    worker: anytype,
    texts: []const BatchText,
) !usize {
    std.debug.assert(texts.len >= 2);
    const state = worker.parallel_state.?;
    state.jobs.clearRetainingCapacity();
    for (state.lanes) |*lane| lane.ids.clearRetainingCapacity();
    try state.jobs.ensureTotalCapacity(worker.gpa, texts.len);
    for (texts, 0..) |_, text_index| {
        state.jobs.appendAssumeCapacity(.{
            .piece_start = text_index,
            .piece_end = text_index + 1,
        });
    }

    const Context = struct {
        worker: @TypeOf(worker),
        texts: []const BatchText,
    };
    var context: Context = .{ .worker = worker, .texts = texts };
    const Dispatch = struct {
        fn encode(raw: *anyopaque, lane_index: usize, job_index: usize) void {
            const run_context: *Context = @ptrCast(@alignCast(raw));
            encodeBatchJob(
                run_context.worker,
                run_context.texts,
                lane_index,
                job_index,
            );
        }
    };
    state.pool.run(@ptrCast(&context), state.jobs.items.len, Dispatch.encode);
    return finishJobs(worker, &worker.batch_ids_scratch);
}

fn finishJobs(worker: anytype, target_ids: *std.ArrayList(u32)) !usize {
    const state = worker.parallel_state.?;
    var required: usize = 0;
    for (state.jobs.items) |*job| {
        if (job.failure) |failure| return failure;
        job.output_offset = required;
        required = std.math.add(usize, required, job.id_count) catch {
            return error.Unsupported;
        };
    }
    try target_ids.ensureTotalCapacity(worker.gpa, required);
    target_ids.items.len = required;
    for (state.jobs.items) |job| {
        const lane = &state.lanes[job.lane_index];
        const source = lane.ids.items[job.id_start..][0..job.id_count];
        const target = target_ids.items[job.output_offset..][0..job.id_count];
        @memcpy(target, source);
    }
    return required;
}

fn encodeBatchJob(
    worker: anytype,
    texts: []const BatchText,
    lane_index: usize,
    job_index: usize,
) void {
    const state = worker.parallel_state.?;
    const job = &state.jobs.items[job_index];
    const lane = &state.lanes[lane_index];
    job.lane_index = lane_index;
    job.id_start = lane.ids.items.len;
    job.id_count = 0;
    encode_pipeline.encodeAppend(
        &lane.worker,
        batchTextBytes(texts[job.piece_start]),
        &lane.ids,
        true,
    ) catch |err| {
        job.failure = err;
        return;
    };
    job.id_count = lane.ids.items.len - job.id_start;
}

fn appendGapPieces(
    worker: anytype,
    text: []const u8,
    gap_start: usize,
    gap_end: usize,
) !void {
    std.debug.assert(gap_start < gap_end);
    const gap = text[gap_start..gap_end];
    const grammar: scanner.Grammar = switch (worker.model.grammar) {
        .gpt2_split_byte_level => .qwen,
        .gpt2_plain_byte_level => .gpt2,
        .llama3_split_byte_level => .llama3,
        .deepseek_v4_triple_split => .deepseek_v4,
    };
    worker.splits.clearRetainingCapacity();
    try scanner.splitWithGrammarOptions(
        worker.gpa,
        gap,
        grammar,
        &worker.splits,
        .{ .use_simd = true },
    );
    const state = worker.parallel_state.?;
    try state.pieces.ensureUnusedCapacity(worker.gpa, worker.splits.items.len);
    for (worker.splits.items) |range| {
        std.debug.assert(range.start < range.end);
        std.debug.assert(range.end <= gap.len);
        const start = gap_start + range.start;
        const end = gap_start + range.end;
        std.debug.assert(end <= text.len);
        state.pieces.appendAssumeCapacity(.{
            .start = @intCast(start),
            .end = @intCast(end),
        });
    }
}

fn partitionJobs(worker: anytype) !void {
    const state = worker.parallel_state.?;
    const pieces = state.pieces.items;
    std.debug.assert(pieces.len > 0);
    std.debug.assert(state.jobs_per_thread > 0);
    const job_limit = @min(
        pieces.len,
        state.pool.threadCount() * state.jobs_per_thread,
    );
    var normalized_bytes: u64 = 0;
    for (pieces) |piece| {
        if (piece.added_id == null) normalized_bytes += piece.end - piece.start;
    }
    if (normalized_bytes == 0) {
        try state.jobs.append(worker.gpa, .{
            .piece_start = 0,
            .piece_end = pieces.len,
        });
        return;
    }

    var piece_start: usize = 0;
    var cumulative_bytes: u64 = 0;
    for (pieces, 0..) |piece, piece_index| {
        if (piece.added_id == null) cumulative_bytes += piece.end - piece.start;
        const jobs_created = state.jobs.items.len;
        if (jobs_created + 1 == job_limit) continue;
        const jobs_left = job_limit - jobs_created;
        const pieces_left = pieces.len - piece_index - 1;
        if (pieces_left + 1 < jobs_left) continue;
        const target_bytes = normalized_bytes * @as(u64, @intCast(jobs_created + 1)) /
            @as(u64, @intCast(job_limit));
        if (cumulative_bytes < target_bytes) continue;
        try state.jobs.append(worker.gpa, .{
            .piece_start = piece_start,
            .piece_end = piece_index + 1,
        });
        piece_start = piece_index + 1;
    }
    if (piece_start < pieces.len) {
        try state.jobs.append(worker.gpa, .{
            .piece_start = piece_start,
            .piece_end = pieces.len,
        });
    }
    std.debug.assert(state.jobs.items.len > 0);
    std.debug.assert(state.jobs.items.len <= job_limit);
    std.debug.assert(state.jobs.items[0].piece_start == 0);
    std.debug.assert(state.jobs.items[state.jobs.items.len - 1].piece_end == pieces.len);
}

fn encodeJob(
    worker: anytype,
    text: []const u8,
    lane_index: usize,
    job_index: usize,
) void {
    const state = worker.parallel_state.?;
    const job = &state.jobs.items[job_index];
    const lane = &state.lanes[lane_index];
    job.lane_index = lane_index;
    job.id_start = lane.ids.items.len;
    job.id_count = 0;
    encodeJobFallible(worker, text, lane, job) catch |err| {
        job.failure = err;
        return;
    };
    job.id_count = lane.ids.items.len - job.id_start;
}

fn encodeJobFallible(
    worker: anytype,
    text: []const u8,
    lane: anytype,
    job: *Job,
) !void {
    for (statePieces(worker)[job.piece_start..job.piece_end]) |piece| {
        if (piece.added_id) |added_id| {
            try lane.ids.append(lane.worker.gpa, added_id);
            continue;
        }
        const bytes = text[piece.start..piece.end];
        std.debug.assert(bytes.len > 0);
        if (worker.model.ignore_merges) {
            if (worker.model.bytes_to_id.get(bytes)) |id| {
                try lane.ids.append(lane.worker.gpa, id);
                continue;
            }
        } else if (bytes.len == 1) {
            const id = lane.worker.single_byte_ids[bytes[0]];
            if (id != std.math.maxInt(u32)) {
                try lane.ids.append(lane.worker.gpa, id);
                continue;
            }
        }
        if (lane.worker.cache) |*cache| {
            if (cache.get(bytes)) |cached_ids| {
                try lane.ids.appendSlice(lane.worker.gpa, cached_ids);
                continue;
            }
        }

        const first_new_id = lane.ids.items.len;
        try bpe.encode(
            lane.worker.gpa,
            lane.worker.model,
            &lane.worker.bpe_scratch,
            bytes,
            &lane.ids,
        );
        if (lane.worker.cache) |*cache| {
            try cache.put(bytes, lane.ids.items[first_new_id..]);
        }
    }
}

fn statePieces(worker: anytype) []const Piece {
    return worker.parallel_state.?.pieces.items;
}
