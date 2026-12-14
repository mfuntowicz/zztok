//! Exact block composition for a deliberately small delimiter transducer.
//!
//! The four incoming states are the empty state, an in-word state, a pending
//! CR, and both bits set. A block never receives a synthetic end-of-input.
//! Relative positions may instead refer to a word or CR begun by an earlier
//! block, which makes enriched transformation composition exact.

const std = @import("std");
const pool_module = @import("../threading/pool.zig");

pub const state_count = 4;
pub const block_bytes_default = 4 * 1024;

pub const Mode = enum {
    sequential,
    exact_scan,
    speculative,
    independent,
};

pub const State = enum(u8) {
    empty = 0,
    in_word = 1,
    pending_cr = 2,
    in_word_pending_cr = 3,

    fn inWord(self: State) bool {
        return (@backingInt(self) & 1) != 0;
    }

    fn pendingCr(self: State) bool {
        return (@backingInt(self) & 2) != 0;
    }

    fn withInWord(self: State, value: bool) State {
        const bits = if (value)
            @backingInt(self) | 1
        else
            @backingInt(self) & ~@as(u8, 1);
        return @fromBackingInt(bits);
    }

    fn withPendingCr(self: State, value: bool) State {
        const bits = if (value)
            @backingInt(self) | 2
        else
            @backingInt(self) & ~@as(u8, 2);
        return @fromBackingInt(bits);
    }
};

pub const EventKind = enum(u8) {
    word,
    newline,
};

pub const Event = struct {
    start: u32,
    end: u32,
    kind: EventKind,
};

pub const Status = enum(u8) {
    ok,
    invalid_byte,
    invalid_utf8,
};

pub const ErrorInfo = struct {
    status: Status = .ok,
    offset: u32 = 0,
};

pub const Block = struct {
    start: u32,
    end: u32,
};

/// A position is relative to the summarized block unless it names an
/// unresolved event carried by the block's incoming state.
pub const Position = union(enum(u8)) {
    none,
    incoming_word,
    incoming_cr,
    relative: u32,
};

pub const FutureKey = struct {
    state: State,
    word_start: Position,
    cr_start: Position,
};

pub const ActualContext = struct {
    state: State = .empty,
    word_start: u32 = 0,
    cr_start: u32 = 0,
};

/// A complete enriched summary. Event counts and the first irreversible error
/// compose together with exit state and pending-event positions.
pub const Transform = struct {
    input_len: u32,
    exits: [state_count]FutureKey,
    event_counts: [state_count]u32,
    errors: [state_count]ErrorInfo,
};

pub const BlockSummary = struct {
    transform: Transform,
    simulated_steps: u64,
    naive_steps: u64,
    state_convergence_bytes: u32,
    exact_convergence_bytes: u32,
    state_converged: bool,
    exact_converged: bool,
};

pub const Config = struct {
    mode: Mode = .sequential,
    block_bytes: u32 = block_bytes_default,
    convergence: bool = false,
    repair_budget: u32 = 2,
};

pub const Stats = struct {
    mode: Mode = .sequential,
    input_bytes: u64 = 0,
    block_count: u32 = 0,
    block_bytes: u32 = 0,
    simulated_steps: u64 = 0,
    naive_steps: u64 = 0,
    state_converged_blocks: u32 = 0,
    exact_converged_blocks: u32 = 0,
    state_convergence_bytes: u64 = 0,
    exact_convergence_bytes: u64 = 0,
    non_converging_blocks: u32 = 0,
    speculative_accepted_blocks: u32 = 0,
    prediction_accepted_bytes: u64 = 0,
    wrong_predictions: u32 = 0,
    repair_count: u32 = 0,
    repair_bytes: u64 = 0,
    wrong_prediction_chain_max: u32 = 0,
    fallback_bytes: u64 = 0,
    scratch_bytes: u64 = 0,
    validation_ns: u64 = 0,
    partition_ns: u64 = 0,
    summary_ns: u64 = 0,
    scan_ns: u64 = 0,
    count_ns: u64 = 0,
    replay_ns: u64 = 0,
};

pub const Result = struct {
    events: []Event,
    status: Status,
    error_offset: ?u32,
    stats: Stats,

    pub fn deinit(self: *Result, gpa: std.mem.Allocator) void {
        gpa.free(self.events);
        self.* = undefined;
    }
};

const EventTemplate = struct {
    start: Position = .none,
    end: Position = .none,
    kind: EventKind = .word,
};

const Step = struct {
    next: FutureKey,
    events: [2]EventTemplate = @splat(.{}),
    event_count: u8 = 0,
    invalid_byte: bool = false,
};

const Cursor = struct {
    key: FutureKey,
    event_count: u32 = 0,
    error_info: ErrorInfo = .{},
};

const RangeOutcome = struct {
    exit: ActualContext,
    error_info: ErrorInfo = .{},
};

fn initialKey(state: State) FutureKey {
    return .{
        .state = state,
        .word_start = if (state.inWord()) .incoming_word else .none,
        .cr_start = if (state.pendingCr()) .incoming_cr else .none,
    };
}

pub fn identity() Transform {
    var exits: [state_count]FutureKey = undefined;
    for (&exits, 0..) |*exit, index| {
        exit.* = initialKey(@fromBackingInt(@as(u8, @intCast(index))));
    }
    return .{
        .input_len = 0,
        .exits = exits,
        .event_counts = @splat(0),
        .errors = @splat(.{}),
    };
}

fn stateIndex(state: State) usize {
    return @backingInt(state);
}

fn appendTemplate(target: *Step, event: EventTemplate) void {
    std.debug.assert(target.event_count < target.events.len);
    target.events[target.event_count] = event;
    target.event_count += 1;
}

fn isWordByte(byte: u8) bool {
    if (byte >= 0x80) return true;
    if (byte >= 'a' and byte <= 'z') return true;
    if (byte >= 'A' and byte <= 'Z') return true;
    if (byte >= '0' and byte <= '9') return true;
    return byte == '_';
}

fn isSafeIndependentBoundary(text: []const u8, offset: usize) bool {
    if (offset == 0) return false;
    const previous = text[offset - 1];
    if (previous == '\r') return false;
    return !isWordByte(previous);
}

fn step(key: FutureKey, byte: u8, relative_index: u32) Step {
    var result: Step = .{ .next = key };
    if (byte == 0) {
        result.invalid_byte = true;
        return result;
    }

    if (key.state.pendingCr()) {
        if (byte == '\n') {
            appendTemplate(&result, .{
                .start = key.cr_start,
                .end = .{ .relative = relative_index + 1 },
                .kind = .newline,
            });
            result.next.state = result.next.state.withPendingCr(false);
            result.next.cr_start = .none;
            // This ordering also gives the otherwise unreachable combined
            // entry state a deterministic, composable interpretation.
            if (key.state.inWord()) {
                appendTemplate(&result, .{
                    .start = key.word_start,
                    .end = .{ .relative = relative_index },
                    .kind = .word,
                });
                result.next.state = result.next.state.withInWord(false);
                result.next.word_start = .none;
            }
            return result;
        }
        appendTemplate(&result, .{
            .start = key.cr_start,
            .end = .{ .relative = relative_index },
            .kind = .newline,
        });
        result.next.state = result.next.state.withPendingCr(false);
        result.next.cr_start = .none;
    }

    if (result.next.state.inWord() and !isWordByte(byte)) {
        appendTemplate(&result, .{
            .start = result.next.word_start,
            .end = .{ .relative = relative_index },
            .kind = .word,
        });
        result.next.state = result.next.state.withInWord(false);
        result.next.word_start = .none;
    }

    if (isWordByte(byte)) {
        if (!result.next.state.inWord()) {
            result.next.state = result.next.state.withInWord(true);
            result.next.word_start = .{ .relative = relative_index };
        }
    } else if (byte == '\r') {
        result.next.state = result.next.state.withPendingCr(true);
        result.next.cr_start = .{ .relative = relative_index };
    } else if (byte == '\n') {
        appendTemplate(&result, .{
            .start = .{ .relative = relative_index },
            .end = .{ .relative = relative_index + 1 },
            .kind = .newline,
        });
    }
    return result;
}

fn resolvePosition(
    position: Position,
    incoming: ActualContext,
    base_offset: u32,
) u32 {
    return switch (position) {
        .none => unreachable,
        .incoming_word => incoming.word_start,
        .incoming_cr => incoming.cr_start,
        .relative => |relative| base_offset + relative,
    };
}

fn resolveKey(
    key: FutureKey,
    incoming: ActualContext,
    base_offset: u32,
) ActualContext {
    return .{
        .state = key.state,
        .word_start = if (key.state.inWord())
            resolvePosition(key.word_start, incoming, base_offset)
        else
            0,
        .cr_start = if (key.state.pendingCr())
            resolvePosition(key.cr_start, incoming, base_offset)
        else
            0,
    };
}

fn composePosition(
    left_len: u32,
    left_exit: FutureKey,
    right_position: Position,
) Position {
    return switch (right_position) {
        .none => .none,
        .incoming_word => left_exit.word_start,
        .incoming_cr => left_exit.cr_start,
        .relative => |relative| .{ .relative = left_len + relative },
    };
}

fn composeExit(left_len: u32, left_exit: FutureKey, right_exit: FutureKey) FutureKey {
    return .{
        .state = right_exit.state,
        .word_start = composePosition(left_len, left_exit, right_exit.word_start),
        .cr_start = composePosition(left_len, left_exit, right_exit.cr_start),
    };
}

/// Consume left and then right. Composition is associative, not commutative.
pub fn compose(left: Transform, right: Transform) Transform {
    var result: Transform = .{
        .input_len = left.input_len + right.input_len,
        .exits = undefined,
        .event_counts = undefined,
        .errors = undefined,
    };
    for (0..state_count) |index| {
        if (left.errors[index].status != .ok) {
            result.exits[index] = left.exits[index];
            result.event_counts[index] = left.event_counts[index];
            result.errors[index] = left.errors[index];
            continue;
        }
        const left_exit = left.exits[index];
        const right_index = stateIndex(left_exit.state);
        result.exits[index] = composeExit(
            left.input_len,
            left_exit,
            right.exits[right_index],
        );
        result.event_counts[index] = left.event_counts[index] +
            right.event_counts[right_index];
        if (right.errors[right_index].status == .ok) {
            result.errors[index] = .{};
        } else {
            result.errors[index] = .{
                .status = right.errors[right_index].status,
                .offset = left.input_len + right.errors[right_index].offset,
            };
        }
    }
    return result;
}

fn applyStep(cursor: *Cursor, next_step: Step, relative_index: u32) void {
    cursor.key = next_step.next;
    cursor.event_count += next_step.event_count;
    if (next_step.invalid_byte) {
        cursor.error_info = .{
            .status = .invalid_byte,
            .offset = relative_index,
        };
    }
}

fn countActiveGroups(cursors: *const [state_count]Cursor, states_only: bool) u32 {
    var representatives: [state_count]usize = undefined;
    var representative_count: usize = 0;
    for (cursors, 0..) |cursor, index| {
        if (cursor.error_info.status != .ok) continue;
        var found = false;
        for (representatives[0..representative_count]) |representative| {
            const other = cursors[representative];
            const equal = if (states_only)
                cursor.key.state == other.key.state
            else
                std.meta.eql(cursor.key, other.key);
            if (equal) {
                found = true;
                break;
            }
        }
        if (!found) {
            representatives[representative_count] = index;
            representative_count += 1;
        }
    }
    return @intCast(representative_count);
}

/// Simulate all four entry states. With convergence enabled, equal future
/// keys share a transition while their already-emitted counts stay separate.
pub fn summarizeBlock(
    text: []const u8,
    block: Block,
    convergence: bool,
) BlockSummary {
    std.debug.assert(block.start <= block.end);
    std.debug.assert(block.end <= text.len);
    const input = text[block.start..block.end];
    var cursors: [state_count]Cursor = undefined;
    for (&cursors, 0..) |*cursor, index| {
        cursor.* = .{ .key = initialKey(@fromBackingInt(@as(u8, @intCast(index)))) };
    }

    var result: BlockSummary = .{
        .transform = undefined,
        .simulated_steps = 0,
        .naive_steps = @as(u64, state_count) * input.len,
        .state_convergence_bytes = 0,
        .exact_convergence_bytes = 0,
        .state_converged = input.len == 0,
        .exact_converged = input.len == 0,
    };
    for (input, 0..) |byte, input_index| {
        const relative_index: u32 = @intCast(input_index);
        var processed: u8 = 0;
        for (0..state_count) |left_index| {
            const left_bit = @as(u8, 1) << @intCast(left_index);
            if ((processed & left_bit) != 0) continue;
            if (cursors[left_index].error_info.status != .ok) continue;
            const group_key = cursors[left_index].key;
            const next_step = step(group_key, byte, relative_index);
            result.simulated_steps += 1;
            for (left_index..state_count) |right_index| {
                if (cursors[right_index].error_info.status != .ok) continue;
                if (right_index != left_index) {
                    if (!convergence) continue;
                    if (!std.meta.eql(group_key, cursors[right_index].key)) continue;
                }
                applyStep(&cursors[right_index], next_step, relative_index);
                processed |= @as(u8, 1) << @intCast(right_index);
            }
        }
        if (!result.state_converged) {
            if (countActiveGroups(&cursors, true) <= 1) {
                result.state_converged = true;
                result.state_convergence_bytes = relative_index + 1;
            }
        }
        if (!result.exact_converged) {
            if (countActiveGroups(&cursors, false) <= 1) {
                result.exact_converged = true;
                result.exact_convergence_bytes = relative_index + 1;
            }
        }
    }

    result.transform.input_len = @intCast(input.len);
    for (cursors, 0..) |cursor, index| {
        result.transform.exits[index] = cursor.key;
        result.transform.event_counts[index] = cursor.event_count;
        result.transform.errors[index] = cursor.error_info;
    }
    return result;
}

pub fn exclusiveScanSequential(
    summaries: []const Transform,
    exclusive: []Transform,
) Transform {
    std.debug.assert(summaries.len == exclusive.len);
    var running = identity();
    for (summaries, exclusive) |summary, *prefix| {
        prefix.* = running;
        running = compose(running, summary);
    }
    return running;
}

fn evaluate(
    transform: Transform,
    incoming: ActualContext,
    base_offset: u32,
) ActualContext {
    const exit = transform.exits[stateIndex(incoming.state)];
    return resolveKey(exit, incoming, base_offset);
}

fn finalEventCount(context: ActualContext) u32 {
    return @as(u32, @intFromBool(context.state.inWord())) +
        @as(u32, @intFromBool(context.state.pendingCr()));
}

fn appendFinalEvents(
    context: ActualContext,
    input_end: u32,
    out: *std.ArrayList(Event),
    gpa: std.mem.Allocator,
) !void {
    if (context.state.pendingCr()) {
        try out.append(gpa, .{
            .start = context.cr_start,
            .end = input_end,
            .kind = .newline,
        });
    }
    if (context.state.inWord()) {
        try out.append(gpa, .{
            .start = context.word_start,
            .end = input_end,
            .kind = .word,
        });
    }
}

fn runRange(
    text: []const u8,
    block: Block,
    incoming: ActualContext,
    out: *std.ArrayList(Event),
    gpa: std.mem.Allocator,
) !RangeOutcome {
    var key = initialKey(incoming.state);
    for (text[block.start..block.end], 0..) |byte, input_index| {
        const relative_index: u32 = @intCast(input_index);
        const next_step = step(key, byte, relative_index);
        for (next_step.events[0..next_step.event_count]) |event| {
            try out.append(gpa, .{
                .start = resolvePosition(event.start, incoming, block.start),
                .end = resolvePosition(event.end, incoming, block.start),
                .kind = event.kind,
            });
        }
        key = next_step.next;
        if (next_step.invalid_byte) {
            return .{
                .exit = resolveKey(key, incoming, block.start),
                .error_info = .{ .status = .invalid_byte, .offset = block.start + relative_index },
            };
        }
    }
    return .{ .exit = resolveKey(key, incoming, block.start) };
}

fn validateUtf8(text: []const u8) ?u32 {
    var index: usize = 0;
    while (index < text.len) {
        const first = text[index];
        if (first < 0x80) {
            index += 1;
            continue;
        }
        var len: usize = 0;
        var code_point: u32 = 0;
        var minimum: u32 = 0;
        if (first >= 0xc2 and first <= 0xdf) {
            len = 2;
            code_point = first & 0x1f;
            minimum = 0x80;
        } else if (first >= 0xe0 and first <= 0xef) {
            len = 3;
            code_point = first & 0x0f;
            minimum = 0x800;
        } else if (first >= 0xf0 and first <= 0xf4) {
            len = 4;
            code_point = first & 0x07;
            minimum = 0x10000;
        } else {
            return @intCast(index);
        }
        if (len > text.len - index) return @intCast(index);
        for (1..len) |continuation_index| {
            const byte = text[index + continuation_index];
            if ((byte & 0xc0) != 0x80) return @intCast(index);
            code_point = (code_point << 6) | (byte & 0x3f);
        }
        if (code_point < minimum) return @intCast(index);
        if (code_point > 0x10ffff) return @intCast(index);
        if (code_point >= 0xd800 and code_point <= 0xdfff) return @intCast(index);
        index += len;
    }
    return null;
}

pub fn partitionBlocks(
    gpa: std.mem.Allocator,
    text: []const u8,
    block_bytes: u32,
) ![]Block {
    return partition(gpa, text, block_bytes);
}

fn partition(
    gpa: std.mem.Allocator,
    text: []const u8,
    block_bytes: u32,
) ![]Block {
    std.debug.assert(block_bytes >= 4);
    var blocks: std.ArrayList(Block) = .empty;
    errdefer blocks.deinit(gpa);
    var start: usize = 0;
    while (start < text.len) {
        var end = @min(text.len, start + block_bytes);
        if (end < text.len) {
            while ((text[end] & 0xc0) == 0x80) end -= 1;
        }
        std.debug.assert(end > start);
        try blocks.append(gpa, .{
            .start = @intCast(start),
            .end = @intCast(end),
        });
        start = end;
    }
    return blocks.toOwnedSlice(gpa);
}

fn partitionIndependent(
    gpa: std.mem.Allocator,
    text: []const u8,
    block_bytes: u32,
) ![]Block {
    std.debug.assert(block_bytes >= 4);
    var blocks: std.ArrayList(Block) = .empty;
    errdefer blocks.deinit(gpa);
    var start: usize = 0;
    while (start < text.len) {
        var end = @min(text.len, start + block_bytes);
        while (end < text.len and !isSafeIndependentBoundary(text, end)) end += 1;
        try blocks.append(gpa, .{
            .start = @intCast(start),
            .end = @intCast(end),
        });
        start = end;
    }
    return blocks.toOwnedSlice(gpa);
}

fn nowNs() i128 {
    const io = std.Io.Threaded.global_single_threaded.io();
    return std.Io.Clock.awake.now(io).nanoseconds;
}

fn elapsedNs(started: i128) u64 {
    const elapsed = nowNs() - started;
    std.debug.assert(elapsed >= 0);
    return @intCast(elapsed);
}

pub fn modeFromEnv(environ_map: *const std.process.Environ.Map) !Mode {
    const name = environ_map.get("ZZTOK_BLOCKS") orelse return .sequential;
    if (std.mem.eql(u8, name, "sequential")) return .sequential;
    if (std.mem.eql(u8, name, "exact_scan")) return .exact_scan;
    if (std.mem.eql(u8, name, "speculative")) return .speculative;
    return error.InvalidBlocksMode;
}

pub const Runner = struct {
    gpa: std.mem.Allocator,
    thread_count: usize,
    pool: pool_module.Pool,

    pub const empty: Runner = .{
        .gpa = undefined,
        .thread_count = 1,
        .pool = .empty,
    };

    pub fn init(self: *Runner, gpa: std.mem.Allocator, thread_count: usize) !void {
        std.debug.assert(thread_count >= 1);
        std.debug.assert(thread_count <= 64);
        self.* = .empty;
        self.gpa = gpa;
        self.thread_count = thread_count;
        if (thread_count >= 2) try self.pool.init(gpa, thread_count);
    }

    pub fn deinit(self: *Runner) void {
        if (self.thread_count >= 2) self.pool.deinit();
        self.* = .empty;
    }

    fn parallelFor(
        self: *Runner,
        context: *anyopaque,
        job_count: usize,
        callback: pool_module.Pool.Callback,
    ) void {
        if (job_count == 0) return;
        if (self.thread_count == 1) {
            for (0..job_count) |job_index| callback(context, 0, job_index);
        } else {
            self.pool.run(context, job_count, callback);
        }
    }

    const DispatchJob = struct {
        active: std.atomic.Value(usize),
        target: usize,

        fn run(raw: *anyopaque, lane: usize, job_index: usize) void {
            _ = lane;
            _ = job_index;
            const self: *DispatchJob = @ptrCast(@alignCast(raw));
            _ = self.active.fetchAdd(1, .acq_rel);
            while (self.active.load(.acquire) < self.target) {
                std.atomic.spinLoopHint();
            }
        }
    };

    /// Measure a real all-lane claim, wakeup, barrier, and join outside encode.
    pub fn measureDispatch(self: *Runner, job_count: usize) u64 {
        std.debug.assert(job_count == self.thread_count);
        var job: DispatchJob = .{
            .active = .init(0),
            .target = job_count,
        };
        const started = nowNs();
        self.parallelFor(&job, job_count, DispatchJob.run);
        return elapsedNs(started);
    }

    pub fn scanEnv(
        self: *Runner,
        text: []const u8,
        config: Config,
        environ_map: *const std.process.Environ.Map,
    ) !Result {
        var resolved = config;
        resolved.mode = try modeFromEnv(environ_map);
        return self.scan(text, resolved);
    }

    pub fn scan(self: *Runner, text: []const u8, config: Config) !Result {
        if (text.len > std.math.maxInt(u32)) return error.Unsupported;
        if (config.block_bytes < 4) return error.InvalidBlockSize;
        var stats: Stats = .{
            .mode = config.mode,
            .input_bytes = text.len,
            .block_bytes = config.block_bytes,
        };
        const validation_started = nowNs();
        const invalid_utf8 = validateUtf8(text);
        stats.validation_ns = elapsedNs(validation_started);
        if (invalid_utf8) |offset| {
            return .{
                .events = try self.gpa.alloc(Event, 0),
                .status = .invalid_utf8,
                .error_offset = offset,
                .stats = stats,
            };
        }
        return switch (config.mode) {
            .sequential => self.scanSequential(text, config, stats),
            .exact_scan => self.scanExact(text, config, stats),
            .speculative => self.scanSpeculative(text, config, stats),
            .independent => self.scanIndependent(text, config, stats),
        };
    }

    fn scanSequential(self: *Runner, text: []const u8, config: Config, stats: Stats) !Result {
        _ = config;
        var events: std.ArrayList(Event) = .empty;
        errdefer events.deinit(self.gpa);
        const replay_started = nowNs();
        const outcome = try runRange(
            text,
            .{ .start = 0, .end = @intCast(text.len) },
            .{},
            &events,
            self.gpa,
        );
        if (outcome.error_info.status == .ok) {
            try appendFinalEvents(outcome.exit, @intCast(text.len), &events, self.gpa);
        }
        var result_stats = stats;
        result_stats.block_count = @intFromBool(text.len != 0);
        result_stats.replay_ns = elapsedNs(replay_started);
        result_stats.scratch_bytes = events.capacity * @sizeOf(Event);
        return .{
            .events = try events.toOwnedSlice(self.gpa),
            .status = outcome.error_info.status,
            .error_offset = if (outcome.error_info.status == .ok) null else outcome.error_info.offset,
            .stats = result_stats,
        };
    }

    const SummaryJob = struct {
        text: []const u8,
        blocks: []const Block,
        summaries: []BlockSummary,
        convergence: bool,

        fn run(raw: *anyopaque, lane: usize, job_index: usize) void {
            _ = lane;
            const self: *SummaryJob = @ptrCast(@alignCast(raw));
            self.summaries[job_index] = summarizeBlock(
                self.text,
                self.blocks[job_index],
                self.convergence,
            );
        }
    };

    const ScanJob = struct {
        source: []const Transform,
        target: []Transform,
        stride: usize,

        fn run(raw: *anyopaque, lane: usize, job_index: usize) void {
            _ = lane;
            const self: *ScanJob = @ptrCast(@alignCast(raw));
            if (job_index < self.stride) {
                self.target[job_index] = self.source[job_index];
            } else {
                self.target[job_index] = compose(
                    self.source[job_index - self.stride],
                    self.source[job_index],
                );
            }
        }
    };

    const ReplayJob = struct {
        text: []const u8,
        blocks: []const Block,
        summaries: []const BlockSummary,
        entries: []const ActualContext,
        offsets: []const usize,
        active_blocks: usize,
        events: []Event,
        exits: []ActualContext,
        verified: []bool,

        fn run(raw: *anyopaque, lane: usize, job_index: usize) void {
            _ = lane;
            const self: *ReplayJob = @ptrCast(@alignCast(raw));
            self.verified[job_index] = true;
            if (job_index >= self.active_blocks) return;
            const block = self.blocks[job_index];
            const incoming = self.entries[job_index];
            const entry_index = stateIndex(incoming.state);
            const summary = self.summaries[job_index].transform;
            var key = initialKey(incoming.state);
            var written: usize = 0;
            const target = self.events[self.offsets[job_index]..][0..summary.event_counts[entry_index]];
            for (self.text[block.start..block.end], 0..) |byte, input_index| {
                const next_step = step(key, byte, @intCast(input_index));
                for (next_step.events[0..next_step.event_count]) |event| {
                    if (written >= target.len) {
                        self.verified[job_index] = false;
                        return;
                    }
                    target[written] = .{
                        .start = resolvePosition(event.start, incoming, block.start),
                        .end = resolvePosition(event.end, incoming, block.start),
                        .kind = event.kind,
                    };
                    written += 1;
                }
                key = next_step.next;
                if (next_step.invalid_byte) break;
            }
            self.exits[job_index] = resolveKey(key, incoming, block.start);
            if (written != target.len) self.verified[job_index] = false;
            if (!std.meta.eql(key, summary.exits[entry_index])) {
                self.verified[job_index] = false;
            }
        }
    };

    fn scanExact(self: *Runner, text: []const u8, config: Config, stats: Stats) !Result {
        const partition_started = nowNs();
        const blocks = try partition(self.gpa, text, config.block_bytes);
        defer self.gpa.free(blocks);
        var result_stats = stats;
        result_stats.partition_ns = elapsedNs(partition_started);
        return self.scanExactBlocks(text, config, result_stats, blocks);
    }

    fn scanExactBlocks(
        self: *Runner,
        text: []const u8,
        config: Config,
        stats: Stats,
        blocks: []const Block,
    ) !Result {
        var result_stats = stats;
        result_stats.block_count = @intCast(blocks.len);
        if (blocks.len == 0) {
            return .{
                .events = try self.gpa.alloc(Event, 0),
                .status = .ok,
                .error_offset = null,
                .stats = result_stats,
            };
        }

        const summaries = try self.gpa.alloc(BlockSummary, blocks.len);
        defer self.gpa.free(summaries);
        const summary_started = nowNs();
        var summary_job: SummaryJob = .{
            .text = text,
            .blocks = blocks,
            .summaries = summaries,
            .convergence = config.convergence,
        };
        self.parallelFor(&summary_job, blocks.len, SummaryJob.run);
        result_stats.summary_ns = elapsedNs(summary_started);
        for (summaries) |summary| {
            result_stats.simulated_steps += summary.simulated_steps;
            result_stats.naive_steps += summary.naive_steps;
            result_stats.state_converged_blocks += @intFromBool(summary.state_converged);
            result_stats.exact_converged_blocks += @intFromBool(summary.exact_converged);
            result_stats.non_converging_blocks += @intFromBool(!summary.exact_converged);
            result_stats.state_convergence_bytes += summary.state_convergence_bytes;
            result_stats.exact_convergence_bytes += summary.exact_convergence_bytes;
        }

        const scan_started = nowNs();
        var source = try self.gpa.alloc(Transform, blocks.len);
        defer self.gpa.free(source);
        var target = try self.gpa.alloc(Transform, blocks.len);
        defer self.gpa.free(target);
        const exclusive = try self.gpa.alloc(Transform, blocks.len);
        defer self.gpa.free(exclusive);
        for (summaries, source) |summary, *transform| transform.* = summary.transform;
        var stride: usize = 1;
        while (stride < blocks.len) : (stride *= 2) {
            var scan_job: ScanJob = .{
                .source = source,
                .target = target,
                .stride = stride,
            };
            self.parallelFor(&scan_job, blocks.len, ScanJob.run);
            const temporary = source;
            source = target;
            target = temporary;
        }
        exclusive[0] = identity();
        for (1..blocks.len) |index| exclusive[index] = source[index - 1];
        const total = source[blocks.len - 1];
        result_stats.scan_ns = elapsedNs(scan_started);

        const entries = try self.gpa.alloc(ActualContext, blocks.len);
        defer self.gpa.free(entries);
        const offsets = try self.gpa.alloc(usize, blocks.len);
        defer self.gpa.free(offsets);
        const exits = try self.gpa.alloc(ActualContext, blocks.len);
        defer self.gpa.free(exits);
        const verified = try self.gpa.alloc(bool, blocks.len);
        defer self.gpa.free(verified);
        const count_started = nowNs();
        var active_blocks = blocks.len;
        var event_count: usize = 0;
        for (blocks, 0..) |_, index| {
            entries[index] = evaluate(exclusive[index], .{}, 0);
            offsets[index] = event_count;
            const prefix_error = exclusive[index].errors[0].status;
            if (prefix_error != .ok) {
                active_blocks = index;
                break;
            }
            const entry_index = stateIndex(entries[index].state);
            event_count += summaries[index].transform.event_counts[entry_index];
            if (summaries[index].transform.errors[entry_index].status != .ok) {
                active_blocks = index + 1;
                break;
            }
        }
        if (active_blocks == blocks.len) {
            std.debug.assert(event_count == total.event_counts[0]);
        } else {
            for (active_blocks..blocks.len) |index| {
                entries[index] = .{};
                offsets[index] = event_count;
            }
            std.debug.assert(event_count == total.event_counts[0]);
        }
        const final_context = evaluate(total, .{}, 0);
        const final_count = if (total.errors[0].status == .ok)
            finalEventCount(final_context)
        else
            0;
        result_stats.count_ns = elapsedNs(count_started);

        const events = try self.gpa.alloc(Event, event_count + final_count);
        errdefer self.gpa.free(events);
        const replay_started = nowNs();
        var replay_job: ReplayJob = .{
            .text = text,
            .blocks = blocks,
            .summaries = summaries,
            .entries = entries,
            .offsets = offsets,
            .active_blocks = active_blocks,
            .events = events,
            .exits = exits,
            .verified = verified,
        };
        self.parallelFor(&replay_job, blocks.len, ReplayJob.run);
        for (verified, 0..) |block_verified, index| {
            if (!block_verified) return error.StatePredictionMismatch;
            if (index + 1 < active_blocks) {
                if (!std.meta.eql(exits[index], entries[index + 1])) {
                    return error.ExitPredictionMismatch;
                }
            }
        }
        if (final_count != 0) {
            var final_events: std.ArrayList(Event) = .empty;
            defer final_events.deinit(self.gpa);
            try appendFinalEvents(final_context, @intCast(text.len), &final_events, self.gpa);
            std.debug.assert(final_events.items.len == final_count);
            @memcpy(events[event_count..], final_events.items);
        }
        result_stats.replay_ns = elapsedNs(replay_started);
        result_stats.scratch_bytes = blocks.len * (@sizeOf(Block) +
            @sizeOf(BlockSummary) + 4 * @sizeOf(Transform) +
            @sizeOf(ActualContext) * 2 + @sizeOf(usize) + @sizeOf(bool)) +
            events.len * @sizeOf(Event);
        return .{
            .events = events,
            .status = total.errors[0].status,
            .error_offset = if (total.errors[0].status == .ok) null else total.errors[0].offset,
            .stats = result_stats,
        };
    }

    const PrivateOutcome = struct {
        events: std.ArrayList(Event) = .empty,
        exit: ActualContext = .{},
        error_info: ErrorInfo = .{},
        failed: bool = false,

        fn deinit(self: *PrivateOutcome) void {
            self.events.deinit(std.heap.page_allocator);
            self.* = .{};
        }
    };

    const PrivateJob = struct {
        text: []const u8,
        blocks: []const Block,
        outcomes: []PrivateOutcome,
        finalize_blocks: bool,

        fn run(raw: *anyopaque, lane: usize, job_index: usize) void {
            _ = lane;
            const self: *PrivateJob = @ptrCast(@alignCast(raw));
            var outcome = &self.outcomes[job_index];
            const block = self.blocks[job_index];
            const range = runRange(
                self.text,
                block,
                .{},
                &outcome.events,
                std.heap.page_allocator,
            ) catch {
                outcome.failed = true;
                return;
            };
            outcome.exit = range.exit;
            outcome.error_info = range.error_info;
            if (self.finalize_blocks and range.error_info.status == .ok) {
                appendFinalEvents(
                    range.exit,
                    block.end,
                    &outcome.events,
                    std.heap.page_allocator,
                ) catch {
                    outcome.failed = true;
                    return;
                };
            }
        }
    };

    fn finishPrivateFailures(outcomes: []PrivateOutcome) !void {
        for (outcomes) |outcome| {
            if (outcome.failed) return error.OutOfMemory;
        }
    }

    fn scanSpeculative(self: *Runner, text: []const u8, config: Config, stats: Stats) !Result {
        const partition_started = nowNs();
        const blocks = try partition(self.gpa, text, config.block_bytes);
        defer self.gpa.free(blocks);
        var result_stats = stats;
        result_stats.partition_ns = elapsedNs(partition_started);
        return self.scanSpeculativeBlocks(text, config, result_stats, blocks);
    }

    fn scanSpeculativeBlocks(
        self: *Runner,
        text: []const u8,
        config: Config,
        stats: Stats,
        blocks: []const Block,
    ) !Result {
        var result_stats = stats;
        result_stats.block_count = @intCast(blocks.len);
        if (blocks.len == 0) {
            return .{
                .events = try self.gpa.alloc(Event, 0),
                .status = .ok,
                .error_offset = null,
                .stats = result_stats,
            };
        }
        const outcomes = try self.gpa.alloc(PrivateOutcome, blocks.len);
        defer {
            for (outcomes) |*outcome| outcome.deinit();
            self.gpa.free(outcomes);
        }
        @memset(outcomes, .{});
        const summary_started = nowNs();
        var private_job: PrivateJob = .{
            .text = text,
            .blocks = blocks,
            .outcomes = outcomes,
            .finalize_blocks = false,
        };
        self.parallelFor(&private_job, blocks.len, PrivateJob.run);
        try finishPrivateFailures(outcomes);
        result_stats.summary_ns = elapsedNs(summary_started);
        result_stats.naive_steps = text.len;
        result_stats.simulated_steps = text.len;

        var events: std.ArrayList(Event) = .empty;
        errdefer events.deinit(self.gpa);
        const replay_started = nowNs();
        var context: ActualContext = .{};
        var chain: u32 = 0;
        var final_error: ErrorInfo = .{};
        var completed_blocks: usize = 0;
        for (blocks, outcomes, 0..) |block, *outcome, index| {
            if (context.state == .empty) {
                chain = 0;
                result_stats.speculative_accepted_blocks += 1;
                result_stats.prediction_accepted_bytes += block.end - block.start;
            } else {
                result_stats.wrong_predictions += 1;
                chain += 1;
                result_stats.wrong_prediction_chain_max = @max(
                    result_stats.wrong_prediction_chain_max,
                    chain,
                );
                if (chain > config.repair_budget) {
                    result_stats.fallback_bytes = text.len - block.start;
                    const fallback = try runRange(
                        text,
                        .{ .start = block.start, .end = @intCast(text.len) },
                        context,
                        &events,
                        self.gpa,
                    );
                    context = fallback.exit;
                    final_error = fallback.error_info;
                    completed_blocks = blocks.len;
                    break;
                }
                outcome.events.clearRetainingCapacity();
                const repaired = try runRange(
                    text,
                    block,
                    context,
                    &outcome.events,
                    std.heap.page_allocator,
                );
                outcome.exit = repaired.exit;
                outcome.error_info = repaired.error_info;
                result_stats.repair_count += 1;
                result_stats.repair_bytes += block.end - block.start;
            }
            try events.appendSlice(self.gpa, outcome.events.items);
            context = outcome.exit;
            completed_blocks = index + 1;
            if (outcome.error_info.status != .ok) {
                final_error = outcome.error_info;
                break;
            }
        }
        if (final_error.status == .ok and completed_blocks == blocks.len) {
            try appendFinalEvents(context, @intCast(text.len), &events, self.gpa);
        }
        result_stats.replay_ns = elapsedNs(replay_started);
        for (outcomes) |outcome| {
            result_stats.scratch_bytes += outcome.events.capacity * @sizeOf(Event);
        }
        result_stats.scratch_bytes += blocks.len * (@sizeOf(Block) +
            @sizeOf(PrivateOutcome)) + events.capacity * @sizeOf(Event);
        return .{
            .events = try events.toOwnedSlice(self.gpa),
            .status = final_error.status,
            .error_offset = if (final_error.status == .ok) null else final_error.offset,
            .stats = result_stats,
        };
    }

    fn scanIndependent(self: *Runner, text: []const u8, config: Config, stats: Stats) !Result {
        const partition_started = nowNs();
        const blocks = try partitionIndependent(self.gpa, text, config.block_bytes);
        defer self.gpa.free(blocks);
        var result_stats = stats;
        result_stats.partition_ns = elapsedNs(partition_started);
        result_stats.block_count = @intCast(blocks.len);
        if (blocks.len == 0) return .{
            .events = try self.gpa.alloc(Event, 0),
            .status = .ok,
            .error_offset = null,
            .stats = result_stats,
        };
        const outcomes = try self.gpa.alloc(PrivateOutcome, blocks.len);
        defer {
            for (outcomes) |*outcome| outcome.deinit();
            self.gpa.free(outcomes);
        }
        @memset(outcomes, .{});
        var private_job: PrivateJob = .{
            .text = text,
            .blocks = blocks,
            .outcomes = outcomes,
            .finalize_blocks = true,
        };
        const replay_started = nowNs();
        self.parallelFor(&private_job, blocks.len, PrivateJob.run);
        try finishPrivateFailures(outcomes);
        var events: std.ArrayList(Event) = .empty;
        errdefer events.deinit(self.gpa);
        var final_error: ErrorInfo = .{};
        for (outcomes) |outcome| {
            try events.appendSlice(self.gpa, outcome.events.items);
            result_stats.scratch_bytes += outcome.events.capacity * @sizeOf(Event);
            if (outcome.error_info.status != .ok) {
                final_error = outcome.error_info;
                break;
            }
        }
        result_stats.replay_ns = elapsedNs(replay_started);
        result_stats.naive_steps = text.len;
        result_stats.simulated_steps = text.len;
        result_stats.scratch_bytes += blocks.len * (@sizeOf(Block) +
            @sizeOf(PrivateOutcome)) + events.capacity * @sizeOf(Event);
        return .{
            .events = try events.toOwnedSlice(self.gpa),
            .status = final_error.status,
            .error_offset = if (final_error.status == .ok) null else final_error.offset,
            .stats = result_stats,
        };
    }
};

pub const Interner = struct {
    pub const Context = struct {
        pub fn hash(_: Context, transform: Transform) u64 {
            var hasher = std.hash.Wyhash.init(0);
            hasher.update(std.mem.asBytes(&transform.input_len));
            hasher.update(std.mem.asBytes(&transform.event_counts));
            var states: [state_count]u8 = undefined;
            for (transform.exits, 0..) |exit, index| states[index] = @backingInt(exit.state);
            hasher.update(&states);
            return hasher.final();
        }

        pub fn eql(_: Context, left: Transform, right: Transform) bool {
            return std.meta.eql(left, right);
        }
    };

    const Map = std.HashMapUnmanaged(Transform, u32, Context, 80);

    values: std.ArrayList(Transform) = .empty,
    map: Map = .empty,

    pub fn deinit(self: *Interner, gpa: std.mem.Allocator) void {
        self.values.deinit(gpa);
        self.map.deinit(gpa);
        self.* = .{};
    }

    pub fn put(self: *Interner, gpa: std.mem.Allocator, transform: Transform) !u32 {
        try self.values.ensureUnusedCapacity(gpa, 1);
        const result = try self.map.getOrPut(gpa, transform);
        if (result.found_existing) return result.value_ptr.*;
        const id: u32 = @intCast(self.values.items.len);
        self.values.appendAssumeCapacity(transform);
        result.value_ptr.* = id;
        return id;
    }
};

pub const PackingStats = struct {
    direct_state_bytes: u64,
    default_exception_bytes: u64,
    equivalence_classes: u64,
};

/// Compare compact state-only representations without dropping enriched data.
pub fn packingStats(summaries: []const BlockSummary) PackingStats {
    var result: PackingStats = .{
        .direct_state_bytes = summaries.len * state_count,
        .default_exception_bytes = 0,
        .equivalence_classes = 0,
    };
    for (summaries) |summary| {
        var frequencies: [state_count]u8 = @splat(0);
        for (summary.transform.exits) |exit| frequencies[stateIndex(exit.state)] += 1;
        var maximum: u8 = 0;
        var classes: u32 = 0;
        for (frequencies) |frequency| {
            maximum = @max(maximum, frequency);
            classes += @intFromBool(frequency != 0);
        }
        const exceptions = state_count - maximum;
        result.default_exception_bytes += 2 + 2 * @as(u64, exceptions);
        result.equivalence_classes += classes;
    }
    return result;
}

fn expectResultEqual(expected: Result, actual: Result) !void {
    try std.testing.expectEqual(expected.status, actual.status);
    try std.testing.expectEqual(expected.error_offset, actual.error_offset);
    try std.testing.expectEqualSlices(Event, expected.events, actual.events);
}

fn expectTransformsEqual(expected: Transform, actual: Transform) !void {
    try std.testing.expect(std.meta.eql(expected, actual));
}

fn expectIrreversibleErrorCase(
    runner: *Runner,
    chunks: []const []const u8,
    expected_error_offset: u32,
) !void {
    // Deliberately put event-producing blocks and a second error after the
    // first irreversible error. EOF also has pending output that must stay
    // unpublished once the first error is observable.
    var storage: [128]u8 = undefined;
    var block_storage: [8]Block = undefined;
    var text_len: usize = 0;
    for (chunks, 0..) |chunk, index| {
        @memcpy(storage[text_len..][0..chunk.len], chunk);
        block_storage[index] = .{
            .start = @intCast(text_len),
            .end = @intCast(text_len + chunk.len),
        };
        text_len += chunk.len;
    }
    const text = storage[0..text_len];
    const blocks = block_storage[0..chunks.len];
    var expected = try runner.scan(text, .{ .mode = .sequential });
    defer expected.deinit(std.testing.allocator);
    try std.testing.expectEqual(Status.invalid_byte, expected.status);
    try std.testing.expectEqual(expected_error_offset, expected.error_offset.?);
    try std.testing.expectEqualSlices(Event, &.{.{
        .start = 0,
        .end = 3,
        .kind = .word,
    }}, expected.events);

    for ([_]bool{ false, true }) |convergence| {
        var exact = try runner.scanExactBlocks(
            text,
            .{ .mode = .exact_scan, .convergence = convergence },
            .{ .mode = .exact_scan, .input_bytes = text.len },
            blocks,
        );
        defer exact.deinit(std.testing.allocator);
        try expectResultEqual(expected, exact);
    }

    var fallback = try runner.scanSpeculativeBlocks(
        text,
        .{ .mode = .speculative, .repair_budget = 0 },
        .{ .mode = .speculative, .input_bytes = text.len },
        blocks,
    );
    defer fallback.deinit(std.testing.allocator);
    try expectResultEqual(expected, fallback);
    try std.testing.expect(fallback.stats.fallback_bytes > 0);

    var repaired = try runner.scanSpeculativeBlocks(
        text,
        .{ .mode = .speculative, .repair_budget = 8 },
        .{ .mode = .speculative, .input_bytes = text.len },
        blocks,
    );
    defer repaired.deinit(std.testing.allocator);
    try expectResultEqual(expected, repaired);
    try std.testing.expect(repaired.stats.repair_count > 0);
    try std.testing.expectEqual(@as(u64, 0), repaired.stats.fallback_bytes);
}

test "identity and enriched associativity include errors and pending positions" {
    // Identity is checked on both sides. The triples exercise noncommutative
    // consumption, CRLF, output counts, pending starts, and a late error.
    const inputs = [_][]const u8{
        "", "alpha", "\r", "\n", "\r\n", "a\r\nb", "a\x00b", "!!!", "e\u{301}",
    };
    var summaries: [inputs.len]Transform = undefined;
    for (inputs, 0..) |input, index| {
        summaries[index] = summarizeBlock(input, .{
            .start = 0,
            .end = @intCast(input.len),
        }, false).transform;
    }
    for (summaries) |summary| {
        try expectTransformsEqual(summary, compose(identity(), summary));
        try expectTransformsEqual(summary, compose(summary, identity()));
    }
    for (summaries) |left| {
        for (summaries) |middle| {
            for (summaries) |right| {
                const left_tree = compose(compose(left, middle), right);
                const right_tree = compose(left, compose(middle, right));
                try expectTransformsEqual(left_tree, right_tree);
            }
        }
    }
    const a = summaries[5];
    const b = summaries[6];
    const c = summaries[7];
    const d = summaries[8];
    const expected = compose(compose(compose(a, b), c), d);
    try expectTransformsEqual(expected, compose(compose(a, compose(b, c)), d));
    try expectTransformsEqual(expected, compose(compose(a, b), compose(c, d)));
    try expectTransformsEqual(expected, compose(a, compose(compose(b, c), d)));
    try expectTransformsEqual(expected, compose(a, compose(b, compose(c, d))));
}

test "irreversible error freezes open events across repair fallback and EOF" {
    const word_chunks = [_][]const u8{
        "pre alpha", "beta", "\x00", " gamma\r\n", "delta\x00", "omega\r",
    };
    const cr_chunks = [_][]const u8{
        "pre\r", "\x00", "\nnext\r\n", "later\x00", "tail\r",
    };
    var runner: Runner = .empty;
    try Runner.init(&runner, std.testing.allocator, 4);
    defer runner.deinit();
    try expectIrreversibleErrorCase(&runner, &word_chunks, 13);
    try expectIrreversibleErrorCase(&runner, &cr_chunks, 4);
}

test "seeded mixed-input differential stays exact under repair and convergence" {
    // A fixed xorshift stream makes failures reproducible without depending on
    // standard-library random API details. NUL exercises a late hard error.
    const atoms = [_][]const u8{
        "a",        "Z",         "0", "_", " ", "!", "\r", "\n", "\r\n",
        "é",
        "e\u{301}", "\u{1f642}", "'", "<", "|", ">",
    };
    var runner: Runner = .empty;
    try Runner.init(&runner, std.testing.allocator, 4);
    defer runner.deinit();
    var random_state: u32 = 0x8e8_2026;
    for (0..256) |case_index| {
        var storage: [512]u8 = undefined;
        var length: usize = 0;
        const atom_count = case_index % 37;
        for (0..atom_count) |_| {
            random_state ^= random_state << 13;
            random_state ^= random_state >> 17;
            random_state ^= random_state << 5;
            const atom = atoms[random_state % atoms.len];
            @memcpy(storage[length..][0..atom.len], atom);
            length += atom.len;
        }
        if (case_index % 11 == 10) {
            storage[length] = 0;
            length += 1;
        }
        const text = storage[0..length];
        var expected = try runner.scan(text, .{ .mode = .sequential });
        defer expected.deinit(std.testing.allocator);
        const configs = [_]Config{
            .{ .mode = .exact_scan, .block_bytes = 4, .convergence = false },
            .{ .mode = .exact_scan, .block_bytes = 17, .convergence = true },
            .{ .mode = .speculative, .block_bytes = 17, .repair_budget = 0 },
            .{ .mode = .speculative, .block_bytes = 256, .repair_budget = 4 },
            .{ .mode = .independent, .block_bytes = 17 },
        };
        for (configs) |config| {
            var actual = try runner.scan(text, config);
            defer actual.deinit(std.testing.allocator);
            try expectResultEqual(expected, actual);
        }
    }
}

test "all scalar split points and reduction trees match sequential output" {
    // Every valid scalar cut is tested, including cuts inside CRLF and combining
    // sequences. Arbitrary byte cuts inside UTF-8 are intentionally not used.
    const texts = [_][]const u8{
        "alpha beta\r\ngamma",
        "e\u{301}x \u{1f642}\r\n",
        "<|endoftext|> unknownword",
        "!!!!!!!!!!!!!!!!word!!!!!!!!",
        "abc\x00def",
    };
    var runner: Runner = .empty;
    try Runner.init(&runner, std.testing.allocator, 2);
    defer runner.deinit();
    for (texts) |text| {
        var expected = try runner.scan(text, .{ .mode = .sequential });
        defer expected.deinit(std.testing.allocator);
        for (0..text.len + 1) |split| {
            if (split < text.len and (text[split] & 0xc0) == 0x80) continue;
            const blocks = [_]Block{
                .{ .start = 0, .end = @intCast(split) },
                .{ .start = @intCast(split), .end = @intCast(text.len) },
            };
            var summaries: [2]BlockSummary = undefined;
            var transforms: [2]Transform = undefined;
            for (blocks, 0..) |block, index| {
                summaries[index] = summarizeBlock(text, block, true);
                transforms[index] = summaries[index].transform;
            }
            var parallel_prefix: [2]Transform = undefined;
            var source = transforms;
            var target: [2]Transform = undefined;
            var scan_job: Runner.ScanJob = .{
                .source = &source,
                .target = &target,
                .stride = 1,
            };
            runner.parallelFor(&scan_job, 2, Runner.ScanJob.run);
            parallel_prefix[0] = identity();
            parallel_prefix[1] = source[0];
            var sequential_prefix: [2]Transform = undefined;
            const total = exclusiveScanSequential(&transforms, &sequential_prefix);
            try expectTransformsEqual(total, target[1]);
            try expectTransformsEqual(sequential_prefix[0], parallel_prefix[0]);
            try expectTransformsEqual(sequential_prefix[1], parallel_prefix[1]);

            const combined = compose(transforms[0], transforms[1]);
            const direct = summarizeBlock(text, .{
                .start = 0,
                .end = @intCast(text.len),
            }, false).transform;
            try expectTransformsEqual(direct, combined);

            const partitioned_blocks = [_]Block{
                .{ .start = 0, .end = 0 },
                .{ .start = 0, .end = @intCast(split) },
                .{ .start = @intCast(split), .end = @intCast(split) },
                .{ .start = @intCast(split), .end = @intCast(text.len) },
                .{ .start = @intCast(text.len), .end = @intCast(text.len) },
            };
            var actual = try runner.scanExactBlocks(
                text,
                .{ .mode = .exact_scan, .convergence = true },
                .{ .mode = .exact_scan, .input_bytes = text.len },
                &partitioned_blocks,
            );
            defer actual.deinit(std.testing.allocator);
            try expectResultEqual(expected, actual);
        }
    }
}

test "environment selection defaults to sequential and rejects unknown modes" {
    var environ = std.process.Environ.Map.init(std.testing.allocator);
    defer environ.deinit();
    try std.testing.expectEqual(Mode.sequential, try modeFromEnv(&environ));
    try environ.put("ZZTOK_BLOCKS", "exact_scan");
    try std.testing.expectEqual(Mode.exact_scan, try modeFromEnv(&environ));
    try environ.put("ZZTOK_BLOCKS", "speculative");
    try std.testing.expectEqual(Mode.speculative, try modeFromEnv(&environ));
    try environ.put("ZZTOK_BLOCKS", "invalid");
    try std.testing.expectError(error.InvalidBlocksMode, modeFromEnv(&environ));
}

test "identical complete summaries intern and state packings stay compact" {
    const left = summarizeBlock("same\r\n", .{ .start = 0, .end = 6 }, false);
    const right = summarizeBlock("same\r\n", .{ .start = 0, .end = 6 }, true);
    var interner: Interner = .{};
    defer interner.deinit(std.testing.allocator);
    const left_id = try interner.put(std.testing.allocator, left.transform);
    const right_id = try interner.put(std.testing.allocator, right.transform);
    try std.testing.expectEqual(left_id, right_id);
    try std.testing.expectEqual(@as(usize, 1), interner.values.items.len);
    const packing = packingStats(&.{ left, right });
    try std.testing.expect(packing.default_exception_bytes <= packing.direct_state_bytes);
}

test "exact speculative and independent scanners match on acceptance corpus" {
    // Cases include empty blocks at the API level, long punctuation, special
    // token spellings, combining marks, unknown words, and late failures.
    const texts = [_][]const u8{
        "",
        "a",
        "alpha beta gamma delta",
        "alpha\r\nbeta\rgamma\ndelta",
        "e\u{301}\u{301}\u{301} unknown \u{1f642}",
        "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!",
        "prefix<|endoftext|>suffix",
        "word!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!next",
        "valid prefix and suffix\x00",
        "incomplete utf8 follows: \xf0\x9f",
    };
    var runner: Runner = .empty;
    try Runner.init(&runner, std.testing.allocator, 4);
    defer runner.deinit();
    const modes = [_]Mode{ .exact_scan, .speculative, .independent };
    for (texts) |text| {
        var expected = try runner.scan(text, .{ .mode = .sequential });
        defer expected.deinit(std.testing.allocator);
        for (modes) |mode| {
            for ([_]u32{ 4, 7, 256 }) |block_bytes| {
                var actual = try runner.scan(text, .{
                    .mode = mode,
                    .block_bytes = block_bytes,
                    .convergence = true,
                    .repair_budget = 0,
                });
                defer actual.deinit(std.testing.allocator);
                try expectResultEqual(expected, actual);
            }
        }
    }
}

test "adversarial long words retain exact pending positions and report no convergence" {
    // State-only exits converge, but the incoming-word and locally-started
    // word positions must never be merged in an enriched exact summary.
    const text_storage: [256]u8 = @splat('a');
    const text = &text_storage;
    const summary = summarizeBlock(text, .{ .start = 0, .end = text.len }, true);
    try std.testing.expect(summary.state_converged);
    try std.testing.expect(!summary.exact_converged);
    try std.testing.expect(summary.simulated_steps < summary.naive_steps);
    const direct = summarizeBlock(text, .{ .start = 0, .end = text.len }, false);
    try expectTransformsEqual(direct.transform, summary.transform);
    try std.testing.expect(packingStats(&.{summary}).direct_state_bytes > 0);
}
