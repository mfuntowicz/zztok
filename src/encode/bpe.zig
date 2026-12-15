const std = @import("std");
const model_module = @import("../model/model.zig");
const pair_rank_module = @import("../model/index.zig");

pub const no_rank = std.math.maxInt(u32);
const no_piece = std.math.maxInt(u32);

// The rejection sentinel is above every real rank and below no_rank. Since
// merges.len < no_rank, no_rank - 1 cannot be a real merge rank.
const bitmap_rejected_rank = no_rank - 1;

/// This view changes only the sparse pair probe's type. All other model fields
/// are borrowed, and the large byte-id table remains a pointer to immutable
/// model storage rather than a per-pre-token copy.
fn PackedPairModel(comptime layout: pair_rank_module.PairLookupLayout) type {
    layout.validate();
    return struct {
        byte_to_id: *const [256]u32,
        merges: []const model_module.Merge,
        boundary_bitmap: *const model_module.BoundaryBitmap,
        dense_pair_rank: *const model_module.DensePairRank,
        pair_rank: DirectPairRank,

        const Self = @This();

        const DirectPairRank = struct {
            base: *const pair_rank_module.PairRank,
            operand_filter_enabled: bool,

            fn operandFilterRejects(
                self: *const @This(),
                left_id: u32,
                right_id: u32,
            ) bool {
                return self.base.operandFilterRejects(left_id, right_id);
            }

            fn rank(self: *const @This(), left_id: u32, right_id: u32) u32 {
                if (self.operandFilterRejects(left_id, right_id)) return no_rank;
                return self.base.rankPacked(layout, left_id, right_id);
            }

            fn rankUnfiltered(
                self: *const @This(),
                left_id: u32,
                right_id: u32,
            ) u32 {
                return self.base.rankPacked(layout, left_id, right_id);
            }

            fn rankCounted(
                self: *const @This(),
                left_id: u32,
                right_id: u32,
                probe_count: *u64,
            ) u32 {
                if (self.operandFilterRejects(left_id, right_id)) return no_rank;
                return self.base.rankPackedCounted(
                    layout,
                    left_id,
                    right_id,
                    probe_count,
                );
            }

            fn rankCountedUnfiltered(
                self: *const @This(),
                left_id: u32,
                right_id: u32,
                probe_count: *u64,
            ) u32 {
                return self.base.rankPackedCounted(
                    layout,
                    left_id,
                    right_id,
                    probe_count,
                );
            }
        };

        fn init(model: *const model_module.Model) Self {
            return .{
                .byte_to_id = &model.byte_to_id,
                .merges = model.merges,
                .boundary_bitmap = model.boundary_bitmap,
                .dense_pair_rank = model.dense_pair_rank,
                .pair_rank = .{
                    .base = model.pair_rank,
                    .operand_filter_enabled = model.pair_rank.operand_filter_enabled,
                },
            };
        }
    };
}

fn runAdaptiveTinyPacked(
    comptime layout: pair_rank_module.PairLookupLayout,
    allocator: std.mem.Allocator,
    model: *const model_module.Model,
    scratch: *Scratch,
    bytes: []const u8,
    out: *std.ArrayList(u32),
) !void {
    var packed_model = PackedPairModel(layout).init(model);
    return runAdaptiveTiny(
        allocator,
        &packed_model,
        scratch,
        bytes,
        out,
        true,
        false,
        undefined,
    );
}

/// Geometry-carrying kernels remain selectable so benchmarks can interleave
/// reference and flat kernels in one process without rebuilding the model.
pub const Algorithm = enum {
    scan,
    incremental,
    incremental_flat,
    heap,
    heap_flat,
    adaptive,
    adaptive_tiny,
    tiny_local,
    tiny_local_mask,
};

/// Counters are opt-in per pre-token and compiled out of the timed path. Hash
/// misses are a useful proxy for unpredictable accesses to the large pair table.
pub const Stats = struct {
    pre_token_count: u64 = 0,
    input_byte_count: u64 = 0,
    pre_token_length_max: u32 = 0,
    merge_iteration_count: u64 = 0,
    pair_candidate_count: u64 = 0,
    bitmap_rejected_count: u64 = 0,
    operand_filter_rejected_count: u64 = 0,
    dense_hit_count: u64 = 0,
    dense_miss_count: u64 = 0,
    dense_rank_buckets: [6]u64 = @splat(0),
    hash_hit_count: u64 = 0,
    hash_miss_count: u64 = 0,
    hash_hit_probe_count: u64 = 0,
    hash_miss_probe_count: u64 = 0,
    hash_first_occurrence_count: u64 = 0,
    hash_repeat_hit_count: u64 = 0,
    hash_repeat_miss_count: u64 = 0,
    hash_changed_adjacency_count: u64 = 0,
    hash_probe_history: ?*std.AutoHashMap(u64, void) = null,
    hash_probe_history_failed: bool = false,
    heap_push_count: u64 = 0,
    heap_pop_count: u64 = 0,
    heap_stale_pop_count: u64 = 0,
    final_piece_lengths: [18]u64 = @splat(0),
};

const Candidate = struct {
    rank: u32,
    left: u32,
    right: u32,
};

const tiny_local_max = 24;
const tiny_ascii_dimension = 128;

/// The initial ASCII lookup carries the merge result as well as its rank, so a
/// two-byte merge does not need a second dependent load from the merge table.
const TinyPair = extern struct {
    rank: u32,
    result_id: u32,
};

const TinyPairTable = struct {
    entries: [tiny_ascii_dimension * tiny_ascii_dimension]TinyPair,
};

comptime {
    std.debug.assert(@sizeOf(Candidate) == 12);
    std.debug.assert(@sizeOf(TinyPair) == 8);
    std.debug.assert(@sizeOf(TinyPairTable) == 128 * 1024);
}

/// Structure-of-arrays scratch keeps the hot pair scan to integer loads. All
/// ranges refer to one contiguous pre-token buffer owned by the caller.
pub const Scratch = struct {
    previous: std.ArrayList(u32) = .empty,
    next: std.ArrayList(u32) = .empty,
    start: std.ArrayList(u32) = .empty,
    length: std.ArrayList(u32) = .empty,
    id: std.ArrayList(u32) = .empty,
    rank: std.ArrayList(u32) = .empty,
    candidates: std.ArrayList(Candidate) = .empty,
    tiny_pairs: ?*TinyPairTable = null,
    tiny_pair_model: ?*const anyopaque = null,
    /// Worker prep validates this tag before any reserved-output pair loop.
    pair_plan: pair_rank_module.PairLookupPlan = .generic,
    head: u32 = no_piece,
    live_count: usize = 0,
    algorithm: Algorithm = .adaptive_tiny,
    heap_threshold: u32 = 16,
    tiny_local_threshold: u32 = tiny_local_max,
    statistics: ?*Stats = null,

    pub fn deinit(self: *Scratch, allocator: std.mem.Allocator) void {
        self.previous.deinit(allocator);
        self.next.deinit(allocator);
        self.start.deinit(allocator);
        self.length.deinit(allocator);
        self.id.deinit(allocator);
        self.rank.deinit(allocator);
        self.candidates.deinit(allocator);
        if (self.tiny_pairs) |table| allocator.destroy(table);
        self.* = undefined;
    }

    fn prepare(self: *Scratch, allocator: std.mem.Allocator, byte_count: usize) !void {
        std.debug.assert(byte_count <= std.math.maxInt(u32));
        try self.previous.ensureTotalCapacity(allocator, byte_count);
        try self.next.ensureTotalCapacity(allocator, byte_count);
        try self.start.ensureTotalCapacity(allocator, byte_count);
        try self.length.ensureTotalCapacity(allocator, byte_count);
        try self.id.ensureTotalCapacity(allocator, byte_count);
        self.previous.items.len = byte_count;
        self.next.items.len = byte_count;
        self.start.items.len = byte_count;
        self.length.items.len = byte_count;
        self.id.items.len = byte_count;
        self.head = if (byte_count == 0) no_piece else 0;
        self.live_count = byte_count;
    }
};

/// Encode one pre-token, appending its final ids. The generic implementation
/// also admits a toy index set in tests; this public entry point always uses
/// the immutable model indexes from CONTRACT §2.2.
pub fn encode(
    allocator: std.mem.Allocator,
    model: *const model_module.Model,
    scratch: *Scratch,
    bytes: []const u8,
    out: *std.ArrayList(u32),
) !void {
    try run(allocator, model, scratch, bytes, out);
}

/// Pure finalized-piece oracle R: deterministic ranked merges only. This
/// entry point never reads worker caches or experimental dispatch state.
pub fn encodeRanked(
    allocator: std.mem.Allocator,
    model: anytype,
    scratch: *Scratch,
    bytes: []const u8,
    out: *std.ArrayList(u32),
) !void {
    if (bytes.len > std.math.maxInt(u32)) return error.Unsupported;
    return runScan(allocator, model, scratch, bytes, out, false, undefined);
}

/// The caller proves one unused output id per input byte. The production
/// adaptive kernel uses unchecked emission under that invariant; diagnostic
/// algorithms retain their configurable implementation and checked emission.
pub fn encodeReserved(
    allocator: std.mem.Allocator,
    model: *const model_module.Model,
    scratch: *Scratch,
    bytes: []const u8,
    out: *std.ArrayList(u32),
) !void {
    if (bytes.len > std.math.maxInt(u32)) return error.Unsupported;
    std.debug.assert(out.capacity - out.items.len >= bytes.len);
    if (scratch.statistics == null) {
        if (scratch.algorithm == .adaptive_tiny) {
            switch (scratch.pair_plan) {
                .generic => return runAdaptiveTiny(
                    allocator,
                    model,
                    scratch,
                    bytes,
                    out,
                    true,
                    false,
                    undefined,
                ),
                .packed18_qwen => return runAdaptiveTinyPacked(
                    pair_rank_module.packed_18_qwen_524288,
                    allocator,
                    model,
                    scratch,
                    bytes,
                    out,
                ),
                .packed18_llama => return runAdaptiveTinyPacked(
                    pair_rank_module.packed_18_llama_1048576,
                    allocator,
                    model,
                    scratch,
                    bytes,
                    out,
                ),
                .packed18_gpt2 => return runAdaptiveTinyPacked(
                    pair_rank_module.packed_18_gpt2_131072,
                    allocator,
                    model,
                    scratch,
                    bytes,
                    out,
                ),
                .packed18_deepseek_v4 => return runAdaptiveTinyPacked(
                    pair_rank_module.packed_18_deepseek_v4_262144,
                    allocator,
                    model,
                    scratch,
                    bytes,
                    out,
                ),
            }
        }
    }
    try run(allocator, model, scratch, bytes, out);
}

fn run(
    allocator: std.mem.Allocator,
    model: anytype,
    scratch: *Scratch,
    bytes: []const u8,
    out: *std.ArrayList(u32),
) !void {
    // The production default has one specialized, statistics-free call path.
    // Every other configuration retains the diagnostic dispatch below.
    if (scratch.statistics == null) {
        if (scratch.algorithm == .adaptive_tiny) {
            return runAdaptiveTiny(
                allocator,
                model,
                scratch,
                bytes,
                out,
                false,
                false,
                undefined,
            );
        }
        return runConfigurable(allocator, model, scratch, bytes, out, false, undefined);
    }
    return runConfigurable(
        allocator,
        model,
        scratch,
        bytes,
        out,
        true,
        scratch.statistics.?,
    );
}

fn runConfigurable(
    allocator: std.mem.Allocator,
    model: anytype,
    scratch: *Scratch,
    bytes: []const u8,
    out: *std.ArrayList(u32),
    comptime profile: bool,
    stats: *Stats,
) !void {
    if (profile) {
        stats.pre_token_count += 1;
        stats.input_byte_count += bytes.len;
        if (bytes.len <= std.math.maxInt(u32)) {
            stats.pre_token_length_max = @max(
                stats.pre_token_length_max,
                @as(u32, @intCast(bytes.len)),
            );
        }
    }
    switch (scratch.algorithm) {
        .scan => try runScan(allocator, model, scratch, bytes, out, profile, stats),
        .incremental => try runIncremental(
            allocator,
            model,
            scratch,
            bytes,
            out,
            profile,
            stats,
        ),
        .incremental_flat => try runIncrementalFlat(
            allocator,
            model,
            scratch,
            bytes,
            out,
            false,
            profile,
            stats,
        ),
        .heap => try runHeap(
            allocator,
            model,
            scratch,
            bytes,
            out,
            false,
            false,
            profile,
            stats,
        ),
        .heap_flat => try runHeap(
            allocator,
            model,
            scratch,
            bytes,
            out,
            true,
            false,
            profile,
            stats,
        ),
        .adaptive => try runAdaptive(
            allocator,
            model,
            scratch,
            bytes,
            out,
            false,
            profile,
            stats,
        ),
        .adaptive_tiny => try runAdaptiveTiny(
            allocator,
            model,
            scratch,
            bytes,
            out,
            false,
            profile,
            stats,
        ),
        .tiny_local => try runTinyLocal(
            allocator,
            model,
            scratch,
            bytes,
            out,
            profile,
            stats,
        ),
        .tiny_local_mask => try runTinyLocalMask(
            allocator,
            model,
            scratch,
            bytes,
            out,
            profile,
            stats,
        ),
    }
}

fn runAdaptiveTiny(
    allocator: std.mem.Allocator,
    model: anytype,
    scratch: *Scratch,
    bytes: []const u8,
    out: *std.ArrayList(u32),
    comptime output_reserved: bool,
    comptime profile: bool,
    stats: *Stats,
) !void {
    if (profile) {
        if (stats.hash_probe_history) |history| history.clearRetainingCapacity();
    }
    if (bytes.len <= 2) {
        return runTiny(
            allocator,
            model,
            bytes,
            out,
            output_reserved,
            profile,
            stats,
        );
    }
    if (bytes.len <= small_piece_max) {
        return runSmall(
            allocator,
            model,
            bytes,
            out,
            output_reserved,
            profile,
            stats,
        );
    }
    return runAdaptive(
        allocator,
        model,
        scratch,
        bytes,
        out,
        output_reserved,
        profile,
        stats,
    );
}

fn runTinyLocal(
    allocator: std.mem.Allocator,
    model: anytype,
    scratch: *Scratch,
    bytes: []const u8,
    out: *std.ArrayList(u32),
    comptime profile: bool,
    stats: *Stats,
) !void {
    return runTinyLocalDispatch(
        allocator,
        model,
        scratch,
        bytes,
        out,
        true,
        profile,
        stats,
    );
}

fn runTinyLocalMask(
    allocator: std.mem.Allocator,
    model: anytype,
    scratch: *Scratch,
    bytes: []const u8,
    out: *std.ArrayList(u32),
    comptime profile: bool,
    stats: *Stats,
) !void {
    return runTinyLocalDispatch(
        allocator,
        model,
        scratch,
        bytes,
        out,
        false,
        profile,
        stats,
    );
}

fn runTinyLocalDispatch(
    allocator: std.mem.Allocator,
    model: anytype,
    scratch: *Scratch,
    bytes: []const u8,
    out: *std.ArrayList(u32),
    comptime compact_shifting: bool,
    comptime profile: bool,
    stats: *Stats,
) !void {
    std.debug.assert(scratch.tiny_local_threshold <= tiny_local_max);
    if (bytes.len == 0) {
        scratch.head = no_piece;
        scratch.live_count = 0;
        return;
    }
    if (bytes.len > @as(usize, scratch.tiny_local_threshold)) {
        return runAdaptive(
            allocator,
            model,
            scratch,
            bytes,
            out,
            false,
            profile,
            stats,
        );
    }
    if (bytes.len == 1) {
        try out.ensureUnusedCapacity(allocator, 1);
        out.appendAssumeCapacity(model.byte_to_id[bytes[0]]);
        scratch.head = 0;
        scratch.live_count = 1;
        if (profile) stats.final_piece_lengths[1] += 1;
        return;
    }

    const table = try tinyPairTable(allocator, model, scratch);
    if (model.pair_rank.operand_filter_enabled) {
        return runTinyLocalImpl(
            allocator,
            model,
            scratch,
            table,
            bytes,
            out,
            compact_shifting,
            profile,
            true,
            stats,
        );
    }
    return runTinyLocalImpl(
        allocator,
        model,
        scratch,
        table,
        bytes,
        out,
        compact_shifting,
        profile,
        false,
        stats,
    );
}

/// Builds the ASCII table once per model and scratch owner. Byte ids are read
/// from the model rather than assumed to equal the input byte values.
fn tinyPairTable(
    allocator: std.mem.Allocator,
    model: anytype,
    scratch: *Scratch,
) !*const TinyPairTable {
    const model_identity: *const anyopaque = @ptrCast(model);
    if (scratch.tiny_pairs) |table| {
        const identity = scratch.tiny_pair_model orelse unreachable;
        if (identity == model_identity) return table;
    }

    const table = try allocator.create(TinyPairTable);
    errdefer allocator.destroy(table);
    for (0..tiny_ascii_dimension) |left_index| {
        for (0..tiny_ascii_dimension) |right_index| {
            const left_byte: u8 = @intCast(left_index);
            const right_byte: u8 = @intCast(right_index);
            var pair: TinyPair = .{
                .rank = bitmap_rejected_rank,
                .result_id = no_piece,
            };
            if (model.boundary_bitmap.mayMerge(left_byte, right_byte)) {
                const rank = model.pair_rank.rankUnfiltered(
                    model.byte_to_id[left_byte],
                    model.byte_to_id[right_byte],
                );
                pair = tinyPairFromRank(model, rank);
            }
            table.entries[left_index * tiny_ascii_dimension + right_index] = pair;
        }
    }

    if (scratch.tiny_pairs) |old_table| allocator.destroy(old_table);
    scratch.tiny_pairs = table;
    scratch.tiny_pair_model = model_identity;
    return table;
}

fn tinyPairFromRank(model: anytype, rank: u32) TinyPair {
    if (rank == no_rank) return .{ .rank = rank, .result_id = no_piece };
    if (rank == bitmap_rejected_rank) {
        return .{ .rank = rank, .result_id = no_piece };
    }
    std.debug.assert(rank < model.merges.len);
    return .{ .rank = rank, .result_id = model.merges[rank].result_id };
}

fn lookupTinyInitialPair(
    model: anytype,
    table: *const TinyPairTable,
    left_byte: u8,
    right_byte: u8,
    comptime profile: bool,
    stats: *Stats,
) TinyPair {
    if (left_byte < tiny_ascii_dimension) {
        if (right_byte < tiny_ascii_dimension) {
            const pair = table.entries[
                @as(usize, left_byte) * tiny_ascii_dimension + right_byte
            ];
            if (profile) {
                if (pair.rank == bitmap_rejected_rank) {
                    stats.bitmap_rejected_count += 1;
                } else if (pair.rank == no_rank) {
                    stats.dense_miss_count += 1;
                } else {
                    stats.dense_hit_count += 1;
                    recordDenseRank(stats, pair.rank);
                }
            }
            return pair;
        }
    }
    return tinyPairFromRank(
        model,
        lookupBytePairRank(model, left_byte, right_byte, profile, stats),
    );
}

fn lookupTinyMergedPair(
    model: anytype,
    left_id: u32,
    right_id: u32,
    comptime profile: bool,
    comptime filter_operands: bool,
    stats: *Stats,
) TinyPair {
    const rank = lookupHashRank(
        model,
        left_id,
        right_id,
        profile,
        filter_operands,
        stats,
    );
    return tinyPairFromRank(model, rank);
}

fn runTinyLocalImpl(
    allocator: std.mem.Allocator,
    model: anytype,
    scratch: *Scratch,
    table: *const TinyPairTable,
    bytes: []const u8,
    out: *std.ArrayList(u32),
    comptime compact_shifting: bool,
    comptime profile: bool,
    comptime filter_operands: bool,
    stats: *Stats,
) !void {
    std.debug.assert(bytes.len > 1);
    std.debug.assert(bytes.len <= tiny_local_max);
    var ids: [tiny_local_max]u32 = undefined;
    var ranks: [tiny_local_max]u32 = undefined;
    var results: [tiny_local_max]u32 = undefined;
    var lengths: [tiny_local_max]u32 = undefined;

    for (bytes, 0..) |byte, piece_index| {
        ids[piece_index] = model.byte_to_id[byte];
        if (profile) lengths[piece_index] = 1;
    }
    for (0..bytes.len - 1) |pair_index| {
        const pair = lookupTinyInitialPair(
            model,
            table,
            bytes[pair_index],
            bytes[pair_index + 1],
            profile,
            stats,
        );
        ranks[pair_index] = pair.rank;
        results[pair_index] = pair.result_id;
    }
    ranks[bytes.len - 1] = no_rank;
    results[bytes.len - 1] = no_piece;

    var live_count: usize = undefined;
    var live_mask: u32 = 0;
    if (compact_shifting) {
        live_count = tinyLocalShiftCore(
            model,
            ids[0..bytes.len],
            ranks[0..bytes.len],
            results[0..bytes.len],
            if (profile) lengths[0..bytes.len] else &.{},
            bytes.len,
            profile,
            filter_operands,
            stats,
        );
    } else {
        live_mask = tinyLocalMaskCore(
            model,
            ids[0..bytes.len],
            ranks[0..bytes.len],
            results[0..bytes.len],
            if (profile) lengths[0..bytes.len] else &.{},
            bytes.len,
            profile,
            filter_operands,
            stats,
        );
        live_count = @popCount(live_mask);
    }
    std.debug.assert(live_count > 0);
    scratch.head = 0;
    scratch.live_count = live_count;

    try out.ensureUnusedCapacity(allocator, live_count);
    if (compact_shifting) {
        for (ids[0..live_count]) |id| out.appendAssumeCapacity(id);
        if (profile) {
            for (lengths[0..live_count]) |piece_length| {
                const histogram_index: usize = if (piece_length <= 17) piece_length else 17;
                stats.final_piece_lengths[histogram_index] += 1;
            }
        }
    } else {
        var remaining = live_mask;
        while (remaining != 0) {
            const piece_index: usize = @ctz(remaining);
            out.appendAssumeCapacity(ids[piece_index]);
            if (profile) {
                const piece_length = lengths[piece_index];
                const histogram_index: usize = if (piece_length <= 17) piece_length else 17;
                stats.final_piece_lengths[histogram_index] += 1;
            }
            remaining &= remaining - 1;
        }
    }
}

fn tinyLocalShiftCore(
    model: anytype,
    ids: []u32,
    ranks: []u32,
    results: []u32,
    lengths: []u32,
    byte_count: usize,
    comptime profile: bool,
    comptime filter_operands: bool,
    stats: *Stats,
) usize {
    std.debug.assert(byte_count > 1);
    std.debug.assert(ids.len == byte_count);
    std.debug.assert(ranks.len == byte_count);
    std.debug.assert(results.len == byte_count);
    if (profile) std.debug.assert(lengths.len == byte_count);

    var live_count = byte_count;
    var merge_count: usize = 0;
    while (merge_count < byte_count) {
        var best_rank: u32 = bitmap_rejected_rank;
        var best_index: usize = 0;
        if (profile) stats.pair_candidate_count += live_count - 1;
        for (0..live_count - 1) |piece_index| {
            const candidate_rank = ranks[piece_index];
            if (candidate_rank < best_rank) {
                best_rank = candidate_rank;
                best_index = piece_index;
            }
        }
        if (best_rank == bitmap_rejected_rank) break;
        std.debug.assert(best_rank < model.merges.len);
        std.debug.assert(best_index + 1 < live_count);

        const old_count = live_count;
        const merge = model.merges[best_rank];
        std.debug.assert(merge.left_id == ids[best_index]);
        std.debug.assert(merge.right_id == ids[best_index + 1]);
        std.debug.assert(results[best_index] == merge.result_id);
        ids[best_index] = results[best_index];
        if (profile) lengths[best_index] += lengths[best_index + 1];

        const trailing_piece_count = old_count - best_index - 2;
        std.mem.copyForwards(
            u32,
            ids[best_index + 1 ..][0..trailing_piece_count],
            ids[best_index + 2 ..][0..trailing_piece_count],
        );
        if (profile) {
            std.mem.copyForwards(
                u32,
                lengths[best_index + 1 ..][0..trailing_piece_count],
                lengths[best_index + 2 ..][0..trailing_piece_count],
            );
        }
        const new_count = old_count - 1;
        live_count = new_count;
        if (best_index + 3 < old_count) {
            const trailing_pair_count = old_count - best_index - 3;
            std.mem.copyForwards(
                u32,
                ranks[best_index + 1 ..][0..trailing_pair_count],
                ranks[best_index + 2 ..][0..trailing_pair_count],
            );
            std.mem.copyForwards(
                u32,
                results[best_index + 1 ..][0..trailing_pair_count],
                results[best_index + 2 ..][0..trailing_pair_count],
            );
        }
        ranks[new_count - 1] = no_rank;
        results[new_count - 1] = no_piece;
        if (best_index > 0) {
            const pair = lookupTinyMergedPair(
                model,
                ids[best_index - 1],
                ids[best_index],
                profile,
                filter_operands,
                stats,
            );
            ranks[best_index - 1] = pair.rank;
            results[best_index - 1] = pair.result_id;
        }
        if (best_index + 1 < new_count) {
            const pair = lookupTinyMergedPair(
                model,
                ids[best_index],
                ids[best_index + 1],
                profile,
                filter_operands,
                stats,
            );
            ranks[best_index] = pair.rank;
            results[best_index] = pair.result_id;
        }
        merge_count += 1;
        if (profile) stats.merge_iteration_count += 1;
        std.debug.assert(live_count + merge_count == byte_count);
    }
    std.debug.assert(merge_count < byte_count);
    std.debug.assert(live_count + merge_count == byte_count);
    return live_count;
}

fn tinyLocalMaskCore(
    model: anytype,
    ids: []u32,
    ranks: []u32,
    results: []u32,
    lengths: []u32,
    byte_count: usize,
    comptime profile: bool,
    comptime filter_operands: bool,
    stats: *Stats,
) u32 {
    std.debug.assert(byte_count > 1);
    std.debug.assert(byte_count <= tiny_local_max);
    std.debug.assert(ids.len == byte_count);
    std.debug.assert(ranks.len == byte_count);
    std.debug.assert(results.len == byte_count);
    if (profile) std.debug.assert(lengths.len == byte_count);

    var live_mask = (@as(u32, 1) << @intCast(byte_count)) - 1;
    var live_count = byte_count;
    var merge_count: usize = 0;
    while (merge_count < byte_count) {
        var best_rank: u32 = bitmap_rejected_rank;
        var best_index: usize = 0;
        if (profile) stats.pair_candidate_count += live_count - 1;
        for (0..byte_count) |piece_index| {
            const piece_bit = @as(u32, 1) << @intCast(piece_index);
            if ((live_mask & piece_bit) == 0) continue;
            const candidate_rank = ranks[piece_index];
            if (candidate_rank < best_rank) {
                best_rank = candidate_rank;
                best_index = piece_index;
            }
        }
        if (best_rank == bitmap_rejected_rank) break;
        std.debug.assert(best_rank < model.merges.len);

        const right_index = tinyNextLive(live_mask, best_index) orelse unreachable;
        const previous_index = tinyPreviousLive(live_mask, best_index);
        const new_right = tinyNextLive(live_mask, right_index);
        const merge = model.merges[best_rank];
        std.debug.assert(merge.left_id == ids[best_index]);
        std.debug.assert(merge.right_id == ids[right_index]);
        std.debug.assert(results[best_index] == merge.result_id);
        ids[best_index] = results[best_index];
        if (profile) lengths[best_index] += lengths[right_index];

        const right_bit = @as(u32, 1) << @intCast(right_index);
        live_mask &= ~right_bit;
        live_count -= 1;
        ranks[right_index] = no_rank;
        results[right_index] = no_piece;
        if (previous_index) |previous| {
            const pair = lookupTinyMergedPair(
                model,
                ids[previous],
                ids[best_index],
                profile,
                filter_operands,
                stats,
            );
            ranks[previous] = pair.rank;
            results[previous] = pair.result_id;
        }
        if (new_right) |next| {
            const pair = lookupTinyMergedPair(
                model,
                ids[best_index],
                ids[next],
                profile,
                filter_operands,
                stats,
            );
            ranks[best_index] = pair.rank;
            results[best_index] = pair.result_id;
        } else {
            ranks[best_index] = no_rank;
            results[best_index] = no_piece;
        }
        merge_count += 1;
        if (profile) stats.merge_iteration_count += 1;
        std.debug.assert(live_count + merge_count == byte_count);
    }
    std.debug.assert(merge_count < byte_count);
    std.debug.assert(live_count + merge_count == byte_count);
    std.debug.assert(@popCount(live_mask) == live_count);
    return live_mask;
}

fn tinyNextLive(live_mask: u32, left_index: usize) ?usize {
    std.debug.assert(left_index < tiny_local_max);
    const shift: u5 = @intCast(left_index + 1);
    const remaining = live_mask & (~@as(u32, 0) << shift);
    if (remaining == 0) return null;
    return @ctz(remaining);
}

fn tinyPreviousLive(live_mask: u32, right_index: usize) ?usize {
    std.debug.assert(right_index < tiny_local_max);
    if (right_index == 0) return null;
    const shift: u5 = @intCast(right_index);
    const remaining = live_mask & ((@as(u32, 1) << shift) - 1);
    if (remaining == 0) return null;
    return @as(usize, 31) - @clz(remaining);
}

fn runAdaptive(
    allocator: std.mem.Allocator,
    model: anytype,
    scratch: *Scratch,
    bytes: []const u8,
    out: *std.ArrayList(u32),
    comptime output_reserved: bool,
    comptime profile: bool,
    stats: *Stats,
) !void {
    if (bytes.len >= scratch.heap_threshold) {
        return runHeap(
            allocator,
            model,
            scratch,
            bytes,
            out,
            true,
            output_reserved,
            profile,
            stats,
        );
    }
    return runIncrementalFlat(
        allocator,
        model,
        scratch,
        bytes,
        out,
        output_reserved,
        profile,
        stats,
    );
}

fn runTiny(
    allocator: std.mem.Allocator,
    model: anytype,
    bytes: []const u8,
    out: *std.ArrayList(u32),
    comptime output_reserved: bool,
    comptime profile: bool,
    stats: *Stats,
) !void {
    std.debug.assert(bytes.len <= 2);
    if (bytes.len == 0) return;
    if (output_reserved) {
        std.debug.assert(out.capacity - out.items.len >= bytes.len);
    } else {
        try out.ensureUnusedCapacity(allocator, bytes.len);
    }
    const left_id = model.byte_to_id[bytes[0]];
    if (bytes.len == 1) {
        if (profile) stats.final_piece_lengths[1] += 1;
        out.appendAssumeCapacity(left_id);
        return;
    }

    const right_id = model.byte_to_id[bytes[1]];
    if (profile) stats.pair_candidate_count += 1;
    var rank: u32 = no_rank;
    if (model.boundary_bitmap.mayMerge(bytes[0], bytes[1])) {
        rank = model.dense_pair_rank.ranks[@as(usize, bytes[0]) * 256 + bytes[1]];
        if (profile) {
            if (rank == no_rank) {
                stats.dense_miss_count += 1;
            } else {
                stats.dense_hit_count += 1;
                recordDenseRank(stats, rank);
            }
        }
    } else {
        if (profile) stats.bitmap_rejected_count += 1;
    }
    if (rank == no_rank) {
        if (profile) stats.final_piece_lengths[1] += 2;
        out.appendAssumeCapacity(left_id);
        out.appendAssumeCapacity(right_id);
        return;
    }
    std.debug.assert(rank < model.merges.len);
    if (profile) {
        stats.merge_iteration_count += 1;
        stats.final_piece_lengths[2] += 1;
    }
    out.appendAssumeCapacity(model.merges[rank].result_id);
}

/// Selects the role-filter instantiation once per scan, outside its pair loops.
fn runScan(
    allocator: std.mem.Allocator,
    model: anytype,
    scratch: *Scratch,
    bytes: []const u8,
    out: *std.ArrayList(u32),
    comptime profile: bool,
    stats: *Stats,
) !void {
    if (model.pair_rank.operand_filter_enabled) {
        return runScanImpl(allocator, model, scratch, bytes, out, profile, true, stats);
    }
    return runScanImpl(allocator, model, scratch, bytes, out, profile, false, stats);
}

fn runScanImpl(
    allocator: std.mem.Allocator,
    model: anytype,
    scratch: *Scratch,
    bytes: []const u8,
    out: *std.ArrayList(u32),
    comptime profile: bool,
    comptime filter_operands: bool,
    stats: *Stats,
) !void {
    if (bytes.len > std.math.maxInt(u32)) return error.Unsupported;
    try scratch.prepare(allocator, bytes.len);
    if (bytes.len == 0) return;

    for (bytes, 0..) |byte, piece_index| {
        scratch.previous.items[piece_index] = if (piece_index == 0)
            no_piece
        else
            @intCast(piece_index - 1);
        scratch.next.items[piece_index] = if (piece_index + 1 == bytes.len)
            no_piece
        else
            @intCast(piece_index + 1);
        scratch.start.items[piece_index] = @intCast(piece_index);
        scratch.length.items[piece_index] = 1;
        scratch.id.items[piece_index] = model.byte_to_id[byte];
    }

    var merge_count: usize = 0;
    while (merge_count < bytes.len) {
        var best_rank: u32 = no_rank;
        var best_left: u32 = no_piece;
        var left_index = scratch.head;
        var scan_count: usize = 0;
        while (left_index != no_piece) : (scan_count += 1) {
            std.debug.assert(scan_count < bytes.len);
            std.debug.assert(left_index < bytes.len);
            const right_index = scratch.next.items[left_index];
            if (right_index == no_piece) break;
            std.debug.assert(right_index < bytes.len);

            const left_start = scratch.start.items[left_index];
            const left_length = scratch.length.items[left_index];
            const right_start = scratch.start.items[right_index];
            const right_length = scratch.length.items[right_index];
            std.debug.assert(left_length > 0);
            std.debug.assert(right_length > 0);
            const last_byte = bytes[left_start + left_length - 1];
            const first_byte = bytes[right_start];
            if (profile) stats.pair_candidate_count += 1;
            if (model.boundary_bitmap.mayMerge(last_byte, first_byte)) {
                var rank: u32 = no_rank;
                if (left_length == 1) {
                    if (right_length == 1) {
                        const dense_index = @as(usize, last_byte) * 256 + first_byte;
                        rank = model.dense_pair_rank.ranks[dense_index];
                    } else {
                        rank = lookupHashRank(
                            model,
                            scratch.id.items[left_index],
                            scratch.id.items[right_index],
                            profile,
                            filter_operands,
                            stats,
                        );
                    }
                } else {
                    rank = lookupHashRank(
                        model,
                        scratch.id.items[left_index],
                        scratch.id.items[right_index],
                        profile,
                        filter_operands,
                        stats,
                    );
                }
                if (profile) {
                    if (left_length == 1) {
                        if (right_length == 1) {
                            if (rank == no_rank) {
                                stats.dense_miss_count += 1;
                            } else {
                                stats.dense_hit_count += 1;
                                recordDenseRank(stats, rank);
                            }
                        }
                    }
                }
                if (rank != no_rank) {
                    std.debug.assert(rank < model.merges.len);
                    if (best_rank == no_rank) {
                        best_rank = rank;
                        best_left = left_index;
                    } else if (rank < best_rank) {
                        best_rank = rank;
                        best_left = left_index;
                    }
                    // A distinct pair cannot repeat a merge's rank. Repeated
                    // occurrences of the same pair can tie; strict < keeps
                    // the leftmost occurrence, as left-to-right BPE requires.
                }
            } else {
                if (profile) stats.bitmap_rejected_count += 1;
            }
            left_index = right_index;
        }

        if (best_rank == no_rank) break;
        if (profile) stats.merge_iteration_count += 1;
        std.debug.assert(best_left != no_piece);
        const right_index = scratch.next.items[best_left];
        std.debug.assert(right_index != no_piece);
        const merge = model.merges[best_rank];
        std.debug.assert(merge.left_id == scratch.id.items[best_left]);
        std.debug.assert(merge.right_id == scratch.id.items[right_index]);

        scratch.length.items[best_left] += scratch.length.items[right_index];
        scratch.id.items[best_left] = merge.result_id;
        scratch.next.items[best_left] = scratch.next.items[right_index];
        const new_right = scratch.next.items[best_left];
        if (new_right != no_piece) {
            scratch.previous.items[new_right] = best_left;
        }
        scratch.previous.items[right_index] = no_piece;
        scratch.next.items[right_index] = no_piece;
        scratch.live_count -= 1;
        merge_count += 1;
        std.debug.assert(scratch.live_count > 0);
        std.debug.assert(scratch.live_count + merge_count == bytes.len);
    }
    std.debug.assert(merge_count < bytes.len);
    std.debug.assert(scratch.live_count + merge_count == bytes.len);

    var piece_index = scratch.head;
    var emitted_count: usize = 0;
    while (piece_index != no_piece) : (emitted_count += 1) {
        std.debug.assert(emitted_count < scratch.live_count);
        if (profile) {
            const piece_length = scratch.length.items[piece_index];
            const histogram_index: usize = if (piece_length <= 17) piece_length else 17;
            stats.final_piece_lengths[histogram_index] += 1;
        }
        try out.append(allocator, scratch.id.items[piece_index]);
        piece_index = scratch.next.items[piece_index];
    }
    std.debug.assert(emitted_count == scratch.live_count);
}

const small_piece_max = 16;

/// Cached ranks remove all unaffected table lookups after a merge. Contiguous
/// pieces make the remaining minimum-rank scan sequential and preserve ties by
/// construction: strictly smaller ranks replace the leftmost best index.
fn runIncremental(
    allocator: std.mem.Allocator,
    model: anytype,
    scratch: *Scratch,
    bytes: []const u8,
    out: *std.ArrayList(u32),
    comptime profile: bool,
    stats: *Stats,
) !void {
    if (bytes.len > std.math.maxInt(u32)) return error.Unsupported;
    try scratch.start.ensureTotalCapacity(allocator, bytes.len);
    try scratch.length.ensureTotalCapacity(allocator, bytes.len);
    try scratch.id.ensureTotalCapacity(allocator, bytes.len);
    try scratch.rank.ensureTotalCapacity(allocator, bytes.len);
    scratch.start.items.len = bytes.len;
    scratch.length.items.len = bytes.len;
    scratch.id.items.len = bytes.len;
    scratch.rank.items.len = bytes.len;
    if (bytes.len == 0) return;
    scratch.live_count = try incrementalCore(
        allocator,
        model,
        scratch.start.items,
        scratch.length.items,
        scratch.id.items,
        scratch.rank.items,
        bytes,
        out,
        profile,
        stats,
    );
}

fn runIncrementalFlat(
    allocator: std.mem.Allocator,
    model: anytype,
    scratch: *Scratch,
    bytes: []const u8,
    out: *std.ArrayList(u32),
    comptime output_reserved: bool,
    comptime profile: bool,
    stats: *Stats,
) !void {
    if (bytes.len > std.math.maxInt(u32)) return error.Unsupported;
    try scratch.id.ensureTotalCapacity(allocator, bytes.len);
    try scratch.rank.ensureTotalCapacity(allocator, bytes.len);
    scratch.id.items.len = bytes.len;
    scratch.rank.items.len = bytes.len;
    if (profile) {
        try scratch.length.ensureTotalCapacity(allocator, bytes.len);
        scratch.length.items.len = bytes.len;
    }
    if (bytes.len == 0) {
        // Direct incremental-flat encodes can reuse scratch after a nonempty
        // token, so the empty result must clear the same traversal state as the
        // linked and heap kernels.
        scratch.head = no_piece;
        scratch.live_count = 0;
        return;
    }
    scratch.live_count = try incrementalFlatCore(
        allocator,
        model,
        if (profile) scratch.length.items else &.{},
        scratch.id.items,
        scratch.rank.items,
        bytes,
        out,
        output_reserved,
        profile,
        stats,
    );
}

fn runSmall(
    allocator: std.mem.Allocator,
    model: anytype,
    bytes: []const u8,
    out: *std.ArrayList(u32),
    comptime output_reserved: bool,
    comptime profile: bool,
    stats: *Stats,
) !void {
    std.debug.assert(bytes.len > 0);
    std.debug.assert(bytes.len <= small_piece_max);
    var ids: [small_piece_max]u32 = undefined;
    var ranks: [small_piece_max]u32 = undefined;
    const live_count = if (profile) count: {
        var lengths: [small_piece_max]u32 = undefined;
        break :count try incrementalFlatCore(
            allocator,
            model,
            lengths[0..bytes.len],
            ids[0..bytes.len],
            ranks[0..bytes.len],
            bytes,
            out,
            output_reserved,
            profile,
            stats,
        );
    } else try incrementalFlatCore(
        allocator,
        model,
        &.{},
        ids[0..bytes.len],
        ranks[0..bytes.len],
        bytes,
        out,
        output_reserved,
        profile,
        stats,
    );
    std.debug.assert(live_count > 0);
}

fn incrementalCore(
    allocator: std.mem.Allocator,
    model: anytype,
    starts: []u32,
    lengths: []u32,
    ids: []u32,
    ranks: []u32,
    bytes: []const u8,
    out: *std.ArrayList(u32),
    comptime profile: bool,
    stats: *Stats,
) !usize {
    if (model.pair_rank.operand_filter_enabled) {
        return incrementalCoreImpl(
            allocator,
            model,
            starts,
            lengths,
            ids,
            ranks,
            bytes,
            out,
            profile,
            true,
            stats,
        );
    }
    return incrementalCoreImpl(
        allocator,
        model,
        starts,
        lengths,
        ids,
        ranks,
        bytes,
        out,
        profile,
        false,
        stats,
    );
}

fn incrementalCoreImpl(
    allocator: std.mem.Allocator,
    model: anytype,
    starts: []u32,
    lengths: []u32,
    ids: []u32,
    ranks: []u32,
    bytes: []const u8,
    out: *std.ArrayList(u32),
    comptime profile: bool,
    comptime filter_operands: bool,
    stats: *Stats,
) !usize {
    std.debug.assert(bytes.len > 0);
    std.debug.assert(starts.len == bytes.len);
    std.debug.assert(lengths.len == bytes.len);
    std.debug.assert(ids.len == bytes.len);
    std.debug.assert(ranks.len == bytes.len);
    for (bytes, 0..) |byte, piece_index| {
        starts[piece_index] = @intCast(piece_index);
        lengths[piece_index] = 1;
        ids[piece_index] = model.byte_to_id[byte];
    }
    var pair_index: usize = 0;
    while (pair_index + 1 < bytes.len) : (pair_index += 1) {
        ranks[pair_index] = lookupPairRankData(
            model,
            starts,
            lengths,
            ids,
            bytes,
            pair_index,
            pair_index + 1,
            profile,
            filter_operands,
            stats,
        );
    }
    ranks[bytes.len - 1] = no_rank;
    var live_count = bytes.len;

    var merge_count: usize = 0;
    while (merge_count < bytes.len) {
        var best_rank: u32 = no_rank;
        var best_index: usize = 0;
        if (profile) stats.pair_candidate_count += live_count - 1;
        var piece_index: usize = 0;
        while (piece_index + 1 < live_count) : (piece_index += 1) {
            const candidate_rank = ranks[piece_index];
            if (candidate_rank < best_rank) {
                best_rank = candidate_rank;
                best_index = piece_index;
            }
        }
        if (best_rank == no_rank) break;
        std.debug.assert(best_rank < model.merges.len);
        std.debug.assert(best_index + 1 < live_count);

        const old_count = live_count;
        const merge = model.merges[best_rank];
        std.debug.assert(merge.left_id == ids[best_index]);
        std.debug.assert(merge.right_id == ids[best_index + 1]);
        lengths[best_index] += lengths[best_index + 1];
        ids[best_index] = merge.result_id;

        const trailing_piece_count = old_count - best_index - 2;
        std.mem.copyForwards(
            u32,
            starts[best_index + 1 ..][0..trailing_piece_count],
            starts[best_index + 2 ..][0..trailing_piece_count],
        );
        std.mem.copyForwards(
            u32,
            lengths[best_index + 1 ..][0..trailing_piece_count],
            lengths[best_index + 2 ..][0..trailing_piece_count],
        );
        std.mem.copyForwards(
            u32,
            ids[best_index + 1 ..][0..trailing_piece_count],
            ids[best_index + 2 ..][0..trailing_piece_count],
        );
        const new_count = old_count - 1;
        live_count = new_count;
        if (best_index + 3 < old_count) {
            const trailing_rank_count = old_count - best_index - 3;
            std.mem.copyForwards(
                u32,
                ranks[best_index + 1 ..][0..trailing_rank_count],
                ranks[best_index + 2 ..][0..trailing_rank_count],
            );
        }
        ranks[new_count - 1] = no_rank;
        if (best_index > 0) {
            ranks[best_index - 1] = lookupPairRankData(
                model,
                starts,
                lengths,
                ids,
                bytes,
                best_index - 1,
                best_index,
                profile,
                filter_operands,
                stats,
            );
        }
        if (best_index + 1 < new_count) {
            ranks[best_index] = lookupPairRankData(
                model,
                starts,
                lengths,
                ids,
                bytes,
                best_index,
                best_index + 1,
                profile,
                filter_operands,
                stats,
            );
        }
        merge_count += 1;
        if (profile) stats.merge_iteration_count += 1;
        std.debug.assert(live_count + merge_count == bytes.len);
    }
    std.debug.assert(merge_count < bytes.len);
    std.debug.assert(live_count + merge_count == bytes.len);

    if (profile) {
        for (lengths[0..live_count]) |piece_length| {
            const histogram_index: usize = if (piece_length <= 17) piece_length else 17;
            stats.final_piece_lengths[histogram_index] += 1;
        }
    }
    try out.appendSlice(allocator, ids[0..live_count]);
    return live_count;
}

fn incrementalFlatCore(
    allocator: std.mem.Allocator,
    model: anytype,
    lengths: []u32,
    ids: []u32,
    ranks: []u32,
    bytes: []const u8,
    out: *std.ArrayList(u32),
    comptime output_reserved: bool,
    comptime profile: bool,
    stats: *Stats,
) !usize {
    if (model.pair_rank.operand_filter_enabled) {
        return incrementalFlatCoreImpl(
            allocator,
            model,
            lengths,
            ids,
            ranks,
            bytes,
            out,
            output_reserved,
            profile,
            true,
            stats,
        );
    }
    return incrementalFlatCoreImpl(
        allocator,
        model,
        lengths,
        ids,
        ranks,
        bytes,
        out,
        output_reserved,
        profile,
        false,
        stats,
    );
}

fn incrementalFlatCoreImpl(
    allocator: std.mem.Allocator,
    model: anytype,
    lengths: []u32,
    ids: []u32,
    ranks: []u32,
    bytes: []const u8,
    out: *std.ArrayList(u32),
    comptime output_reserved: bool,
    comptime profile: bool,
    comptime filter_operands: bool,
    stats: *Stats,
) !usize {
    std.debug.assert(bytes.len > 0);
    std.debug.assert(model.merges.len < no_rank);
    std.debug.assert(ids.len == bytes.len);
    std.debug.assert(ranks.len == bytes.len);
    if (profile) std.debug.assert(lengths.len == bytes.len);
    for (bytes, 0..) |byte, piece_index| {
        if (profile) lengths[piece_index] = 1;
        ids[piece_index] = model.byte_to_id[byte];
    }
    var pair_index: usize = 0;
    while (pair_index + 1 < bytes.len) : (pair_index += 1) {
        ranks[pair_index] = lookupBytePairRank(
            model,
            bytes[pair_index],
            bytes[pair_index + 1],
            profile,
            stats,
        );
    }
    ranks[bytes.len - 1] = no_rank;
    var live_count = bytes.len;

    var merge_count: usize = 0;
    while (merge_count < bytes.len) {
        // Initializing to the rejection sentinel excludes both that sentinel
        // and no_rank, so only actual merge ranks can become the best candidate.
        var best_rank: u32 = bitmap_rejected_rank;
        var best_index: usize = 0;
        if (profile) stats.pair_candidate_count += live_count - 1;
        var piece_index: usize = 0;
        while (piece_index + 1 < live_count) : (piece_index += 1) {
            const candidate_rank = ranks[piece_index];
            if (candidate_rank < best_rank) {
                best_rank = candidate_rank;
                best_index = piece_index;
            }
        }
        if (best_rank == bitmap_rejected_rank) break;
        std.debug.assert(best_rank < model.merges.len);
        std.debug.assert(best_index + 1 < live_count);

        const old_count = live_count;
        const left_rejected = if (best_index > 0)
            ranks[best_index - 1] == bitmap_rejected_rank
        else
            false;
        const right_rejected = if (best_index + 2 < old_count)
            ranks[best_index + 1] == bitmap_rejected_rank
        else
            false;
        const merge = model.merges[best_rank];
        std.debug.assert(merge.left_id == ids[best_index]);
        std.debug.assert(merge.right_id == ids[best_index + 1]);
        if (profile) lengths[best_index] += lengths[best_index + 1];
        ids[best_index] = merge.result_id;

        const trailing_piece_count = old_count - best_index - 2;
        std.mem.copyForwards(
            u32,
            ids[best_index + 1 ..][0..trailing_piece_count],
            ids[best_index + 2 ..][0..trailing_piece_count],
        );
        if (profile) {
            std.mem.copyForwards(
                u32,
                lengths[best_index + 1 ..][0..trailing_piece_count],
                lengths[best_index + 2 ..][0..trailing_piece_count],
            );
        }
        const new_count = old_count - 1;
        live_count = new_count;
        if (best_index + 3 < old_count) {
            const trailing_rank_count = old_count - best_index - 3;
            std.mem.copyForwards(
                u32,
                ranks[best_index + 1 ..][0..trailing_rank_count],
                ranks[best_index + 2 ..][0..trailing_rank_count],
            );
        }
        ranks[new_count - 1] = no_rank;
        if (best_index > 0) {
            ranks[best_index - 1] = lookupMergedPairRank(
                model,
                ids[best_index - 1],
                ids[best_index],
                left_rejected,
                profile,
                filter_operands,
                stats,
            );
        }
        if (best_index + 1 < new_count) {
            ranks[best_index] = lookupMergedPairRank(
                model,
                ids[best_index],
                ids[best_index + 1],
                right_rejected,
                profile,
                filter_operands,
                stats,
            );
        }
        merge_count += 1;
        if (profile) stats.merge_iteration_count += 1;
        std.debug.assert(live_count + merge_count == bytes.len);
    }
    std.debug.assert(merge_count < bytes.len);
    std.debug.assert(live_count + merge_count == bytes.len);

    if (profile) {
        for (lengths[0..live_count]) |piece_length| {
            const histogram_index: usize = if (piece_length <= 17) piece_length else 17;
            stats.final_piece_lengths[histogram_index] += 1;
        }
    }
    if (output_reserved) {
        std.debug.assert(out.capacity - out.items.len >= live_count);
        out.appendSliceAssumeCapacity(ids[0..live_count]);
    } else {
        try out.appendSlice(allocator, ids[0..live_count]);
    }
    return live_count;
}

fn lookupBytePairRank(
    model: anytype,
    last_byte: u8,
    first_byte: u8,
    comptime profile: bool,
    stats: *Stats,
) u32 {
    if (!model.boundary_bitmap.mayMerge(last_byte, first_byte)) {
        if (profile) stats.bitmap_rejected_count += 1;
        return bitmap_rejected_rank;
    }
    const dense_index = @as(usize, last_byte) * 256 + first_byte;
    const rank = model.dense_pair_rank.ranks[dense_index];
    if (profile) {
        if (rank == no_rank) {
            stats.dense_miss_count += 1;
        } else {
            stats.dense_hit_count += 1;
            recordDenseRank(stats, rank);
        }
    }
    return rank;
}

fn lookupMergedPairRank(
    model: anytype,
    left_id: u32,
    right_id: u32,
    permanently_rejected: bool,
    comptime profile: bool,
    comptime filter_operands: bool,
    stats: *Stats,
) u32 {
    if (permanently_rejected) {
        if (profile) stats.bitmap_rejected_count += 1;
        return bitmap_rejected_rank;
    }
    return lookupHashRank(model, left_id, right_id, profile, filter_operands, stats);
}

fn lookupPairRank(
    model: anytype,
    scratch: *const Scratch,
    bytes: []const u8,
    left_index: usize,
    right_index: usize,
    comptime flat: bool,
    comptime profile: bool,
    comptime filter_operands: bool,
    stats: *Stats,
) u32 {
    if (flat) {
        return lookupPairRankDataFlat(
            model,
            scratch.length.items,
            scratch.id.items,
            bytes,
            left_index,
            right_index,
            profile,
            filter_operands,
            stats,
        );
    }
    return lookupPairRankData(
        model,
        scratch.start.items,
        scratch.length.items,
        scratch.id.items,
        bytes,
        left_index,
        right_index,
        profile,
        filter_operands,
        stats,
    );
}

fn lookupPairRankData(
    model: anytype,
    starts: []const u32,
    lengths: []const u32,
    ids: []const u32,
    bytes: []const u8,
    left_index: usize,
    right_index: usize,
    comptime profile: bool,
    comptime filter_operands: bool,
    stats: *Stats,
) u32 {
    std.debug.assert(starts.len == lengths.len);
    std.debug.assert(starts.len == ids.len);
    std.debug.assert(left_index < starts.len);
    std.debug.assert(right_index < starts.len);
    return lookupPairRankBytes(
        model,
        starts[left_index],
        lengths[left_index],
        starts[right_index],
        lengths[right_index],
        ids[left_index],
        ids[right_index],
        bytes,
        profile,
        filter_operands,
        stats,
    );
}

fn lookupPairRankDataFlat(
    model: anytype,
    lengths: []const u32,
    ids: []const u32,
    bytes: []const u8,
    left_index: usize,
    right_index: usize,
    comptime profile: bool,
    comptime filter_operands: bool,
    stats: *Stats,
) u32 {
    std.debug.assert(lengths.len == ids.len);
    std.debug.assert(left_index < lengths.len);
    std.debug.assert(right_index < lengths.len);
    const left_start: u32 = @intCast(left_index);
    const right_start: u32 = @intCast(right_index);
    const left_length = lengths[left_index];
    std.debug.assert(left_start + left_length == right_start);
    return lookupPairRankBytes(
        model,
        left_start,
        left_length,
        right_start,
        lengths[right_index],
        ids[left_index],
        ids[right_index],
        bytes,
        profile,
        filter_operands,
        stats,
    );
}

fn lookupPairRankBytes(
    model: anytype,
    left_start: u32,
    left_length: u32,
    right_start: u32,
    right_length: u32,
    left_id: u32,
    right_id: u32,
    bytes: []const u8,
    comptime profile: bool,
    comptime filter_operands: bool,
    stats: *Stats,
) u32 {
    std.debug.assert(left_length > 0);
    std.debug.assert(right_length > 0);
    const last_byte = bytes[left_start + left_length - 1];
    const first_byte = bytes[right_start];
    if (!model.boundary_bitmap.mayMerge(last_byte, first_byte)) {
        if (profile) stats.bitmap_rejected_count += 1;
        return no_rank;
    }
    var rank: u32 = no_rank;
    if (left_length == 1) {
        if (right_length == 1) {
            const dense_index = @as(usize, last_byte) * 256 + first_byte;
            rank = model.dense_pair_rank.ranks[dense_index];
            if (profile) {
                if (rank == no_rank) {
                    stats.dense_miss_count += 1;
                } else {
                    stats.dense_hit_count += 1;
                    recordDenseRank(stats, rank);
                }
            }
            return rank;
        }
    }
    return lookupHashRank(model, left_id, right_id, profile, filter_operands, stats);
}

fn recordDenseRank(stats: *Stats, rank: u32) void {
    var bucket: usize = 5;
    if (rank < 256) {
        bucket = 0;
    } else if (rank < 1024) {
        bucket = 1;
    } else if (rank < 4096) {
        bucket = 2;
    } else if (rank < 16384) {
        bucket = 3;
    } else if (rank < 65536) {
        bucket = 4;
    }
    stats.dense_rank_buckets[bucket] += 1;
}

/// Kernel entries select this comptime mode once; false emits the original hash path.
fn lookupHashRank(
    model: anytype,
    left_id: u32,
    right_id: u32,
    comptime profile: bool,
    comptime filter_operands: bool,
    stats: *Stats,
) u32 {
    if (profile) {
        // A role rejection never touches the hash table. Account for it here,
        // where Stats is in scope, so it cannot be misreported as a hash miss.
        if (filter_operands) {
            if (model.pair_rank.operandFilterRejects(left_id, right_id)) {
                stats.operand_filter_rejected_count += 1;
                return no_rank;
            }
        }
        var probe_count: u64 = 0;
        const rank = if (filter_operands)
            model.pair_rank.rankCounted(left_id, right_id, &probe_count)
        else
            model.pair_rank.rankCountedUnfiltered(left_id, right_id, &probe_count);
        if (rank == no_rank) {
            stats.hash_miss_count += 1;
            stats.hash_miss_probe_count += probe_count;
        } else {
            stats.hash_hit_count += 1;
            stats.hash_hit_probe_count += probe_count;
        }
        if (stats.hash_probe_history) |history| {
            // adaptive_tiny's initial pairs all use the dense byte table; every
            // sparse lookup therefore follows a merge and a changed adjacency.
            stats.hash_changed_adjacency_count += 1;
            const key = (@as(u64, left_id) << 32) | right_id;
            const entry = history.getOrPut(key) catch {
                stats.hash_probe_history_failed = true;
                return rank;
            };
            if (!entry.found_existing) {
                stats.hash_first_occurrence_count += 1;
            } else if (rank == no_rank) {
                stats.hash_repeat_miss_count += 1;
            } else {
                stats.hash_repeat_hit_count += 1;
            }
        }
        return rank;
    }
    if (filter_operands) return model.pair_rank.rank(left_id, right_id);
    return model.pair_rank.rankUnfiltered(left_id, right_id);
}

/// The heap carries both piece indexes and verifies the merge's exact operand
/// ids on pop. In the flat variant an index is also the piece's original byte
/// start, so the identity start[] array is not initialized or consulted.
fn runHeap(
    allocator: std.mem.Allocator,
    model: anytype,
    scratch: *Scratch,
    bytes: []const u8,
    out: *std.ArrayList(u32),
    comptime flat: bool,
    comptime output_reserved: bool,
    comptime profile: bool,
    stats: *Stats,
) !void {
    if (model.pair_rank.operand_filter_enabled) {
        return runHeapImpl(
            allocator,
            model,
            scratch,
            bytes,
            out,
            flat,
            output_reserved,
            profile,
            true,
            stats,
        );
    }
    return runHeapImpl(
        allocator,
        model,
        scratch,
        bytes,
        out,
        flat,
        output_reserved,
        profile,
        false,
        stats,
    );
}

fn runHeapImpl(
    allocator: std.mem.Allocator,
    model: anytype,
    scratch: *Scratch,
    bytes: []const u8,
    out: *std.ArrayList(u32),
    comptime flat: bool,
    comptime output_reserved: bool,
    comptime profile: bool,
    comptime filter_operands: bool,
    stats: *Stats,
) !void {
    if (bytes.len > std.math.maxInt(u32)) return error.Unsupported;
    if (flat) {
        try scratch.previous.ensureTotalCapacity(allocator, bytes.len);
        try scratch.next.ensureTotalCapacity(allocator, bytes.len);
        try scratch.length.ensureTotalCapacity(allocator, bytes.len);
        try scratch.id.ensureTotalCapacity(allocator, bytes.len);
        scratch.previous.items.len = bytes.len;
        scratch.next.items.len = bytes.len;
        scratch.length.items.len = bytes.len;
        scratch.id.items.len = bytes.len;
        scratch.head = if (bytes.len == 0) no_piece else 0;
        scratch.live_count = bytes.len;
    } else {
        try scratch.prepare(allocator, bytes.len);
    }
    if (bytes.len == 0) return;
    const candidate_capacity = std.math.mul(usize, bytes.len, 3) catch {
        return error.Unsupported;
    };
    try scratch.candidates.ensureTotalCapacity(allocator, candidate_capacity);
    scratch.candidates.items.len = 0;

    for (bytes, 0..) |byte, piece_index| {
        scratch.previous.items[piece_index] = if (piece_index == 0)
            no_piece
        else
            @intCast(piece_index - 1);
        scratch.next.items[piece_index] = if (piece_index + 1 == bytes.len)
            no_piece
        else
            @intCast(piece_index + 1);
        if (!flat) scratch.start.items[piece_index] = @intCast(piece_index);
        scratch.length.items[piece_index] = 1;
        scratch.id.items[piece_index] = model.byte_to_id[byte];
    }

    var left_index: usize = 0;
    while (left_index + 1 < bytes.len) : (left_index += 1) {
        const rank = lookupPairRank(
            model,
            scratch,
            bytes,
            left_index,
            left_index + 1,
            flat,
            profile,
            filter_operands,
            stats,
        );
        if (rank != no_rank) {
            heapPush(scratch, .{
                .rank = rank,
                .left = @intCast(left_index),
                .right = @intCast(left_index + 1),
            }, profile, stats);
        }
    }

    var merge_count: usize = 0;
    while (merge_count < bytes.len) {
        const candidate = heapPop(scratch, profile, stats) orelse break;
        const left = candidate.left;
        const right = candidate.right;
        std.debug.assert(left < bytes.len);
        std.debug.assert(right < bytes.len);
        if (scratch.next.items[left] != right) {
            if (profile) stats.heap_stale_pop_count += 1;
            continue;
        }
        const merge = model.merges[candidate.rank];
        if (scratch.id.items[left] != merge.left_id) {
            if (profile) stats.heap_stale_pop_count += 1;
            continue;
        }
        if (scratch.id.items[right] != merge.right_id) {
            if (profile) stats.heap_stale_pop_count += 1;
            continue;
        }
        if (profile) stats.pair_candidate_count += 1;

        const previous = scratch.previous.items[left];
        const new_right = scratch.next.items[right];
        scratch.length.items[left] += scratch.length.items[right];
        scratch.id.items[left] = merge.result_id;
        scratch.next.items[left] = new_right;
        if (new_right != no_piece) {
            scratch.previous.items[new_right] = left;
        }
        scratch.previous.items[right] = no_piece;
        scratch.next.items[right] = no_piece;
        scratch.live_count -= 1;
        merge_count += 1;
        if (profile) stats.merge_iteration_count += 1;

        if (previous != no_piece) {
            const rank = lookupPairRank(
                model,
                scratch,
                bytes,
                previous,
                left,
                flat,
                profile,
                filter_operands,
                stats,
            );
            if (rank != no_rank) {
                heapPush(scratch, .{
                    .rank = rank,
                    .left = previous,
                    .right = left,
                }, profile, stats);
            }
        }
        if (new_right != no_piece) {
            const rank = lookupPairRank(
                model,
                scratch,
                bytes,
                left,
                new_right,
                flat,
                profile,
                filter_operands,
                stats,
            );
            if (rank != no_rank) {
                heapPush(scratch, .{
                    .rank = rank,
                    .left = left,
                    .right = new_right,
                }, profile, stats);
            }
        }
        std.debug.assert(scratch.live_count > 0);
        std.debug.assert(scratch.live_count + merge_count == bytes.len);
    }
    std.debug.assert(merge_count < bytes.len);
    std.debug.assert(scratch.live_count + merge_count == bytes.len);

    var piece_index = scratch.head;
    var emitted_count: usize = 0;
    while (piece_index != no_piece) : (emitted_count += 1) {
        std.debug.assert(emitted_count < scratch.live_count);
        if (profile) {
            const piece_length = scratch.length.items[piece_index];
            const histogram_index: usize = if (piece_length <= 17) piece_length else 17;
            stats.final_piece_lengths[histogram_index] += 1;
        }
        piece_index = scratch.next.items[piece_index];
    }
    if (output_reserved) {
        std.debug.assert(out.capacity - out.items.len >= scratch.live_count);
    } else {
        try out.ensureUnusedCapacity(allocator, scratch.live_count);
    }
    piece_index = scratch.head;
    emitted_count = 0;
    while (piece_index != no_piece) : (emitted_count += 1) {
        out.appendAssumeCapacity(scratch.id.items[piece_index]);
        piece_index = scratch.next.items[piece_index];
    }
    std.debug.assert(emitted_count == scratch.live_count);
}

fn candidateLess(left: Candidate, right: Candidate) bool {
    if (left.rank != right.rank) return left.rank < right.rank;
    return left.left < right.left;
}

fn heapPush(
    scratch: *Scratch,
    candidate: Candidate,
    comptime profile: bool,
    stats: *Stats,
) void {
    std.debug.assert(scratch.candidates.items.len < scratch.candidates.capacity);
    var item_index = scratch.candidates.items.len;
    scratch.candidates.items.len += 1;
    while (item_index > 0) {
        const parent_index = (item_index - 1) / 2;
        const parent = scratch.candidates.items[parent_index];
        if (!candidateLess(candidate, parent)) break;
        scratch.candidates.items[item_index] = parent;
        item_index = parent_index;
    }
    scratch.candidates.items[item_index] = candidate;
    if (profile) stats.heap_push_count += 1;
}

fn heapPop(
    scratch: *Scratch,
    comptime profile: bool,
    stats: *Stats,
) ?Candidate {
    if (scratch.candidates.items.len == 0) return null;
    if (profile) stats.heap_pop_count += 1;
    const result = scratch.candidates.items[0];
    const new_count = scratch.candidates.items.len - 1;
    const candidate = scratch.candidates.items[new_count];
    scratch.candidates.items.len = new_count;
    if (new_count == 0) return result;

    var item_index: usize = 0;
    while (item_index < new_count) {
        const left_index = item_index * 2 + 1;
        if (left_index >= new_count) break;
        const right_index = left_index + 1;
        var child_index = left_index;
        if (right_index < new_count) {
            if (candidateLess(
                scratch.candidates.items[right_index],
                scratch.candidates.items[left_index],
            )) {
                child_index = right_index;
            }
        }
        if (!candidateLess(scratch.candidates.items[child_index], candidate)) break;
        scratch.candidates.items[item_index] = scratch.candidates.items[child_index];
        item_index = child_index;
    }
    scratch.candidates.items[item_index] = candidate;
    return result;
}

const TestPairRank = struct {
    merges: []const model_module.Merge,
    operand_filter_enabled: bool = false,

    pub fn rank(self: *const TestPairRank, left_id: u32, right_id: u32) u32 {
        for (self.merges, 0..) |merge, merge_rank| {
            if (merge.left_id == left_id) {
                if (merge.right_id == right_id) return @intCast(merge_rank);
            }
        }
        return no_rank;
    }

    pub fn rankUnfiltered(self: *const TestPairRank, left_id: u32, right_id: u32) u32 {
        return self.rank(left_id, right_id);
    }

    pub fn rankCounted(
        self: *const TestPairRank,
        left_id: u32,
        right_id: u32,
        probe_count: *u64,
    ) u32 {
        probe_count.* = 1;
        return self.rank(left_id, right_id);
    }

    pub fn rankCountedUnfiltered(
        self: *const TestPairRank,
        left_id: u32,
        right_id: u32,
        probe_count: *u64,
    ) u32 {
        return self.rankCounted(left_id, right_id, probe_count);
    }

    pub fn operandFilterRejects(
        self: *const TestPairRank,
        left_id: u32,
        right_id: u32,
    ) bool {
        _ = self;
        _ = left_id;
        _ = right_id;
        return false;
    }
};

const TestDensePairRank = struct {
    ranks: [256 * 256]u32,
};

const TestBoundaryBitmap = struct {
    words: [8192]u8,

    pub fn mayMerge(self: *const TestBoundaryBitmap, last_byte: u8, first_byte: u8) bool {
        const bit = @as(usize, last_byte) * 256 + first_byte;
        const mask = @as(u8, 1) << @intCast(bit % 8);
        return (self.words[bit / 8] & mask) != 0;
    }

    fn set(self: *TestBoundaryBitmap, last_byte: u8, first_byte: u8) void {
        const bit = @as(usize, last_byte) * 256 + first_byte;
        const mask = @as(u8, 1) << @intCast(bit % 8);
        self.words[bit / 8] |= mask;
    }
};

const TestModel = struct {
    byte_to_id: [256]u32,
    merges: []const model_module.Merge,
    pair_rank: *const TestPairRank,
    dense_pair_rank: *const TestDensePairRank,
    boundary_bitmap: *const TestBoundaryBitmap,
};

const TestFixture = struct {
    arena: std.heap.ArenaAllocator,
    pool: std.ArrayList(u8),
    offsets: std.ArrayList(u32),
    model: TestModel,

    fn init(merges: []const model_module.Merge) !TestFixture {
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        errdefer arena.deinit();
        const arena_allocator = arena.allocator();
        const pair_rank = try arena_allocator.create(TestPairRank);
        const dense = try arena_allocator.create(TestDensePairRank);
        const boundary = try arena_allocator.create(TestBoundaryBitmap);
        pair_rank.* = .{ .merges = merges };
        @memset(dense.ranks[0..], no_rank);
        @memset(boundary.words[0..], 0);

        var pool: std.ArrayList(u8) = .empty;
        errdefer pool.deinit(std.testing.allocator);
        var offsets: std.ArrayList(u32) = .empty;
        errdefer offsets.deinit(std.testing.allocator);
        var byte_to_id: [256]u32 = undefined;
        for (0..256) |byte| {
            byte_to_id[byte] = @intCast(byte);
            try offsets.append(std.testing.allocator, @intCast(pool.items.len));
            try pool.append(std.testing.allocator, @intCast(byte));
        }
        try offsets.append(std.testing.allocator, @intCast(pool.items.len));

        for (merges) |merge| {
            // Reserve before taking slices into the pool. Appending the left
            // operand may otherwise reallocate and invalidate the right slice.
            const left_length = offsets.items[merge.left_id + 1] - offsets.items[merge.left_id];
            const right_length = offsets.items[merge.right_id + 1] - offsets.items[merge.right_id];
            try pool.ensureUnusedCapacity(
                std.testing.allocator,
                left_length + right_length,
            );
            const left = testVocabString(pool.items, offsets.items, merge.left_id);
            const right = testVocabString(pool.items, offsets.items, merge.right_id);
            boundary.set(left[left.len - 1], right[0]);
            if (merge.left_id < 256) {
                if (merge.right_id < 256) {
                    dense.ranks[merge.left_id * 256 + merge.right_id] =
                        pair_rank.rank(merge.left_id, merge.right_id);
                }
            }
            try std.testing.expectEqual(
                @as(u32, @intCast(offsets.items.len - 1)),
                merge.result_id,
            );
            try pool.appendSlice(std.testing.allocator, left);
            try pool.appendSlice(std.testing.allocator, right);
            try offsets.append(std.testing.allocator, @intCast(pool.items.len));
        }

        return .{
            .arena = arena,
            .pool = pool,
            .offsets = offsets,
            .model = .{
                .byte_to_id = byte_to_id,
                .merges = merges,
                .pair_rank = pair_rank,
                .dense_pair_rank = dense,
                .boundary_bitmap = boundary,
            },
        };
    }

    fn deinit(self: *TestFixture) void {
        self.pool.deinit(std.testing.allocator);
        self.offsets.deinit(std.testing.allocator);
        self.arena.deinit();
    }
};

fn testVocabString(pool: []const u8, offsets: []const u32, id: u32) []const u8 {
    std.debug.assert(id + 1 < offsets.len);
    return pool[offsets[id]..offsets[id + 1]];
}

const TestPiece = struct {
    len: u32,
    id: u32,
};

fn expectBpe(fixture: *const TestFixture, bytes: []const u8) !void {
    const algorithms = [_]Algorithm{
        .adaptive_tiny,
        .tiny_local,
        .tiny_local_mask,
    };
    for (algorithms) |algorithm| {
        try expectBpeAlgorithm(fixture, bytes, algorithm);
    }
}

fn expectBpeAlgorithm(
    fixture: *const TestFixture,
    bytes: []const u8,
    algorithm: Algorithm,
) !void {
    std.debug.assert(bytes.len <= 64);
    var scratch: Scratch = .{};
    scratch.algorithm = algorithm;
    defer scratch.deinit(std.testing.allocator);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    try run(std.testing.allocator, &fixture.model, &scratch, bytes, &actual);

    var pieces: [64]TestPiece = undefined;
    for (bytes, 0..) |byte, index| {
        pieces[index] = .{ .len = 1, .id = byte };
    }
    var piece_count = bytes.len;
    var merge_count: usize = 0;
    while (merge_count < bytes.len) {
        var best_rank: u32 = no_rank;
        var best_index: usize = 0;
        if (piece_count > 1) {
            for (0..piece_count - 1) |index| {
                const rank = fixture.model.pair_rank.rank(pieces[index].id, pieces[index + 1].id);
                if (rank < best_rank) {
                    best_rank = rank;
                    best_index = index;
                }
            }
        }
        if (best_rank == no_rank) break;
        const merge = fixture.model.merges[best_rank];
        pieces[best_index].len += pieces[best_index + 1].len;
        pieces[best_index].id = merge.result_id;
        var index = best_index + 1;
        while (index + 1 < piece_count) : (index += 1) {
            pieces[index] = pieces[index + 1];
        }
        piece_count -= 1;
        merge_count += 1;
    }

    try std.testing.expectEqual(piece_count, actual.items.len);
    for (actual.items, pieces[0..piece_count]) |actual_id, piece| {
        try std.testing.expectEqual(piece.id, actual_id);
    }
}

fn expectExhaustive(fixture: *const TestFixture, alphabet: []const u8, length_max: usize) !void {
    const algorithms = [_]Algorithm{
        .adaptive_tiny,
        .tiny_local,
        .tiny_local_mask,
    };
    try expectExhaustiveAlgorithms(fixture, alphabet, length_max, &algorithms);
}

fn expectExhaustiveAlgorithms(
    fixture: *const TestFixture,
    alphabet: []const u8,
    length_max: usize,
    algorithms: []const Algorithm,
) !void {
    var combination_count: usize = 1;
    var length: usize = 0;
    while (length <= length_max) : (length += 1) {
        for (0..combination_count) |combination| {
            var bytes: [16]u8 = undefined;
            var digits = combination;
            for (0..length) |index| {
                bytes[index] = alphabet[digits % alphabet.len];
                digits /= alphabet.len;
            }
            for (algorithms) |algorithm| {
                try expectBpeAlgorithm(fixture, bytes[0..length], algorithm);
            }
        }
        combination_count *= alphabet.len;
    }
}

fn expectOperandFilterEquivalence(
    pair_rank: *model_module.PairRank,
    pairs: []const [2]u32,
) !void {
    for (pairs) |pair| {
        pair_rank.operand_filter_enabled = false;
        var expected_probe_count: u64 = 0;
        const expected = pair_rank.rankCounted(
            pair[0],
            pair[1],
            &expected_probe_count,
        );

        pair_rank.operand_filter_enabled = true;
        var actual_probe_count: u64 = 0;
        const actual = pair_rank.rankCounted(pair[0], pair[1], &actual_probe_count);
        try std.testing.expectEqual(expected, actual);
        try std.testing.expectEqual(expected, pair_rank.rank(pair[0], pair[1]));
        if (pair_rank.operandFilterRejects(pair[0], pair[1])) {
            try std.testing.expectEqual(@as(u64, 0), actual_probe_count);
        } else {
            try std.testing.expectEqual(expected_probe_count, actual_probe_count);
        }
    }
}

test "operand-role filter matches packed wide and legacy rank lookups" {
    // Id 1 is a possible right operand but never a left operand. Thus (1, 1)
    // isolates LEFT-role rejection; (0, 0) similarly isolates RIGHT-role
    // rejection because 0 is a possible left but not a possible right operand.
    const merges = [_]model_module.Merge{
        .{ .left_id = 0, .right_id = 1, .result_id = 2 },
        .{ .left_id = 2, .right_id = 3, .result_id = 4 },
        .{ .left_id = 5, .right_id = 6, .result_id = 7 },
    };
    const pair_rank = try model_module.PairRank.build(std.testing.allocator, &merges);
    defer pair_rank.deinit();
    try std.testing.expect(pair_rank.packed_layout);
    for (0..10) |left_id| {
        for (0..10) |right_id| {
            const pair = [_][2]u32{.{ @intCast(left_id), @intCast(right_id) }};
            try expectOperandFilterEquivalence(pair_rank, pair[0..]);
        }
    }

    var probe_count: u64 = 0;
    try std.testing.expect(pair_rank.operandFilterRejects(1, 1));
    try std.testing.expectEqual(no_rank, pair_rank.rankCounted(1, 1, &probe_count));
    try std.testing.expectEqual(@as(u64, 0), probe_count);
    probe_count = 0;
    try std.testing.expectEqual(no_rank, pair_rank.rankCounted(0, 0, &probe_count));
    try std.testing.expectEqual(@as(u64, 0), probe_count);
    probe_count = 0;
    try std.testing.expectEqual(@as(u32, 1), pair_rank.rankCounted(2, 3, &probe_count));
    try std.testing.expect(probe_count > 0);

    const wide_id: u32 = (@as(u32, 1) << 18) + 1;
    const wide_merges = [_]model_module.Merge{
        .{ .left_id = wide_id, .right_id = 1, .result_id = 2 },
        .{ .left_id = 2, .right_id = wide_id + 1, .result_id = 4 },
        .{ .left_id = wide_id + 2, .right_id = 3, .result_id = 7 },
    };
    const wide = try model_module.PairRank.build(std.testing.allocator, &wide_merges);
    defer wide.deinit();
    try std.testing.expect(!wide.packed_layout);
    try expectOperandFilterEquivalence(wide, &.{
        .{ wide_id, 1 },
        .{ 2, wide_id + 1 },
        .{ wide_id + 2, 3 },
        .{ 1, 1 },
        .{ 0, wide_id },
        .{ wide_id + 3, 0 },
        .{ std.math.maxInt(u32), 1 },
    });

    const legacy = try model_module.PairRank.buildLegacy(std.testing.allocator, &merges);
    defer legacy.deinit();
    try std.testing.expect(!legacy.packed_layout);
    try std.testing.expect(legacy.legacy_hash);
    try expectOperandFilterEquivalence(legacy, &.{
        .{ 0, 1 },
        .{ 2, 3 },
        .{ 5, 6 },
        .{ 1, 1 },
        .{ 0, 0 },
        .{ 4, 0 },
        .{ 9, 9 },
    });
}

test "operand-role filter covers empty tables and word transitions" {
    // Ids 63, 64, and 65 place live bits on both sides of the first u64 word
    // boundary. Exhaustive nearby pairs check both present and absent ranks.
    const boundary_merges = [_]model_module.Merge{
        .{ .left_id = 62, .right_id = 63, .result_id = 0 },
        .{ .left_id = 63, .right_id = 64, .result_id = 0 },
        .{ .left_id = 64, .right_id = 65, .result_id = 0 },
        .{ .left_id = 65, .right_id = 62, .result_id = 0 },
    };
    const boundary = try model_module.PairRank.build(
        std.testing.allocator,
        &boundary_merges,
    );
    defer boundary.deinit();
    for (61..67) |left_id| {
        for (61..67) |right_id| {
            const pair = [_][2]u32{.{ @intCast(left_id), @intCast(right_id) }};
            try expectOperandFilterEquivalence(boundary, pair[0..]);
        }
    }

    const empty = try model_module.PairRank.build(std.testing.allocator, &.{});
    defer empty.deinit();
    try expectOperandFilterEquivalence(empty, &.{
        .{ 0, 0 },
        .{ 63, 64 },
        .{ 64, 65 },
        .{ std.math.maxInt(u32), std.math.maxInt(u32) },
    });
    var probe_count: u64 = 0;
    try std.testing.expectEqual(no_rank, empty.rankCounted(0, 0, &probe_count));
    try std.testing.expectEqual(@as(u64, 0), probe_count);
}

test "operand-role rejections have separate counters and zero hash probes" {
    const merges = [_]model_module.Merge{
        .{ .left_id = 0, .right_id = 1, .result_id = 2 },
    };
    const pair_rank = try model_module.PairRank.build(std.testing.allocator, &merges);
    defer pair_rank.deinit();
    const HashLookupModel = struct {
        pair_rank: *const model_module.PairRank,
    };
    const hash_model = HashLookupModel{ .pair_rank = pair_rank };
    var stats: Stats = .{};

    pair_rank.operand_filter_enabled = true;
    try std.testing.expectEqual(
        no_rank,
        lookupHashRank(hash_model, 1, 1, true, true, &stats),
    );
    try std.testing.expectEqual(@as(u64, 1), stats.operand_filter_rejected_count);
    try std.testing.expectEqual(@as(u64, 0), stats.hash_miss_count);
    try std.testing.expectEqual(@as(u64, 0), stats.hash_miss_probe_count);

    // Forcing the filter off must restore both the hash lookup and its normal
    // miss accounting, without incrementing the rejection counter again.
    pair_rank.operand_filter_enabled = false;
    try std.testing.expectEqual(
        no_rank,
        lookupHashRank(hash_model, 1, 1, true, false, &stats),
    );
    try std.testing.expectEqual(@as(u64, 1), stats.operand_filter_rejected_count);
    try std.testing.expectEqual(@as(u64, 1), stats.hash_miss_count);
    try std.testing.expect(stats.hash_miss_probe_count > 0);
}

test "operand-role filter defaults off with unchanged ranks and hash accounting" {
    // Available bitsets must not change construction defaults or lookup costs.
    // A present pair and a left-role-rejectable absent pair check ordinary hit
    // and miss probes, identical ranks, and zero rejection accounting.
    const merges = [_]model_module.Merge{
        .{ .left_id = 0, .right_id = 1, .result_id = 2 },
    };
    const pair_rank = try model_module.PairRank.build(std.testing.allocator, &merges);
    defer pair_rank.deinit();
    try std.testing.expect(pair_rank.operands.available);
    try std.testing.expect(!pair_rank.operand_filter_enabled);
    try std.testing.expect(!pair_rank.operandFilterRejects(1, 1));

    const pairs = [_][2]u32{ .{ 0, 1 }, .{ 1, 1 } };
    for (pairs) |pair| {
        var expected_probe_count: u64 = 0;
        const expected = pair_rank.rankCountedUnfiltered(
            pair[0],
            pair[1],
            &expected_probe_count,
        );
        var actual_probe_count: u64 = 0;
        const actual = pair_rank.rankCounted(pair[0], pair[1], &actual_probe_count);
        try std.testing.expectEqual(expected, actual);
        try std.testing.expectEqual(expected_probe_count, actual_probe_count);
    }

    const HashLookupModel = struct {
        pair_rank: *const model_module.PairRank,
    };
    const hash_model = HashLookupModel{ .pair_rank = pair_rank };
    var stats: Stats = .{};
    try std.testing.expectEqual(
        @as(u32, 0),
        lookupHashRank(hash_model, 0, 1, true, false, &stats),
    );
    try std.testing.expectEqual(
        no_rank,
        lookupHashRank(hash_model, 1, 1, true, false, &stats),
    );
    try std.testing.expectEqual(@as(u64, 0), stats.operand_filter_rejected_count);
    try std.testing.expectEqual(@as(u64, 1), stats.hash_hit_count);
    try std.testing.expectEqual(@as(u64, 1), stats.hash_miss_count);
    try std.testing.expect(stats.hash_hit_probe_count > 0);
    try std.testing.expect(stats.hash_miss_probe_count > 0);
}

test "minimum-rank BPE handles the b-c before a-b ordering trap" {
    // Enumerating every short a/b/c input compares the linked kernel against
    // a flat-array reference, not merely a single hand-picked merge trace.
    const merges = [_]model_module.Merge{
        .{ .left_id = 'b', .right_id = 'c', .result_id = 256 },
        .{ .left_id = 'a', .right_id = 'b', .result_id = 257 },
    };
    var fixture = try TestFixture.init(&merges);
    defer fixture.deinit();
    try expectExhaustive(&fixture, &.{ 'a', 'b', 'c' }, 5);

    var scratch: Scratch = .{};
    defer scratch.deinit(std.testing.allocator);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(std.testing.allocator);
    try run(std.testing.allocator, &fixture.model, &scratch, "abc", &ids);
    try std.testing.expectEqualSlices(u32, &.{ 'a', 256 }, ids.items);
}

test "multi-byte pairs and repeated equal ranks follow left-to-right order" {
    const nested_merges = [_]model_module.Merge{
        .{ .left_id = 'a', .right_id = 'b', .result_id = 256 },
        .{ .left_id = 256, .right_id = 'c', .result_id = 257 },
    };
    var nested = try TestFixture.init(&nested_merges);
    defer nested.deinit();
    try expectExhaustive(&nested, &.{ 'a', 'b', 'c' }, 5);

    const repeated_merges = [_]model_module.Merge{
        .{ .left_id = 'a', .right_id = 'a', .result_id = 256 },
    };
    var repeated = try TestFixture.init(&repeated_merges);
    defer repeated.deinit();
    try expectExhaustive(&repeated, &.{ 'a', 'b', 'c' }, 5);

    var scratch: Scratch = .{};
    defer scratch.deinit(std.testing.allocator);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(std.testing.allocator);
    try run(std.testing.allocator, &repeated.model, &scratch, "aaa", &ids);
    try std.testing.expectEqualSlices(u32, &.{ 256, 'a' }, ids.items);
}

test "single-byte dense pairs and a 256-byte run terminate exactly" {
    const single_merges = [_]model_module.Merge{
        .{ .left_id = 'a', .right_id = 'b', .result_id = 256 },
    };
    var single = try TestFixture.init(&single_merges);
    defer single.deinit();
    try expectExhaustive(&single, &.{ 'a', 'b', 'c' }, 5);

    var merges: [8]model_module.Merge = undefined;
    for (&merges, 0..) |*merge, rank| {
        const piece_id: u32 = if (rank == 0) 'a' else @intCast(255 + rank);
        merge.* = .{
            .left_id = piece_id,
            .right_id = piece_id,
            .result_id = @intCast(256 + rank),
        };
    }
    var fixture = try TestFixture.init(&merges);
    defer fixture.deinit();
    const bytes: [256]u8 = @splat('a');
    var scratch: Scratch = .{};
    defer scratch.deinit(std.testing.allocator);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(std.testing.allocator);
    const algorithms = [_]Algorithm{
        .adaptive_tiny,
        .adaptive,
        .incremental,
        .incremental_flat,
        .heap,
        .heap_flat,
        .tiny_local,
        .tiny_local_mask,
    };
    for (algorithms) |algorithm| {
        scratch.algorithm = algorithm;
        ids.clearRetainingCapacity();
        try run(std.testing.allocator, &fixture.model, &scratch, &bytes, &ids);
        try std.testing.expectEqualSlices(u32, &.{263}, ids.items);
    }
}

fn expectHeapSamples(fixture: *const TestFixture, alphabet: []const u8, sample_count: usize) !void {
    // Lengths 17..48 force the heap kernel (adaptive_tiny routes >16-byte
    // inputs through runAdaptive -> runHeap); the flat-array reference in
    // expectBpe is the exhaustive minimum-rank shadow.
    var prng = std.Random.DefaultPrng.init(0x5a77c0de20261212);
    const random = prng.random();
    for (0..sample_count) |_| {
        var bytes: [48]u8 = undefined;
        const length = 17 + random.uintLessThan(usize, 32);
        for (bytes[0..length]) |*byte| {
            byte.* = alphabet[random.uintLessThan(usize, alphabet.len)];
        }
        try expectBpe(fixture, bytes[0..length]);
    }
}

fn expectKernelSamples(
    fixture: *const TestFixture,
    alphabet: []const u8,
    sample_count: usize,
    algorithms: []const Algorithm,
) !void {
    var prng = std.Random.DefaultPrng.init(0x2e4f6a8120261212);
    const random = prng.random();
    for (0..sample_count) |_| {
        var bytes: [64]u8 = undefined;
        const length = 3 + random.uintLessThan(usize, 62);
        for (bytes[0..length]) |*byte| {
            byte.* = alphabet[random.uintLessThan(usize, alphabet.len)];
        }
        for (algorithms) |algorithm| {
            try expectBpeAlgorithm(fixture, bytes[0..length], algorithm);
        }
    }
}

test "flat and tiny kernels match geometry kernels exhaustively and on randomized inputs" {
    // Explicitly interleave old and new variants. The stale-content table also
    // distinguishes an allowed dense miss (c,d) from a permanent bitmap miss:
    // after b+c merges, that same boundary must use the hash path for bc+d.
    const algorithms = [_]Algorithm{
        .incremental,
        .incremental_flat,
        .heap,
        .heap_flat,
        .tiny_local,
        .tiny_local_mask,
    };
    const stale_content = [_]model_module.Merge{
        .{ .left_id = 'b', .right_id = 'c', .result_id = 256 },
        .{ .left_id = 'a', .right_id = 'b', .result_id = 257 },
        .{ .left_id = 256, .right_id = 'd', .result_id = 258 },
        .{ .left_id = 257, .right_id = 256, .result_id = 259 },
    };
    var stale = try TestFixture.init(&stale_content);
    defer stale.deinit();
    const abcd = [_]u8{ 'a', 'b', 'c', 'd' };
    try expectExhaustiveAlgorithms(&stale, &abcd, 5, &algorithms);
    try expectKernelSamples(&stale, &abcd, 256, &algorithms);

    const disjoint = [_]model_module.Merge{
        .{ .left_id = 'a', .right_id = 'b', .result_id = 256 },
        .{ .left_id = 'c', .right_id = 'd', .result_id = 257 },
    };
    var split = try TestFixture.init(&disjoint);
    defer split.deinit();
    try expectExhaustiveAlgorithms(&split, &abcd, 5, &algorithms);
}

test "heap kernel shadows exhaustive search on stale-content and disjoint-merge tables" {
    // Review #2 counterexample A: after b+c merges at rank 0, the stale a+b
    // entry (rank 1) still references live adjacent positions whose right
    // operand content changed; the kernel must reject it (operand-id check)
    // in favor of the still-valid bc+d at rank 2. Counterexample B: merging
    // a+b must not invalidate the disjoint c+d pair. Both tables are
    // enumerated exhaustively over a four-symbol alphabet AND sampled on the
    // heap path, against the independent flat-array exhaustive reference.
    const stale_content = [_]model_module.Merge{
        .{ .left_id = 'b', .right_id = 'c', .result_id = 256 },
        .{ .left_id = 'a', .right_id = 'b', .result_id = 257 },
        .{ .left_id = 256, .right_id = 'd', .result_id = 258 },
        .{ .left_id = 257, .right_id = 256, .result_id = 259 },
    };
    var stale = try TestFixture.init(&stale_content);
    defer stale.deinit();
    const abcd = [_]u8{ 'a', 'b', 'c', 'd' };
    try expectExhaustive(&stale, &abcd, 5);
    try expectHeapSamples(&stale, &abcd, 256);

    const disjoint = [_]model_module.Merge{
        .{ .left_id = 'a', .right_id = 'b', .result_id = 256 },
        .{ .left_id = 'c', .right_id = 'd', .result_id = 257 },
    };
    var split = try TestFixture.init(&disjoint);
    defer split.deinit();
    try expectExhaustive(&split, &abcd, 5);
    try expectHeapSamples(&split, &abcd, 256);

    // Deterministic trace of counterexample A: a b c d -> a bc d (r0) ->
    // a bcd (r2); the a+b entry (r1) is stale once b is consumed and must
    // never win. Final ids: 'a', 258.
    var scratch: Scratch = .{};
    defer scratch.deinit(std.testing.allocator);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(std.testing.allocator);
    try run(std.testing.allocator, &stale.model, &scratch, "abcd", &ids);
    try std.testing.expectEqualSlices(u32, &.{ 'a', 258 }, ids.items);

    // Heap-threshold boundary: 15/16-byte inputs stay on the small path,
    // 17+ enter the heap; an equal-rank run crosses the threshold and
    // exercises the leftmost tie-break against repeated merges.
    const repeated = [_]model_module.Merge{
        .{ .left_id = 'a', .right_id = 'a', .result_id = 256 },
    };
    var repeated_fixture = try TestFixture.init(&repeated);
    defer repeated_fixture.deinit();
    for (&[_]usize{ 15, 16, 17, 18, 31, 32, 33 }) |length| {
        var bytes: [33]u8 = @splat('a');
        try expectBpe(&repeated_fixture, bytes[0..length]);
    }
}

test "tiny local kernels match reference on adversarial cutoff inputs" {
    // Exercise singleton bytes, fully mergeable chains, equal-rank ties,
    // non-ASCII initial pairs, and merges at both sides of the local cutoff.
    const algorithms = [_]Algorithm{ .tiny_local, .tiny_local_mask };
    var singleton = try TestFixture.init(&.{});
    defer singleton.deinit();
    var singleton_bytes: [64]u8 = undefined;
    for (&singleton_bytes, 0..) |*byte, index| {
        byte.* = @intCast((index * 37) % 251);
    }
    for (1..9) |length| {
        for (algorithms) |algorithm| {
            try expectBpeAlgorithm(&singleton, singleton_bytes[0..length], algorithm);
        }
    }
    for (&[_]usize{ 16, 24, 25, 64 }) |length| {
        for (algorithms) |algorithm| {
            try expectBpeAlgorithm(&singleton, singleton_bytes[0..length], algorithm);
        }
    }

    var chain_merges: [tiny_local_max]model_module.Merge = undefined;
    for (&chain_merges, 0..) |*merge, rank| {
        merge.* = .{
            .left_id = if (rank == 0) 'a' else @intCast(255 + rank),
            .right_id = @intCast('a' + rank + 1),
            .result_id = @intCast(256 + rank),
        };
    }
    var chain = try TestFixture.init(&chain_merges);
    defer chain.deinit();
    var chain_bytes: [64]u8 = undefined;
    for (&chain_bytes, 0..) |*byte, index| byte.* = @intCast('a' + index);
    for (1..27) |length| {
        for (algorithms) |algorithm| {
            try expectBpeAlgorithm(&chain, chain_bytes[0..length], algorithm);
        }
    }
    for (&[_]usize{ 32, 64 }) |length| {
        for (algorithms) |algorithm| {
            try expectBpeAlgorithm(&chain, chain_bytes[0..length], algorithm);
        }
    }

    const repeated_merges = [_]model_module.Merge{
        .{ .left_id = 'a', .right_id = 'a', .result_id = 256 },
    };
    var repeated = try TestFixture.init(&repeated_merges);
    defer repeated.deinit();
    const repeated_bytes: [64]u8 = @splat('a');
    for (1..9) |length| {
        for (algorithms) |algorithm| {
            try expectBpeAlgorithm(&repeated, repeated_bytes[0..length], algorithm);
        }
    }
    for (&[_]usize{ 16, 24, 25, 64 }) |length| {
        for (algorithms) |algorithm| {
            try expectBpeAlgorithm(&repeated, repeated_bytes[0..length], algorithm);
        }
    }

    const non_ascii_merges = [_]model_module.Merge{
        .{ .left_id = 0x80, .right_id = 0xff, .result_id = 256 },
        .{ .left_id = 256, .right_id = 'a', .result_id = 257 },
        .{ .left_id = 'a', .right_id = 'b', .result_id = 258 },
        .{ .left_id = 0x7f, .right_id = 0x80, .result_id = 259 },
    };
    var non_ascii = try TestFixture.init(&non_ascii_merges);
    defer non_ascii.deinit();
    const alphabet = [_]u8{ 0x7f, 0x80, 0xff, 'a', 'b' };
    try expectExhaustiveAlgorithms(&non_ascii, &alphabet, 4, &algorithms);

    const late_merges = [_]model_module.Merge{
        .{ .left_id = 'b', .right_id = 'c', .result_id = 256 },
    };
    var late = try TestFixture.init(&late_merges);
    defer late.deinit();
    for (&[_]usize{ 16, 23, 24, 25, 26 }) |length| {
        var bytes: [64]u8 = @splat('x');
        bytes[length - 2] = 'b';
        bytes[length - 1] = 'c';
        for (algorithms) |algorithm| {
            try expectBpeAlgorithm(&late, bytes[0..length], algorithm);
        }
    }

    var stats: Stats = .{};
    var scratch: Scratch = .{
        .algorithm = .tiny_local,
        .statistics = &stats,
    };
    defer scratch.deinit(std.testing.allocator);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(std.testing.allocator);
    try run(std.testing.allocator, &chain.model, &scratch, chain_bytes[0..4], &ids);
    try std.testing.expectEqualSlices(u32, &.{258}, ids.items);
    try std.testing.expectEqual(@as(u64, 1), stats.pre_token_count);
    try std.testing.expectEqual(@as(u64, 3), stats.merge_iteration_count);
}

test "tiny ASCII table resolves the model's actual byte ids" {
    // Swapping the ids for a and b catches accidental byte-as-id indexing.
    // The scan kernel supplies an independent execution path through the same
    // remapped dense, boundary, and merge tables.
    const merges = [_]model_module.Merge{
        .{ .left_id = 'b', .right_id = 'a', .result_id = 256 },
        .{ .left_id = 256, .right_id = 'c', .result_id = 257 },
    };
    var fixture = try TestFixture.init(&merges);
    defer fixture.deinit();
    fixture.model.byte_to_id['a'] = 'b';
    fixture.model.byte_to_id['b'] = 'a';
    const dense = @constCast(fixture.model.dense_pair_rank);
    const boundary = @constCast(fixture.model.boundary_bitmap);
    @memset(dense.ranks[0..], no_rank);
    @memset(boundary.words[0..], 0);
    dense.ranks[@as(usize, 'a') * 256 + 'b'] = 0;
    boundary.set('a', 'b');
    boundary.set('b', 'c');

    const algorithms = [_]Algorithm{
        .scan,
        .tiny_local,
        .tiny_local_mask,
    };
    var scratch: Scratch = .{};
    defer scratch.deinit(std.testing.allocator);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(std.testing.allocator);
    for (algorithms) |algorithm| {
        scratch.algorithm = algorithm;
        ids.clearRetainingCapacity();
        try run(std.testing.allocator, &fixture.model, &scratch, "abc", &ids);
        try std.testing.expectEqualSlices(u32, &.{257}, ids.items);
        ids.clearRetainingCapacity();
        try run(std.testing.allocator, &fixture.model, &scratch, "ba", &ids);
        try std.testing.expectEqualSlices(u32, &.{ 'a', 'b' }, ids.items);
    }
}
