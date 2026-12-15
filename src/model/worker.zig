const std = @import("std");
const builtin = @import("builtin");
const model_module = @import("model.zig");
const scanner = @import("../encode/scanner.zig");
const added = @import("../encode/added.zig");
const bpe = @import("../encode/bpe.zig");
const bpe_proposal = @import("../encode/bpe_proposal.zig");
const encode_pipeline = @import("../encode/encode.zig");
const decode_pipeline = @import("../decode/decode.zig");
const compiler = @import("../compiler/compile.zig");
const pool_module = @import("../threading/pool.zig");
const parallel = @import("../encode/parallel.zig");
const pair_rank_module = @import("index.zig");
const root = @import("root");

/// Standalone diagnostic roots can publish `zztok_enable_cache_stats = true`.
/// Tests also collect counters; ordinary library and executable roots compile
/// both the counter traffic and its storage out of the cache hot path.
pub const enable_cache_stats = builtin.is_test or
    (@hasDecl(root, "zztok_enable_cache_stats") and root.zztok_enable_cache_stats);

pub const Backend = enum {
    auto,
    scalar,
    neon,
};

pub const BpeKernel = bpe_proposal.Kernel;
pub const PairCheck = bpe_proposal.PairCheck;

pub const P5PairLookup = enum {
    auto,
    generic,
    packed18,
    packed18_qwen,
};

pub const P5DispatchStats = struct {
    pair_plan_selections: u64 = 0,
    sparse_rank_calls: u64 = 0,
};

pub const WorkerOptions = struct {
    /// Pre-token cache size in bytes (0 = no cache allocation). One entry is
    /// `cache_entry_bytes` = 64 B (one cache line, comptime-asserted), so the
    /// value must be a multiple of that. Default 8 MiB/worker = 131072 entries.
    cache_bytes: usize = 8 * 1024 * 1024,
    backend: Backend = .auto,
    /// One retains the original direct path. Higher counts own a persistent
    /// caller-participating pool; zero and excessive counts are unsupported.
    thread_count: usize = 1,
    /// Zero disables retained decode scratch: decoding keeps the independent 16 KiB
    /// stack allowance, then immediately uses the two-pass fallback without heap staging.
    /// Zero does not mean unlimited retention. Positive values retain bounded staging and
    /// restart with two-pass decoding on exhaustion. Crossing the ceiling can cost more
    /// than 2x execution time at unfavorable boundaries, so retention is opt-in for
    /// workloads that measure a benefit.
    decode_scratch_bytes_max: usize = 0,
    /// Null resolves ZZTOK_BPE_KERNEL once per worker, defaulting to ranked.
    bpe_kernel: ?BpeKernel = null,
    /// Null resolves ZZTOK_PAIR_CHECK once per worker, defaulting to reencode.
    pair_check: ?PairCheck = null,
    /// Zero performs exact pair reencoding without a table. Positive capacities
    /// must be powers of two and apply only when pair checking is cached.
    pair_cache_capacity: usize = bpe_proposal.pair_cache_capacity_default,
    /// P5 variants remain opt-in until their qualification is recorded.
    p5_pair_lookup: P5PairLookup = .auto,
};

pub const EncodeError = error{
    OutOfMemory,
    SpaceLeft,
    InvalidUtf8,
    Unsupported,
};

pub const cache_key_bytes_max: usize = 16;
pub const cache_id_count_max: usize = 8;

const cache_entry_alignment = 64;

const CacheEntry = struct {
    ids: [cache_id_count_max]u32 = @splat(0),
    key: [cache_key_bytes_max]u8 = @splat(0),
    hash: u64 = 0,
    key_len: u8 = 0,
    id_len: u8 = 0,
    occupied: bool = false,
};

/// Bytes per pretoken-cache entry. `WorkerOptions.cache_bytes` is converted to
/// entries with this divisor and must be a multiple of it.
pub const cache_entry_bytes: usize = @sizeOf(CacheEntry);

// One probe touches exactly one cache line, and storage is bounded at init.
comptime {
    std.debug.assert(@sizeOf(CacheEntry) == cache_entry_alignment);
    std.debug.assert(cache_entry_bytes == 64);
}

/// Optional counters are collected only by the benchmark's diagnostic passes.
/// Production encodes leave the pointer null, so instrumentation adds no writes.
pub const CacheStats = struct {
    lookups: u64 = 0,
    lookup_bytes: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    hit_bytes: u64 = 0,
    hit_ids: u64 = 0,
    insertions: u64 = 0,
    inserted_bytes: u64 = 0,
    replacements: u64 = 0,
    // Bounds are 1-2, 3-4, 5-8, 9-16, and 17+ pretoken bytes.
    length_histogram: [5]u64 = @splat(0),
    hash_reuses: u64 = 0,
    /// Pair probes reuse the proposal kernel's existing diagnostic counters.
    pair: bpe_proposal.Stats = .{},
};

/// A direct-mapped cache owns one fixed-size table. Keys longer than 16 bytes
/// and results longer than eight ids bypass it, so novel input cannot grow the
/// cache beyond its initialized capacity. Replacement is deterministic newest-
/// wins, and a hit is copied to output before the next lookup can replace it.
pub const PieceCache = struct {
    allocator: std.mem.Allocator,
    entries: []align(cache_entry_alignment) CacheEntry,
    stats: if (enable_cache_stats) ?*CacheStats else void =
        if (enable_cache_stats) null else {},
    pending_hash: u64 = 0,
    pending_key_address: ?[*]const u8 = null,
    pending_key_len: usize = 0,

    pub fn init(allocator: std.mem.Allocator, capacity: usize) !PieceCache {
        std.debug.assert(capacity > 0);
        const entries = try allocator.alignedAlloc(
            CacheEntry,
            .fromByteUnits(cache_entry_alignment),
            capacity,
        );
        std.debug.assert(@intFromPtr(entries.ptr) % cache_entry_alignment == 0);
        @memset(entries, .{});
        return .{
            .allocator = allocator,
            .entries = entries,
        };
    }

    pub fn deinit(self: *PieceCache) void {
        self.allocator.free(self.entries);
        self.* = undefined;
    }

    fn reset(self: *PieceCache) void {
        @memset(self.entries, .{});
        self.pending_key_address = null;
    }

    pub fn get(self: *PieceCache, key: []const u8) ?[]const u32 {
        if (comptime enable_cache_stats) {
            if (self.stats) |stats| {
                stats.lookups += 1;
                stats.lookup_bytes += key.len;
                const length_bucket: usize = if (key.len <= 2)
                    0
                else if (key.len <= 4)
                    1
                else if (key.len <= 8)
                    2
                else if (key.len <= 16)
                    3
                else
                    4;
                stats.length_histogram[length_bucket] += 1;
            }
        }
        if (key.len > cache_key_bytes_max) {
            self.pending_key_address = null;
            if (comptime enable_cache_stats) {
                if (self.stats) |stats| stats.misses += 1;
            }
            return null;
        }
        const hash = hashPreToken(key);
        const entry = &self.entries[cacheIndex(hash, self.entries.len)];
        const found = found: {
            if (!entry.occupied) break :found false;
            if (entry.hash != hash) break :found false;
            if (entry.key_len != key.len) break :found false;
            break :found std.mem.eql(u8, entry.key[0..entry.key_len], key);
        };
        if (comptime enable_cache_stats) {
            if (self.stats) |stats| {
                if (found) {
                    stats.hits += 1;
                    stats.hit_bytes += key.len;
                    stats.hit_ids += entry.id_len;
                } else {
                    stats.misses += 1;
                }
            }
        }
        // The hash selects a slot only; exact bytes prove a cache hit. A miss
        // lends its hash to the immediately following put; no bytes are owned
        // or retained by this transient pointer.
        if (found) {
            self.pending_key_address = null;
            return entry.ids[0..entry.id_len];
        }
        self.pending_hash = hash;
        self.pending_key_address = key.ptr;
        self.pending_key_len = key.len;
        return null;
    }

    pub fn put(self: *PieceCache, key: []const u8, ids: []const u32) !void {
        if (key.len > cache_key_bytes_max) {
            self.pending_key_address = null;
            return;
        }
        if (ids.len > cache_id_count_max) {
            self.pending_key_address = null;
            return;
        }
        var hash: u64 = undefined;
        if (self.pending_key_address) |address| {
            if (address == key.ptr) {
                if (self.pending_key_len == key.len) {
                    hash = self.pending_hash;
                    if (comptime enable_cache_stats) {
                        if (self.stats) |stats| stats.hash_reuses += 1;
                    }
                } else {
                    hash = hashPreToken(key);
                }
            } else {
                hash = hashPreToken(key);
            }
        } else {
            hash = hashPreToken(key);
        }
        self.pending_key_address = null;
        const entry = &self.entries[cacheIndex(hash, self.entries.len)];
        if (comptime enable_cache_stats) {
            if (self.stats) |stats| {
                stats.insertions += 1;
                stats.inserted_bytes += key.len;
                if (entry.occupied) stats.replacements += 1;
            }
        }
        // Publish occupancy last; a failed or interrupted fill is never a hit.
        entry.occupied = false;
        entry.hash = hash;
        entry.key_len = @intCast(key.len);
        entry.id_len = @intCast(ids.len);
        @memcpy(entry.key[0..key.len], key);
        @memcpy(entry.ids[0..ids.len], ids);
        entry.occupied = true;
    }
};

fn hashPreToken(bytes: []const u8) u64 {
    var hash: u64 = 0xcbf29ce484222325;
    for (bytes) |byte| {
        hash ^= byte;
        hash *%= 0x100000001b3;
    }
    return hash;
}

fn cacheIndex(hash: u64, capacity: usize) usize {
    std.debug.assert(capacity > 0);
    const wide_capacity: u64 = @intCast(capacity);
    if ((capacity & (capacity - 1)) == 0) {
        return @intCast(hash & (wide_capacity - 1));
    }
    return @intCast(hash % wide_capacity);
}

pub const thread_count_max: usize = 64;
pub const BatchText = parallel.BatchText;
pub const InitError = error{Unsupported} || std.mem.Allocator.Error || std.Thread.SpawnError;

const EnvironmentLookup = *const fn (name: [*:0]const u8) callconv(.c) ?[*:0]const u8;
var environment_lookup: ?EnvironmentLookup = null;

/// C and executable adapters install process-environment lookup explicitly.
/// Keeping it out of the core Worker preserves standalone Zig users that do
/// not link libc; explicit WorkerOptions always take precedence either way.
pub fn useProcessEnvironment() void {
    if (!builtin.link_libc) return;
    environment_lookup = std.c.getenv;
}

fn environmentValue(comptime name: [*:0]const u8) ?[]const u8 {
    const lookup = environment_lookup orelse return null;
    const value = lookup(name) orelse return null;
    return std.mem.span(value);
}

fn resolveBpeKernel(configured: ?BpeKernel) InitError!BpeKernel {
    if (configured) |kernel| return kernel;
    const value = environmentValue("ZZTOK_BPE_KERNEL") orelse return .ranked;
    if (std.mem.eql(u8, value, "ranked")) return .ranked;
    if (std.mem.eql(u8, value, "propose")) return .propose;
    return error.Unsupported;
}

fn resolvePairCheck(configured: ?PairCheck) InitError!PairCheck {
    if (configured) |check| return check;
    const value = environmentValue("ZZTOK_PAIR_CHECK") orelse return .reencode;
    if (std.mem.eql(u8, value, "reencode")) return .reencode;
    if (std.mem.eql(u8, value, "cached")) return .cached;
    return error.Unsupported;
}

const packed_id_count_max: u32 = 1 << 18;
const qwen_merge_count: usize = 247_587;

fn packedModelIdsFit(model: *const model_module.Model) bool {
    if (model.vocab_len > packed_id_count_max) return false;
    if (model.merges.len > pair_rank_module.packed_rank_count_max) return false;
    for (model.byte_to_id) |id| {
        if (id >= packed_id_count_max) return false;
    }
    for (model.merges) |merge| {
        if (merge.left_id >= packed_id_count_max) return false;
        if (merge.right_id >= packed_id_count_max) return false;
        if (merge.result_id >= packed_id_count_max) return false;
    }
    return true;
}

fn packedPlanForCapacity(
    model: *const model_module.Model,
) InitError!pair_rank_module.PairLookupPlan {
    if (!packedModelIdsFit(model)) return error.Unsupported;
    if (model.pair_rank.supportsPackedLayout(pair_rank_module.packed_18_qwen_524288)) {
        return .packed18_qwen;
    }
    if (model.pair_rank.supportsPackedLayout(pair_rank_module.packed_18_llama_1048576)) {
        return .packed18_llama;
    }
    if (model.pair_rank.supportsPackedLayout(pair_rank_module.packed_18_gpt2_131072)) {
        return .packed18_gpt2;
    }
    if (model.pair_rank.supportsPackedLayout(
        pair_rank_module.packed_18_deepseek_v4_262144,
    )) {
        return .packed18_deepseek_v4;
    }
    return error.Unsupported;
}

fn resolvePairLookupPlan(
    model: *const model_module.Model,
    configured: P5PairLookup,
) InitError!pair_rank_module.PairLookupPlan {
    switch (configured) {
        .auto, .generic => return .generic,
        .packed18 => return packedPlanForCapacity(model),
        .packed18_qwen => {
            if (model.merges.len != qwen_merge_count) return error.Unsupported;
            if (!packedModelIdsFit(model)) return error.Unsupported;
            if (!model.pair_rank.supportsPackedLayout(
                pair_rank_module.packed_18_qwen_524288,
            )) {
                return error.Unsupported;
            }
            return .packed18_qwen;
        },
    }
}

const ParallelLane = struct {
    worker: Worker,
    /// Ordered intra-text ranges. Whole-text batches instead accumulate in
    /// worker.ids_scratch and skip this intermediate destination.
    ids: std.ArrayList(u32),

    fn init(
        model: *const model_module.Model,
        cache_bytes: usize,
        pair_plan: pair_rank_module.PairLookupPlan,
    ) !ParallelLane {
        // A full serial worker preserves normalization, added tokens,
        // certification, and caching for whole-text batch jobs. The page
        // allocator is explicitly thread-safe, so concurrent ArrayList growth
        // on distinct lane workers shares no unsafe allocator metadata.
        var lane_worker = try Worker.initWithAllocator(
            model,
            std.heap.page_allocator,
            .{ .cache_bytes = cache_bytes },
        );
        errdefer lane_worker.deinit();
        lane_worker.pair_plan = pair_plan;
        lane_worker.bpe_scratch.pair_plan = pair_plan;
        return .{
            .worker = lane_worker,
            .ids = .empty,
        };
    }

    fn deinit(self: *ParallelLane) void {
        self.ids.deinit(self.worker.gpa);
        self.worker.deinit();
        self.* = undefined;
    }
};

pub const ParallelState = struct {
    pool: pool_module.Pool,
    lanes: []ParallelLane,
    pieces: std.ArrayList(parallel.Piece),
    jobs: std.ArrayList(parallel.Job),
    jobs_per_thread: usize,
    min_bytes: usize,

    fn create(
        allocator: std.mem.Allocator,
        model: *const model_module.Model,
        thread_count: usize,
        cache_bytes: usize,
        pair_plan: pair_rank_module.PairLookupPlan,
    ) !*ParallelState {
        std.debug.assert(thread_count >= 2);
        std.debug.assert(thread_count <= thread_count_max);
        const self = try allocator.create(ParallelState);
        errdefer allocator.destroy(self);
        self.* = .{
            .pool = .empty,
            .lanes = &.{},
            .pieces = .empty,
            .jobs = .empty,
            .jobs_per_thread = parallel.jobs_per_thread_default,
            .min_bytes = parallel.min_input_bytes,
        };
        errdefer self.pieces.deinit(allocator);
        errdefer self.jobs.deinit(allocator);
        try self.pool.init(allocator, thread_count);
        errdefer self.pool.deinit();

        self.lanes = try std.heap.page_allocator.alloc(ParallelLane, thread_count);
        var initialized_count: usize = 0;
        errdefer {
            for (self.lanes[0..initialized_count]) |*lane| lane.deinit();
            std.heap.page_allocator.free(self.lanes);
            self.lanes = &.{};
        }
        for (self.lanes) |*lane| {
            lane.* = try ParallelLane.init(
                model,
                cache_bytes,
                pair_plan,
            );
            initialized_count += 1;
        }
        return self;
    }

    fn deinit(self: *ParallelState, allocator: std.mem.Allocator) void {
        self.pool.deinit();
        for (self.lanes) |*lane| lane.deinit();
        std.heap.page_allocator.free(self.lanes);
        self.jobs.deinit(allocator);
        self.pieces.deinit(allocator);
        self.* = undefined;
    }
};

pub const Worker = struct {
    model: *const model_module.Model,
    gpa: std.mem.Allocator,
    backend: Backend,
    normalization_arena: std.heap.ArenaAllocator,
    normalized: std.ArrayList(u8),
    splits: std.ArrayList(scanner.Split),
    added_matcher: added.Matcher,
    added_events: std.ArrayList(added.Event),
    ids_scratch: std.ArrayList(u32),
    batch_ids_scratch: std.ArrayList(u32),
    decode_scratch: decode_pipeline.Scratch,
    bpe_scratch: bpe.Scratch,
    proposal: ?bpe_proposal.Proposal = null,
    proposal_scratch: bpe_proposal.Scratch = .{},
    bpe_kernel: BpeKernel = .ranked,
    pair_check: PairCheck = .reencode,
    pair_plan: pair_rank_module.PairLookupPlan = .generic,
    cache: ?PieceCache,
    /// Exact one-byte vocabulary ids avoid hashing and BPE setup in the encoder.
    single_byte_ids: [256]u32,
    /// Force-off switch for the literal matcher's first-byte candidate search.
    use_added_first_byte_skip: bool = true,
    /// Force-off switch for the allocation-free NFC identity proof.
    use_nfc_identity_check: bool = true,
    /// Force-off switch for localizing full NFC to independent input segments.
    use_nfc_islands: bool = true,
    /// Null is the zero-synchronization serial configuration.
    parallel_state: ?*ParallelState = null,
    /// Public operations hold this across preparation, execution, assembly, and
    /// caller-output publication. Destruction waits for an entered operation;
    /// callers must not start new operations after destruction begins.
    lifecycle_mutex: std.Io.Mutex = .init,

    pub const SliceOutcome = encode_pipeline.SliceOutcome;
    pub const SliceOutcome2 = decode_pipeline.SliceOutcome;

    pub fn init(model: *const model_module.Model, options: WorkerOptions) !Worker {
        return initWithAllocator(model, model.allocator, options);
    }

    /// Allocator injection keeps the frozen public init signature while
    /// allowing the steady-state allocation gate to instrument every call.
    pub fn initWithAllocator(
        model: *const model_module.Model,
        allocator: std.mem.Allocator,
        options: WorkerOptions,
    ) InitError!Worker {
        const bpe_kernel = try resolveBpeKernel(options.bpe_kernel);
        const pair_check = try resolvePairCheck(options.pair_check);
        if (options.pair_cache_capacity > 0) {
            if (!std.math.isPowerOfTwo(options.pair_cache_capacity)) {
                return error.Unsupported;
            }
        }
        const pair_plan = try resolvePairLookupPlan(model, options.p5_pair_lookup);
        const backend: Backend = switch (options.backend) {
            .auto, .scalar => .scalar,
            .neon => return error.Unsupported,
        };
        var self: Worker = construct: {
            var cache: ?PieceCache = null;
            if (options.cache_bytes > 0) {
                if (options.cache_bytes % cache_entry_bytes != 0) return error.Unsupported;
                cache = try PieceCache.init(allocator, options.cache_bytes / cache_entry_bytes);
            }
            errdefer if (cache) |*initialized_cache| initialized_cache.deinit();
            const added_matcher = try added.Matcher.init(allocator, model.added);
            var single_byte_ids: [256]u32 = @splat(std.math.maxInt(u32));
            if (!model.ignore_merges) {
                for (0..single_byte_ids.len) |byte_index| {
                    const byte = [1]u8{@intCast(byte_index)};
                    single_byte_ids[byte_index] =
                        model.bytes_to_id.get(&byte) orelse std.math.maxInt(u32);
                }
            }
            break :construct .{
                .model = model,
                .gpa = allocator,
                .backend = backend,
                .normalization_arena = std.heap.ArenaAllocator.init(allocator),
                .normalized = .empty,
                .splits = .empty,
                .added_matcher = added_matcher,
                .added_events = .empty,
                .ids_scratch = .empty,
                .batch_ids_scratch = .empty,
                .decode_scratch = .init(allocator, options.decode_scratch_bytes_max),
                .bpe_scratch = .{},
                .cache = cache,
                .single_byte_ids = single_byte_ids,
            };
        };
        errdefer self.deinit();
        self.bpe_kernel = bpe_kernel;
        self.pair_check = pair_check;
        self.pair_plan = pair_plan;
        self.bpe_scratch.pair_plan = pair_plan;
        if (bpe_kernel == .propose) {
            if (try bpe_proposal.Proposal.build(allocator, model)) |proposal| {
                self.proposal = proposal;
                if (pair_check == .cached) {
                    if (options.pair_cache_capacity > 0) {
                        try self.proposal_scratch.initCache(
                            allocator,
                            options.pair_cache_capacity,
                        );
                    }
                }
            }
        }
        try self.setThreads(options.thread_count);
        return self;
    }

    pub fn deinit(self: *Worker) void {
        self.lockLifecycle();
        if (self.parallel_state) |state| {
            state.deinit(self.gpa);
            self.gpa.destroy(state);
        }
        if (self.cache) |*cache| cache.deinit();
        self.added_matcher.deinit(self.gpa);
        if (self.proposal) |*proposal| proposal.deinit();
        self.proposal_scratch.deinit(self.gpa);
        self.bpe_scratch.deinit(self.gpa);
        self.batch_ids_scratch.deinit(self.gpa);
        self.ids_scratch.deinit(self.gpa);
        self.decode_scratch.deinit();
        self.added_events.deinit(self.gpa);
        self.splits.deinit(self.gpa);
        self.normalized.deinit(self.normalization_arena.allocator());
        self.normalization_arena.deinit();
        self.unlockLifecycle();
        self.* = undefined;
    }

    /// Instrumented roots opt in explicitly; reset preserves the diagnostic
    /// sinks across cache clears. Non-instrumented roots accept only null.
    pub fn setCacheStats(self: *Worker, stats: ?*CacheStats) void {
        self.lockLifecycle();
        defer self.unlockLifecycle();
        if (comptime enable_cache_stats) {
            if (self.cache) |*cache| cache.stats = stats;
            self.proposal_scratch.statistics =
                if (stats) |measurements| &measurements.pair else null;
        } else {
            std.debug.assert(stats == null);
        }
    }

    pub fn reset(self: *Worker) void {
        self.lockLifecycle();
        defer self.unlockLifecycle();
        if (self.parallel_state) |state| {
            state.pool.wait();
            for (state.lanes) |*lane| {
                lane.worker.reset();
                lane.ids.clearRetainingCapacity();
            }
            state.pieces.clearRetainingCapacity();
            state.jobs.clearRetainingCapacity();
        }
        if (self.cache) |*cache| cache.reset();
        self.proposal_scratch.clearPairCache();
        if (!self.normalization_arena.reset(.retain_capacity)) {
            const released = self.normalization_arena.reset(.free_all);
            std.debug.assert(released);
        }
        self.normalized = .empty;
        self.splits.clearRetainingCapacity();
        self.added_events.clearRetainingCapacity();
        self.batch_ids_scratch.clearRetainingCapacity();
        self.ids_scratch.clearRetainingCapacity();
        self.decode_scratch.reset();
        self.bpe_scratch.head = std.math.maxInt(u32);
        self.bpe_scratch.live_count = 0;
    }

    pub fn encodeSlice(self: *Worker, text: []const u8, out: []u32) !SliceOutcome {
        self.lockLifecycle();
        defer self.unlockLifecycle();
        if (self.parallel_state) |state| {
            if (text.len >= state.min_bytes) {
                if (try parallel.encodeIntoScratch(self, text)) |required| {
                    if (required > out.len) return .{ .space_left = required };
                    @memcpy(out[0..required], self.ids_scratch.items);
                    return .{ .ok = required };
                }
            }
        }
        return encode_pipeline.encodeSlice(self, text, out, true);
    }

    pub fn encodeAppend(
        self: *Worker,
        text: []const u8,
        out: *std.ArrayList(u32),
    ) !void {
        self.lockLifecycle();
        defer self.unlockLifecycle();
        if (self.parallel_state) |state| {
            if (text.len >= state.min_bytes) {
                if (try parallel.encodeIntoScratch(self, text)) |required| {
                    std.debug.assert(required == self.ids_scratch.items.len);
                    try out.appendSlice(self.gpa, self.ids_scratch.items);
                    return;
                }
            }
        }
        return encode_pipeline.encodeAppend(self, text, out, true);
    }

    pub fn encodeBatchSlice(
        self: *Worker,
        texts: []const BatchText,
        out: []u32,
    ) !SliceOutcome {
        self.lockLifecycle();
        defer self.unlockLifecycle();
        self.batch_ids_scratch.clearRetainingCapacity();
        if (self.parallel_state != null and texts.len >= 2) {
            const required = try parallel.encodeBatchIntoScratch(self, texts);
            if (required > out.len) return .{ .space_left = required };
            @memcpy(out[0..required], self.batch_ids_scratch.items);
            return .{ .ok = required };
        }

        // Tiny batches bypass both fan-out and intra-text range parallelism.
        for (texts) |text| {
            try encode_pipeline.encodeAppend(
                self,
                parallel.batchTextBytes(text),
                &self.batch_ids_scratch,
                true,
            );
        }
        const required = self.batch_ids_scratch.items.len;
        if (required > out.len) return .{ .space_left = required };
        @memcpy(out[0..required], self.batch_ids_scratch.items);
        return .{ .ok = required };
    }

    pub fn count(self: *Worker, text: []const u8) !usize {
        self.lockLifecycle();
        defer self.unlockLifecycle();
        if (self.parallel_state) |state| {
            if (text.len >= state.min_bytes) {
                if (try parallel.encodeIntoScratch(self, text)) |required| return required;
            }
        }
        return encode_pipeline.count(self, text, true);
    }

    pub fn setThreads(self: *Worker, thread_count: usize) !void {
        self.lockLifecycle();
        defer self.unlockLifecycle();
        if (thread_count == 0 or thread_count > thread_count_max) {
            return error.Unsupported;
        }
        const current_count: usize = if (self.parallel_state) |state|
            state.pool.threadCount()
        else
            1;
        if (thread_count == current_count) return;
        if (thread_count == 1) {
            if (self.parallel_state) |state| {
                state.deinit(self.gpa);
                self.gpa.destroy(state);
                self.parallel_state = null;
            }
            return;
        }

        const cache_bytes: usize = if (self.cache) |cache| cache.entries.len * cache_entry_bytes else 0;
        const replacement = try ParallelState.create(
            self.gpa,
            self.model,
            thread_count,
            cache_bytes,
            self.pair_plan,
        );
        if (self.parallel_state) |state| {
            state.deinit(self.gpa);
            self.gpa.destroy(state);
        }
        self.parallel_state = replacement;
    }

    pub fn decodeSlice(
        self: *Worker,
        ids: []const u32,
        out: []u8,
    ) !SliceOutcome2 {
        self.lockLifecycle();
        defer self.unlockLifecycle();
        return decode_pipeline.decodeSliceScratch(
            self.model,
            ids,
            out,
            &self.decode_scratch,
        );
    }

    fn lockLifecycle(self: *Worker) void {
        std.Io.Threaded.mutexLockUncancelable(&self.lifecycle_mutex);
    }

    fn unlockLifecycle(self: *Worker) void {
        std.Io.Threaded.mutexUnlock(&self.lifecycle_mutex);
    }
};

const CountingAllocator = struct {
    child: std.mem.Allocator,
    calls: usize = 0,
    fail_after: ?usize = null,

    fn allocator(self: *CountingAllocator) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &vtable };
    }

    const vtable: std.mem.Allocator.VTable = .{
        .alloc = alloc,
        .resize = resize,
        .remap = remap,
        .free = free,
    };

    fn fromPointer(pointer: *anyopaque) *CountingAllocator {
        return @ptrCast(@alignCast(pointer));
    }

    fn alloc(
        pointer: *anyopaque,
        len: usize,
        alignment: std.mem.Alignment,
        return_address: usize,
    ) ?[*]u8 {
        const self = fromPointer(pointer);
        self.calls += 1;
        if (self.fail_after) |limit| {
            if (self.calls > limit) return null;
        }
        return self.child.rawAlloc(len, alignment, return_address);
    }

    fn resize(
        pointer: *anyopaque,
        memory: []u8,
        alignment: std.mem.Alignment,
        new_len: usize,
        return_address: usize,
    ) bool {
        const self = fromPointer(pointer);
        self.calls += 1;
        if (self.fail_after) |limit| {
            if (self.calls > limit) return false;
        }
        return self.child.rawResize(memory, alignment, new_len, return_address);
    }

    fn remap(
        pointer: *anyopaque,
        memory: []u8,
        alignment: std.mem.Alignment,
        new_len: usize,
        return_address: usize,
    ) ?[*]u8 {
        const self = fromPointer(pointer);
        self.calls += 1;
        if (self.fail_after) |limit| {
            if (self.calls > limit) return null;
        }
        return self.child.rawRemap(memory, alignment, new_len, return_address);
    }

    fn free(
        pointer: *anyopaque,
        memory: []u8,
        alignment: std.mem.Alignment,
        return_address: usize,
    ) void {
        const self = fromPointer(pointer);
        self.calls += 1;
        self.child.rawFree(memory, alignment, return_address);
    }
};

test "E4 worker proposal switch preserves ranked ids and default control" {
    const merges = [_]model_module.Merge{
        .{ .left_id = 'b', .right_id = 'c', .result_id = 256 },
        .{ .left_id = 'a', .right_id = 'b', .result_id = 257 },
    };
    const model = try createTestModel(std.testing.allocator, &merges, &.{});
    defer model.deinit();
    var control = try Worker.init(model, .{
        .cache_bytes = 0,
        .bpe_kernel = .ranked,
    });
    defer control.deinit();
    try std.testing.expect(control.proposal == null);
    try expectEncodeIds(&control, "abc", &.{ 'a', 256 });

    var proposed = try Worker.init(model, .{
        .cache_bytes = 0,
        .bpe_kernel = .propose,
        .pair_check = .cached,
    });
    defer proposed.deinit();
    try std.testing.expect(proposed.proposal != null);
    try expectEncodeIds(&proposed, "abc", &.{ 'a', 256 });
    proposed.reset();
    try expectEncodeIds(&proposed, "abc", &.{ 'a', 256 });
}

fn testVocabString(pool: []const u8, offsets: []const u32, id: u32) []const u8 {
    return pool[offsets[id]..offsets[id + 1]];
}

fn createTestModel(
    allocator: std.mem.Allocator,
    merges: []const model_module.Merge,
    added_tokens: []const model_module.AddedToken,
) !*model_module.Model {
    var pool: std.ArrayList(u8) = .empty;
    defer pool.deinit(allocator);
    var offsets: std.ArrayList(u32) = .empty;
    defer offsets.deinit(allocator);
    var byte_to_id: [256]u32 = undefined;
    for (0..256) |byte| {
        byte_to_id[byte] = @intCast(byte);
        try offsets.append(allocator, @intCast(pool.items.len));
        try pool.append(allocator, @intCast(byte));
    }
    try offsets.append(allocator, @intCast(pool.items.len));
    for (merges) |merge| {
        const left = testVocabString(pool.items, offsets.items, merge.left_id);
        const right = testVocabString(pool.items, offsets.items, merge.right_id);
        try std.testing.expectEqual(
            @as(u32, @intCast(offsets.items.len - 1)),
            merge.result_id,
        );
        try pool.appendSlice(allocator, left);
        try pool.appendSlice(allocator, right);
        try offsets.append(allocator, @intCast(pool.items.len));
    }

    const owned_pool = try allocator.dupe(u8, pool.items);
    errdefer allocator.free(owned_pool);
    const owned_offsets = try allocator.dupe(u32, offsets.items);
    errdefer allocator.free(owned_offsets);
    const owned_merges = try allocator.dupe(model_module.Merge, merges);
    errdefer allocator.free(owned_merges);
    const owned_added = try allocator.alloc(model_module.AddedToken, added_tokens.len);
    var added_init_count: usize = 0;
    errdefer {
        for (owned_added[0..added_init_count]) |token| allocator.free(token.content);
        allocator.free(owned_added);
    }
    for (added_tokens, 0..) |token, index| {
        owned_added[index] = .{
            .id = token.id,
            .content = try allocator.dupe(u8, token.content),
            .special = token.special,
        };
        added_init_count += 1;
    }

    return model_module.Model.createOwned(allocator, .{
        .vocab_strings = owned_pool,
        .vocab_offsets = owned_offsets,
        .merges = owned_merges,
        .byte_to_id = byte_to_id,
        .added = owned_added,
        .unicode_version = model_module.default_unicode_version,
    });
}

fn expectEncodeIds(worker: *Worker, text: []const u8, expected: []const u32) !void {
    var output: [128]u32 = undefined;
    const outcome = try worker.encodeSlice(text, &output);
    switch (outcome) {
        .space_left => return error.TestUnexpectedResult,
        .ok => |count| try std.testing.expectEqualSlices(u32, expected, output[0..count]),
    }
    try std.testing.expectEqual(expected.len, try worker.count(text));
}

fn expectParallelShortBuffer(
    serial: *Worker,
    threaded: *Worker,
    text: []const u8,
    expected_count: usize,
) !void {
    if (expected_count == 0) return;
    const capacity = @min(expected_count - 1, 2);
    var expected_output: [2]u32 = @splat(0xdeadbeef);
    var actual_output: [2]u32 = @splat(0xdeadbeef);
    const expected_required = switch (try serial.encodeSlice(
        text,
        expected_output[0..capacity],
    )) {
        .ok => return error.TestUnexpectedResult,
        .space_left => |required| required,
    };
    const actual_required = switch (try threaded.encodeSlice(
        text,
        actual_output[0..capacity],
    )) {
        .ok => return error.TestUnexpectedResult,
        .space_left => |required| required,
    };
    try std.testing.expectEqual(expected_required, actual_required);
    try std.testing.expectEqualSlices(u32, &expected_output, &actual_output);
    for (actual_output) |value| try std.testing.expectEqual(@as(u32, 0xdeadbeef), value);
}

fn expectParallelBatchMatches(
    serial: *Worker,
    threaded: *Worker,
    texts: []const BatchText,
    expected_ids: *std.ArrayList(u32),
    actual_ids: *std.ArrayList(u32),
) !void {
    expected_ids.clearRetainingCapacity();
    for (texts) |text| {
        try encode_pipeline.encodeAppend(
            serial,
            parallel.batchTextBytes(text),
            expected_ids,
            true,
        );
    }
    try actual_ids.resize(std.testing.allocator, expected_ids.items.len);
    @memset(actual_ids.items, 0xdeadbeef);
    switch (try threaded.encodeBatchSlice(texts, actual_ids.items)) {
        .ok => |written| try std.testing.expectEqual(expected_ids.items.len, written),
        .space_left => return error.TestUnexpectedResult,
    }
    try std.testing.expectEqualSlices(u32, expected_ids.items, actual_ids.items);

    if (expected_ids.items.len == 0) return;
    @memset(actual_ids.items, 0xdeadbeef);
    switch (try threaded.encodeBatchSlice(
        texts,
        actual_ids.items[0 .. expected_ids.items.len - 1],
    )) {
        .ok => return error.TestUnexpectedResult,
        .space_left => |required| {
            try std.testing.expectEqual(expected_ids.items.len, required);
        },
    }
    for (actual_ids.items) |id| {
        try std.testing.expectEqual(@as(u32, 0xdeadbeef), id);
    }
}

fn expectParallelEncode(
    serial: *Worker,
    threaded: *Worker,
    text: []const u8,
    expected_ids: *std.ArrayList(u32),
    actual_ids: *std.ArrayList(u32),
) !void {
    expected_ids.clearRetainingCapacity();
    actual_ids.clearRetainingCapacity();
    try serial.encodeAppend(text, expected_ids);
    try threaded.encodeAppend(text, actual_ids);
    try std.testing.expectEqualSlices(u32, expected_ids.items, actual_ids.items);
    try std.testing.expectEqual(expected_ids.items.len, try threaded.count(text));
    try expectParallelShortBuffer(serial, threaded, text, expected_ids.items.len);
}

test "parallel encode differential covers adversarial inputs and random boundaries" {
    // Complete ID streams, counts, short-buffer requirements, and output
    // atomicity are compared at every width. Non-ASCII cases must take the
    // serial fallback, while ASCII jobs cross added and grammar boundaries.
    const merges = [_]model_module.Merge{
        .{ .left_id = 'a', .right_id = 'b', .result_id = 256 },
        .{ .left_id = 256, .right_id = 'c', .result_id = 257 },
        .{ .left_id = ' ', .right_id = 't', .result_id = 258 },
        .{ .left_id = 258, .right_id = 'h', .result_id = 259 },
    };
    const tokens = [_]model_module.AddedToken{
        .{ .id = 260, .content = "<xy>", .special = true },
        .{ .id = 261, .content = "<x>", .special = false },
    };
    const model = try createTestModel(std.testing.allocator, &merges, &tokens);
    defer model.deinit();
    var serial = try Worker.init(model, .{ .cache_bytes = 2 * cache_entry_bytes });
    defer serial.deinit();
    var threaded = try Worker.init(model, .{ .cache_bytes = 3 * cache_entry_bytes });
    defer threaded.deinit();
    var expected_ids: std.ArrayList(u32) = .empty;
    defer expected_ids.deinit(std.testing.allocator);
    var actual_ids: std.ArrayList(u32) = .empty;
    defer actual_ids.deinit(std.testing.allocator);

    const long_indivisible: [4096]u8 = @splat('a');
    const fixed_inputs = [_][]const u8{
        "",
        "abc ababc the the  can't you're I'd we've they'll\r\n\r\n  !!!???",
        "a<xy>b<x>c<xy><x><xy>tail",
        "<x><x><xy> overlapping <x y> and partial <xy candidates",
        "ASCII e\u{0301}<x>\u{0301} and precomposed \u{00e9}",
        "Hangul \u{1100}\u{1161}<x>\u{ac00} and combining \u{0301}\u{0323}",
        "Unicode-adjacent ASCII café <x> abc 123\r\n",
        &long_indivisible,
    };

    var prng = std.Random.DefaultPrng.init(0xc7a11e12026b9e);
    const random = prng.random();
    const alphabet = "abcxyz0123 '?!_<>\t\r\n";
    var random_bytes: [4096]u8 = undefined;
    for ([_]usize{ 1, 2, 4, 8 }) |thread_count| {
        try threaded.setThreads(thread_count);
        if (threaded.parallel_state) |state| state.min_bytes = 0;
        for (fixed_inputs) |text| {
            if (threaded.parallel_state) |state| {
                state.jobs_per_thread = 1 + random.uintLessThan(usize, 8);
            }
            try expectParallelEncode(
                &serial,
                &threaded,
                text,
                &expected_ids,
                &actual_ids,
            );
        }
        for (0..16) |_| {
            const length = random.uintLessThan(usize, random_bytes.len + 1);
            for (random_bytes[0..length]) |*byte| {
                byte.* = alphabet[random.uintLessThan(usize, alphabet.len)];
            }
            if (threaded.parallel_state) |state| {
                state.jobs_per_thread = 1 + random.uintLessThan(usize, 8);
            }
            try expectParallelEncode(
                &serial,
                &threaded,
                random_bytes[0..length],
                &expected_ids,
                &actual_ids,
            );
        }

        var invalid_output: [8]u32 = @splat(0xdeadbeef);
        const invalid = [_][]const u8{ "\xff", "valid<x>\xff", "\xf0\x9f\x92" };
        for (invalid) |text| {
            try std.testing.expectError(
                error.InvalidUtf8,
                serial.encodeSlice(text, &invalid_output),
            );
            try std.testing.expectError(
                error.InvalidUtf8,
                threaded.encodeSlice(text, &invalid_output),
            );
            for (invalid_output) |value| {
                try std.testing.expectEqual(@as(u32, 0xdeadbeef), value);
            }
        }
    }
}

test "parallel pool resize reset and destruction preserve encoding" {
    // Repeated replacement joins old workers before their lanes are freed.
    // Reset clears every lane cache, and returning to one removes the pool.
    const merges = [_]model_module.Merge{
        .{ .left_id = 'a', .right_id = 'b', .result_id = 256 },
    };
    const model = try createTestModel(std.testing.allocator, &merges, &.{});
    defer model.deinit();
    var serial = try Worker.init(model, .{ .cache_bytes = cache_entry_bytes });
    defer serial.deinit();
    var threaded = try Worker.init(model, .{
        .cache_bytes = cache_entry_bytes,
        .thread_count = 2,
    });
    defer threaded.deinit();
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(std.testing.allocator);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    var text: [8192]u8 = undefined;
    for (&text, 0..) |*byte, index| byte.* = if (index % 3 == 0) 'a' else 'b';

    for ([_]usize{ 2, 8, 1, 4, 4, 1, 2 }) |thread_count| {
        try threaded.setThreads(thread_count);
        if (threaded.parallel_state) |state| {
            state.min_bytes = 0;
            state.jobs_per_thread = thread_count;
        }
        try expectParallelEncode(&serial, &threaded, &text, &expected, &actual);
        threaded.reset();
        try expectParallelEncode(&serial, &threaded, &text, &expected, &actual);
        try std.testing.expectError(error.Unsupported, threaded.setThreads(0));
        try std.testing.expectError(
            error.Unsupported,
            threaded.setThreads(thread_count_max + 1),
        );
    }
    try std.testing.expectError(
        error.Unsupported,
        Worker.init(model, .{ .thread_count = 0 }),
    );

    for ([_]usize{ 2, 4, 8 }) |thread_count| {
        var temporary = try Worker.init(model, .{ .thread_count = thread_count });
        temporary.parallel_state.?.min_bytes = 0;
        try temporary.encodeAppend("abba", &actual);
        temporary.deinit();
    }
}

fn makeBatchText(text: []const u8) BatchText {
    return .{ .bytes = text.ptr, .len = text.len };
}

test "batch fan-out matches sequential encoding and preserves atomicity" {
    // More than one hundred mixed texts exercise empty and one-byte inputs,
    // Unicode, added literals, order, and per-text serial inputs straddling 128 KiB.
    const merges = [_]model_module.Merge{
        .{ .left_id = 'a', .right_id = 'b', .result_id = 256 },
        .{ .left_id = 256, .right_id = 'c', .result_id = 257 },
    };
    const tokens = [_]model_module.AddedToken{
        .{ .id = 258, .content = "<xy>", .special = true },
        .{ .id = 259, .content = "<x>", .special = false },
    };
    const model = try createTestModel(std.testing.allocator, &merges, &tokens);
    defer model.deinit();
    var serial = try Worker.init(model, .{ .cache_bytes = 2 * cache_entry_bytes });
    defer serial.deinit();
    var threaded = try Worker.init(model, .{ .cache_bytes = 3 * cache_entry_bytes });
    defer threaded.deinit();

    const storage = try std.testing.allocator.alloc(u8, 1024 * 1024);
    defer std.testing.allocator.free(storage);
    var storage_used: usize = 0;
    var texts: std.ArrayList(BatchText) = .empty;
    defer texts.deinit(std.testing.allocator);
    const patterns = [_][]const u8{
        "",
        "a",
        "abc abc can't you're 123\r\n  !?",
        "é e\u{0301}<x>\u{0301} \u{1100}\u{1161}",
        "<xy><x>left<xy>right",
    };
    var prng = std.Random.DefaultPrng.init(0xba7c412026b9e);
    const random = prng.random();
    for (0..132) |text_index| {
        if (text_index >= 64 and text_index < 68) {
            const boundary_lengths = [_]usize{
                128 * 1024 - 1,
                128 * 1024,
                128 * 1024 + 1,
                160 * 1024,
            };
            const large_length = boundary_lengths[text_index - 64];
            const large = storage[storage_used..][0..large_length];
            for (large, 0..) |*byte, index| byte.* = patterns[2][index % patterns[2].len];
            try texts.append(std.testing.allocator, makeBatchText(large));
            storage_used += large_length;
            continue;
        }
        const pattern = patterns[text_index % patterns.len];
        const repetitions = 1 + random.uintLessThan(usize, 48);
        const byte_count = pattern.len * repetitions;
        const target = storage[storage_used..][0..byte_count];
        for (0..repetitions) |repetition| {
            @memcpy(target[repetition * pattern.len ..][0..pattern.len], pattern);
        }
        try texts.append(std.testing.allocator, makeBatchText(target));
        storage_used += byte_count;
    }

    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(std.testing.allocator);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    for ([_]usize{ 1, 2, 4, 8 }) |thread_count| {
        try threaded.setThreads(thread_count);
        const cases = [_][]const BatchText{
            texts.items[0..0],
            texts.items[0..1],
            texts.items[1..2],
            texts.items,
        };
        for (cases) |case| {
            expected.clearRetainingCapacity();
            for (case) |text| {
                try encode_pipeline.encodeAppend(
                    &serial,
                    parallel.batchTextBytes(text),
                    &expected,
                    true,
                );
            }
            try actual.resize(std.testing.allocator, expected.items.len);
            const outcome = try threaded.encodeBatchSlice(case, actual.items);
            switch (outcome) {
                .ok => |written| try std.testing.expectEqual(expected.items.len, written),
                .space_left => return error.TestUnexpectedResult,
            }
            try std.testing.expectEqualSlices(u32, expected.items, actual.items);

            if (expected.items.len > 0) {
                @memset(actual.items, 0xdeadbeef);
                const short = try threaded.encodeBatchSlice(
                    case,
                    actual.items[0 .. expected.items.len - 1],
                );
                switch (short) {
                    .ok => return error.TestUnexpectedResult,
                    .space_left => |required| {
                        try std.testing.expectEqual(expected.items.len, required);
                    },
                }
                for (actual.items) |id| try std.testing.expectEqual(@as(u32, 0xdeadbeef), id);
            }
        }
        threaded.reset();
    }

    const invalid_bytes = [_]u8{0xff};
    const invalid_batch = [_]BatchText{
        makeBatchText("abc"),
        makeBatchText(&invalid_bytes),
        makeBatchText("tail"),
    };
    var invalid_output: [32]u32 = @splat(0xdeadbeef);
    for ([_]usize{ 1, 2, 4, 8 }) |thread_count| {
        try threaded.setThreads(thread_count);
        try std.testing.expectError(
            error.InvalidUtf8,
            threaded.encodeBatchSlice(&invalid_batch, &invalid_output),
        );
        for (invalid_output) |id| try std.testing.expectEqual(@as(u32, 0xdeadbeef), id);
    }
}

test "threading lifecycle matrix preserves complete ID sequences" {
    // Two hundred resize rounds cover retained and fresh workers, both cache
    // modes, invalid-input recovery, threshold crossings, short buffers, and
    // allocation failure. Every successful encode is compared with an
    // independent serial worker, including output after a short-buffer retry.
    const merges = [_]model_module.Merge{
        .{ .left_id = 'a', .right_id = 'b', .result_id = 256 },
        .{ .left_id = 256, .right_id = 'c', .result_id = 257 },
    };
    const tokens = [_]model_module.AddedToken{
        .{ .id = 258, .content = "<xy>", .special = true },
        .{ .id = 259, .content = "<x>", .special = false },
    };
    const model = try createTestModel(std.testing.allocator, &merges, &tokens);
    defer model.deinit();
    var serial = try Worker.init(model, .{ .cache_bytes = cache_entry_bytes });
    defer serial.deinit();

    const threshold = parallel.min_input_bytes;
    const storage = try std.testing.allocator.alloc(u8, 4 * threshold);
    defer std.testing.allocator.free(storage);
    const below = storage[0 .. threshold - 1];
    const exact = storage[threshold - 1 .. 2 * threshold - 1];
    const above = storage[2 * threshold - 1 .. 3 * threshold];
    const non_ascii = storage[3 * threshold .. 4 * threshold];
    const ascii_pattern = "abc ababc <x> can't you're 123\r\n  !?";
    for (below, 0..) |*byte, index| byte.* = ascii_pattern[index % ascii_pattern.len];
    for (exact, 0..) |*byte, index| {
        byte.* = ascii_pattern[(index + 3) % ascii_pattern.len];
    }
    for (above, 0..) |*byte, index| {
        byte.* = ascii_pattern[(index + 7) % ascii_pattern.len];
    }
    for (0..non_ascii.len / 2) |index| {
        non_ascii[index * 2] = 0xc3;
        non_ascii[index * 2 + 1] = 0xa9;
    }

    const small_texts = [_]BatchText{
        makeBatchText(""),
        makeBatchText("abc<x>ab<xy>tail"),
        makeBatchText("é e\u{0301}<x>\u{0301}"),
        makeBatchText("<x><xy><x>"),
        makeBatchText("ordinary tail"),
    };
    const retry_texts = [_]BatchText{
        makeBatchText("different valid input"),
        makeBatchText(""),
        makeBatchText("<xy>abc<x>"),
    };
    const large_texts = [_]BatchText{
        makeBatchText(""),
        makeBatchText(below),
        makeBatchText("<x>"),
        makeBatchText(above),
        makeBatchText(non_ascii),
    };
    const invalid_bytes = [_]u8{0xff};
    const invalid_texts = [_]BatchText{
        makeBatchText("valid prefix"),
        makeBatchText(&invalid_bytes),
        makeBatchText("valid suffix"),
    };
    const thread_counts = [_]usize{ 1, 8, 2, 1, 8 };

    for ([_]usize{ 0, 3 }) |cache_entries| {
        var threaded = try Worker.init(model, .{ .cache_bytes = cache_entries * cache_entry_bytes });
        defer threaded.deinit();
        var expected: std.ArrayList(u32) = .empty;
        defer expected.deinit(std.testing.allocator);
        var actual: std.ArrayList(u32) = .empty;
        defer actual.deinit(std.testing.allocator);

        for (0..100) |iteration| {
            const thread_count = thread_counts[iteration % thread_counts.len];
            try threaded.setThreads(thread_count);
            const texts: []const BatchText = if (iteration % 20 == 0)
                &large_texts
            else
                &small_texts;
            try expectParallelBatchMatches(
                &serial,
                &threaded,
                texts,
                &expected,
                &actual,
            );

            if (iteration % 10 == 0) {
                var invalid_output: [32]u32 = @splat(0xdeadbeef);
                try std.testing.expectError(
                    error.InvalidUtf8,
                    threaded.encodeBatchSlice(&invalid_texts, &invalid_output),
                );
                for (invalid_output) |id| {
                    try std.testing.expectEqual(@as(u32, 0xdeadbeef), id);
                }
                try expectParallelBatchMatches(
                    &serial,
                    &threaded,
                    &retry_texts,
                    &expected,
                    &actual,
                );
            }
            if (iteration % 7 == 0) {
                threaded.reset();
                try expectParallelBatchMatches(
                    &serial,
                    &threaded,
                    &retry_texts,
                    &expected,
                    &actual,
                );
            }
            if (iteration % 20 == 0) {
                for ([_][]const u8{ below, exact, above, non_ascii }) |text| {
                    try expectParallelEncode(
                        &serial,
                        &threaded,
                        text,
                        &expected,
                        &actual,
                    );
                }
            }
            if (iteration % 25 == 0) {
                var fresh = try Worker.init(model, .{
                    .cache_bytes = cache_entries * cache_entry_bytes,
                    .thread_count = thread_count,
                });
                defer fresh.deinit();
                try expectParallelBatchMatches(
                    &serial,
                    &fresh,
                    texts,
                    &expected,
                    &actual,
                );
            }
        }

        var failing: CountingAllocator = .{ .child = std.testing.allocator };
        var allocation_worker = try Worker.initWithAllocator(
            model,
            failing.allocator(),
            .{ .cache_bytes = cache_entries * cache_entry_bytes, .thread_count = 2 },
        );
        defer allocation_worker.deinit();
        failing.fail_after = failing.calls;
        var failed_output: [64]u32 = @splat(0xdeadbeef);
        try std.testing.expectError(
            error.OutOfMemory,
            allocation_worker.encodeBatchSlice(&small_texts, &failed_output),
        );
        for (failed_output) |id| {
            try std.testing.expectEqual(@as(u32, 0xdeadbeef), id);
        }
        failing.fail_after = null;
        try expectParallelBatchMatches(
            &serial,
            &allocation_worker,
            &small_texts,
            &expected,
            &actual,
        );
    }
}

test "piece cache storage is cache-line aligned" {
    // Every 64-byte entry must start on a 64-byte boundary so one probe cannot
    // straddle two cache lines merely because the base allocation was underaligned.
    var cache = try PieceCache.init(std.testing.allocator, 3);
    defer cache.deinit();
    try std.testing.expectEqual(
        @as(usize, 0),
        @intFromPtr(cache.entries.ptr) % cache_entry_alignment,
    );
    for (cache.entries) |*entry| {
        try std.testing.expectEqual(
            @as(usize, 0),
            @intFromPtr(entry) % cache_entry_alignment,
        );
    }
}

test "piece cache verifies hits, reports counters, and overwrites a slot" {
    // Capacity one forces replacement; exact key verification distinguishes
    // a same-slot miss from a genuine hit independently of hash collisions.
    var stats: CacheStats = .{};
    // a same-slot miss from a genuine hit independently of hash collisions.
    var cache = try PieceCache.init(std.testing.allocator, 1);
    defer cache.deinit();
    cache.stats = &stats;
    try std.testing.expect(cache.get("alpha") == null);
    try cache.put("alpha", &.{ 1, 2 });
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, cache.get("alpha").?);
    try std.testing.expect(cache.get("beta") == null);
    try cache.put("beta", &.{3});
    try std.testing.expect(cache.get("alpha") == null);
    try std.testing.expectEqualSlices(u32, &.{3}, cache.get("beta").?);
    try std.testing.expectEqual(@as(u64, 5), stats.lookups);
    try std.testing.expectEqual(@as(u64, 2), stats.hits);
    try std.testing.expectEqual(@as(u64, 23), stats.lookup_bytes);
    try std.testing.expectEqual(@as(u64, 9), stats.hit_bytes);
    try std.testing.expectEqual(@as(u64, 3), stats.hit_ids);
    try std.testing.expectEqual(@as(u64, 2), stats.insertions);
    try std.testing.expectEqual(@as(u64, 1), stats.replacements);
    try std.testing.expectEqual(@as(u64, 2), stats.hash_reuses);
    var oversized_key: [cache_key_bytes_max + 1]u8 = @splat('x');
    try cache.put(&oversized_key, &.{ 1, 2, 3 });
    try cache.put("beta", &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 });
    try std.testing.expectEqual(@as(u64, 2), stats.insertions);
    try std.testing.expect(cache.get(&oversized_key) == null);
    try std.testing.expectEqualSlices(u32, &.{3}, cache.get("beta").?);
    cache.reset();
    try std.testing.expect(cache.get("beta") == null);
}

test "one-slot collisions preserve outputs across retries and entry sizes" {
    // Alternating keys force same-slot replacement. Empty-output retries must
    // publish only complete entries and return the same ids on the retry.
    const merges = [_]model_module.Merge{
        .{ .left_id = 'a', .right_id = 'b', .result_id = 256 },
        .{ .left_id = 'c', .right_id = 'd', .result_id = 257 },
        .{ .left_id = 256, .right_id = 'c', .result_id = 258 },
        .{ .left_id = 'e', .right_id = 'f', .result_id = 259 },
    };
    const model = try createTestModel(std.testing.allocator, &merges, &.{});
    defer model.deinit();
    var cached = try Worker.init(model, .{ .cache_bytes = cache_entry_bytes });
    defer cached.deinit();
    var plain = try Worker.init(model, .{ .cache_bytes = 0 });
    defer plain.deinit();
    try expectEncodeIds(&cached, "ab", &.{256});
    try expectEncodeIds(&plain, "ab", &.{256});
    cached.reset();
    plain.reset();

    var oversized: [129]u8 = @splat('q');
    const inputs = [_][]const u8{
        "ab", "cd",  "ab", "ef", "cd",       "ab",
        "a",  "abc", "xy", "z",  &oversized,
    };
    for (inputs) |input| {
        var expected: [256]u32 = undefined;
        const expected_count = switch (try plain.encodeSlice(input, &expected)) {
            .ok => |count| count,
            .space_left => return error.TestUnexpectedResult,
        };
        switch (try cached.encodeSlice(input, &.{})) {
            .ok => return error.TestUnexpectedResult,
            .space_left => |required| try std.testing.expectEqual(expected_count, required),
        }
        var actual: [256]u32 = undefined;
        const actual_count = switch (try cached.encodeSlice(input, &actual)) {
            .ok => |count| count,
            .space_left => return error.TestUnexpectedResult,
        };
        try std.testing.expectEqualSlices(
            u32,
            expected[0..expected_count],
            actual[0..actual_count],
        );
    }
}

test "piece cache inserts make no allocator calls" {
    // Fixed inline slots must remain allocation-free even for novel keys and
    // deterministic replacements, not merely after one particular warmup.
    var counting: CountingAllocator = .{ .child = std.testing.allocator };
    var cache = try PieceCache.init(counting.allocator(), 4);
    defer cache.deinit();
    counting.calls = 0;
    try cache.put("alpha", &.{ 1, 2 });
    try cache.put("beta", &.{3});
    _ = cache.get("alpha");
    try std.testing.expectEqual(@as(usize, 0), counting.calls);
}

test "cache bytes must be a multiple of the 64-byte entry" {
    const model = try createTestModel(std.testing.allocator, &.{}, &.{});
    defer model.deinit();
    try std.testing.expectEqual(@as(usize, 64), cache_entry_bytes);
    try std.testing.expectError(
        error.Unsupported,
        Worker.init(model, .{ .cache_bytes = cache_entry_bytes - 1 }),
    );
    try std.testing.expectError(
        error.Unsupported,
        Worker.init(model, .{ .cache_bytes = cache_entry_bytes + 1 }),
    );
    var worker = try Worker.init(model, .{ .cache_bytes = cache_entry_bytes });
    defer worker.deinit();
    try std.testing.expectEqual(@as(usize, 1), worker.cache.?.entries.len);
}

test "cache bytes zero is identical and neon fails closed" {
    const merges = [_]model_module.Merge{
        .{ .left_id = 'a', .right_id = 'b', .result_id = 256 },
        .{ .left_id = 256, .right_id = 'c', .result_id = 257 },
    };
    const model = try createTestModel(std.testing.allocator, &merges, &.{});
    defer model.deinit();
    var cached = try Worker.init(model, .{ .cache_bytes = 2 * cache_entry_bytes });
    defer cached.deinit();
    var uncached = try Worker.init(model, .{ .cache_bytes = 0 });
    defer uncached.deinit();
    try std.testing.expect(uncached.cache == null);
    try std.testing.expectError(
        error.Unsupported,
        Worker.init(model, .{ .backend = .neon }),
    );

    const inputs = [_][]const u8{ "abc", "ab", "abc", "x abc ab", "abc" };
    for (inputs) |text| {
        var cached_ids: std.ArrayList(u32) = .empty;
        defer cached_ids.deinit(std.testing.allocator);
        var plain_ids: std.ArrayList(u32) = .empty;
        defer plain_ids.deinit(std.testing.allocator);
        try cached.encodeAppend(text, &cached_ids);
        try uncached.encodeAppend(text, &plain_ids);
        try std.testing.expectEqualSlices(u32, plain_ids.items, cached_ids.items);
    }
}

test "short encode buffers report capacity without partial writes" {
    const model = try createTestModel(std.testing.allocator, &.{}, &.{});
    defer model.deinit();
    var worker = try Worker.init(model, .{ .cache_bytes = 0 });
    defer worker.deinit();
    var output: [1]u32 = .{0xdeadbeef};
    const outcome = try worker.encodeSlice("ab", &output);
    switch (outcome) {
        .ok => return error.TestUnexpectedResult,
        .space_left => |required| try std.testing.expectEqual(@as(usize, 2), required),
    }
    try std.testing.expectEqual(@as(u32, 0xdeadbeef), output[0]);
}

test "added tokens are hard NFC and encode boundaries" {
    // These are the oracle's distinguishing probes: composition occurs inside
    // each gap, never through an added token, and added ids remain in raw order.
    const tokens = [_]model_module.AddedToken{
        .{ .id = 256, .content = "<x>", .special = true },
    };
    const model = try createTestModel(std.testing.allocator, &.{}, &tokens);
    defer model.deinit();
    var worker = try Worker.init(model, .{ .cache_bytes = 2 * cache_entry_bytes });
    defer worker.deinit();
    try expectEncodeIds(&worker, "é<x>", &.{ 0xc3, 0xa9, 256 });
    try expectEncodeIds(&worker, "e\u{0301}<x>", &.{ 0xc3, 0xa9, 256 });
    try expectEncodeIds(&worker, "e<x>\u{0301}", &.{ 'e', 256, 0xcc, 0x81 });
    try expectEncodeIds(&worker, "\u{0301}<x>e", &.{ 0xcc, 0x81, 256, 'e' });
    try expectEncodeIds(&worker, "x<x>y<x><x>", &.{ 'x', 256, 'y', 256, 256 });
    try std.testing.expectError(
        error.InvalidUtf8,
        worker.encodeSlice("valid<x>\xff", &.{}),
    );
}

test "encode and count perform no allocator calls after warmup" {
    // A forwarding vtable counts allocation, resize, remap, and free calls.
    // Repeating an already-sized NFC+BPE input with no cache must make none.
    var counting: CountingAllocator = .{ .child = std.testing.allocator };
    const allocator = counting.allocator();
    const merges = [_]model_module.Merge{
        .{ .left_id = 'a', .right_id = 'b', .result_id = 256 },
        .{ .left_id = 256, .right_id = 'c', .result_id = 257 },
    };
    const model = try createTestModel(allocator, &merges, &.{});
    defer model.deinit();
    var worker = try Worker.initWithAllocator(model, allocator, .{ .cache_bytes = 0 });
    defer worker.deinit();
    var output: [32]u32 = undefined;
    const warm_outcome = try worker.encodeSlice("e\u{0301}", &output);
    switch (warm_outcome) {
        .ok => {},
        .space_left => return error.TestUnexpectedResult,
    }
    _ = try worker.count("e\u{0301}");

    counting.calls = 0;
    const outcome = try worker.encodeSlice("e\u{0301}", &output);
    const encoded_count = switch (outcome) {
        .ok => |count| count,
        .space_left => return error.TestUnexpectedResult,
    };
    var decoded: [8]u8 = undefined;
    const decode_outcome = try worker.decodeSlice(output[0..encoded_count], &decoded);
    switch (decode_outcome) {
        .ok => {},
        .space_left => return error.TestUnexpectedResult,
    }
    try std.testing.expectEqual(@as(usize, 2), try worker.count("e\u{0301}"));
    try std.testing.expectEqual(@as(usize, 0), counting.calls);
}

test "default worker decode matches explicit zero across 16 KiB" {
    // Default initialization must keep the historical stack-then-two-pass path:
    // exact stack fits succeed, larger short outputs stay atomic, and invalid ids
    // discovered after crossing the boundary leave both caller buffers untouched.
    const model = try createTestModel(std.testing.allocator, &.{}, &.{});
    defer model.deinit();
    var default_worker = try Worker.init(model, .{});
    defer default_worker.deinit();
    var zero_worker = try Worker.init(model, .{ .decode_scratch_bytes_max = 0 });
    defer zero_worker.deinit();

    var ids: [scratch_capacity_for_test + 3]u32 = @splat('A');
    var default_output: [ids.len]u8 = @splat(0xa5);
    var zero_output: [ids.len]u8 = @splat(0xa5);
    const default_exact = try default_worker.decodeSlice(
        ids[0..scratch_capacity_for_test],
        default_output[0..scratch_capacity_for_test],
    );
    const zero_exact = try zero_worker.decodeSlice(
        ids[0..scratch_capacity_for_test],
        zero_output[0..scratch_capacity_for_test],
    );
    try std.testing.expectEqual(@as(usize, scratch_capacity_for_test), default_exact.ok);
    try std.testing.expectEqual(default_exact.ok, zero_exact.ok);
    try std.testing.expectEqualSlices(u8, &default_output, &zero_output);
    for (default_output[0..scratch_capacity_for_test]) |byte| {
        try std.testing.expectEqual(@as(u8, 'A'), byte);
    }
    try std.testing.expectEqual(@as(u8, 0xa5), default_output[scratch_capacity_for_test]);
    try std.testing.expectEqual(@as(usize, 0), default_worker.decode_scratch.bytes.capacity);
    try std.testing.expectEqual(@as(usize, 0), zero_worker.decode_scratch.bytes.capacity);

    default_output = @splat(0xa5);
    zero_output = @splat(0xa5);
    const default_short = try default_worker.decodeSlice(
        ids[0 .. scratch_capacity_for_test + 1],
        default_output[0..scratch_capacity_for_test],
    );
    const zero_short = try zero_worker.decodeSlice(
        ids[0 .. scratch_capacity_for_test + 1],
        zero_output[0..scratch_capacity_for_test],
    );
    try std.testing.expectEqual(
        @as(usize, scratch_capacity_for_test + 1),
        default_short.space_left,
    );
    try std.testing.expectEqual(default_short.space_left, zero_short.space_left);
    try std.testing.expectEqualSlices(u8, &default_output, &zero_output);
    for (default_output) |byte| try std.testing.expectEqual(@as(u8, 0xa5), byte);
    try std.testing.expectEqual(@as(usize, 0), default_worker.decode_scratch.bytes.capacity);
    try std.testing.expectEqual(@as(usize, 0), zero_worker.decode_scratch.bytes.capacity);

    ids[scratch_capacity_for_test + 1] = 256;
    default_output = @splat(0xa5);
    zero_output = @splat(0xa5);
    try std.testing.expectError(
        error.InvalidId,
        default_worker.decodeSlice(&ids, &default_output),
    );
    try std.testing.expectError(
        error.InvalidId,
        zero_worker.decodeSlice(&ids, &zero_output),
    );
    try std.testing.expectEqualSlices(u8, &default_output, &zero_output);
    for (default_output) |byte| try std.testing.expectEqual(@as(u8, 0xa5), byte);
    try std.testing.expectEqual(@as(usize, 0), default_worker.decode_scratch.bytes.capacity);
    try std.testing.expectEqual(@as(usize, 0), zero_worker.decode_scratch.bytes.capacity);
}

test "worker decode reset retains scratch and stays allocation-free" {
    // The first large decode grows retained storage. Reset must preserve that
    // allocation, and the repeated inline-table decode must make no vtable calls.
    var counting: CountingAllocator = .{ .child = std.testing.allocator };
    const allocator = counting.allocator();
    const model = try createTestModel(allocator, &.{}, &.{});
    defer model.deinit();
    const entries = try allocator.alloc(u64, 256);
    for (entries, 0..) |*word, byte| {
        word.* = model_module.packInlineVocabEntry(&.{@intCast(byte)});
    }
    model.inline_vocab = entries;

    var worker = try Worker.initWithAllocator(model, allocator, .{
        .cache_bytes = 0,
        .decode_scratch_bytes_max = scratch_capacity_for_test + 1,
    });
    defer worker.deinit();
    const ids: [scratch_capacity_for_test + 1]u32 = @splat('A');
    var decoded: [scratch_capacity_for_test + 1]u8 = undefined;
    const warm_outcome = try worker.decodeSlice(&ids, &decoded);
    switch (warm_outcome) {
        .ok => |count| try std.testing.expectEqual(ids.len, count),
        .space_left => return error.TestUnexpectedResult,
    }
    const retained_capacity = worker.decode_scratch.bytes.capacity;
    try std.testing.expect(retained_capacity >= ids.len);

    worker.reset();
    try std.testing.expectEqual(retained_capacity, worker.decode_scratch.bytes.capacity);
    try std.testing.expectEqual(@as(usize, 0), worker.decode_scratch.bytes.items.len);
    counting.calls = 0;
    const outcome = try worker.decodeSlice(&ids, &decoded);
    switch (outcome) {
        .ok => |count| try std.testing.expectEqual(ids.len, count),
        .space_left => return error.TestUnexpectedResult,
    }
    try std.testing.expectEqual(@as(u8, 'A'), decoded[0]);
    try std.testing.expectEqual(@as(u8, 'A'), decoded[decoded.len - 1]);
    try std.testing.expectEqual(@as(usize, 0), counting.calls);
}

const scratch_capacity_for_test: usize = 16 * 1024;

const GoldenRecord = struct {
    input_hex: []const u8,
    ids: []const u32,
};

fn appendHexDecoded(
    allocator: std.mem.Allocator,
    hex: []const u8,
    out: *std.ArrayList(u8),
) !void {
    if (hex.len % 2 != 0) return error.InvalidFixture;
    try out.ensureUnusedCapacity(allocator, hex.len / 2);
    var index: usize = 0;
    while (index < hex.len) : (index += 2) {
        const high = try hexNibble(hex[index]);
        const low = try hexNibble(hex[index + 1]);
        out.appendAssumeCapacity((high << 4) | low);
    }
}

fn hexNibble(byte: u8) !u8 {
    if (byte >= '0') {
        if (byte <= '9') return byte - '0';
    }
    if (byte >= 'a') {
        if (byte <= 'f') return byte - 'a' + 10;
    }
    if (byte >= 'A') {
        if (byte <= 'F') return byte - 'A' + 10;
    }
    return error.InvalidFixture;
}

test "golden JSONL fixtures match encode ids and count exactly" {
    // Every required family is named explicitly: a missing file is a failed
    // gate, never an empty test. Unknown JSON fields carry oracle metadata.
    const source = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "models/qwen35-4b/tokenizer.json",
        std.testing.allocator,
        .limited(32 * 1024 * 1024),
    );
    defer std.testing.allocator.free(source);
    const model = try compiler.compileFromJson(std.testing.allocator, source);
    defer model.deinit();
    // Capacity one makes every distinct pretoken a replacement candidate, so
    // the oracle differential also gates deterministic collision behavior.
    var worker = try Worker.init(model, .{ .cache_bytes = cache_entry_bytes });
    defer worker.deinit();

    const fixture_paths = [_][]const u8{
        "tests/fixtures/golden/core_grammar.jsonl",
        "tests/fixtures/golden/unicode.jsonl",
        "tests/fixtures/golden/added_tokens.jsonl",
        "tests/fixtures/golden/pathological.jsonl",
        "tests/fixtures/golden/vocab_sample.jsonl",
        "tests/fixtures/golden/corpus_sample.jsonl",
    };
    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(std.testing.allocator);
    var actual_ids: std.ArrayList(u32) = .empty;
    defer actual_ids.deinit(std.testing.allocator);

    for (fixture_paths) |path| {
        const contents = try std.Io.Dir.cwd().readFileAlloc(
            std.testing.io,
            path,
            std.testing.allocator,
            .limited(64 * 1024 * 1024),
        );
        defer std.testing.allocator.free(contents);
        var record_count: usize = 0;
        var lines = std.mem.splitScalar(u8, contents, '\n');
        while (lines.next()) |line| {
            if (line.len == 0) continue;
            var parsed = try std.json.parseFromSlice(
                GoldenRecord,
                std.testing.allocator,
                line,
                .{ .ignore_unknown_fields = true },
            );
            defer parsed.deinit();
            input.clearRetainingCapacity();
            actual_ids.clearRetainingCapacity();
            try appendHexDecoded(
                std.testing.allocator,
                parsed.value.input_hex,
                &input,
            );
            try worker.encodeAppend(input.items, &actual_ids);
            try std.testing.expectEqualSlices(u32, parsed.value.ids, actual_ids.items);
            try std.testing.expectEqual(parsed.value.ids.len, try worker.count(input.items));
            record_count += 1;
        }
        try std.testing.expect(record_count > 0);
    }
}
