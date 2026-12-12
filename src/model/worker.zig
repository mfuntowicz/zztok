const std = @import("std");
const model_module = @import("model.zig");
const scanner = @import("../encode/scanner.zig");
const added = @import("../encode/added.zig");
const bpe = @import("../encode/bpe.zig");
const encode_pipeline = @import("../encode/encode.zig");
const decode_pipeline = @import("../decode/decode.zig");
const compiler = @import("../compiler/compile.zig");

pub const Backend = enum {
    auto,
    scalar,
    neon,
};

pub const WorkerOptions = struct {
    cache_capacity: usize = 4096,
    backend: Backend = .auto,
    /// Zero disables retained decode scratch: decoding keeps the independent 16 KiB
    /// stack allowance, then immediately uses the two-pass fallback without heap staging.
    /// Zero does not mean unlimited retention. Positive values retain bounded staging and
    /// restart with two-pass decoding on exhaustion. Crossing the ceiling can cost more
    /// than 2x execution time at unfavorable boundaries, so retention is opt-in for
    /// workloads that measure a benefit.
    decode_scratch_bytes_max: usize = 0,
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

// One probe touches exactly one cache line, and storage is bounded at init.
comptime {
    std.debug.assert(@sizeOf(CacheEntry) == cache_entry_alignment);
}

/// Optional counters are collected only by the benchmark's diagnostic passes.
/// Production encodes leave the pointer null, so instrumentation adds no writes.
pub const CacheStats = struct {
    lookups: u64 = 0,
    lookup_bytes: u64 = 0,
    hits: u64 = 0,
    hit_bytes: u64 = 0,
    hit_ids: u64 = 0,
    insertions: u64 = 0,
    inserted_bytes: u64 = 0,
    replacements: u64 = 0,
    // Bounds are 1-2, 3-4, 5-8, 9-16, and 17+ pretoken bytes.
    length_histogram: [5]u64 = @splat(0),
    hash_reuses: u64 = 0,
};

/// A direct-mapped cache owns one fixed-size table. Keys longer than 16 bytes
/// and results longer than eight ids bypass it, so novel input cannot grow the
/// cache beyond its initialized capacity. Replacement is deterministic newest-
/// wins, and a hit is copied to output before the next lookup can replace it.
pub const PieceCache = struct {
    allocator: std.mem.Allocator,
    entries: []align(cache_entry_alignment) CacheEntry,
    stats: ?*CacheStats = null,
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
        if (key.len > cache_key_bytes_max) {
            self.pending_key_address = null;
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
        if (self.stats) |stats| {
            if (found) {
                stats.hits += 1;
                stats.hit_bytes += key.len;
                stats.hit_ids += entry.id_len;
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
                    if (self.stats) |stats| stats.hash_reuses += 1;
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
        if (self.stats) |stats| {
            stats.insertions += 1;
            stats.inserted_bytes += key.len;
            if (entry.occupied) stats.replacements += 1;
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
    decode_scratch: decode_pipeline.Scratch,
    bpe_scratch: bpe.Scratch,
    cache: ?PieceCache,
    /// Exact one-byte vocabulary ids avoid hashing and BPE setup in the encoder.
    single_byte_ids: [256]u32,
    /// Force-off switch for the literal matcher's first-byte candidate search.
    use_added_first_byte_skip: bool = true,
    /// Force-off switch for the allocation-free NFC identity proof.
    use_nfc_identity_check: bool = true,
    /// Force-off switch for localizing full NFC to independent input segments.
    use_nfc_islands: bool = true,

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
    ) !Worker {
        const backend: Backend = switch (options.backend) {
            .auto, .scalar => .scalar,
            .neon => return error.Unsupported,
        };
        var cache: ?PieceCache = null;
        if (options.cache_capacity > 0) {
            cache = try PieceCache.init(allocator, options.cache_capacity);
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
        return .{
            .model = model,
            .gpa = allocator,
            .backend = backend,
            .normalization_arena = std.heap.ArenaAllocator.init(allocator),
            .normalized = .empty,
            .splits = .empty,
            .added_matcher = added_matcher,
            .added_events = .empty,
            .ids_scratch = .empty,
            .decode_scratch = .init(allocator, options.decode_scratch_bytes_max),
            .bpe_scratch = .{},
            .cache = cache,
            .single_byte_ids = single_byte_ids,
        };
    }

    pub fn deinit(self: *Worker) void {
        if (self.cache) |*cache| cache.deinit();
        self.added_matcher.deinit(self.gpa);
        self.bpe_scratch.deinit(self.gpa);
        self.ids_scratch.deinit(self.gpa);
        self.decode_scratch.deinit();
        self.added_events.deinit(self.gpa);
        self.splits.deinit(self.gpa);
        self.normalized.deinit(self.normalization_arena.allocator());
        self.normalization_arena.deinit();
        self.* = undefined;
    }

    /// Benchmark diagnostics opt in explicitly; normal encoding has no counter
    /// traffic and reset preserves the diagnostic sink across cache clears.
    pub fn setCacheStats(self: *Worker, stats: ?*CacheStats) void {
        if (self.cache) |*cache| cache.stats = stats;
    }

    pub fn reset(self: *Worker) void {
        if (self.cache) |*cache| cache.reset();
        if (!self.normalization_arena.reset(.retain_capacity)) {
            const released = self.normalization_arena.reset(.free_all);
            std.debug.assert(released);
        }
        self.normalized = .empty;
        self.splits.clearRetainingCapacity();
        self.added_events.clearRetainingCapacity();
        self.ids_scratch.clearRetainingCapacity();
        self.decode_scratch.reset();
        self.bpe_scratch.head = std.math.maxInt(u32);
        self.bpe_scratch.live_count = 0;
    }

    pub fn encodeSlice(self: *Worker, text: []const u8, out: []u32) !SliceOutcome {
        return encode_pipeline.encodeSlice(self, text, out, true);
    }

    pub fn encodeAppend(
        self: *Worker,
        text: []const u8,
        out: *std.ArrayList(u32),
    ) !void {
        return encode_pipeline.encodeAppend(self, text, out, true);
    }

    pub fn count(self: *Worker, text: []const u8) !usize {
        return encode_pipeline.count(self, text, true);
    }

    pub fn decodeSlice(
        self: *Worker,
        ids: []const u32,
        out: []u8,
    ) !SliceOutcome2 {
        return decode_pipeline.decodeSliceScratch(
            self.model,
            ids,
            out,
            &self.decode_scratch,
        );
    }
};

const CountingAllocator = struct {
    child: std.mem.Allocator,
    calls: usize = 0,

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
    var cached = try Worker.init(model, .{ .cache_capacity = 1 });
    defer cached.deinit();
    var plain = try Worker.init(model, .{ .cache_capacity = 0 });
    defer plain.deinit();
    try expectEncodeIds(&cached, "ab", &.{256});
    try expectEncodeIds(&plain, "ab", &.{256});
    cached.reset();
    plain.reset();

    var oversized: [129]u8 = @splat('q');
    const inputs = [_][]const u8{
        "ab", "cd", "ab", "ef", "cd", "ab",
        "a", "abc", "xy", "z", &oversized,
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

test "cache capacity zero is identical and neon fails closed" {
    const merges = [_]model_module.Merge{
        .{ .left_id = 'a', .right_id = 'b', .result_id = 256 },
        .{ .left_id = 256, .right_id = 'c', .result_id = 257 },
    };
    const model = try createTestModel(std.testing.allocator, &merges, &.{});
    defer model.deinit();
    var cached = try Worker.init(model, .{ .cache_capacity = 2 });
    defer cached.deinit();
    var uncached = try Worker.init(model, .{ .cache_capacity = 0 });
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
    var worker = try Worker.init(model, .{ .cache_capacity = 0 });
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
    var worker = try Worker.init(model, .{ .cache_capacity = 2 });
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
    var worker = try Worker.initWithAllocator(model, allocator, .{ .cache_capacity = 0 });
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
        .cache_capacity = 0,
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
    var worker = try Worker.init(model, .{ .cache_capacity = 1 });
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
