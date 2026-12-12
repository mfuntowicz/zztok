const std = @import("std");

pub const NONE: u32 = 0xffffffff;

pub const Merge = extern struct {
    left_id: u32,
    right_id: u32,
    result_id: u32,
};

fn tableCapacity(entry_count: usize) !usize {
    const target_capacity = std.math.mul(usize, entry_count, 2) catch {
        return error.OutOfMemory;
    };
    var capacity: usize = 8;
    while (capacity < target_capacity) {
        if (capacity > std.math.maxInt(usize) / 2) {
            return error.OutOfMemory;
        }
        capacity *= 2;
    }
    return capacity;
}

/// One full-width multiply puts both id halves into the folded low bits.
/// Exact pair comparison still decides membership after every probe.
fn hashPairKey(input: u64) u64 {
    const product = input *% 0x9e3779b97f4a7c15;
    return product ^ (product >> 32);
}

fn hashPairKeyLegacy(input: u64) u64 {
    var value = input;
    value = (value ^ (value >> 30)) *% 0xbf58476d1ce4e5b9;
    value = (value ^ (value >> 27)) *% 0x94d049bb133111eb;
    return value ^ (value >> 31);
}

const packed_id_bits = 18;
const packed_rank_shift = 36;
const packed_id_mask: u64 = (@as(u64, 1) << packed_id_bits) - 1;
const packed_pair_mask: u64 = (@as(u64, 1) << packed_rank_shift) - 1;

/// Fixture ids and ranks fit in 18 bits, so a probe needs one aligned u64 load
/// instead of touching separate four- and two-megabyte arrays. The original
/// representation remains as a correctness fallback for wider external models.
pub const PairRank = struct {
    allocator: std.mem.Allocator,
    entries: []u64,
    keys: []u64,
    ranks: []u32,
    mask: usize,
    packed_layout: bool,
    legacy_hash: bool,

    pub fn build(allocator: std.mem.Allocator, merges: []const Merge) !*PairRank {
        std.debug.assert(merges.len < NONE);
        var packed_layout = merges.len < (@as(usize, 1) << packed_id_bits);
        for (merges) |merge| {
            if (merge.left_id > packed_id_mask) packed_layout = false;
            if (merge.right_id > packed_id_mask) packed_layout = false;
        }
        if (packed_layout) return buildPacked(allocator, merges);
        return buildWide(allocator, merges);
    }

    fn buildPacked(allocator: std.mem.Allocator, merges: []const Merge) !*PairRank {
        const capacity = try tableCapacity(merges.len);
        const entries = try allocator.alloc(u64, capacity);
        errdefer allocator.free(entries);
        @memset(entries, 0);
        const mask = capacity - 1;
        const wide_mask: u64 = @intCast(mask);
        for (merges, 0..) |merge, rank_index| {
            const entry = packPairEntry(
                merge.left_id,
                merge.right_id,
                @intCast(rank_index),
            );
            const key = pairKey(merge.left_id, merge.right_id);
            var slot: usize = @intCast(hashPairKey(key) & wide_mask);
            var probe_count: usize = 0;
            while (probe_count < capacity) : (probe_count += 1) {
                const stored = entries[slot];
                if (stored == 0) {
                    entries[slot] = entry;
                    break;
                }
                if ((stored & packed_pair_mask) == (entry & packed_pair_mask)) {
                    return error.DuplicatePair;
                }
                slot = (slot + 1) & mask;
            }
            std.debug.assert(probe_count < capacity);
        }
        const self = try allocator.create(PairRank);
        self.* = .{
            .allocator = allocator,
            .entries = entries,
            .keys = &.{},
            .ranks = &.{},
            .mask = mask,
            .packed_layout = true,
            .legacy_hash = false,
        };
        return self;
    }

    fn buildWide(allocator: std.mem.Allocator, merges: []const Merge) !*PairRank {
        return buildWideImpl(allocator, merges, false);
    }

    /// Builds the pre-optimization layout and hash for interleaved baseline
    /// benchmarks. Production model construction never calls this entry point.
    pub fn buildLegacy(allocator: std.mem.Allocator, merges: []const Merge) !*PairRank {
        return buildWideImpl(allocator, merges, true);
    }

    fn buildWideImpl(
        allocator: std.mem.Allocator,
        merges: []const Merge,
        comptime legacy_hash: bool,
    ) !*PairRank {
        const capacity = try tableCapacity(merges.len);
        const keys = try allocator.alloc(u64, capacity);
        errdefer allocator.free(keys);
        const ranks = try allocator.alloc(u32, capacity);
        errdefer allocator.free(ranks);
        @memset(keys, 0);
        @memset(ranks, NONE);
        const mask = capacity - 1;
        const wide_mask: u64 = @intCast(mask);
        for (merges, 0..) |merge, rank_index| {
            const key = pairKey(merge.left_id, merge.right_id);
            const hashed_key = if (legacy_hash) hashPairKeyLegacy(key) else hashPairKey(key);
            var slot: usize = @intCast(hashed_key & wide_mask);
            var probe_count: usize = 0;
            while (probe_count < capacity) : (probe_count += 1) {
                if (ranks[slot] == NONE) {
                    keys[slot] = key;
                    ranks[slot] = @intCast(rank_index);
                    break;
                }
                if (keys[slot] == key) return error.DuplicatePair;
                slot = (slot + 1) & mask;
            }
            std.debug.assert(probe_count < capacity);
        }
        const self = try allocator.create(PairRank);
        self.* = .{
            .allocator = allocator,
            .entries = &.{},
            .keys = keys,
            .ranks = ranks,
            .mask = mask,
            .packed_layout = false,
            .legacy_hash = legacy_hash,
        };
        return self;
    }

    pub fn rank(self: *const PairRank, left_id: u32, right_id: u32) u32 {
        return self.rankImpl(left_id, right_id, false, undefined);
    }

    pub fn rankCounted(
        self: *const PairRank,
        left_id: u32,
        right_id: u32,
        probe_count: *u64,
    ) u32 {
        return self.rankImpl(left_id, right_id, true, probe_count);
    }

    fn rankImpl(
        self: *const PairRank,
        left_id: u32,
        right_id: u32,
        comptime count_probes: bool,
        probe_count: *u64,
    ) u32 {
        const key = pairKey(left_id, right_id);
        const wide_mask: u64 = @intCast(self.mask);
        if (self.packed_layout) {
            var slot: usize = @intCast(hashPairKey(key) & wide_mask);
            const pair_payload = (@as(u64, left_id) << packed_id_bits) | right_id;
            var probes: usize = 0;
            while (probes <= self.mask) : (probes += 1) {
                if (count_probes) probe_count.* += 1;
                const stored = self.entries[slot];
                if (stored == 0) return NONE;
                if ((stored & packed_pair_mask) == pair_payload) {
                    return @intCast((stored >> packed_rank_shift) - 1);
                }
                slot = (slot + 1) & self.mask;
            }
            unreachable;
        }
        const hashed_key = if (self.legacy_hash) hashPairKeyLegacy(key) else hashPairKey(key);
        var slot: usize = @intCast(hashed_key & wide_mask);
        var probes: usize = 0;
        while (probes <= self.mask) : (probes += 1) {
            if (count_probes) probe_count.* += 1;
            const stored_rank = self.ranks[slot];
            if (stored_rank == NONE) return NONE;
            if (self.keys[slot] == key) return stored_rank;
            slot = (slot + 1) & self.mask;
        }
        unreachable;
    }

    pub fn deinit(self: *PairRank) void {
        const allocator = self.allocator;
        if (self.packed_layout) {
            allocator.free(self.entries);
        } else {
            allocator.free(self.keys);
            allocator.free(self.ranks);
        }
        allocator.destroy(self);
    }
};

fn packPairEntry(left_id: u32, right_id: u32, rank: u32) u64 {
    std.debug.assert(left_id <= packed_id_mask);
    std.debug.assert(right_id <= packed_id_mask);
    std.debug.assert(rank < (@as(u32, 1) << packed_id_bits));
    return (@as(u64, left_id) << packed_id_bits) |
        right_id |
        ((@as(u64, rank) + 1) << packed_rank_shift);
}

fn pairKey(left_id: u32, right_id: u32) u64 {
    return (@as(u64, left_id) << 32) | @as(u64, right_id);
}

fn hashBytesSeed(seed: u32, bytes: []const u8) u32 {
    var hash = seed;
    for (bytes) |byte| {
        hash ^= byte;
        hash *%= 0x01000193;
    }
    return hash;
}

fn hashBytes(bytes: []const u8) u32 {
    return hashBytesSeed(0x811c9dc5, bytes);
}

pub const BytesToId = struct {
    allocator: std.mem.Allocator,
    vocab_ids: []u32,
    hashes: []u32,
    vocab_strings: []const u8,
    vocab_offsets: []const u32,
    mask: usize,

    pub fn build(
        allocator: std.mem.Allocator,
        vocab_strings: []const u8,
        vocab_offsets: []const u32,
    ) !*BytesToId {
        std.debug.assert(vocab_offsets.len > 0);
        const vocab_count = vocab_offsets.len - 1;
        std.debug.assert(vocab_count <= NONE);
        const capacity = try tableCapacity(vocab_count);
        const vocab_ids = try allocator.alloc(u32, capacity);
        errdefer allocator.free(vocab_ids);
        const hashes = try allocator.alloc(u32, capacity);
        errdefer allocator.free(hashes);
        @memset(vocab_ids, NONE);
        @memset(hashes, 0);

        const mask = capacity - 1;
        for (0..vocab_count) |id| {
            const bytes = stringAt(vocab_strings, vocab_offsets, @intCast(id));
            const hash = hashBytes(bytes);
            var slot: usize = @as(usize, hash) & mask;
            var probe_count: usize = 0;
            while (probe_count < capacity) : (probe_count += 1) {
                const stored_id = vocab_ids[slot];
                if (stored_id == NONE) {
                    vocab_ids[slot] = @intCast(id);
                    hashes[slot] = hash;
                    break;
                }
                if (hashes[slot] == hash) {
                    const stored_bytes = stringAt(
                        vocab_strings,
                        vocab_offsets,
                        stored_id,
                    );
                    if (std.mem.eql(u8, stored_bytes, bytes)) {
                        return error.DuplicateEntry;
                    }
                }
                slot = (slot + 1) & mask;
            }
            std.debug.assert(probe_count < capacity);
        }
        std.debug.assert(vocab_count * 2 <= capacity);
        const self = try allocator.create(BytesToId);
        self.* = .{
            .allocator = allocator,
            .vocab_ids = vocab_ids,
            .hashes = hashes,
            .vocab_strings = vocab_strings,
            .vocab_offsets = vocab_offsets,
            .mask = mask,
        };
        return self;
    }

    pub fn get(self: *const BytesToId, bytes: []const u8) ?u32 {
        const hash = hashBytes(bytes);
        var slot: usize = @as(usize, hash) & self.mask;
        var probe_count: usize = 0;
        while (probe_count <= self.mask) : (probe_count += 1) {
            const stored_id = self.vocab_ids[slot];
            if (stored_id == NONE) {
                return null;
            }
            if (self.hashes[slot] == hash) {
                const stored_bytes = stringAt(
                    self.vocab_strings,
                    self.vocab_offsets,
                    stored_id,
                );
                if (std.mem.eql(u8, stored_bytes, bytes)) {
                    return stored_id;
                }
            }
            slot = (slot + 1) & self.mask;
        }
        unreachable;
    }

    /// Looks up `left ++ right` without allocating a temporary concatenation.
    /// The full two-part comparison makes a hash collision harmless.
    pub fn getConcat(self: *const BytesToId, left: []const u8, right: []const u8) ?u32 {
        var hash = hashBytesSeed(0x811c9dc5, left);
        hash = hashBytesSeed(hash, right);
        var slot: usize = @as(usize, hash) & self.mask;
        var probe_count: usize = 0;
        while (probe_count <= self.mask) : (probe_count += 1) {
            const stored_id = self.vocab_ids[slot];
            if (stored_id == NONE) {
                return null;
            }
            if (self.hashes[slot] == hash) {
                const stored_bytes = stringAt(
                    self.vocab_strings,
                    self.vocab_offsets,
                    stored_id,
                );
                if (eqlConcat(stored_bytes, left, right)) {
                    return stored_id;
                }
            }
            slot = (slot + 1) & self.mask;
        }
        unreachable;
    }

    pub fn deinit(self: *BytesToId) void {
        const allocator = self.allocator;
        allocator.free(self.vocab_ids);
        allocator.free(self.hashes);
        allocator.destroy(self);
    }
};

pub fn eqlConcat(candidate: []const u8, left: []const u8, right: []const u8) bool {
    if (candidate.len != left.len + right.len) {
        return false;
    }
    if (!std.mem.eql(u8, candidate[0..left.len], left)) {
        return false;
    }
    return std.mem.eql(u8, candidate[left.len..], right);
}

fn stringAt(
    vocab_strings: []const u8,
    vocab_offsets: []const u32,
    id: u32,
) []const u8 {
    std.debug.assert(id < vocab_offsets.len - 1);
    const start = vocab_offsets[id];
    const end = vocab_offsets[id + 1];
    std.debug.assert(start <= end);
    std.debug.assert(end <= vocab_strings.len);
    return vocab_strings[start..end];
}

pub const DensePairRank = struct {
    allocator: std.mem.Allocator,
    ranks: [256 * 256]u32,

    pub fn build(
        allocator: std.mem.Allocator,
        merges: []const Merge,
        vocab_strings: []const u8,
        vocab_offsets: []const u32,
        byte_to_id: [256]u32,
    ) !*DensePairRank {
        const self = try allocator.create(DensePairRank);
        @memset(self.ranks[0..], NONE);
        self.allocator = allocator;
        for (merges, 0..) |merge, rank_index| {
            const left = stringAt(vocab_strings, vocab_offsets, merge.left_id);
            const right = stringAt(vocab_strings, vocab_offsets, merge.right_id);
            if (left.len == 1) {
                if (right.len == 1) {
                    std.debug.assert(byte_to_id[left[0]] == merge.left_id);
                    std.debug.assert(byte_to_id[right[0]] == merge.right_id);
                    const dense_index = @as(usize, left[0]) * 256 + right[0];
                    std.debug.assert(self.ranks[dense_index] == NONE);
                    self.ranks[dense_index] = @intCast(rank_index);
                }
            }
        }
        return self;
    }

    pub fn deinit(self: *DensePairRank) void {
        const allocator = self.allocator;
        allocator.destroy(self);
    }
};

pub const BoundaryBitmap = struct {
    allocator: std.mem.Allocator,
    words: [8192]u8,

    pub fn build(
        allocator: std.mem.Allocator,
        merges: []const Merge,
        vocab_strings: []const u8,
        vocab_offsets: []const u32,
    ) !*BoundaryBitmap {
        const self = try allocator.create(BoundaryBitmap);
        @memset(self.words[0..], 0);
        self.allocator = allocator;
        for (merges) |merge| {
            const left = stringAt(vocab_strings, vocab_offsets, merge.left_id);
            const right = stringAt(vocab_strings, vocab_offsets, merge.right_id);
            std.debug.assert(left.len > 0);
            std.debug.assert(right.len > 0);
            const bit_index = @as(u32, left[left.len - 1]) << 8 | right[0];
            self.words[bit_index >> 3] |= @as(u8, 1) << @intCast(bit_index & 7);
        }
        return self;
    }

    pub fn mayMerge(self: *const BoundaryBitmap, last_byte: u8, first_byte: u8) bool {
        const bit_index = @as(u32, last_byte) << 8 | first_byte;
        const mask = @as(u8, 1) << @intCast(bit_index & 7);
        return (self.words[bit_index >> 3] & mask) != 0;
    }

    pub fn deinit(self: *BoundaryBitmap) void {
        const allocator = self.allocator;
        allocator.destroy(self);
    }
};

test "wide PairRank fallback preserves rank zero and absent keys" {
    // An id above the packed 18-bit range forces the original wide layout;
    // rank zero must remain distinct from both empty slots and absent pairs.
    const wide_id: u32 = @as(u32, 1) << packed_id_bits;
    const merges = [_]Merge{
        .{ .left_id = wide_id, .right_id = 0, .result_id = wide_id + 1 },
    };
    const pair_rank = try PairRank.build(std.testing.allocator, &merges);
    defer pair_rank.deinit();
    try std.testing.expect(!pair_rank.packed_layout);
    try std.testing.expectEqual(@as(u32, 0), pair_rank.rank(wide_id, 0));
    try std.testing.expectEqual(NONE, pair_rank.rank(0, wide_id));
}

test "indexes use exact keys and bytes on lookup" {
    // The toy entries exercise the sentinel, absent-key, duplicate-byte and
    // concatenated-lookup paths without relying on hash collision accidents.
    const merges = [_]Merge{
        .{ .left_id = 0, .right_id = 1, .result_id = 2 },
    };
    const pair_rank = try PairRank.build(std.testing.allocator, &merges);
    defer pair_rank.deinit();
    try std.testing.expectEqual(@as(u32, 0), pair_rank.rank(0, 1));
    try std.testing.expectEqual(NONE, pair_rank.rank(1, 0));
    try std.testing.expectEqual(NONE, pair_rank.rank(0, 0));
    const legacy_pair_rank = try PairRank.buildLegacy(std.testing.allocator, &merges);
    defer legacy_pair_rank.deinit();
    try std.testing.expectEqual(@as(u32, 0), legacy_pair_rank.rank(0, 1));
    try std.testing.expectEqual(NONE, legacy_pair_rank.rank(1, 0));

    const pool = "ababc";
    const offsets = [_]u32{ 0, 1, 2, 5 };
    const bytes_to_id = try BytesToId.build(std.testing.allocator, pool, &offsets);
    defer bytes_to_id.deinit();
    try std.testing.expectEqual(@as(?u32, 2), bytes_to_id.get("abc"));
    try std.testing.expectEqual(@as(?u32, 2), bytes_to_id.getConcat("a", "bc"));
    try std.testing.expectEqual(@as(?u32, null), bytes_to_id.get("ac"));
}
