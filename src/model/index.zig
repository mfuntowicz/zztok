const std = @import("std");

pub const NONE: u32 = 0xffffffff;

pub const Merge = extern struct {
    left_id: u32,
    right_id: u32,
    result_id: u32,
};

/// Rank sentinels must remain unreachable in release builds too. Compiler input
/// rejects this case as InvalidMerges; direct index construction treats it as a
/// programmer error rather than allowing no_rank - 1 to become a real rank.
fn requireRepresentableRanks(merges: []const Merge) void {
    if (merges.len >= NONE) {
        @panic("PairRank merge count collides with the no-rank sentinel");
    }
}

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

/// A validated packed table geometry is part of the probe's type. Workers prove
/// every model id before selecting one of these plans, so the hot loop needs no
/// width guard, layout branch, or runtime mask loads.
pub const PairLookupLayout = struct {
    id_bits: u6,
    rank_shift: u6,
    capacity: usize,
    mask: usize,

    pub fn validate(comptime self: PairLookupLayout) void {
        comptime {
            const rank_bits: u7 = 64 - @as(u7, self.rank_shift);
            std.debug.assert(self.id_bits == 18);
            std.debug.assert(self.rank_shift == 2 * self.id_bits);
            std.debug.assert(rank_bits == 28);
            std.debug.assert(self.capacity >= 8);
            std.debug.assert(std.math.isPowerOfTwo(self.capacity));
            std.debug.assert(self.mask == self.capacity - 1);
        }
    }
};

pub const packed_18_qwen_524288: PairLookupLayout = .{
    .id_bits = 18,
    .rank_shift = 36,
    .capacity = 524_288,
    .mask = 524_287,
};
pub const packed_18_llama_1048576: PairLookupLayout = .{
    .id_bits = 18,
    .rank_shift = 36,
    .capacity = 1_048_576,
    .mask = 1_048_575,
};
pub const packed_18_gpt2_131072: PairLookupLayout = .{
    .id_bits = 18,
    .rank_shift = 36,
    .capacity = 131_072,
    .mask = 131_071,
};
pub const packed_18_deepseek_v4_262144: PairLookupLayout = .{
    .id_bits = 18,
    .rank_shift = 36,
    .capacity = 262_144,
    .mask = 262_143,
};

pub const PairLookupPlan = enum {
    generic,
    packed18_qwen,
    packed18_llama,
    packed18_gpt2,
    packed18_deepseek_v4,
};

const packed_id_bits = packed_18_qwen_524288.id_bits;
const packed_rank_shift = packed_18_qwen_524288.rank_shift;
const packed_rank_bits: u6 = @intCast(64 - @as(u7, packed_rank_shift));
const packed_id_mask: u64 = (@as(u64, 1) << packed_id_bits) - 1;
const packed_pair_mask: u64 = (@as(u64, 1) << packed_rank_shift) - 1;

/// The zero-based rank is stored plus one, so the largest count is one less
/// than the first value that would overflow the 28-bit encoded rank field.
pub const packed_rank_count_max: usize = (@as(usize, 1) << packed_rank_bits) - 1;

comptime {
    packed_18_qwen_524288.validate();
    packed_18_llama_1048576.validate();
    packed_18_gpt2_131072.validate();
    packed_18_deepseek_v4_262144.validate();
    std.debug.assert(packed_id_bits == 18);
    std.debug.assert(packed_rank_shift == 36);
    std.debug.assert(packed_rank_bits == 28);
}

// Cap both role bitsets at 64 MiB total (32 MiB each). Sparser external ids
// disable the optimization instead of turning a tiny merge table into a huge
// allocation; rank lookups then use the unfiltered table path.
const operand_bitsets_bytes_max: usize = 64 * 1024 * 1024;
const operand_bitset_words_max: usize =
    operand_bitsets_bytes_max / (2 * @sizeOf(u64));

const OperandBitsets = struct {
    can_left: []u64,
    can_right: []u64,
    available: bool,

    fn build(allocator: std.mem.Allocator, merges: []const Merge) !OperandBitsets {
        var max_operand_id: u32 = 0;
        for (merges) |merge| {
            max_operand_id = @max(max_operand_id, merge.left_id);
            max_operand_id = @max(max_operand_id, merge.right_id);
        }
        // Shifting before adding one is overflow-safe even at maxInt(u32) on
        // 32-bit targets. Nonempty tables always need at least one word.
        const word_count: usize = if (merges.len == 0)
            0
        else
            (@as(usize, max_operand_id) >> 6) + 1;
        if (word_count > operand_bitset_words_max) {
            return .{
                .can_left = &.{},
                .can_right = &.{},
                .available = false,
            };
        }
        const can_left = try allocator.alloc(u64, word_count);
        errdefer allocator.free(can_left);
        const can_right = try allocator.alloc(u64, word_count);
        errdefer allocator.free(can_right);
        @memset(can_left, 0);
        @memset(can_right, 0);
        for (merges) |merge| {
            set(can_left, merge.left_id);
            set(can_right, merge.right_id);
        }
        return .{
            .can_left = can_left,
            .can_right = can_right,
            .available = true,
        };
    }

    fn set(words: []u64, id: u32) void {
        const word_index = @as(usize, id) >> 6;
        const bit_index: u6 = @intCast(id & 63);
        words[word_index] |= @as(u64, 1) << bit_index;
    }

    fn contains(words: []const u64, id: u32) bool {
        const word_index = @as(usize, id) >> 6;
        if (word_index < words.len) {
            const bit_index: u6 = @intCast(id & 63);
            return (words[word_index] & (@as(u64, 1) << bit_index)) != 0;
        }
        return false;
    }

    fn deinit(self: OperandBitsets, allocator: std.mem.Allocator) void {
        allocator.free(self.can_left);
        allocator.free(self.can_right);
    }
};

/// Fixture operand ids fit in 18 bits and ranks occupy the remaining 28 bits,
/// so a probe needs one aligned u64 load instead of touching separate arrays.
/// The original representation remains as a correctness fallback for wider
/// external models.
pub const PairRank = struct {
    allocator: std.mem.Allocator,
    entries: []u64,
    keys: []u64,
    ranks: []u32,
    mask: usize,
    packed_layout: bool,
    legacy_hash: bool,
    // Explicit opt-in only; encode kernels snapshot this outside their pair loops.
    operand_filter_enabled: bool,
    operands: OperandBitsets,

    pub fn build(allocator: std.mem.Allocator, merges: []const Merge) !*PairRank {
        requireRepresentableRanks(merges);
        var packed_layout = merges.len <= packed_rank_count_max;
        for (merges) |merge| {
            if (merge.left_id > packed_id_mask) packed_layout = false;
            if (merge.right_id > packed_id_mask) packed_layout = false;
        }
        if (packed_layout) return buildPacked(allocator, merges);
        return buildWide(allocator, merges);
    }

    fn buildPacked(allocator: std.mem.Allocator, merges: []const Merge) !*PairRank {
        std.debug.assert(merges.len <= packed_rank_count_max);
        const operands = try OperandBitsets.build(allocator, merges);
        errdefer operands.deinit(allocator);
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
            .operand_filter_enabled = false,
            .operands = operands,
        };
        return self;
    }

    fn buildWide(allocator: std.mem.Allocator, merges: []const Merge) !*PairRank {
        return buildWideImpl(allocator, merges, false);
    }

    /// Builds the pre-optimization layout and hash for interleaved baseline
    /// benchmarks. Production model construction never calls this entry point.
    pub fn buildLegacy(allocator: std.mem.Allocator, merges: []const Merge) !*PairRank {
        requireRepresentableRanks(merges);
        return buildWideImpl(allocator, merges, true);
    }

    fn buildWideImpl(
        allocator: std.mem.Allocator,
        merges: []const Merge,
        comptime legacy_hash: bool,
    ) !*PairRank {
        const operands = try OperandBitsets.build(allocator, merges);
        errdefer operands.deinit(allocator);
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
            .operand_filter_enabled = false,
            .operands = operands,
        };
        return self;
    }

    /// Reports a role rejection without probing the hash table. An unavailable
    /// or forced-off filter rejects nothing, preserving unfiltered rank results.
    pub fn operandFilterRejects(
        self: *const PairRank,
        left_id: u32,
        right_id: u32,
    ) bool {
        if (!self.operand_filter_enabled) return false;
        if (!self.operands.available) return false;
        if (!OperandBitsets.contains(self.operands.can_left, left_id)) return true;
        return !OperandBitsets.contains(self.operands.can_right, right_id);
    }

    pub fn rank(self: *const PairRank, left_id: u32, right_id: u32) u32 {
        return self.rankImpl(left_id, right_id, true, false, undefined);
    }

    /// Skips operand-role checks for encode kernels specialized with filtering off.
    pub fn rankUnfiltered(self: *const PairRank, left_id: u32, right_id: u32) u32 {
        return self.rankImpl(left_id, right_id, false, false, undefined);
    }

    /// Check the immutable table geometry before a worker selects a direct
    /// probe. Merge and vocabulary id ranges are validated separately by prep.
    pub fn supportsPackedLayout(
        self: *const PairRank,
        comptime layout: PairLookupLayout,
    ) bool {
        layout.validate();
        if (!self.packed_layout) return false;
        if (self.legacy_hash) return false;
        if (self.entries.len != layout.capacity) return false;
        return self.mask == layout.mask;
    }

    /// Probe a validated packed table with the mask folded into this instance.
    /// The caller's worker prep proves that both operands fit `layout.id_bits`.
    pub fn rankPacked(
        self: *const PairRank,
        comptime layout: PairLookupLayout,
        left_id: u32,
        right_id: u32,
    ) u32 {
        return self.rankPackedImpl(layout, left_id, right_id, false, undefined);
    }

    /// Diagnostic counterpart whose probe counter is compiled out of timed paths.
    pub fn rankPackedCounted(
        self: *const PairRank,
        comptime layout: PairLookupLayout,
        left_id: u32,
        right_id: u32,
        probe_count: *u64,
    ) u32 {
        return self.rankPackedImpl(layout, left_id, right_id, true, probe_count);
    }

    fn rankPackedImpl(
        self: *const PairRank,
        comptime layout: PairLookupLayout,
        left_id: u32,
        right_id: u32,
        comptime count_probes: bool,
        probe_count: *u64,
    ) u32 {
        layout.validate();
        std.debug.assert(self.supportsPackedLayout(layout));
        const id_mask: u64 = (@as(u64, 1) << layout.id_bits) - 1;
        std.debug.assert(left_id <= id_mask);
        std.debug.assert(right_id <= id_mask);
        const pair_mask: u64 = (@as(u64, 1) << layout.rank_shift) - 1;
        const pair_payload = (@as(u64, left_id) << layout.id_bits) |
            @as(u64, right_id);
        const key = pairKey(left_id, right_id);
        const wide_mask: u64 = @intCast(layout.mask);
        const entries = self.entries;
        var slot: usize = @intCast(hashPairKey(key) & wide_mask);
        var probes: usize = 0;
        while (probes < layout.capacity) : (probes += 1) {
            if (count_probes) probe_count.* += 1;
            const stored = entries[slot];
            if (stored == 0) return NONE;
            if ((stored & pair_mask) == pair_payload) {
                return @intCast((stored >> layout.rank_shift) - 1);
            }
            slot = (slot + 1) & layout.mask;
        }
        unreachable;
    }

    pub fn rankCounted(
        self: *const PairRank,
        left_id: u32,
        right_id: u32,
        probe_count: *u64,
    ) u32 {
        return self.rankImpl(left_id, right_id, true, true, probe_count);
    }

    /// Counts ordinary hash probes without reading the operand-role bitsets.
    pub fn rankCountedUnfiltered(
        self: *const PairRank,
        left_id: u32,
        right_id: u32,
        probe_count: *u64,
    ) u32 {
        return self.rankImpl(left_id, right_id, false, true, probe_count);
    }

    fn rankImpl(
        self: *const PairRank,
        left_id: u32,
        right_id: u32,
        comptime filter_operands: bool,
        comptime count_probes: bool,
        probe_count: *u64,
    ) u32 {
        if (filter_operands) {
            if (self.operandFilterRejects(left_id, right_id)) return NONE;
        }
        const key = pairKey(left_id, right_id);
        const wide_mask: u64 = @intCast(self.mask);
        if (self.packed_layout) {
            // Audit #5 P0: the packed payload (left << 18) | right performs no
            // width validation at lookup time. An oversized right operand shifts
            // into the left field, so e.g. (0, 5 << 18) would match a stored
            // (5, 0) — and linear probing always reaches the single entry,
            // returning its rank instead of NONE. Construction validates merge
            // operands; lookups must enforce the same width.
            const wide_id_max: u32 = @intCast(packed_id_mask);
            if (left_id > wide_id_max) return NONE;
            if (right_id > wide_id_max) return NONE;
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
        self.operands.deinit(allocator);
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
    std.debug.assert(@as(usize, rank) < packed_rank_count_max);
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

test "huge sparse operand ids fall back to unfiltered rank lookup" {
    // The maximum u32 id also exercises the overflow-safe word-count formula.
    // Construction must not attempt a roughly one-GiB role-bitset allocation.
    const sparse_id = std.math.maxInt(u32);
    const merges = [_]Merge{
        .{ .left_id = sparse_id, .right_id = 0, .result_id = 1 },
    };
    const pair_rank = try PairRank.build(std.testing.allocator, &merges);
    defer pair_rank.deinit();
    try std.testing.expect(!pair_rank.operands.available);
    try std.testing.expect(!pair_rank.operand_filter_enabled);
    try std.testing.expectEqual(@as(u32, 0), pair_rank.rank(sparse_id, 0));
    try std.testing.expectEqual(NONE, pair_rank.rank(0, sparse_id));

    // Availability, not just the initial toggle, prevents an accidental manual
    // re-enable from rejecting every pair against empty fallback storage.
    pair_rank.operand_filter_enabled = true;
    try std.testing.expect(!pair_rank.operandFilterRejects(sparse_id, 0));
    try std.testing.expectEqual(@as(u32, 0), pair_rank.rank(sparse_id, 0));
    try std.testing.expectEqual(NONE, pair_rank.rank(0, sparse_id));
}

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

test "packed lookup rejects out-of-width operand ids (payload aliasing guard)" {
    // Audit #5 P0: the packed payload (left << 18) | right has no width
    // validation at lookup time. A query whose right operand exceeds the
    // 18-bit field shifts into the left field, so (0, 5 << 18) produces the
    // same payload as a stored (5, 0) — and linear probing always reaches
    // the single entry, returning its rank instead of NONE. The width guard
    // must reject the query before payload comparison.
    const merges = [_]Merge{
        .{ .left_id = 5, .right_id = 0, .result_id = 0 },
    };
    const pair_rank = try PairRank.build(std.testing.allocator, &merges);
    defer pair_rank.deinit();
    try std.testing.expect(pair_rank.packed_layout);

    // The stored pair still resolves to rank zero.
    try std.testing.expectEqual(@as(u32, 0), pair_rank.rank(5, 0));
    // The aliasing query must be rejected by the width guard, not matched.
    const oversized_right: u32 = @as(u32, 5) << packed_id_bits;
    try std.testing.expectEqual(NONE, pair_rank.rank(0, oversized_right));
    // The guard is symmetric: an oversized left operand is rejected too.
    try std.testing.expectEqual(NONE, pair_rank.rank(oversized_right, 0));
    // Width-in-range absent keys remain NONE, and the max in-range ids work.
    try std.testing.expectEqual(NONE, pair_rank.rank(5, 1));
    const max_id: u32 = @intCast(packed_id_mask);
    try std.testing.expectEqual(NONE, pair_rank.rank(max_id, max_id));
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

test "packed layout keeps ranks above the 18-bit operand width" {
    // More than 2^18 unique pairs exercise the old width cliff. Selected
    // ranks cross 2^18 and reach the high end through every packed API.
    const merge_count = 300_000;
    const merges = try std.testing.allocator.alloc(Merge, merge_count);
    defer std.testing.allocator.free(merges);
    for (merges, 0..) |*merge, merge_index| {
        merge.* = .{
            .left_id = @intCast(merge_index >> 9),
            .right_id = @intCast(merge_index & 511),
            .result_id = 0,
        };
    }

    const pair_rank = try PairRank.build(std.testing.allocator, merges);
    defer pair_rank.deinit();
    try std.testing.expect(pair_rank.packed_layout);
    try std.testing.expect(pair_rank.supportsPackedLayout(packed_18_llama_1048576));

    for ([_]usize{ 0, 262_143, 262_144, merge_count - 1 }) |rank_index| {
        const merge = merges[rank_index];
        const expected: u32 = @intCast(rank_index);
        try std.testing.expectEqual(expected, pair_rank.rank(merge.left_id, merge.right_id));
        try std.testing.expectEqual(
            expected,
            pair_rank.rankUnfiltered(merge.left_id, merge.right_id),
        );
        try std.testing.expectEqual(
            expected,
            pair_rank.rankPacked(
                packed_18_llama_1048576,
                merge.left_id,
                merge.right_id,
            ),
        );
        var probe_count: u64 = 0;
        try std.testing.expectEqual(
            expected,
            pair_rank.rankPackedCounted(
                packed_18_llama_1048576,
                merge.left_id,
                merge.right_id,
                &probe_count,
            ),
        );
        try std.testing.expect(probe_count > 0);
    }

    for ([_][2]u32{ .{ 1024, 0 }, .{ 0, 512 } }) |pair| {
        try std.testing.expectEqual(NONE, pair_rank.rank(pair[0], pair[1]));
        try std.testing.expectEqual(NONE, pair_rank.rankUnfiltered(pair[0], pair[1]));
        var probe_count: u64 = 0;
        try std.testing.expectEqual(
            NONE,
            pair_rank.rankPackedCounted(
                packed_18_llama_1048576,
                pair[0],
                pair[1],
                &probe_count,
            ),
        );
        try std.testing.expect(probe_count > 0);
    }

    const wide_id: u32 = @as(u32, 1) << packed_id_bits;
    for ([_][2]u32{ .{ wide_id, 0 }, .{ 0, wide_id } }) |pair| {
        try std.testing.expectEqual(NONE, pair_rank.rank(pair[0], pair[1]));
        try std.testing.expectEqual(NONE, pair_rank.rankUnfiltered(pair[0], pair[1]));
    }

    const max_packed_id: u32 = @intCast(packed_id_mask);
    const id_edge = [_]Merge{.{
        .left_id = max_packed_id,
        .right_id = 0,
        .result_id = 0,
    }};
    const edge_pr = try PairRank.build(std.testing.allocator, &id_edge);
    defer edge_pr.deinit();
    try std.testing.expect(edge_pr.packed_layout);
    try std.testing.expectEqual(@as(u32, 0), edge_pr.rank(max_packed_id, 0));

    // The upper rank boundary is exact too: rank+1 fills all 28 bits without
    // overflowing the u64 entry or changing either 18-bit operand.
    const max_rank: u32 = @intCast(packed_rank_count_max - 1);
    const entry = packPairEntry(max_packed_id, max_packed_id, max_rank);
    const decoded_rank: u32 = @intCast((entry >> packed_rank_shift) - 1);
    try std.testing.expectEqual(max_rank, decoded_rank);
    const expected_pair = (@as(u64, max_packed_id) << packed_id_bits) | max_packed_id;
    try std.testing.expectEqual(expected_pair, entry & packed_pair_mask);
}
