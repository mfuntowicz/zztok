const std = @import("std");

/// Normalized pretokens larger than this retain no key or result in the cache.
/// The test-only encoder histogram measures whether this bound needs tuning.
pub const key_bytes_max = 64;
/// Eight ids cover ordinary word segmentations without inflating every slot.
pub const id_count_max = 8;

const CacheEntry = struct {
    key: [key_bytes_max]u8,
    ids: [id_count_max]u32,
    hash: u64,
    key_len: u8,
    id_len: u8,
};

/// Returns a fixed-capacity, direct-mapped cache with fully inline entries.
/// Occupancy is cleared separately so initialization need not erase every key.
pub fn PieceCache(comptime capacity: usize) type {
    if (capacity == 0) @compileError("PieceCache capacity must be nonzero");
    if (!std.math.isPowerOfTwo(capacity)) {
        @compileError("PieceCache capacity must be a power of two");
    }

    return struct {
        entries: [capacity]CacheEntry,
        occupied: [capacity]bool,
        pending_hash: u64,
        pending_key: ?[]const u8,

        const Self = @This();

        pub const empty: Self = .{
            .entries = undefined,
            .occupied = @splat(false),
            .pending_hash = 0,
            .pending_key = null,
        };

        /// A returned slice remains valid until the next put into this cache.
        /// The caller appends it before another lookup, so no allocation or
        /// borrowed normalization-buffer storage occurs on a hit.
        pub fn get(self: *Self, key: []const u8) ?[]const u32 {
            if (key.len > key_bytes_max) {
                self.pending_key = null;
                return null;
            }

            const hash = hashKey(key);
            const slot = cacheIndex(hash, capacity);
            if (self.occupied[slot]) {
                const entry = &self.entries[slot];
                if (entry.hash == hash) {
                    if (entry.key_len == key.len) {
                        if (std.mem.eql(u8, entry.key[0..entry.key_len], key)) {
                            self.pending_key = null;
                            return entry.ids[0..entry.id_len];
                        }
                    }
                }
            }

            // This transient borrow only avoids hashing twice between a miss
            // and its immediate put. Occupied entries always own their bytes.
            self.pending_hash = hash;
            self.pending_key = key;
            return null;
        }

        pub fn put(self: *Self, key: []const u8, ids: []const u32) void {
            if (key.len > key_bytes_max or ids.len > id_count_max) {
                self.pending_key = null;
                return;
            }
            std.debug.assert(key.len <= key_bytes_max);
            std.debug.assert(ids.len <= id_count_max);

            var hash = hashKey(key);
            if (self.pending_key) |pending_key| {
                if (pending_key.ptr == key.ptr and pending_key.len == key.len) {
                    hash = self.pending_hash;
                }
            }
            self.pending_key = null;

            const slot = cacheIndex(hash, capacity);
            self.occupied[slot] = false;
            const entry = &self.entries[slot];
            entry.hash = hash;
            entry.key_len = @intCast(key.len);
            entry.id_len = @intCast(ids.len);
            @memcpy(entry.key[0..key.len], key);
            @memcpy(entry.ids[0..ids.len], ids);
            self.occupied[slot] = true;
        }
    };
}

fn hashKey(bytes: []const u8) u64 {
    var hash: u64 = 0xcbf29ce484222325;
    for (bytes) |byte| {
        hash ^= byte;
        hash *%= 0x100000001b3;
    }
    return hash;
}

fn cacheIndex(hash: u64, capacity: usize) usize {
    std.debug.assert(capacity > 0);
    std.debug.assert(std.math.isPowerOfTwo(capacity));
    return @intCast(hash & @as(u64, capacity - 1));
}

test "cache owns exact keys and bypasses oversized entries" {
    // Mutating the source after insertion must not alter the owned key. Equal
    // hashes alone are insufficient, and oversized results must remain misses.
    const Cache = PieceCache(4);
    var cache: Cache = .empty;
    var source = [_]u8{ 'a', 'b', 'c' };
    try std.testing.expect(cache.get(&source) == null);
    cache.put(&source, &.{ 7, 8 });
    @memcpy(&source, "xyz");
    try std.testing.expectEqualSlices(u32, &.{ 7, 8 }, cache.get("abc").?);
    try std.testing.expect(cache.get("xyz") == null);

    const long_key: [key_bytes_max + 1]u8 = @splat('k');
    try std.testing.expect(cache.get(&long_key) == null);
    cache.put(&long_key, &.{1});
    try std.testing.expect(cache.get(&long_key) == null);

    const long_ids: [id_count_max + 1]u32 = @splat(3);
    cache.put("short", &long_ids);
    try std.testing.expect(cache.get("short") == null);
}
