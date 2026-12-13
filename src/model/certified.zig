const std = @import("std");

/// Immutable, model-owned proof that encoding a vocabulary entry's raw bytes
/// with ordinary BPE produces exactly that entry. Certification is deliberately
/// independent of vocabulary membership: unreachable entries remain unset.
pub const Certified = struct {
    pub const length_max = 16;

    words: []const u64,
    certified_count: u32 = 0,
    eligible_count: u32 = 0,
    certified_by_length: [length_max + 1]u32 = @splat(0),
    eligible_by_length: [length_max + 1]u32 = @splat(0),

    pub fn empty() Certified {
        return .{ .words = &.{} };
    }

    pub fn contains(self: *const Certified, id: u32) bool {
        const word_index = @as(usize, id) >> 6;
        if (word_index >= self.words.len) return false;
        const bit_index: u6 = @intCast(id & 63);
        return (self.words[word_index] & (@as(u64, 1) << bit_index)) != 0;
    }

    pub fn byteCount(self: *const Certified) usize {
        return self.words.len * @sizeOf(u64);
    }

    pub fn deinit(self: *Certified, allocator: std.mem.Allocator) void {
        if (self.words.len != 0) allocator.free(self.words);
        self.* = undefined;
    }
};

/// Runs the production baseline encoder once per eligible ordinary vocabulary
/// entry. The caller supplies the fully constructed model so initialization,
/// merge ranks, and tie-breaking are exactly those used by normal encoding.
pub fn build(
    allocator: std.mem.Allocator,
    model: anytype,
) error{OutOfMemory}!Certified {
    const bpe = @import("../encode/bpe.zig");

    if (model.ignore_merges) return Certified.empty();

    const word_count = (@as(usize, model.vocab_len) + 63) / 64;
    const words = try allocator.alloc(u64, word_count);
    errdefer allocator.free(words);
    @memset(words, 0);

    var result = Certified{
        .words = words,
    };
    var scratch: bpe.Scratch = .{};
    defer scratch.deinit(allocator);
    var output: std.ArrayList(u32) = .empty;
    defer output.deinit(allocator);

    for (0..model.vocab_len) |id_usize| {
        const id: u32 = @intCast(id_usize);
        const bytes = model.vocabString(id);
        if (bytes.len < 2 or bytes.len > Certified.length_max) continue;
        if (model.addedById(id) != null) continue;

        result.eligible_count += 1;
        result.eligible_by_length[bytes.len] += 1;
        output.clearRetainingCapacity();
        bpe.encode(allocator, model, &scratch, bytes, &output) catch |err| {
            switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.Unsupported => unreachable,
            }
        };
        if (output.items.len != 1) continue;
        if (output.items[0] != id) continue;

        const word_index = id_usize >> 6;
        const bit_index: u6 = @intCast(id & 63);
        words[word_index] |= @as(u64, 1) << bit_index;
        result.certified_count += 1;
        result.certified_by_length[bytes.len] += 1;
    }

    return result;
}

test "empty certification contains no vocabulary id" {
    // The empty representation is used by ignore_merges models and must be
    // inert even for the largest external id.
    const certified = Certified.empty();
    try std.testing.expect(!certified.contains(0));
    try std.testing.expect(!certified.contains(std.math.maxInt(u32)));
    try std.testing.expectEqual(@as(usize, 0), certified.byteCount());
}
