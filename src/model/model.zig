const std = @import("std");

const index = @import("index.zig");
const certified_module = @import("certified.zig");

pub const Certified = certified_module.Certified;
pub const PairRank = index.PairRank;
pub const BytesToId = index.BytesToId;
pub const DensePairRank = index.DensePairRank;
pub const BoundaryBitmap = index.BoundaryBitmap;

pub const Merge = index.Merge;

pub const AddedToken = struct {
    id: u32,
    content: []const u8,
    special: bool,
};

pub const Grammar = enum {
    gpt2_split_byte_level,
    gpt2_plain_byte_level,
    llama3_split_byte_level,
    deepseek_v4_triple_split,
};

pub const Normalizer = enum {
    nfc,
    none,
    identity,
};

/// Returns the standard GPT-2 byte-to-Unicode image. There are 68, not 72,
/// bytes outside the three direct ranges; they map to U+0100 through U+0143.
fn makeByteToUnicode() [256]u21 {
    var result: [256]u21 = undefined;
    var extra_codepoint: u21 = 0x100;
    for (0..256) |byte_index| {
        const byte: u8 = @intCast(byte_index);
        const direct = (byte >= '!' and byte <= '~') or
            (byte >= 0xa1 and byte <= 0xac) or
            (byte >= 0xae and byte <= 0xff);
        if (direct) {
            result[byte_index] = byte;
        } else {
            result[byte_index] = extra_codepoint;
            extra_codepoint += 1;
        }
    }
    std.debug.assert(extra_codepoint == 0x144);
    return result;
}

fn makeByteInverse() [512]u16 {
    var result: [512]u16 = @splat(0xffff);
    for (byte_to_unicode, 0..) |codepoint, byte_index| {
        std.debug.assert(codepoint < result.len);
        result[codepoint] = @intCast(byte_index);
    }
    return result;
}

pub const byte_to_unicode: [256]u21 = makeByteToUnicode();
pub const canonical_byte_inverse: [512]u16 = makeByteInverse();
pub const default_unicode_version: [4]u8 = .{ '1', '7', '.', '0' };

/// Long entries retain the pool representation; short words store their length
/// in the high byte so a little-endian u64 store emits up to seven payload bytes.
pub const inline_vocab_long: u64 = 0xff00000000000000;

pub fn packInlineVocabEntry(bytes: []const u8) u64 {
    if (bytes.len > 7) return inline_vocab_long;
    var word = @as(u64, @intCast(bytes.len)) << 56;
    for (bytes, 0..) |byte, byte_index| {
        word |= @as(u64, byte) << @intCast(byte_index * 8);
    }
    return word;
}

comptime {
    std.debug.assert(@sizeOf(Merge) == 12);
    std.debug.assert(byte_to_unicode[0x20] == 0x120);
    std.debug.assert(byte_to_unicode[0xff] == 0xff);
    std.debug.assert(canonical_byte_inverse[0x20] == 0xffff);
    std.debug.assert(canonical_byte_inverse[0x120] == 0x20);
    for (byte_to_unicode) |codepoint| {
        // The literal ASCII merge separator cannot occur inside either side.
        std.debug.assert(codepoint != 0x20);
    }
}

/// Ownership transferred to `Model` only when construction succeeds. The
/// caller retains its cleanup obligation on every error path.
pub const OwnedData = struct {
    vocab_strings: []u8,
    vocab_offsets: []u32,
    merges: []Merge,
    byte_to_id: [256]u32,
    /// Added contents are owned individually. Construction puts this slice
    /// in ascending-id order and a duplicate in matcher order.
    added: []AddedToken,
    unicode_version: [4]u8,
    inline_vocab: ?[]u64 = null,
    grammar: Grammar = .gpt2_split_byte_level,
    normalizer: Normalizer = .nfc,
    ignore_merges: bool = false,

    pub fn deinit(self: *OwnedData, allocator: std.mem.Allocator) void {
        for (self.added) |added_token| {
            allocator.free(added_token.content);
        }
        allocator.free(self.added);
        allocator.free(self.merges);
        allocator.free(self.vocab_offsets);
        allocator.free(self.vocab_strings);
        if (self.inline_vocab) |entries| allocator.free(entries);
        self.* = undefined;
    }
};

pub const Model = struct {
    // Cold data is owned and immutable after construction.
    vocab_strings: []const u8,
    vocab_offsets: []const u32,
    inline_vocab: ?[]const u64 = null,
    vocab_len: u32,
    merges: []const Merge,
    merge_len: u32,
    byte_to_id: [256]u32,
    /// Matcher order: content length descending, then bytes, then id.
    added: []const AddedToken,
    added_len: u32,
    max_piece_len: u32,
    grammar: Grammar,
    normalizer: Normalizer,
    ignore_merges: bool,
    unicode_version: [4]u8,

    // Runtime indexes are built once and immutable after construction.
    pair_rank: *const PairRank,
    bytes_to_id: *const BytesToId,
    dense_pair_rank: *const DensePairRank,
    boundary_bitmap: *const BoundaryBitmap,
    /// Set bits prove that ordinary BPE emits exactly the indexed whole piece.
    certified: Certified,

    /// Unicode scalar value to original byte; 0xffff marks an unmapped value.
    byte_inverse: [512]u16,
    /// Decode order: ascending external id, with contents shared with `added`.
    added_by_id: []const AddedToken,
    allocator: std.mem.Allocator,

    pub fn vocabString(self: *const Model, id: u32) []const u8 {
        std.debug.assert(id < self.vocab_len);
        std.debug.assert(self.vocab_offsets.len == @as(usize, self.vocab_len) + 1);
        const start = self.vocab_offsets[id];
        const end = self.vocab_offsets[@as(usize, id) + 1];
        std.debug.assert(start <= end);
        std.debug.assert(end <= self.vocab_strings.len);
        return self.vocab_strings[start..end];
    }

    pub fn addedById(self: *const Model, id: u32) ?*const AddedToken {
        var low: usize = 0;
        var high: usize = self.added_by_id.len;
        while (low < high) {
            const middle = low + (high - low) / 2;
            const candidate_id = self.added_by_id[middle].id;
            if (candidate_id < id) {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        if (low < self.added_by_id.len) {
            if (self.added_by_id[low].id == id) {
                return &self.added_by_id[low];
            }
        }
        return null;
    }

    pub fn addedString(self: *const Model, id: u32) ?[]const u8 {
        const added_token = self.addedById(id) orelse return null;
        return added_token.content;
    }

    /// Builds the remaining indexes around an already-built byte index.
    /// Ownership of `owned` and `bytes_index` transfers only on success.
    pub fn createOwnedWithBytesIndex(
        allocator: std.mem.Allocator,
        owned: OwnedData,
        bytes_index: *BytesToId,
    ) !*Model {
        std.debug.assert(owned.vocab_offsets.len > 0);
        std.debug.assert(owned.vocab_offsets.len - 1 <= std.math.maxInt(u32));
        std.debug.assert(owned.merges.len < index.NONE);
        std.debug.assert(owned.added.len <= std.math.maxInt(u32));

        const pair_rank = try PairRank.build(allocator, owned.merges);
        errdefer pair_rank.deinit();
        const dense_pair_rank = try DensePairRank.build(
            allocator,
            owned.merges,
            owned.vocab_strings,
            owned.vocab_offsets,
            owned.byte_to_id,
        );
        errdefer dense_pair_rank.deinit();
        const boundary_bitmap = try BoundaryBitmap.build(
            allocator,
            owned.merges,
            owned.vocab_strings,
            owned.vocab_offsets,
        );
        errdefer boundary_bitmap.deinit();

        std.sort.pdq(AddedToken, owned.added, {}, addedIdLessThan);
        const matcher_added = try allocator.dupe(AddedToken, owned.added);
        errdefer allocator.free(matcher_added);
        std.sort.pdq(AddedToken, matcher_added, {}, addedMatcherLessThan);

        var max_piece_len: u32 = 0;
        for (0..owned.vocab_offsets.len - 1) |id| {
            const piece_len = owned.vocab_offsets[id + 1] - owned.vocab_offsets[id];
            max_piece_len = @max(max_piece_len, piece_len);
        }

        const self = try allocator.create(Model);
        self.* = .{
            .vocab_strings = owned.vocab_strings,
            .vocab_offsets = owned.vocab_offsets,
            .inline_vocab = owned.inline_vocab,
            .vocab_len = @intCast(owned.vocab_offsets.len - 1),
            .merges = owned.merges,
            .merge_len = @intCast(owned.merges.len),
            .byte_to_id = owned.byte_to_id,
            .added = matcher_added,
            .added_len = @intCast(matcher_added.len),
            .max_piece_len = max_piece_len,
            .grammar = owned.grammar,
            .normalizer = owned.normalizer,
            .ignore_merges = owned.ignore_merges,
            .unicode_version = owned.unicode_version,
            .pair_rank = pair_rank,
            .bytes_to_id = bytes_index,
            .dense_pair_rank = dense_pair_rank,
            .boundary_bitmap = boundary_bitmap,
            .certified = Certified.empty(),
            .byte_inverse = canonical_byte_inverse,
            .added_by_id = owned.added,
            .allocator = allocator,
        };
        self.certified = certified_module.build(allocator, self) catch |err| {
            allocator.destroy(self);
            return err;
        };
        return self;
    }

    /// Builds all indexes. Ownership of `owned` transfers only on success.
    pub fn createOwned(allocator: std.mem.Allocator, owned: OwnedData) !*Model {
        const bytes_index = try BytesToId.build(
            allocator,
            owned.vocab_strings,
            owned.vocab_offsets,
        );
        errdefer bytes_index.deinit();
        return createOwnedWithBytesIndex(allocator, owned, bytes_index);
    }

    pub fn deinit(self: *Model) void {
        const allocator = self.allocator;
        self.certified.deinit(allocator);
        @constCast(self.boundary_bitmap).deinit();
        @constCast(self.dense_pair_rank).deinit();
        @constCast(self.bytes_to_id).deinit();
        @constCast(self.pair_rank).deinit();
        for (self.added_by_id) |added_token| {
            allocator.free(added_token.content);
        }
        allocator.free(self.added_by_id);
        allocator.free(self.added);
        allocator.free(self.merges);
        allocator.free(self.vocab_offsets);
        allocator.free(self.vocab_strings);
        if (self.inline_vocab) |entries| allocator.free(entries);
        allocator.destroy(self);
    }
};

fn addedIdLessThan(_: void, left: AddedToken, right: AddedToken) bool {
    return left.id < right.id;
}

fn addedMatcherLessThan(_: void, left: AddedToken, right: AddedToken) bool {
    if (left.content.len != right.content.len) {
        return left.content.len > right.content.len;
    }
    const order = std.mem.order(u8, left.content, right.content);
    if (order != .eq) {
        return order == .lt;
    }
    return left.id < right.id;
}

test "inline vocabulary words preserve seven bytes and mark longer entries" {
    // The fixed-width representation must round-trip arbitrary bytes, while an
    // eight-byte entry selects the pool fallback instead of truncating output.
    const bytes = [_]u8{ 0, 0xff, 'a', 0x80, 'b', 0xc3, 0xa9 };
    const word = packInlineVocabEntry(&bytes);
    var stored: [8]u8 = undefined;
    std.mem.writeInt(u64, &stored, word, .little);
    try std.testing.expectEqualSlices(u8, &bytes, stored[0..7]);
    try std.testing.expectEqual(@as(u8, 7), stored[7]);

    const long = [_]u8{ '0', '1', '2', '3', '4', '5', '6', '7' };
    try std.testing.expectEqual(inline_vocab_long, packInlineVocabEntry(&long));
    try std.testing.expectEqual(@as(u64, 0), packInlineVocabEntry(&.{}));
}

fn createInlineTestModel(allocator: std.mem.Allocator) !*Model {
    const vocab_strings = try allocator.dupe(u8, "A");
    errdefer allocator.free(vocab_strings);
    const vocab_offsets = try allocator.dupe(u32, &.{ 0, 1 });
    errdefer allocator.free(vocab_offsets);
    const merges = try allocator.alloc(Merge, 0);
    errdefer allocator.free(merges);
    const added = try allocator.alloc(AddedToken, 0);
    errdefer allocator.free(added);
    const entries = try allocator.alloc(u64, 1);
    errdefer allocator.free(entries);
    entries[0] = packInlineVocabEntry("A");
    var byte_to_id: [256]u32 = @splat(index.NONE);
    byte_to_id['A'] = 0;

    return Model.createOwned(allocator, .{
        .vocab_strings = vocab_strings,
        .vocab_offsets = vocab_offsets,
        .merges = merges,
        .byte_to_id = byte_to_id,
        .added = added,
        .unicode_version = default_unicode_version,
        .inline_vocab = entries,
    });
}

test "owned model construction carries the inline vocabulary" {
    // Ownership transfer is the model's copy path: the immutable table must
    // survive construction and be released by Model.deinit exactly once.
    const model = try createInlineTestModel(std.testing.allocator);
    defer model.deinit();
    try std.testing.expect(model.inline_vocab != null);
    try std.testing.expectEqual(@as(usize, 1), model.inline_vocab.?.len);
    try std.testing.expectEqual(packInlineVocabEntry("A"), model.inline_vocab.?[0]);
}

test "GPT-2 byte image is a bijection over all 256 byte values" {
    // Exhausting both directions catches omissions in the three direct ranges
    // and off-by-one errors in the supplementary code-point range.
    for (byte_to_unicode, 0..) |codepoint, byte_index| {
        try std.testing.expectEqual(
            @as(u16, @intCast(byte_index)),
            canonical_byte_inverse[codepoint],
        );
    }
    try std.testing.expectEqual(@as(u16, 0xffff), canonical_byte_inverse[0x20]);
    try std.testing.expectEqual(@as(u16, 0x20), canonical_byte_inverse[0x120]);
}
