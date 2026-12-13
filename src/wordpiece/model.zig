const std = @import("std");
const linmaxmatch = @import("linmaxmatch.zig");
const pipeline = @import("pipeline.zig");
const utf8 = @import("utf8.zig");

pub const CompileError = error{
    OutOfMemory,
    InvalidJson,
    UnsupportedPipeline,
    InvalidVocab,
};

/// The fused front end provisions exactly enough storage for this configured
/// limit. Other limits are rejected during compilation rather than clamped.
pub const max_input_chars_per_word: u32 = 100;

pub const AddedToken = struct {
    id: u32,
    content: []const u8,
};

// Matcher order is longest first. The contents are static because compilation
// accepts exactly these five entries and verifies their aliases in the vocab.
const pinned_added = [5]AddedToken{
    .{ .id = 103, .content = "[MASK]" },
    .{ .id = 0, .content = "[PAD]" },
    .{ .id = 100, .content = "[UNK]" },
    .{ .id = 101, .content = "[CLS]" },
    .{ .id = 102, .content = "[SEP]" },
};

const BytesIndex = struct {
    slots: []u32,
    prefix_len: u8,

    fn build(
        allocator: std.mem.Allocator,
        vocab_strings: []const u8,
        vocab_offsets: []const u32,
        prefix_len: u8,
    ) CompileError!BytesIndex {
        std.debug.assert(prefix_len == 0 or prefix_len == 2);
        const vocab_len = vocab_offsets.len - 1;
        var capacity: usize = 1;
        while (capacity / 2 < vocab_len) {
            if (capacity > std.math.maxInt(usize) / 2) return error.InvalidVocab;
            capacity *= 2;
        }
        const slots = try allocator.alloc(u32, capacity);
        errdefer allocator.free(slots);
        @memset(slots, 0);

        const result = BytesIndex{ .slots = slots, .prefix_len = prefix_len };
        for (0..vocab_len) |id| {
            const full_bytes = entryBytes(vocab_strings, vocab_offsets, 0, id);
            if (prefix_len == 2) {
                if (!std.mem.startsWith(u8, full_bytes, "##")) continue;
            }
            const bytes = entryBytes(vocab_strings, vocab_offsets, prefix_len, id);
            var slot = initialSlot(result.slots, bytes);
            var probes: usize = 0;
            var inserted = false;
            while (probes < result.slots.len) : (probes += 1) {
                const slot_value = result.slots[slot];
                if (slot_value == 0) {
                    result.slots[slot] = @intCast(id + 1);
                    inserted = true;
                    break;
                }
                const other_id: usize = slot_value - 1;
                const other = entryBytes(
                    vocab_strings,
                    vocab_offsets,
                    prefix_len,
                    other_id,
                );
                if (std.mem.eql(u8, bytes, other)) return error.InvalidVocab;
                slot = (slot + 1) & (result.slots.len - 1);
            }
            if (!inserted) return error.InvalidVocab;
        }
        return result;
    }

    fn deinit(self: *BytesIndex, allocator: std.mem.Allocator) void {
        allocator.free(self.slots);
        self.* = undefined;
    }

    fn get(
        self: *const BytesIndex,
        vocab_strings: []const u8,
        vocab_offsets: []const u32,
        bytes: []const u8,
    ) ?u32 {
        if (self.slots.len == 0) return null;
        var slot = initialSlot(self.slots, bytes);
        var probes: usize = 0;
        while (probes < self.slots.len) : (probes += 1) {
            const slot_value = self.slots[slot];
            if (slot_value == 0) return null;
            const id: usize = slot_value - 1;
            const candidate = entryBytes(
                vocab_strings,
                vocab_offsets,
                self.prefix_len,
                id,
            );
            if (std.mem.eql(u8, bytes, candidate)) return @intCast(id);
            slot = (slot + 1) & (self.slots.len - 1);
        }
        return null;
    }
};

fn initialSlot(slots: []const u32, bytes: []const u8) usize {
    std.debug.assert(slots.len > 0);
    const mask: u64 = slots.len - 1;
    return @intCast(std.hash.Wyhash.hash(0, bytes) & mask);
}

fn entryBytes(
    vocab_strings: []const u8,
    vocab_offsets: []const u32,
    prefix_len: u8,
    id: usize,
) []const u8 {
    std.debug.assert(id + 1 < vocab_offsets.len);
    const start = vocab_offsets[id] + prefix_len;
    const end = vocab_offsets[id + 1];
    std.debug.assert(start <= end);
    std.debug.assert(end <= vocab_strings.len);
    return vocab_strings[start..end];
}

pub const Model = struct {
    vocab_strings: []const u8,
    vocab_offsets: []const u32,
    vocab_len: u32,
    unk_id: u32,
    added: [5]AddedToken,
    base_index: BytesIndex,
    continuation_index: BytesIndex,
    automaton: linmaxmatch.Automaton,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *Model) void {
        const allocator = self.allocator;
        self.automaton.deinit(allocator);
        self.continuation_index.deinit(allocator);
        self.base_index.deinit(allocator);
        allocator.free(self.vocab_offsets);
        allocator.free(self.vocab_strings);
        self.* = undefined;
    }

    pub fn vocabString(self: *const Model, id: u32) []const u8 {
        std.debug.assert(id < self.vocab_len);
        return entryBytes(self.vocab_strings, self.vocab_offsets, 0, id);
    }

    pub fn lookupBase(self: *const Model, bytes: []const u8) ?u32 {
        return self.base_index.get(self.vocab_strings, self.vocab_offsets, bytes);
    }

    pub fn lookupContinuation(self: *const Model, bytes: []const u8) ?u32 {
        return self.continuation_index.get(
            self.vocab_strings,
            self.vocab_offsets,
            bytes,
        );
    }
};

/// Packs an id-indexed vocabulary and builds exact base and continuation maps.
/// This is also the small-model construction primitive used by kernel tests.
pub fn initFromVocab(
    allocator: std.mem.Allocator,
    vocab: []const []const u8,
    unk_id: u32,
) CompileError!Model {
    if (vocab.len == 0) return error.InvalidVocab;
    if (vocab.len > std.math.maxInt(u32)) return error.InvalidVocab;
    if (unk_id >= vocab.len) return error.InvalidVocab;

    var pool_len: usize = 0;
    for (vocab) |bytes| {
        if (bytes.len == 0) return error.InvalidVocab;
        utf8.validate(bytes) catch return error.InvalidVocab;
        const sum = @addWithOverflow(pool_len, bytes.len);
        if (sum[1] != 0) return error.InvalidVocab;
        pool_len = sum[0];
        if (pool_len > std.math.maxInt(u32)) return error.InvalidVocab;
    }

    const vocab_strings = try allocator.alloc(u8, pool_len);
    errdefer allocator.free(vocab_strings);
    const vocab_offsets = try allocator.alloc(u32, vocab.len + 1);
    errdefer allocator.free(vocab_offsets);

    var pool_offset: usize = 0;
    for (vocab, 0..) |bytes, id| {
        vocab_offsets[id] = @intCast(pool_offset);
        @memcpy(vocab_strings[pool_offset..][0..bytes.len], bytes);
        pool_offset += bytes.len;
    }
    vocab_offsets[vocab.len] = @intCast(pool_offset);
    std.debug.assert(pool_offset == pool_len);

    var base_index = try BytesIndex.build(
        allocator,
        vocab_strings,
        vocab_offsets,
        0,
    );
    errdefer base_index.deinit(allocator);
    var continuation_index = try BytesIndex.build(
        allocator,
        vocab_strings,
        vocab_offsets,
        2,
    );
    errdefer continuation_index.deinit(allocator);
    var automaton = try linmaxmatch.build(
        allocator,
        vocab_strings,
        vocab_offsets,
    );
    errdefer automaton.deinit(allocator);

    return .{
        .vocab_strings = vocab_strings,
        .vocab_offsets = vocab_offsets,
        .vocab_len = @intCast(vocab.len),
        .unk_id = unk_id,
        .added = pinned_added,
        .base_index = base_index,
        .continuation_index = continuation_index,
        .automaton = automaton,
        .allocator = allocator,
    };
}

pub fn compileFromJson(
    allocator: std.mem.Allocator,
    json: []const u8,
) CompileError!Model {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, json, .{}) catch |err| {
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.InvalidJson,
        };
    };
    defer parsed.deinit();
    if (parsed.value != .object) return error.UnsupportedPipeline;
    const root = parsed.value.object;
    try pipeline.validate(root);

    const model_object = root.get("model").?.object;
    const configured_limit = model_object.get("max_input_chars_per_word").?;
    std.debug.assert(configured_limit == .integer);
    if (configured_limit.integer != @as(i64, max_input_chars_per_word)) {
        return error.UnsupportedPipeline;
    }
    const vocab = model_object.get("vocab").?.object;
    std.debug.assert(vocab.count() == pipeline.pinned_vocab_len);

    const entries = try allocator.alloc([]const u8, vocab.count());
    defer allocator.free(entries);
    const seen = try allocator.alloc(bool, vocab.count());
    defer allocator.free(seen);
    @memset(seen, false);

    var iterator = vocab.iterator();
    var remaining = vocab.count();
    while (iterator.next()) |entry| {
        if (entry.value_ptr.* != .integer) return error.InvalidVocab;
        const integer = entry.value_ptr.*.integer;
        if (integer < 0) return error.InvalidVocab;
        if (integer >= @as(i64, @intCast(entries.len))) return error.InvalidVocab;
        const id: usize = @intCast(integer);
        if (seen[id]) return error.InvalidVocab;
        seen[id] = true;
        entries[id] = entry.key_ptr.*;
        remaining -= 1;
    }
    if (remaining != 0) return error.InvalidVocab;

    try expectVocabId(entries, "[PAD]", 0);
    try expectVocabId(entries, "[UNK]", 100);
    try expectVocabId(entries, "[CLS]", 101);
    try expectVocabId(entries, "[SEP]", 102);
    try expectVocabId(entries, "[MASK]", 103);

    const model = try initFromVocab(allocator, entries, 100);
    std.debug.assert(model.vocab_len == pipeline.pinned_vocab_len);
    return model;
}

fn expectVocabId(
    entries: []const []const u8,
    bytes: []const u8,
    expected_id: u32,
) CompileError!void {
    std.debug.assert(expected_id < entries.len);
    if (!std.mem.eql(u8, entries[expected_id], bytes)) return error.InvalidVocab;
}

test "vocabulary indexes distinguish base and continuation spellings" {
    // The continuation index strips ## only for lookup; vocabString retains it.
    const vocab = [_][]const u8{ "[UNK]", "play", "##ing" };
    var model = try initFromVocab(std.testing.allocator, &vocab, 0);
    defer model.deinit();
    try std.testing.expectEqual(@as(?u32, 1), model.lookupBase("play"));
    try std.testing.expectEqual(@as(?u32, 2), model.lookupBase("##ing"));
    try std.testing.expectEqual(@as(?u32, 2), model.lookupContinuation("ing"));
    try std.testing.expectEqual(@as(?u32, null), model.lookupContinuation("play"));
    try std.testing.expectEqualStrings("##ing", model.vocabString(2));
}

test {
    _ = &linmaxmatch;
}

test "duplicate vocabulary strings fail closed" {
    // Dense ids alone are insufficient: an exact byte index must be a bijection.
    const vocab = [_][]const u8{ "[UNK]", "same", "same" };
    try std.testing.expectError(
        error.InvalidVocab,
        initFromVocab(std.testing.allocator, &vocab, 0),
    );
}
