const std = @import("std");
const model_module = @import("../model/model.zig");

const Model = model_module.Model;
const AddedToken = model_module.AddedToken;

pub const DecodeError = error{
    InvalidId,
    Overflow,
};

pub const SliceOutcome = union(enum) {
    ok: usize,
    space_left: usize,
};

/// Returns the exact decoded size while validating every id.
/// No output is produced, so all failures happen before a caller buffer changes.
pub fn countDecodeBytes(model: *const Model, ids: []const u32) DecodeError!usize {
    var required_bytes: usize = 0;
    for (ids) |id| {
        const bytes = try entryForId(model, id);
        const sum = @addWithOverflow(required_bytes, bytes.len);
        if (sum[1] != 0) return error.Overflow;
        required_bytes = sum[0];
    }
    return required_bytes;
}

// Tokbench decodes 10 KiB documents. Bounded stack scratch covers those calls
// without allocation or per-thread retained memory; larger documents retain
// the two-pass fallback rather than imposing an unbounded stack footprint.
const scratch_capacity: usize = 16 * 1024;
const inline_store_padding: usize = 8;

/// Worker-owned storage is an implementation detail of the worker decode path.
/// The ceiling bounds retained decoded bytes; eight additional bytes permit the
/// final fixed-width inline store without exposing padding to the caller.
pub const Scratch = struct {
    bytes: std.ArrayList(u8) = .empty,
    allocator: std.mem.Allocator,
    retention_bytes_max: usize,

    pub fn init(allocator: std.mem.Allocator, retention_bytes_max: usize) Scratch {
        return .{
            .allocator = allocator,
            .retention_bytes_max = retention_bytes_max,
        };
    }

    pub fn deinit(self: *Scratch) void {
        self.bytes.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn reset(self: *Scratch) void {
        self.bytes.items.len = 0;
    }

    fn reserve(self: *Scratch, logical_bytes: usize) bool {
        if (logical_bytes > self.retention_bytes_max) return false;
        const minimum_capacity = std.math.add(
            usize,
            logical_bytes,
            inline_store_padding,
        ) catch return false;
        if (self.bytes.capacity >= minimum_capacity) return true;

        const capacity_limit = std.math.add(
            usize,
            self.retention_bytes_max,
            inline_store_padding,
        ) catch std.math.maxInt(usize);
        const doubled_capacity = std.math.mul(
            usize,
            self.bytes.capacity,
            2,
        ) catch capacity_limit;
        const new_capacity = @min(
            capacity_limit,
            @max(minimum_capacity, doubled_capacity),
        );
        self.bytes.ensureTotalCapacityPrecise(
            self.allocator,
            new_capacity,
        ) catch return false;
        return true;
    }
};

/// Decodes through private scratch, so invalid ids leave the caller untouched
/// without resolving every id twice. Bytes are returned verbatim, including
/// sequences that are not UTF-8.
pub fn decodeSlice(
    model: *const Model,
    ids: []const u32,
    out: []u8,
) DecodeError!SliceOutcome {
    return decodeSliceInternal(model, ids, out, null);
}

/// Uses retained scratch only after the bounded stack path fills. Allocation
/// failure and ceiling exhaustion retain the original two-pass behavior.
pub fn decodeSliceScratch(
    model: *const Model,
    ids: []const u32,
    out: []u8,
    worker_scratch: *Scratch,
) DecodeError!SliceOutcome {
    return decodeSliceInternal(model, ids, out, worker_scratch);
}

const ResolvedEntry = union(enum) {
    inline_word: u64,
    bytes: []const u8,

    fn len(self: ResolvedEntry) usize {
        return switch (self) {
            .inline_word => |word| @intCast(word >> 56),
            .bytes => |bytes| bytes.len,
        };
    }

    fn write(self: ResolvedEntry, target: []u8) usize {
        std.debug.assert(target.len >= inline_store_padding);
        switch (self) {
            .inline_word => |word| {
                std.mem.writeInt(u64, target[0..8], word, .little);
                return @intCast(word >> 56);
            },
            .bytes => |bytes| {
                std.debug.assert(target.len >= bytes.len);
                @memcpy(target[0..bytes.len], bytes);
                return bytes.len;
            },
        }
    }
};

fn resolveEntry(model: *const Model, id: u32) DecodeError!ResolvedEntry {
    if (id < model.vocab_len) {
        if (model.inline_vocab) |entries| {
            const word = entries[id];
            if (word >> 56 <= 7) return .{ .inline_word = word };
        }
        // The compiler has already inverted byte_to_unicode in the vocab pool.
        return .{ .bytes = model.vocabString(id) };
    }
    if (model.addedById(id)) |added_token| {
        // Added content is stored as raw UTF-8 and needs no byte-level inverse.
        return .{ .bytes = added_token.content };
    }
    return error.InvalidId;
}

fn decodeSliceInternal(
    model: *const Model,
    ids: []const u32,
    out: []u8,
    worker_scratch: ?*Scratch,
) DecodeError!SliceOutcome {
    var stack_scratch: [scratch_capacity + inline_store_padding]u8 = undefined;
    var retained_scratch: ?*Scratch = null;
    var required_bytes: usize = 0;
    for (ids) |id| {
        const entry = try resolveEntry(model, id);
        const entry_bytes = entry.len();
        const sum = @addWithOverflow(required_bytes, entry_bytes);
        if (sum[1] != 0) return error.Overflow;

        if (retained_scratch == null) {
            if (sum[0] <= scratch_capacity) {
                const written = entry.write(stack_scratch[required_bytes..]);
                std.debug.assert(written == entry_bytes);
                required_bytes = sum[0];
                continue;
            }
        }

        const scratch = retained_scratch orelse scratch: {
            const initialized = worker_scratch orelse {
                return decodeSliceTwoPass(model, ids, out);
            };
            initialized.bytes.items.len = 0;
            if (!initialized.reserve(sum[0])) {
                return decodeSliceTwoPass(model, ids, out);
            }
            @memcpy(
                initialized.bytes.allocatedSlice()[0..required_bytes],
                stack_scratch[0..required_bytes],
            );
            initialized.bytes.items.len = required_bytes;
            retained_scratch = initialized;
            break :scratch initialized;
        };
        if (!scratch.reserve(sum[0])) {
            return decodeSliceTwoPass(model, ids, out);
        }
        const written = entry.write(scratch.bytes.allocatedSlice()[required_bytes..]);
        std.debug.assert(written == entry_bytes);
        scratch.bytes.items.len = sum[0];
        required_bytes = sum[0];
    }

    const decoded = if (retained_scratch) |scratch|
        scratch.bytes.items[0..required_bytes]
    else
        stack_scratch[0..required_bytes];
    if (required_bytes > out.len) {
        return .{ .space_left = required_bytes };
    }

    @memcpy(out[0..required_bytes], decoded);
    return .{ .ok = required_bytes };
}

fn decodeSliceTwoPass(
    model: *const Model,
    ids: []const u32,
    out: []u8,
) DecodeError!SliceOutcome {
    const required_bytes = try countDecodeBytes(model, ids);
    if (required_bytes > out.len) {
        return .{ .space_left = required_bytes };
    }

    var target_offset: usize = 0;
    for (ids) |id| {
        const bytes = try entryForId(model, id);
        @memcpy(out[target_offset..][0..bytes.len], bytes);
        target_offset += bytes.len;
    }
    std.debug.assert(target_offset == required_bytes);
    return .{ .ok = target_offset };
}

fn entryForId(model: *const Model, id: u32) DecodeError![]const u8 {
    if (id < model.vocab_len) {
        // The compiler has already inverted byte_to_unicode in the vocab pool.
        return model.vocabString(id);
    }
    if (model.addedById(id)) |added| {
        // Added content is stored as raw UTF-8 and needs no byte-level inverse.
        return added.content;
    }
    return error.InvalidId;
}

fn initTestModel(
    model: *Model,
    vocab_offsets: []const u32,
    added_by_id: []const AddedToken,
) void {
    initTestModelWithPool(
        model,
        &test_vocab_strings,
        vocab_offsets,
        added_by_id,
    );
}

fn initTestModelWithPool(
    model: *Model,
    vocab_strings: []const u8,
    vocab_offsets: []const u32,
    added_by_id: []const AddedToken,
) void {
    // Only decode-owned fields are initialized; runtime indexes are never read.
    model.* = undefined;
    model.vocab_strings = vocab_strings;
    model.vocab_offsets = vocab_offsets;
    model.inline_vocab = null;
    model.vocab_len = @intCast(vocab_offsets.len - 1);
    model.added = added_by_id;
    model.added_by_id = added_by_id;
    model.added_len = @intCast(added_by_id.len);
}

const test_vocab_strings = [_]u8{ 'A', 0xc3, 0xa9, ' ', 0x82, 0xe2, 0xac };
const test_vocab_offsets = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
const test_added_by_id = [_]AddedToken{.{
    .id = 7,
    .content = "<|im_end|>",
    .special = true,
}};

fn testModel(model: *Model) void {
    initTestModel(model, &test_vocab_offsets, &test_added_by_id);
}

test "inline vocabulary decoding is identical to pool decoding" {
    // Lengths seven and eight select the inline and pool paths respectively.
    // Added tokens and arbitrary non-UTF-8 bytes must remain exact in both.
    const pool = "A1234567abcdefgh\x00\xff\x80\xc3\xa9\x20\x7f";
    const offsets = [_]u32{ 0, 1, 8, 16, 23 };
    const added_tokens = [_]AddedToken{.{
        .id = 4,
        .content = "<added>",
        .special = true,
    }};
    const words = [_]u64{
        model_module.packInlineVocabEntry(pool[0..1]),
        model_module.packInlineVocabEntry(pool[1..8]),
        model_module.packInlineVocabEntry(pool[8..16]),
        model_module.packInlineVocabEntry(pool[16..23]),
    };
    var pool_model: Model = undefined;
    initTestModelWithPool(&pool_model, pool, &offsets, &added_tokens);
    pool_model.inline_vocab = null;
    var inline_model: Model = undefined;
    initTestModelWithPool(&inline_model, pool, &offsets, &added_tokens);
    inline_model.inline_vocab = &words;

    const ids = [_]u32{ 0, 1, 2, 3, 4, 1, 3, 2, 0 };
    var expected: [128]u8 = @splat(0xa5);
    var actual: [128]u8 = @splat(0xa5);
    const expected_outcome = try decodeSlice(&pool_model, &ids, &expected);
    const actual_outcome = try decodeSlice(&inline_model, &ids, &actual);
    try std.testing.expectEqual(expected_outcome.ok, actual_outcome.ok);
    try std.testing.expectEqualSlices(
        u8,
        expected[0..expected_outcome.ok],
        actual[0..actual_outcome.ok],
    );
    try std.testing.expectEqualSlices(u8, &expected, &actual);

    var short_expected: [3]u8 = @splat(0x5a);
    var short_actual: [3]u8 = @splat(0x5a);
    const short_pool = try decodeSlice(&pool_model, &ids, &short_expected);
    const short_inline = try decodeSlice(&inline_model, &ids, &short_actual);
    try std.testing.expectEqual(short_pool.space_left, short_inline.space_left);
    try std.testing.expectEqualSlices(u8, &short_expected, &short_actual);
}

test "retained decode scratch preserves 16 KiB boundary atomicity" {
    // Exact-fit input stays on the stack. Every larger case crosses into
    // retained scratch, including fixed-width inline stores and added tokens.
    const words = [_]u64{
        model_module.packInlineVocabEntry("A"),
        model_module.packInlineVocabEntry(&.{0xc3}),
        model_module.packInlineVocabEntry(&.{0xa9}),
        model_module.packInlineVocabEntry(" "),
        model_module.packInlineVocabEntry(&.{0x82}),
        model_module.packInlineVocabEntry(&.{0xe2}),
        model_module.packInlineVocabEntry(&.{0xac}),
    };
    var model: Model = undefined;
    testModel(&model);
    model.inline_vocab = &words;
    var scratch: Scratch = .init(std.testing.allocator, 64 * 1024);
    defer scratch.deinit();

    var ids: [16386]u32 = @splat(0);
    var canary: [1639 * 10 + 16]u8 = @splat(0xa5);
    const exact = try decodeSliceScratch(
        &model,
        ids[0..16384],
        canary[0..16384],
        &scratch,
    );
    try std.testing.expectEqual(@as(usize, 16384), exact.ok);
    try std.testing.expectEqual(@as(usize, 0), scratch.bytes.capacity);
    for (canary[0..16384]) |byte| try std.testing.expectEqual(@as(u8, 'A'), byte);
    try std.testing.expectEqual(@as(u8, 0xa5), canary[16384]);

    canary = @splat(0xa5);
    const crossing = try decodeSliceScratch(
        &model,
        ids[0..16385],
        canary[0..16385],
        &scratch,
    );
    try std.testing.expectEqual(@as(usize, 16385), crossing.ok);
    for (canary[0..16385]) |byte| try std.testing.expectEqual(@as(u8, 'A'), byte);
    try std.testing.expectEqual(@as(u8, 0xa5), canary[16385]);

    canary = @splat(0xa5);
    const short = try decodeSliceScratch(
        &model,
        ids[0..16385],
        canary[0..16384],
        &scratch,
    );
    try std.testing.expectEqual(@as(usize, 16385), short.space_left);
    for (canary[0..16385]) |byte| try std.testing.expectEqual(@as(u8, 0xa5), byte);

    ids[16385] = 8;
    canary = @splat(0xa5);
    try std.testing.expectError(
        error.InvalidId,
        decodeSliceScratch(&model, &ids, canary[0..16386], &scratch),
    );
    for (canary[0..16386]) |byte| try std.testing.expectEqual(@as(u8, 0xa5), byte);
    ids[16385] = 0;

    for (ids[0..1639]) |*id| id.* = 7;
    canary = @splat(0xa5);
    const straddle = try decodeSliceScratch(
        &model,
        ids[0..1639],
        canary[0 .. 1639 * 10],
        &scratch,
    );
    try std.testing.expectEqual(@as(usize, 1639 * 10), straddle.ok);
    const token = "<|im_end|>";
    for (canary[0 .. 1639 * 10], 0..) |byte, offset| {
        try std.testing.expectEqual(token[offset % token.len], byte);
    }
    try std.testing.expectEqual(@as(u8, 0xa5), canary[1639 * 10]);

    for (ids[0..1639]) |*id| id.* = 0;
    canary = @splat(0xa5);
    const zero = try decodeSliceScratch(
        &model,
        ids[0..16385],
        canary[0..0],
        &scratch,
    );
    try std.testing.expectEqual(@as(usize, 16385), zero.space_left);
    try std.testing.expectEqual(@as(u8, 0xa5), canary[0]);
}

test "decode scratch ceiling exhaustion uses the original fallback" {
    // Zero disables retention and an exact 16 KiB ceiling rejects 16 KiB + 1.
    // The last ceiling first allocates, then exhausts on the following token.
    var model: Model = undefined;
    testModel(&model);
    const ids: [16386]u32 = @splat(0);
    for ([_]usize{ 0, scratch_capacity, scratch_capacity + 1 }) |ceiling| {
        var scratch: Scratch = .init(std.testing.allocator, ceiling);
        defer scratch.deinit();
        var output: [16386]u8 = @splat(0xa5);
        const outcome = try decodeSliceScratch(&model, &ids, &output, &scratch);
        try std.testing.expectEqual(@as(usize, ids.len), outcome.ok);
        if (ceiling + 1 == ids.len) {
            try std.testing.expect(scratch.bytes.capacity > 0);
        } else {
            try std.testing.expectEqual(@as(usize, 0), scratch.bytes.capacity);
        }
        for (output) |byte| try std.testing.expectEqual(@as(u8, 'A'), byte);

        output = @splat(0xa5);
        const zero = try decodeSliceScratch(&model, &ids, output[0..0], &scratch);
        try std.testing.expectEqual(@as(usize, ids.len), zero.space_left);
        try std.testing.expectEqual(@as(u8, 0xa5), output[0]);
    }
}

test "decode copies vocab and added ids without allocating" {
    // Vocab entries are already raw bytes and added content is already raw UTF-8;
    // both must be copied verbatim rather than inverted a second time.
    var model: Model = undefined;
    testModel(&model);

    var storage: [32]u8 = undefined;
    const vocab_result = try decodeSlice(&model, &.{ 0, 3 }, &storage);
    try std.testing.expectEqual(@as(usize, 2), vocab_result.ok);
    try std.testing.expectEqualSlices(u8, "A ", storage[0..2]);

    const added_result = try decodeSlice(&model, &.{7}, &storage);
    try std.testing.expectEqual(@as(usize, 10), added_result.ok);
    try std.testing.expectEqualSlices(u8, "<|im_end|>", storage[0..10]);
}

test "decode joins byte fragments across token boundaries" {
    // Individual ids may decode to invalid UTF-8 fragments. Their bytes must be
    // concatenated unchanged so multi-token sequences become valid codepoints.
    var model: Model = undefined;
    testModel(&model);

    var storage: [8]u8 = undefined;
    const pair_result = try decodeSlice(&model, &.{ 1, 2 }, &storage);
    try std.testing.expectEqual(@as(usize, 2), pair_result.ok);
    try std.testing.expectEqualSlices(u8, "é", storage[0..2]);

    const triple_result = try decodeSlice(&model, &.{ 5, 4, 6 }, &storage);
    try std.testing.expectEqual(@as(usize, 3), triple_result.ok);
    try std.testing.expectEqualSlices(u8, "€", storage[0..3]);

    const fragment_result = try decodeSlice(&model, &.{2}, &storage);
    try std.testing.expectEqual(@as(usize, 1), fragment_result.ok);
    try std.testing.expectEqualSlices(u8, &.{0xa9}, storage[0..1]);
}

test "decode rejects invalid ids before touching output" {
    // An invalid id after a valid id exercises fail-closed validation rather
    // than a streaming implementation that leaves a misleading prefix behind.
    var model: Model = undefined;
    testModel(&model);

    var storage: [8]u8 = @splat(0xa5);
    const expected: [8]u8 = @splat(0xa5);
    try std.testing.expectError(
        error.InvalidId,
        decodeSlice(&model, &.{ 0, 8, 0 }, &storage),
    );
    try std.testing.expectEqualSlices(u8, &expected, &storage);
    try std.testing.expectError(error.InvalidId, countDecodeBytes(&model, &.{8}));
}

test "decode reports exact capacity and accepts empty ids" {
    // Capacity failures and empty input are structured outcomes, and neither
    // writes a partial token prefix into the caller's storage.
    var model: Model = undefined;
    testModel(&model);

    try std.testing.expectEqual(@as(usize, 12), try countDecodeBytes(&model, &.{ 1, 2, 7 }));
    var storage: [4]u8 = @splat(0x5a);
    const expected: [4]u8 = @splat(0x5a);
    const short_result = try decodeSlice(&model, &.{ 1, 2, 7 }, &storage);
    try std.testing.expectEqual(@as(usize, 12), short_result.space_left);
    try std.testing.expectEqualSlices(u8, &expected, &storage);

    const empty_result = try decodeSlice(&model, &.{}, storage[0..0]);
    try std.testing.expectEqual(@as(usize, 0), empty_result.ok);
    try std.testing.expectEqual(@as(usize, 0), try countDecodeBytes(&model, &.{}));
}

test "decode stays atomic across the 16 KiB single-pass boundary" {
    // Review #2: the single-pass path (private stack scratch) hands over to
    // the two-pass path when cumulative output would exceed 16 KiB. The
    // transition, the exact-fit case, and failures after the transition must
    // all leave the caller's buffer byte-identical. id 0 decodes to 'A'
    // (1 byte); id 5 decodes to a 3-byte sequence.
    var model: Model = undefined;
    testModel(&model);

    var ids: [32 * 1024]u32 = @splat(0);

    // Exact fit: 16384 single-byte ids stay on the single-pass path.
    var canary: [32 * 1024 + 16]u8 = @splat(0xa5);
    const exact = try decodeSlice(&model, ids[0..16384], canary[0..16384]);
    try std.testing.expectEqual(@as(usize, 16384), exact.ok);
    for (canary[0..16384]) |byte| try std.testing.expectEqual(@as(u8, 'A'), byte);
    try std.testing.expectEqual(@as(u8, 0xa5), canary[16384]); // untouched beyond

    // Crossing: 16385 ids overflow the scratch mid-loop and restart via the
    // two-pass path; the caller still sees one atomic write.
    canary = @splat(0xa5);
    const crossing = try decodeSlice(&model, ids[0..16385], canary[0..16385]);
    try std.testing.expectEqual(@as(usize, 16385), crossing.ok);
    for (canary[0..16385]) |byte| try std.testing.expectEqual(@as(u8, 'A'), byte);

    // Crossing with one byte too little capacity: structured failure, buffer
    // untouched.
    canary = @splat(0xa5);
    const short = try decodeSlice(&model, ids[0..16385], canary[0..16384]);
    try std.testing.expectEqual(@as(usize, 16385), short.space_left);
    for (canary[0..16384]) |byte| try std.testing.expectEqual(@as(u8, 0xa5), byte);

    // Invalid id immediately after the transition: the two-pass count phase
    // validates every id before any byte is written.
    ids[16385] = 8; // beyond vocab and added range
    canary = @splat(0xa5);
    try std.testing.expectError(
        error.InvalidId,
        decodeSlice(&model, ids[0..16386], canary[0..16386]),
    );
    for (canary[0..16386]) |byte| try std.testing.expectEqual(@as(u8, 0xa5), byte);
    ids[16385] = 0;

    // Invalid id last (pure two-pass): same atomicity.
    ids[32 * 1024 - 1] = 8;
    canary = @splat(0xa5);
    try std.testing.expectError(
        error.InvalidId,
        decodeSlice(&model, ids[0 .. 32 * 1024], canary[0 .. 32 * 1024]),
    );
    for (canary[0 .. 32 * 1024]) |byte| try std.testing.expectEqual(@as(u8, 0xa5), byte);
    ids[32 * 1024 - 1] = 0;

    // Multibyte straddling the threshold: 1638 ten-byte added tokens fill
    // 16380 bytes (single-pass); the 1639th crosses mid-token and restarts
    // via the two-pass path.
    for (&ids) |*id| id.* = 7;
    canary = @splat(0xa5);
    const straddle = try decodeSlice(&model, ids[0..1639], canary[0 .. 1639 * 10]);
    try std.testing.expectEqual(@as(usize, 1639 * 10), straddle.ok);
    // Every position must match its slot in the repeating 10-byte token.
    const token = "<|im_end|>";
    for (canary[0 .. 1639 * 10], 0..) |byte, offset| {
        try std.testing.expectEqual(token[offset % 10], byte);
    }
    try std.testing.expectEqual(@as(u8, 0xa5), canary[1639 * 10]);

    // Zero capacity: structured failure, nothing written.
    const zero = try decodeSlice(&model, ids[0..1], canary[0..0]);
    try std.testing.expectEqual(@as(usize, 10), zero.space_left);
}
