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

/// Decodes through private scratch, so invalid ids leave the caller untouched
/// without resolving every id twice. Bytes are returned verbatim, including
/// sequences that are not UTF-8.
pub fn decodeSlice(
    model: *const Model,
    ids: []const u32,
    out: []u8,
) DecodeError!SliceOutcome {
    var scratch: [scratch_capacity]u8 = undefined;
    var required_bytes: usize = 0;
    for (ids) |id| {
        const bytes = try entryForId(model, id);
        const sum = @addWithOverflow(required_bytes, bytes.len);
        if (sum[1] != 0) return error.Overflow;
        if (sum[0] > scratch.len) return decodeSliceTwoPass(model, ids, out);
        @memcpy(scratch[required_bytes..][0..bytes.len], bytes);
        required_bytes = sum[0];
    }
    if (required_bytes > out.len) {
        return .{ .space_left = required_bytes };
    }

    @memcpy(out[0..required_bytes], scratch[0..required_bytes]);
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
    // Only decode-owned fields are initialized; runtime indexes are never read.
    model.* = undefined;
    model.vocab_strings = &test_vocab_strings;
    model.vocab_offsets = vocab_offsets;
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
