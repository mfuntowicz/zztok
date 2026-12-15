//! P5 packed-pair tests replay identical probes and complete encodes through
//! generic and specialized kernels. Selector failures are tested without ever
//! entering a probe whose table geometry or model ids are unsupported.

const std = @import("std");
const index = @import("index.zig");
const model_module = @import("model.zig");
const worker_module = @import("worker.zig");
const scanner = @import("../encode/scanner.zig");

const qwen_merge_count = 247_587;
const deepseek_merge_count = 127_741;
const gpt2_merge_count = 50_000;
const llama_merge_count = 280_147;
const llama_vocab_count = 128_000;
const wide_rank_merge_count = 300_000;

fn expectPackedProbeDifferential(
    comptime layout: index.PairLookupLayout,
    merge_count: usize,
) !void {
    const allocator = std.testing.allocator;
    const merges = try allocator.alloc(index.Merge, merge_count);
    defer allocator.free(merges);
    for (merges, 0..) |*merge, merge_index| {
        merge.* = .{
            .left_id = @intCast(merge_index / 512),
            .right_id = @intCast(merge_index % 512),
            .result_id = @intCast(merge_index % 1024),
        };
    }
    const pair_rank = try index.PairRank.build(allocator, merges);
    defer pair_rank.deinit();
    try std.testing.expect(pair_rank.supportsPackedLayout(layout));

    for (merges, 0..) |merge, merge_index| {
        const expected = pair_rank.rankUnfiltered(merge.left_id, merge.right_id);
        const actual = pair_rank.rankPacked(layout, merge.left_id, merge.right_id);
        if (expected != actual) {
            std.debug.print(
                "first pair difference: operation=probe index={d} left={d} right={d}\n",
                .{ merge_index, merge.left_id, merge.right_id },
            );
            return error.TestUnexpectedResult;
        }
        try std.testing.expectEqual(@as(u32, @intCast(merge_index)), actual);
        try std.testing.expectEqual(
            expected,
            pair_rank.rank(merge.left_id, merge.right_id),
        );

        var expected_probes: u64 = 0;
        var actual_probes: u64 = 0;
        const counted_expected = pair_rank.rankCountedUnfiltered(
            merge.left_id,
            merge.right_id,
            &expected_probes,
        );
        const counted_actual = pair_rank.rankPackedCounted(
            layout,
            merge.left_id,
            merge.right_id,
            &actual_probes,
        );
        try std.testing.expectEqual(expected, counted_expected);
        try std.testing.expectEqual(expected, counted_actual);
        try std.testing.expectEqual(expected_probes, actual_probes);
    }

    for (0..4096) |query_index| {
        const left_id: u32 = @intCast(600 + query_index);
        const right_id: u32 = @intCast(4096 + query_index * 3);
        const expected = pair_rank.rankUnfiltered(left_id, right_id);
        const actual = pair_rank.rankPacked(layout, left_id, right_id);
        if (expected != actual) {
            std.debug.print(
                "first pair difference: operation=absent index={d}\n",
                .{query_index},
            );
            return error.TestUnexpectedResult;
        }
        var expected_probes: u64 = 0;
        var actual_probes: u64 = 0;
        const counted_expected = pair_rank.rankCountedUnfiltered(
            left_id,
            right_id,
            &expected_probes,
        );
        const counted_actual = pair_rank.rankPackedCounted(
            layout,
            left_id,
            right_id,
            &actual_probes,
        );
        try std.testing.expectEqual(counted_expected, counted_actual);
        try std.testing.expectEqual(expected_probes, actual_probes);
    }
}

test "P5 packed-18 probes match generic ranks and probe sequences" {
    try expectPackedProbeDifferential(
        index.packed_18_gpt2_131072,
        gpt2_merge_count,
    );
    try expectPackedProbeDifferential(
        index.packed_18_deepseek_v4_262144,
        deepseek_merge_count,
    );
    try expectPackedProbeDifferential(
        index.packed_18_qwen_524288,
        qwen_merge_count,
    );
    try expectPackedProbeDifferential(
        index.packed_18_llama_1048576,
        wide_rank_merge_count,
    );
}

test "P5 pair selector rejects stale layouts and narrow capacities" {
    const merges = [_]index.Merge{
        .{ .left_id = 5, .right_id = 7, .result_id = 11 },
    };
    const pair_rank = try index.PairRank.build(std.testing.allocator, &merges);
    defer pair_rank.deinit();
    try std.testing.expect(!pair_rank.supportsPackedLayout(
        index.packed_18_gpt2_131072,
    ));

    const saved_mask = pair_rank.mask;
    defer {
        pair_rank.entries.len = 8;
        pair_rank.mask = saved_mask;
        pair_rank.legacy_hash = false;
    }
    pair_rank.mask = index.packed_18_gpt2_131072.mask;
    pair_rank.entries.len = index.packed_18_gpt2_131072.capacity;
    pair_rank.legacy_hash = true;
    try std.testing.expect(!pair_rank.supportsPackedLayout(
        index.packed_18_gpt2_131072,
    ));
}

fn createPairModel(
    allocator: std.mem.Allocator,
    merge_count: usize,
    vocab_count: usize,
) !*model_module.Model {
    std.debug.assert(vocab_count >= 256);
    const piece_count = vocab_count - 256;
    if (merge_count > 0) std.debug.assert(piece_count > 0);
    const extended_strings = piece_count > 256 * 256;
    const piece_bytes: usize = if (extended_strings) 4 else 2;
    const pool_size = 256 + piece_bytes * piece_count;
    const pool = try allocator.alloc(u8, pool_size);
    errdefer allocator.free(pool);
    const offsets = try allocator.alloc(u32, vocab_count + 1);
    errdefer allocator.free(offsets);
    const merges = try allocator.alloc(model_module.Merge, merge_count);
    errdefer allocator.free(merges);
    const added_tokens = try allocator.alloc(model_module.AddedToken, 0);
    errdefer allocator.free(added_tokens);

    var byte_to_id: [256]u32 = undefined;
    for (0..256) |byte_index| {
        pool[byte_index] = @intCast(byte_index);
        offsets[byte_index] = @intCast(byte_index);
        byte_to_id[byte_index] = @intCast(byte_index);
    }
    for (0..piece_count) |piece_index| {
        const pool_offset = 256 + piece_bytes * piece_index;
        if (extended_strings) {
            pool[pool_offset] = @truncate(piece_index >> 24);
            pool[pool_offset + 1] = @truncate(piece_index >> 16);
            pool[pool_offset + 2] = @truncate(piece_index >> 8);
            pool[pool_offset + 3] = @truncate(piece_index);
        } else {
            pool[pool_offset] = @intCast(piece_index / 256);
            pool[pool_offset + 1] = @intCast(piece_index % 256);
        }
        offsets[256 + piece_index] = @intCast(pool_offset);
    }
    offsets[vocab_count] = @intCast(pool_size);

    for (merges, 0..) |*merge, merge_index| {
        const left_id: u32 = @intCast(merge_index / 256);
        const right_id: u32 = @intCast(merge_index % 256);
        std.debug.assert(left_id < vocab_count);
        merge.* = .{
            .left_id = left_id,
            .right_id = right_id,
            .result_id = @intCast(256 + merge_index % piece_count),
        };
    }

    return model_module.Model.createOwned(allocator, .{
        .vocab_strings = pool,
        .vocab_offsets = offsets,
        .merges = merges,
        .byte_to_id = byte_to_id,
        .added = added_tokens,
        .unicode_version = model_module.default_unicode_version,
    });
}

fn createBytePairModel(
    allocator: std.mem.Allocator,
    merge_count: usize,
) !*model_module.Model {
    std.debug.assert(merge_count <= 256 * 256);
    return createPairModel(allocator, merge_count, 256 + merge_count);
}

fn expectWorkerParity(
    generic: *worker_module.Worker,
    specialized: *worker_module.Worker,
    text: []const u8,
) !void {
    const allocator = std.testing.allocator;
    var expected_ids: std.ArrayList(u32) = .empty;
    defer expected_ids.deinit(allocator);
    var actual_ids: std.ArrayList(u32) = .empty;
    defer actual_ids.deinit(allocator);
    generic.reset();
    specialized.reset();
    try generic.encodeAppend(text, &expected_ids);
    try specialized.encodeAppend(text, &actual_ids);
    if (expected_ids.items.len != actual_ids.items.len) {
        std.debug.print("first pair difference: operation=encode-length\n", .{});
        return error.TestUnexpectedResult;
    }
    for (expected_ids.items, actual_ids.items, 0..) |expected, actual, id_index| {
        if (expected != actual) {
            std.debug.print(
                "first pair difference: operation=encode index={d}\n",
                .{id_index},
            );
            return error.TestUnexpectedResult;
        }
    }
    try std.testing.expectEqualSlices(
        scanner.Split,
        generic.splits.items,
        specialized.splits.items,
    );
    try std.testing.expectEqualStrings(
        generic.normalized.items,
        specialized.normalized.items,
    );
    try std.testing.expectEqual(generic.bpe_scratch.head, specialized.bpe_scratch.head);
    try std.testing.expectEqual(
        generic.bpe_scratch.live_count,
        specialized.bpe_scratch.live_count,
    );
    try std.testing.expectEqual(expected_ids.items.len, try specialized.count(text));
}

test "P5 packed worker fails closed and preserves complete encoding state" {
    const allocator = std.testing.allocator;
    const small_model = try createBytePairModel(allocator, 2);
    defer small_model.deinit();
    try std.testing.expectError(
        error.Unsupported,
        worker_module.Worker.init(small_model, .{
            .cache_bytes = 0,
            .p5_pair_lookup = .packed18,
        }),
    );
    try std.testing.expectError(
        error.Unsupported,
        worker_module.Worker.init(small_model, .{
            .cache_bytes = 0,
            .p5_pair_lookup = .packed18_qwen,
        }),
    );

    const model = try createBytePairModel(allocator, gpt2_merge_count);
    defer model.deinit();
    var generic = try worker_module.Worker.init(model, .{
        .cache_bytes = 0,
        .p5_pair_lookup = .generic,
    });
    defer generic.deinit();
    var specialized = try worker_module.Worker.init(model, .{
        .cache_bytes = 0,
        .p5_pair_lookup = .packed18,
    });
    defer specialized.deinit();
    try std.testing.expectEqual(index.PairLookupPlan.packed18_gpt2, specialized.pair_plan);

    var repeated: [301]u8 = @splat('a');
    var mixed: [257]u8 = undefined;
    const alphabet = " abcdefABCDEF0123\r\n\t!?";
    for (&mixed, 0..) |*byte, byte_index| {
        byte.* = alphabet[byte_index % alphabet.len];
    }
    repeated[137] = 'Z';
    const inputs = [_][]const u8{
        "",
        "a",
        "ab",
        "abc",
        "aaaaaa",
        "abc abc can't you're 123\r\n  !?",
        &repeated,
        &mixed,
    };
    for (inputs) |text| try expectWorkerParity(&generic, &specialized, text);

    specialized.reset();
    var short_output: [2]u32 = @splat(0xdeadbeef);
    const short = try specialized.encodeSlice("abcdefgh", &short_output);
    switch (short) {
        .ok => return error.TestUnexpectedResult,
        .space_left => |required| {
            var full_output: [8]u32 = undefined;
            const full = try generic.encodeSlice("abcdefgh", &full_output);
            switch (full) {
                .space_left => return error.TestUnexpectedResult,
                .ok => |count| try std.testing.expectEqual(count, required),
            }
        },
    }
}

test "P5 packed-18 plan supports Llama rank-width geometry" {
    const allocator = std.testing.allocator;
    const model = try createPairModel(
        allocator,
        llama_merge_count,
        llama_vocab_count,
    );
    defer model.deinit();
    try std.testing.expect(model.pair_rank.packed_layout);
    try std.testing.expect(model.pair_rank.supportsPackedLayout(
        index.packed_18_llama_1048576,
    ));

    var generic = try worker_module.Worker.init(model, .{
        .cache_bytes = 0,
        .p5_pair_lookup = .generic,
    });
    defer generic.deinit();
    var specialized = try worker_module.Worker.init(model, .{
        .cache_bytes = 0,
        .p5_pair_lookup = .packed18,
    });
    defer specialized.deinit();
    try std.testing.expectEqual(index.PairLookupPlan.packed18_llama, specialized.pair_plan);
    try expectWorkerParity(&generic, &specialized, "abcabc abc");
}

test "P5 packed plans survive parallel resize reset and model sequencing" {
    const allocator = std.testing.allocator;
    const model = try createBytePairModel(allocator, gpt2_merge_count);
    defer model.deinit();
    var generic = try worker_module.Worker.init(model, .{
        .cache_bytes = 0,
        .p5_pair_lookup = .generic,
    });
    defer generic.deinit();
    var specialized = try worker_module.Worker.init(model, .{
        .cache_bytes = 0,
        .p5_pair_lookup = .packed18,
        .thread_count = 2,
    });
    defer specialized.deinit();

    var text: [16 * 1024]u8 = undefined;
    for (&text, 0..) |*byte, byte_index| {
        byte.* = if (byte_index % 5 == 0) 'b' else 'a';
    }
    var expected_ids: std.ArrayList(u32) = .empty;
    defer expected_ids.deinit(allocator);
    var actual_ids: std.ArrayList(u32) = .empty;
    defer actual_ids.deinit(allocator);
    try generic.encodeAppend(&text, &expected_ids);
    for ([_]usize{ 2, 4, 1, 2 }) |thread_count| {
        try specialized.setThreads(thread_count);
        if (specialized.parallel_state) |state| state.min_bytes = 0;
        specialized.reset();
        actual_ids.clearRetainingCapacity();
        try specialized.encodeAppend(&text, &actual_ids);
        try std.testing.expectEqualSlices(u32, expected_ids.items, actual_ids.items);
    }

    const replacement_model = try createBytePairModel(allocator, gpt2_merge_count);
    defer replacement_model.deinit();
    specialized.deinit();
    specialized = try worker_module.Worker.init(replacement_model, .{
        .cache_bytes = 0,
        .p5_pair_lookup = .packed18,
    });
    try expectWorkerParity(&generic, &specialized, "sequential model swap abcabc");
}
