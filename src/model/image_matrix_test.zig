const std = @import("std");

const compiler = @import("../compiler/compile.zig");
const image = @import("image.zig");
const model_module = @import("model.zig");
const worker_module = @import("worker.zig");

const tiny_source = "{\"fixture\":\"tiny-byte-level-v1\"}";
const image_bytes_max: usize = 64 * 1024 * 1024;
const fuzz_mutation_count_max: u32 = 100000;

const Edit = union(enum) {
    byte: struct { offset: usize, value: u8 },
    word: struct { offset: usize, value: u32 },
    wide: struct { offset: usize, value: u64 },
};

fn makeTinyModel(allocator: std.mem.Allocator) !*model_module.Model {
    const vocab_strings = try allocator.alloc(u8, 261);
    errdefer allocator.free(vocab_strings);
    for (0..256) |id| vocab_strings[id] = @intCast(id);
    @memcpy(vocab_strings[256..258], "ab");
    @memcpy(vocab_strings[258..261], "abc");

    const vocab_offsets = try allocator.alloc(u32, 259);
    errdefer allocator.free(vocab_offsets);
    for (0..257) |id| vocab_offsets[id] = @intCast(id);
    vocab_offsets[257] = 258;
    vocab_offsets[258] = 261;

    const merges = try allocator.dupe(model_module.Merge, &.{
        .{ .left_id = 'a', .right_id = 'b', .result_id = 256 },
        .{ .left_id = 256, .right_id = 'c', .result_id = 257 },
    });
    errdefer allocator.free(merges);

    var byte_to_id: [256]u32 = undefined;
    for (0..256) |id| byte_to_id[id] = @intCast(id);

    const added = try allocator.alloc(model_module.AddedToken, 2);
    var added_initialized: usize = 0;
    errdefer {
        for (added[0..added_initialized]) |token| allocator.free(token.content);
        allocator.free(added);
    }
    added[0] = .{
        .id = 258,
        .content = try allocator.dupe(u8, "<s>"),
        .special = true,
    };
    added_initialized += 1;
    added[1] = .{
        .id = 259,
        .content = try allocator.dupe(u8, "</s>"),
        .special = false,
    };
    added_initialized += 1;

    return model_module.Model.createOwned(allocator, .{
        .vocab_strings = vocab_strings,
        .vocab_offsets = vocab_offsets,
        .merges = merges,
        .byte_to_id = byte_to_id,
        .added = added,
        .unicode_version = model_module.default_unicode_version,
        .grammar = .gpt2_split_byte_level,
        .normalizer = .nfc,
        .ignore_merges = false,
    });
}

fn sourceDigest(source: []const u8) [32]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(source, &digest, .{});
    return digest;
}

fn serializeTiny(allocator: std.mem.Allocator, model: *const model_module.Model) ![]u8 {
    return image.serialize(allocator, model, sourceDigest(tiny_source));
}

fn readU32(bytes: []const u8, offset: usize) u32 {
    std.debug.assert(offset <= bytes.len);
    std.debug.assert(bytes.len - offset >= 4);
    return @as(u32, bytes[offset]) |
        @as(u32, bytes[offset + 1]) << 8 |
        @as(u32, bytes[offset + 2]) << 16 |
        @as(u32, bytes[offset + 3]) << 24;
}

fn readU64(bytes: []const u8, offset: usize) u64 {
    const low = readU32(bytes, offset);
    const high = readU32(bytes, offset + 4);
    return @as(u64, low) | @as(u64, high) << 32;
}

fn writeU32(bytes: []u8, offset: usize, value: u32) void {
    std.debug.assert(offset <= bytes.len);
    std.debug.assert(bytes.len - offset >= 4);
    bytes[offset] = @truncate(value);
    bytes[offset + 1] = @truncate(value >> 8);
    bytes[offset + 2] = @truncate(value >> 16);
    bytes[offset + 3] = @truncate(value >> 24);
}

fn writeU64(bytes: []u8, offset: usize, value: u64) void {
    writeU32(bytes, offset, @truncate(value));
    writeU32(bytes, offset + 4, @truncate(value >> 32));
}

fn descriptorOffset(bytes: []const u8, section_index: usize) usize {
    const table_offset = image.section_table_offset +
        @as(u64, section_index) * image.descriptor_size;
    return @intCast(readU64(bytes, @intCast(table_offset + 8)));
}

fn descriptorTableOffset(section_index: usize, field_offset: usize) usize {
    return @as(usize, @intCast(image.section_table_offset +
        @as(u64, section_index) * image.descriptor_size)) + field_offset;
}

fn repairHeaderChecksum(bytes: []u8) void {
    writeU32(bytes, 64, image.crc32c(bytes[0..64]));
}

fn mutateAlloc(
    allocator: std.mem.Allocator,
    original: []const u8,
    edits: []const Edit,
) ![]u8 {
    const mutated = try allocator.dupe(u8, original);
    errdefer allocator.free(mutated);
    for (edits) |edit| {
        switch (edit) {
            .byte => |item| mutated[item.offset] = item.value,
            .word => |item| writeU32(mutated, item.offset, item.value),
            .wide => |item| writeU64(mutated, item.offset, item.value),
        }
    }
    // Structural tests deliberately repair the checksum so validation cannot
    // stop at the header and hide a missing deeper check.
    repairHeaderChecksum(mutated);
    return mutated;
}

fn expectMutation(
    allocator: std.mem.Allocator,
    original: []const u8,
    expected: anyerror,
    edits: []const Edit,
) !void {
    const mutated = try mutateAlloc(allocator, original, edits);
    defer allocator.free(mutated);
    try std.testing.expectError(expected, image.loadFromSlice(allocator, mutated));
}

test "tiny valid image rejects every truncation and deep structural mutation" {
    // Exhaustive prefixes cover the header, every descriptor, and every payload
    // boundary. Focused mutations then repair CRC-32C to reach semantic checks.
    const allocator = std.testing.allocator;
    const model = try makeTinyModel(allocator);
    defer model.deinit();
    const valid = try serializeTiny(allocator, model);
    defer allocator.free(valid);

    for (0..valid.len) |length| {
        try std.testing.expectError(
            error.BadImage,
            image.loadFromSlice(allocator, valid[0..length]),
        );
    }

    const unaligned_storage = try allocator.alloc(u8, valid.len + 1);
    defer allocator.free(unaligned_storage);
    @memcpy(unaligned_storage[1..], valid);
    const unaligned_model = try image.loadFromSlice(allocator, unaligned_storage[1..]);
    unaligned_model.deinit();

    const meta = descriptorOffset(valid, 0);
    const merges = descriptorOffset(valid, 3);
    const bytes_to_id = descriptorOffset(valid, 4);
    const added = descriptorOffset(valid, 5);
    const added_record_size: usize = 20;
    const vocab_offsets = descriptorOffset(valid, 2);
    const vocab_pool = descriptorOffset(valid, 1);
    const vocab_pool_end = vocab_pool + 261;

    try expectMutation(allocator, valid, error.BadImage, &.{.{
        .byte = .{ .offset = 0, .value = 'X' },
    }});
    try expectMutation(allocator, valid, error.UnsupportedImage, &.{.{
        .word = .{ .offset = 16, .value = 3 },
    }});
    try expectMutation(allocator, valid, error.UnsupportedImage, &.{.{
        .word = .{ .offset = 8, .value = image.schema_version + 1 },
    }});
    try expectMutation(allocator, valid, error.BadImage, &.{.{
        .word = .{ .offset = 56, .value = image.section_count + 1 },
    }});
    try expectMutation(allocator, valid, error.BadImage, &.{.{
        .word = .{ .offset = descriptorTableOffset(0, 4), .value = 1 },
    }});
    try expectMutation(allocator, valid, error.BadImage, &.{.{
        .word = .{ .offset = descriptorTableOffset(1, 0), .value = 1 },
    }});
    try expectMutation(allocator, valid, error.BadImage, &.{.{
        .word = .{ .offset = descriptorTableOffset(2, 0), .value = 7 },
    }});
    try expectMutation(allocator, valid, error.BadImage, &.{.{
        .wide = .{
            .offset = descriptorTableOffset(2, 8),
            .value = descriptorOffset(valid, 1),
        },
    }});
    try expectMutation(allocator, valid, error.BadImage, &.{.{
        .word = .{ .offset = meta + 8, .value = std.math.maxInt(u32) },
    }});
    try expectMutation(allocator, valid, error.BadImage, &.{.{
        .wide = .{
            .offset = descriptorTableOffset(5, 8),
            .value = std.math.maxInt(u64) - 15,
        },
    }});
    try expectMutation(allocator, valid, error.BadImage, &.{
        .{ .wide = .{ .offset = descriptorTableOffset(1, 8), .value = 0 } },
        .{ .wide = .{ .offset = descriptorTableOffset(1, 16), .value = 261 } },
    });
    try expectMutation(allocator, valid, error.BadImage, &.{.{
        .wide = .{
            .offset = descriptorTableOffset(1, 8),
            .value = @as(u64, @intCast(vocab_pool)) + 1,
        },
    }});
    try expectMutation(allocator, valid, error.BadImage, &.{.{
        .word = .{ .offset = vocab_offsets + 4, .value = std.math.maxInt(u32) },
    }});
    try expectMutation(allocator, valid, error.BadImage, &.{.{
        .word = .{ .offset = vocab_offsets + 8, .value = 0 },
    }});
    try expectMutation(allocator, valid, error.BadImage, &.{.{
        .wide = .{
            .offset = descriptorTableOffset(3, 16),
            .value = @as(u64, model.merge_len) * 16,
        },
    }});
    try expectMutation(allocator, valid, error.BadImage, &.{.{
        .word = .{ .offset = merges, .value = std.math.maxInt(u32) },
    }});
    try expectMutation(allocator, valid, error.BadImage, &.{.{
        .word = .{ .offset = merges + 8, .value = 'a' },
    }});
    try expectMutation(allocator, valid, error.BadImage, &.{.{
        .word = .{ .offset = bytes_to_id, .value = std.math.maxInt(u32) },
    }});
    try expectMutation(allocator, valid, error.BadImage, &.{.{
        .word = .{ .offset = added + added_record_size, .value = 258 },
    }});
    try expectMutation(allocator, valid, error.BadImage, &.{.{
        .word = .{ .offset = added + 8, .value = 0 },
    }});
    try expectMutation(allocator, valid, error.BadImage, &.{.{
        .word = .{ .offset = added + 12, .value = 2 },
    }});
    try expectMutation(allocator, valid, error.BadImage, &.{.{
        .word = .{ .offset = added + added_record_size + 4, .value = 0 },
    }});
    try expectMutation(allocator, valid, error.BadImage, &.{
        .{ .byte = .{ .offset = added + 2 * added_record_size, .value = 0xed } },
        .{ .byte = .{ .offset = added + 2 * added_record_size + 1, .value = 0xa0 } },
        .{ .byte = .{ .offset = added + 2 * added_record_size + 2, .value = 0x80 } },
    });
    try expectMutation(allocator, valid, error.BadImage, &.{.{
        .word = .{ .offset = meta + 20, .value = 0 },
    }});
    try expectMutation(allocator, valid, error.BadImage, &.{.{
        .word = .{ .offset = meta + 24, .value = 1 },
    }});
    try expectMutation(allocator, valid, error.BadImage, &.{.{
        .word = .{ .offset = meta + 28, .value = 2 },
    }});
    try expectMutation(allocator, valid, error.BadImage, &.{.{
        .byte = .{ .offset = vocab_pool_end, .value = 1 },
    }});

    const trailing = try allocator.alloc(u8, valid.len + 1);
    defer allocator.free(trailing);
    @memcpy(trailing[0..valid.len], valid);
    trailing[valid.len] = 0;
    try std.testing.expectError(error.BadImage, image.loadFromSlice(allocator, trailing));

    const stale_checksum = try allocator.dupe(u8, valid);
    defer allocator.free(stale_checksum);
    stale_checksum[24] ^= 1;
    try std.testing.expectError(
        error.BadImage,
        image.loadFromSlice(allocator, stale_checksum),
    );
}

test "source digest and every semantic identity input fail closed" {
    // Cache queries vary one identity at a time. Consistent grammar mutations
    // prove that a well-formed image for another pipeline is a miss, not a load.
    const allocator = std.testing.allocator;
    const model = try makeTinyModel(allocator);
    defer model.deinit();
    const valid = try serializeTiny(allocator, model);
    defer allocator.free(valid);
    const digest = sourceDigest(tiny_source);
    const identity: image.Identity = .{
        .source_sha256 = digest,
        .unicode_version = model.unicode_version,
        .grammar = model.grammar,
        .normalizer = model.normalizer,
        .ignore_merges = model.ignore_merges,
    };
    const loaded = try image.loadFromSliceMatching(allocator, valid, identity);
    loaded.deinit();
    const validated = try image.validateMatching(valid, identity);
    const staged = try validated.load(allocator);
    staged.deinit();
    const source_loaded = try image.loadFromSliceForSource(allocator, valid, tiny_source);
    source_loaded.deinit();
    try std.testing.expectError(
        error.BadImage,
        image.loadFromSliceForSource(allocator, valid, "different source"),
    );

    var wrong_identity = identity;
    wrong_identity.source_sha256 = sourceDigest("different source");
    try std.testing.expectError(
        error.BadImage,
        image.loadFromSliceMatching(allocator, valid, wrong_identity),
    );
    wrong_identity = identity;
    wrong_identity.unicode_version = .{ '1', '6', '.', '0' };
    try std.testing.expectError(
        error.UnsupportedImage,
        image.loadFromSliceMatching(allocator, valid, wrong_identity),
    );
    wrong_identity = identity;
    wrong_identity.grammar = .gpt2_plain_byte_level;
    try std.testing.expectError(
        error.UnsupportedImage,
        image.loadFromSliceMatching(allocator, valid, wrong_identity),
    );
    wrong_identity = identity;
    wrong_identity.normalizer = .none;
    try std.testing.expectError(
        error.UnsupportedImage,
        image.loadFromSliceMatching(allocator, valid, wrong_identity),
    );
    wrong_identity = identity;
    wrong_identity.ignore_merges = true;
    try std.testing.expectError(
        error.UnsupportedImage,
        image.loadFromSliceMatching(allocator, valid, wrong_identity),
    );

    const stale = try mutateAlloc(allocator, valid, &.{.{
        .byte = .{ .offset = 24, .value = valid[24] ^ 1 },
    }});
    defer allocator.free(stale);
    try std.testing.expectError(
        error.BadImage,
        image.loadFromSliceForSource(allocator, stale, tiny_source),
    );

    const meta = descriptorOffset(valid, 0);
    const other_unicode = try mutateAlloc(allocator, valid, &.{
        .{ .byte = .{ .offset = meta, .value = '1' } },
        .{ .byte = .{ .offset = meta + 1, .value = '6' } },
    });
    defer allocator.free(other_unicode);
    try std.testing.expectError(
        error.UnsupportedImage,
        image.loadFromSlice(allocator, other_unicode),
    );

    const other_grammar = try mutateAlloc(allocator, valid, &.{
        .{ .word = .{ .offset = meta + 4, .value = 1 } },
        .{ .word = .{ .offset = meta + 24, .value = 1 } },
    });
    defer allocator.free(other_grammar);
    try std.testing.expectError(
        error.UnsupportedImage,
        image.loadFromSliceMatching(allocator, other_grammar, identity),
    );
}

test "staged loading rejects bytes other than the validated image" {
    // A token retains its original bytes and integrity digest. Replacing those
    // bytes with independently corrupted duplicates must not bypass validation.
    const allocator = std.testing.allocator;
    const model = try makeTinyModel(allocator);
    defer model.deinit();
    const valid = try serializeTiny(allocator, model);
    defer allocator.free(valid);
    const digest = sourceDigest(tiny_source);
    const validated = try image.validateMatching(valid, .{
        .source_sha256 = digest,
    });

    const loaded = try validated.load(allocator);
    defer loaded.deinit();
    const round_trip = try image.serialize(allocator, loaded, digest);
    defer allocator.free(round_trip);
    try std.testing.expectEqualSlices(u8, valid, round_trip);

    const corrupt_magic = try allocator.dupe(u8, valid);
    defer allocator.free(corrupt_magic);
    corrupt_magic[0] = valid[0] ^ 1;
    var corrupted_token = validated;
    corrupted_token.image_bytes = corrupt_magic;
    try std.testing.expectError(error.BadImage, corrupted_token.load(allocator));

    const corrupt_digest = try allocator.dupe(u8, valid);
    defer allocator.free(corrupt_digest);
    corrupt_digest[24] = valid[24] ^ 1;
    corrupted_token.image_bytes = corrupt_digest;
    try std.testing.expectError(error.BadImage, corrupted_token.load(allocator));
}

test "image bytes are deterministic across fresh allocators and directories" {
    // The wire format is explicitly little-endian with zero padding and no host
    // pointers, so allocator addresses, directory names, and native layout do
    // not contribute bytes. Separate SafeAllocators also prove balanced cleanup.
    const allocator = std.testing.allocator;
    const model = try makeTinyModel(allocator);
    defer model.deinit();
    var first_gpa: std.heap.SafeAllocator = .init(std.testing.allocator, .{});
    defer {
        const leaks = first_gpa.deinit();
        std.debug.assert(leaks == 0);
    }
    var second_gpa: std.heap.SafeAllocator = .init(std.testing.allocator, .{});
    defer {
        const leaks = second_gpa.deinit();
        std.debug.assert(leaks == 0);
    }
    const first = try serializeTiny(first_gpa.allocator(), model);
    defer first_gpa.allocator().free(first);
    const second = try serializeTiny(second_gpa.allocator(), model);
    defer second_gpa.allocator().free(second);
    try std.testing.expectEqualSlices(u8, first, second);

    var first_dir = std.testing.tmpDir(.{});
    defer first_dir.cleanup();
    var second_dir = std.testing.tmpDir(.{});
    defer second_dir.cleanup();
    try first_dir.dir.writeFile(std.testing.io, .{
        .sub_path = "model.img",
        .data = first,
    });
    try second_dir.dir.writeFile(std.testing.io, .{
        .sub_path = "model.img",
        .data = second,
    });
    const first_read = try first_dir.dir.readFileAlloc(
        std.testing.io,
        "model.img",
        first_gpa.allocator(),
        .limited(image_bytes_max),
    );
    defer first_gpa.allocator().free(first_read);
    const second_read = try second_dir.dir.readFileAlloc(
        std.testing.io,
        "model.img",
        second_gpa.allocator(),
        .limited(image_bytes_max),
    );
    defer second_gpa.allocator().free(second_read);
    try std.testing.expectEqualSlices(u8, first_read, second_read);
}

test "image persistence failures and mid-read replacement stay isolated" {
    // Missing input and an unwritable destination are hard failures. Atomic
    // replacement cannot change the inode already being read on POSIX, so the
    // reader must finish one complete generation rather than a mixed image.
    const allocator = std.testing.allocator;
    const model = try makeTinyModel(allocator);
    defer model.deinit();
    const original = try serializeTiny(allocator, model);
    defer allocator.free(original);
    const replacement = try image.serialize(allocator, model, sourceDigest("replacement"));
    defer allocator.free(replacement);

    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try std.testing.expectError(error.FileNotFound, tmp.dir.readFileAlloc(
        std.testing.io,
        "missing.json",
        allocator,
        .limited(image_bytes_max),
    ));

    try tmp.dir.setPermissions(std.testing.io, .fromMode(0o500));
    defer tmp.dir.setPermissions(std.testing.io, .fromMode(0o700)) catch |err| {
        std.debug.panic("failed to restore temporary directory permissions: {s}", .{
            @errorName(err),
        });
    };
    const blocked = tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "must-not-exist.img",
        .data = original,
    });
    if (blocked) {
        return error.ReadOnlyEnforcementUnavailable;
    } else |err| switch (err) {
        error.AccessDenied, error.PermissionDenied, error.ReadOnlyFileSystem => {},
        else => return err,
    }
    try tmp.dir.setPermissions(std.testing.io, .fromMode(0o700));

    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "current.img",
        .data = original,
    });
    const file = try tmp.dir.openFile(std.testing.io, "current.img", .{});
    defer file.close(std.testing.io);
    var read_buffer: [17]u8 = undefined;
    var reader = file.readerStreaming(std.testing.io, &read_buffer);
    var prefix: [128]u8 = undefined;
    try reader.interface.readSliceAll(&prefix);

    var atomic = try tmp.dir.createFileAtomic(std.testing.io, "current.img", .{
        .replace = true,
    });
    defer atomic.deinit(std.testing.io);
    try atomic.file.writeStreamingAll(std.testing.io, replacement);
    try atomic.replace(std.testing.io);

    const suffix = try reader.interface.allocRemaining(allocator, .limited(image_bytes_max));
    defer allocator.free(suffix);
    try std.testing.expectEqual(original.len, prefix.len + suffix.len);
    const completed = try allocator.alloc(u8, original.len);
    defer allocator.free(completed);
    @memcpy(completed[0..prefix.len], &prefix);
    @memcpy(completed[prefix.len..], suffix);
    try std.testing.expectEqualSlices(u8, original, completed);
    const completed_model = try image.loadFromSlice(allocator, completed);
    completed_model.deinit();
}

const FuzzEdit = struct {
    offset: usize,
    value: u8,
};

fn makeFuzzCandidate(
    allocator: std.mem.Allocator,
    original: []const u8,
    edits: []const FuzzEdit,
    truncation: ?usize,
) ![]u8 {
    const length = truncation orelse original.len;
    const candidate = try allocator.alloc(u8, length);
    errdefer allocator.free(candidate);
    @memcpy(candidate, original[0..length]);
    for (edits) |edit| {
        if (edit.offset < length) candidate[edit.offset] = edit.value;
    }
    return candidate;
}

fn checkFuzzCandidate(allocator: std.mem.Allocator, candidate: []const u8) !void {
    const loaded = image.loadFromSlice(allocator, candidate) catch |err| switch (err) {
        error.BadImage, error.UnsupportedImage => return,
        error.OutOfMemory => return error.OutOfMemory,
    };
    defer loaded.deinit();
    // Accepted non-canonical records need not reproduce the mutated input, but
    // canonical serialization must stabilize after exactly one round trip.
    const first = try image.serialize(allocator, loaded, candidate[24..56].*);
    defer allocator.free(first);
    const second_model = try image.loadFromSlice(allocator, first);
    defer second_model.deinit();
    const second = try image.serialize(allocator, second_model, candidate[24..56].*);
    defer allocator.free(second);
    if (!std.mem.eql(u8, first, second)) return error.FuzzRoundTripMismatch;
}

fn minimizeFuzzCandidate(
    allocator: std.mem.Allocator,
    original: []const u8,
    edits: []const FuzzEdit,
    truncation: ?usize,
) ![]u8 {
    var current: [4]FuzzEdit = undefined;
    @memcpy(current[0..edits.len], edits);
    var current_len = edits.len;
    var edit_index: usize = 0;
    while (edit_index < current_len) {
        var trial: [4]FuzzEdit = undefined;
        var trial_len: usize = 0;
        for (current[0..current_len], 0..) |edit, index| {
            if (index == edit_index) continue;
            trial[trial_len] = edit;
            trial_len += 1;
        }
        const candidate = try makeFuzzCandidate(
            allocator,
            original,
            trial[0..trial_len],
            truncation,
        );
        const failed = if (checkFuzzCandidate(allocator, candidate)) blk: {
            break :blk false;
        } else |_| true;
        allocator.free(candidate);
        if (failed) {
            @memcpy(current[0..trial_len], trial[0..trial_len]);
            current_len = trial_len;
        } else {
            edit_index += 1;
        }
    }
    return makeFuzzCandidate(allocator, original, current[0..current_len], truncation);
}

fn printFuzzReproducer(seed: u64, iteration: u32, candidate: []const u8) void {
    std.debug.print(
        "image fuzz failure seed={d} iteration={d} minimized_bytes={d} hex=",
        .{ seed, iteration, candidate.len },
    );
    for (candidate) |byte| std.debug.print("{x:0>2}", .{byte});
    std.debug.print("\n", .{});
}

/// Runs a bounded deterministic mutation campaign. Call with mutation_count =
/// 100000 from a separate launcher for the extended campaign; the gate uses
/// 1000. Any semantic failure prints a greedily minimized byte reproducer.
pub fn fuzz(
    allocator: std.mem.Allocator,
    valid_image: []const u8,
    mutation_count: u32,
    seed: u64,
) !void {
    if (valid_image.len < image.first_section_offset) return error.InvalidArguments;
    if (mutation_count > fuzz_mutation_count_max) return error.InvalidArguments;
    var prng: std.Random.DefaultPrng = .init(seed);
    const random = prng.random();
    for (0..mutation_count) |iteration_usize| {
        const iteration: u32 = @intCast(iteration_usize);
        var edits: [4]FuzzEdit = undefined;
        const edit_count = 1 + random.uintLessThan(usize, edits.len);
        for (edits[0..edit_count]) |*edit| {
            edit.* = .{
                .offset = random.uintLessThan(usize, valid_image.len),
                .value = random.int(u8),
            };
        }
        const truncation: ?usize = if (random.uintLessThan(u8, 8) == 0)
            random.uintLessThan(usize, valid_image.len)
        else
            null;
        const candidate = try makeFuzzCandidate(
            allocator,
            valid_image,
            edits[0..edit_count],
            truncation,
        );
        defer allocator.free(candidate);
        checkFuzzCandidate(allocator, candidate) catch |err| {
            const minimized = try minimizeFuzzCandidate(
                allocator,
                valid_image,
                edits[0..edit_count],
                truncation,
            );
            defer allocator.free(minimized);
            printFuzzReproducer(seed, iteration, minimized);
            return err;
        };
    }
}

test "seeded image fuzz preserves rejection and canonical round trips" {
    // Random byte edits include recomputed and stale checksums, truncations,
    // invalid identities, and valid alternate identities. No file is published.
    const allocator = std.testing.allocator;
    const model = try makeTinyModel(allocator);
    defer model.deinit();
    const valid = try serializeTiny(allocator, model);
    defer allocator.free(valid);
    try fuzz(allocator, valid, 1000, 0x50a6_2026_1214);
}

test "qwen image rejects section edges and preserves JSON encoding" {
    // The real fixture supplies large directory and section extents. The same
    // compiled model is encoded through JSON and image workers over existing
    // English corpus bytes plus normalization and special-token edge strings.
    const allocator = std.testing.allocator;
    const source = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "models/qwen35-4b/tokenizer.json",
        allocator,
        .limited(32 * 1024 * 1024),
    );
    defer allocator.free(source);
    const json_model = try compiler.compileFromJson(allocator, source);
    defer json_model.deinit();
    const digest = sourceDigest(source);
    const encoded_image = try image.serialize(allocator, json_model, digest);
    defer allocator.free(encoded_image);

    var edges: std.ArrayList(usize) = .empty;
    defer edges.deinit(allocator);
    try edges.appendSlice(allocator, &.{ 0, 1, 7, 8, 63, 64, 65, 127, 128, 129, 271, 272 });
    for (0..image.section_count) |section_index| {
        const offset = descriptorOffset(encoded_image, section_index);
        const length: usize = @intCast(readU64(
            encoded_image,
            descriptorTableOffset(section_index, 16),
        ));
        try edges.appendSlice(allocator, &.{ offset - 1, offset, offset + 1 });
        if (length > 0) try edges.append(allocator, offset + length - 1);
        try edges.append(allocator, offset + length);
    }
    for (edges.items) |length| {
        if (length >= encoded_image.len) continue;
        try std.testing.expectError(
            error.BadImage,
            image.loadFromSlice(allocator, encoded_image[0..length]),
        );
    }

    const image_model = try image.loadFromSliceForSource(allocator, encoded_image, source);
    defer image_model.deinit();
    const round_trip = try image.serialize(allocator, image_model, digest);
    defer allocator.free(round_trip);
    try std.testing.expectEqualSlices(u8, encoded_image, round_trip);

    var json_worker = try worker_module.Worker.init(json_model, .{
        .cache_capacity = 0,
        .backend = .scalar,
        .bpe_kernel = .ranked,
        .pair_check = .reencode,
    });
    defer json_worker.deinit();
    var image_worker = try worker_module.Worker.init(image_model, .{
        .cache_capacity = 0,
        .backend = .scalar,
        .bpe_kernel = .ranked,
        .pair_check = .reencode,
    });
    defer image_worker.deinit();
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(allocator);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(allocator);

    const english = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "fixtures/english.txt",
        allocator,
        .limited(8 * 1024 * 1024),
    );
    defer allocator.free(english);
    var english_len = @min(english.len, 16 * 1024);
    while (!std.unicode.utf8ValidateSlice(english[0..english_len])) english_len -= 1;
    const inputs = [_][]const u8{
        "",
        "Hello, world!\n",
        "Cafe\u{301} vs Caf\u{e9}",
        "<|im_start|>user\nabc<|im_end|>",
        english[0..english_len],
    };
    for (inputs) |text| {
        json_worker.reset();
        image_worker.reset();
        expected.clearRetainingCapacity();
        actual.clearRetainingCapacity();
        try json_worker.encodeAppend(text, &expected);
        try image_worker.encodeAppend(text, &actual);
        try std.testing.expectEqualSlices(u32, expected.items, actual.items);
    }
}
