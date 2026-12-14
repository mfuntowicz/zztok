// Schema v1 reuses META's two former reserved words for normalizer mode and
// configuration flags. Qwen keeps both zero, so its serialized bytes and all
// legacy Qwen images remain unchanged; other grammars require matching modes.
const std = @import("std");

const model_module = @import("model.zig");
const index = @import("index.zig");

pub const Model = model_module.Model;
pub const LoadError = error{
    BadImage,
    UnsupportedImage,
    OutOfMemory,
};

// The fixed eight-byte field cannot hold eight ASCII letters plus a NUL;
// schema v1 therefore stores exactly `ZZTOKIMG` and starts the version at 8.
pub const image_magic = "ZZTOKIMG";
pub const schema_version: u32 = 1;
pub const compiler_version: u32 = 1 << 16;
pub const portable_flag: u32 = 1;
pub const header_size: u64 = 128;
pub const descriptor_size: u64 = 24;
pub const section_count: u32 = 6;
pub const section_table_offset: u64 = header_size;
pub const first_section_offset: u64 = header_size + section_count * descriptor_size;
pub const section_alignment: u64 = 16;

comptime {
    std.debug.assert(image_magic.len == 8);
    std.debug.assert(first_section_offset == 272);
    std.debug.assert(std.math.isPowerOfTwo(section_alignment));
    std.debug.assert(section_alignment >= @alignOf(u64));
}

const Descriptor = struct {
    offset: u64,
    length: u64,
};

const Meta = struct {
    unicode_version: [4]u8,
    grammar: model_module.Grammar,
    normalizer: model_module.Normalizer,
    ignore_merges: bool,
    vocab_len: u32,
    merge_len: u32,
    added_len: u32,
    max_piece_len: u32,
};

const ParsedImage = struct {
    descriptors: [6]Descriptor,
    meta: Meta,
};

/// Non-null fields are required cache identities. A mismatch rejects the image
/// instead of silently constructing a model with different token semantics.
pub const Identity = struct {
    source_sha256: ?[32]u8 = null,
    unicode_version: ?[4]u8 = null,
    grammar: ?model_module.Grammar = null,
    normalizer: ?model_module.Normalizer = null,
    ignore_merges: ?bool = null,
};

/// A structural-validation token bound to the exact originating byte slice.
/// The bytes must remain alive and unchanged until loading finishes; the digest
/// rejects mutation between validation and loading, including through an alias.
pub const ValidatedImage = struct {
    image_bytes: []const u8,
    image_sha256: [32]u8,
    parsed: ParsedImage,

    /// Deep-copies and semantically validates the retained image, then builds
    /// its immutable indexes without accepting an independent byte slice.
    pub fn load(
        self: *const ValidatedImage,
        allocator: std.mem.Allocator,
    ) LoadError!*Model {
        var actual_sha256: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(self.image_bytes, &actual_sha256, .{});
        if (!std.mem.eql(u8, &self.image_sha256, &actual_sha256)) {
            return error.BadImage;
        }

        var owned = try readOwnedData(allocator, self.image_bytes, self.parsed);
        errdefer owned.deinit(allocator);
        return Model.createOwned(allocator, owned) catch |err| {
            return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                error.DuplicateEntry => error.BadImage,
                error.DuplicatePair => error.BadImage,
            };
        };
    }
};

fn align16(value: u64) !u64 {
    const with_padding = std.math.add(u64, value, 15) catch return error.InvalidModel;
    return with_padding & ~@as(u64, 15);
}

fn sectionLength(count: usize, item_size: u64) !u64 {
    return std.math.mul(u64, @as(u64, @intCast(count)), item_size) catch {
        return error.InvalidModel;
    };
}

/// Serializes the canonical little-endian v1 representation. All padding is
/// zero and no timestamps or host pointers enter the image.
pub fn serialize(
    allocator: std.mem.Allocator,
    model: *const Model,
    src_sha256: [32]u8,
) ![]u8 {
    std.debug.assert(model.vocab_offsets.len == @as(usize, model.vocab_len) + 1);
    std.debug.assert(model.merges.len == model.merge_len);
    std.debug.assert(model.added_by_id.len == model.added_len);

    const lengths = [6]u64{
        32,
        @intCast(model.vocab_strings.len),
        try sectionLength(model.vocab_offsets.len, 4),
        try sectionLength(model.merges.len, 12),
        256 * 4,
        blk: {
            var content_size: u64 = 0;
            for (model.added_by_id) |added_token| {
                content_size = std.math.add(u64, content_size, added_token.content.len) catch {
                    return error.InvalidModel;
                };
            }
            const table_size = try sectionLength(model.added_by_id.len, 20);
            break :blk std.math.add(u64, table_size, content_size) catch {
                return error.InvalidModel;
            };
        },
    };

    var descriptors: [6]Descriptor = undefined;
    var image_size = first_section_offset;
    for (lengths, 0..) |length, section_index| {
        image_size = try align16(image_size);
        descriptors[section_index] = .{ .offset = image_size, .length = length };
        image_size = std.math.add(u64, image_size, length) catch {
            return error.InvalidModel;
        };
    }
    const image_size_native = std.math.cast(usize, image_size) orelse {
        return error.InvalidModel;
    };
    const bytes = try allocator.alloc(u8, image_size_native);
    errdefer allocator.free(bytes);
    @memset(bytes, 0);

    @memcpy(bytes[0..8], image_magic);
    writeU32(bytes, 8, schema_version);
    writeU32(bytes, 12, compiler_version);
    writeU32(bytes, 16, portable_flag);
    writeU32(bytes, 20, 0);
    @memcpy(bytes[24..56], &src_sha256);
    writeU32(bytes, 56, section_count);
    writeU32(bytes, 60, 0);
    writeU32(bytes, 64, crc32c(bytes[0..64]));

    for (descriptors, 0..) |descriptor, section_index| {
        const table_offset: usize = @intCast(
            section_table_offset + section_index * descriptor_size,
        );
        writeU32(bytes, table_offset, @intCast(section_index + 1));
        writeU32(bytes, table_offset + 4, 0);
        writeU64(bytes, table_offset + 8, descriptor.offset);
        writeU64(bytes, table_offset + 16, descriptor.length);
    }

    const meta_offset: usize = @intCast(descriptors[0].offset);
    @memcpy(bytes[meta_offset..][0..4], &model.unicode_version);
    const grammar_code: u32 = switch (model.grammar) {
        .gpt2_split_byte_level => 0,
        .gpt2_plain_byte_level => 1,
        .llama3_split_byte_level => 2,
        .deepseek_v4_triple_split => 3,
    };
    writeU32(bytes, meta_offset + 4, grammar_code);
    writeU32(bytes, meta_offset + 8, model.vocab_len);
    writeU32(bytes, meta_offset + 12, model.merge_len);
    writeU32(bytes, meta_offset + 16, model.added_len);
    writeU32(bytes, meta_offset + 20, model.max_piece_len);
    const normalizer_code: u32 = switch (model.normalizer) {
        .nfc => 0,
        .none => 1,
        .identity => 2,
    };
    writeU32(bytes, meta_offset + 24, normalizer_code);
    writeU32(bytes, meta_offset + 28, if (model.ignore_merges) 1 else 0);

    const strings_offset: usize = @intCast(descriptors[1].offset);
    @memcpy(bytes[strings_offset..][0..model.vocab_strings.len], model.vocab_strings);
    const offsets_offset: usize = @intCast(descriptors[2].offset);
    for (model.vocab_offsets, 0..) |offset, id| {
        writeU32(bytes, offsets_offset + id * 4, offset);
    }
    const merges_offset: usize = @intCast(descriptors[3].offset);
    for (model.merges, 0..) |merge, rank| {
        const merge_offset = merges_offset + rank * 12;
        writeU32(bytes, merge_offset, merge.left_id);
        writeU32(bytes, merge_offset + 4, merge.right_id);
        writeU32(bytes, merge_offset + 8, merge.result_id);
    }
    const bytes_offset: usize = @intCast(descriptors[4].offset);
    for (model.byte_to_id, 0..) |id, byte_index| {
        writeU32(bytes, bytes_offset + byte_index * 4, id);
    }

    const added_offset: usize = @intCast(descriptors[5].offset);
    const added_table_size = model.added_by_id.len * 20;
    var content_offset: u32 = 0;
    for (model.added_by_id, 0..) |added_token, added_index| {
        const record_offset = added_offset + added_index * 20;
        const content_len = std.math.cast(u32, added_token.content.len) orelse {
            return error.InvalidModel;
        };
        writeU32(bytes, record_offset, added_token.id);
        writeU32(bytes, record_offset + 4, content_offset);
        writeU32(bytes, record_offset + 8, content_len);
        writeU32(bytes, record_offset + 12, if (added_token.special) 1 else 0);
        const target_offset = added_offset + added_table_size + content_offset;
        @memcpy(bytes[target_offset..][0..added_token.content.len], added_token.content);
        content_offset = std.math.add(u32, content_offset, content_len) catch {
            return error.InvalidModel;
        };
    }
    std.debug.assert(@as(u64, added_table_size) + content_offset == descriptors[5].length);
    return bytes;
}

/// Validates and deep-copies a v1 image. The input slice may be unaligned and
/// is not retained, so the same path serves byte buffers and read-only mappings.
pub fn loadFromSlice(
    allocator: std.mem.Allocator,
    image_bytes: []const u8,
) LoadError!*Model {
    return loadFromSliceMatching(allocator, image_bytes, .{});
}

/// Verifies every supplied cache identity before allocating model storage. The
/// source SHA-256 binds an image to source bytes; neither it nor the CRC-32C is
/// authentication, so callers must still treat both as untrusted input.
pub fn loadFromSliceMatching(
    allocator: std.mem.Allocator,
    image_bytes: []const u8,
    identity: Identity,
) LoadError!*Model {
    const validated = try validateMatching(image_bytes, identity);
    return validated.load(allocator);
}

/// Recomputes the source SHA-256 and rejects a stale image before construction.
pub fn loadFromSliceForSource(
    allocator: std.mem.Allocator,
    image_bytes: []const u8,
    source_bytes: []const u8,
) LoadError!*Model {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(source_bytes, &digest, .{});
    return loadFromSliceMatching(allocator, image_bytes, .{
        .source_sha256 = digest,
    });
}

/// Performs bounded structural validation and retains the validated byte slice.
pub fn validate(image_bytes: []const u8) LoadError!ValidatedImage {
    return validateMatching(image_bytes, .{});
}

/// Performs structural validation and checks each requested cache identity.
pub fn validateMatching(
    image_bytes: []const u8,
    identity: Identity,
) LoadError!ValidatedImage {
    var image_sha256: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(image_bytes, &image_sha256, .{});
    const parsed = try parseImage(image_bytes);
    if (identity.source_sha256) |expected| {
        if (!std.mem.eql(u8, image_bytes[24..56], &expected)) return error.BadImage;
    }
    if (identity.unicode_version) |expected| {
        if (!std.mem.eql(u8, &parsed.meta.unicode_version, &expected)) {
            return error.UnsupportedImage;
        }
    }
    if (identity.grammar) |expected| {
        if (parsed.meta.grammar != expected) return error.UnsupportedImage;
    }
    if (identity.normalizer) |expected| {
        if (parsed.meta.normalizer != expected) return error.UnsupportedImage;
    }
    if (identity.ignore_merges) |expected| {
        if (parsed.meta.ignore_merges != expected) return error.UnsupportedImage;
    }
    return .{
        .image_bytes = image_bytes,
        .image_sha256 = image_sha256,
        .parsed = parsed,
    };
}

fn parseImage(image_bytes: []const u8) LoadError!ParsedImage {
    const file_len = std.math.cast(u64, image_bytes.len) orelse return error.BadImage;
    if (file_len < first_section_offset) return error.BadImage;
    if (section_table_offset > file_len) return error.BadImage;
    const directory_available = file_len - section_table_offset;
    if (@as(u64, section_count) > directory_available / descriptor_size) {
        return error.BadImage;
    }
    const directory_length = std.math.mul(
        u64,
        section_count,
        descriptor_size,
    ) catch return error.BadImage;
    const directory_end = std.math.add(
        u64,
        section_table_offset,
        directory_length,
    ) catch return error.BadImage;
    if (directory_end != first_section_offset) return error.BadImage;
    if (directory_end > file_len) return error.BadImage;

    if (!std.mem.eql(u8, image_bytes[0..8], image_magic)) return error.BadImage;
    if (try readU32(image_bytes, 64) != crc32c(image_bytes[0..64])) {
        return error.BadImage;
    }
    if (try readU32(image_bytes, 60) != 0) return error.BadImage;
    if (try readU32(image_bytes, 56) != section_count) return error.BadImage;
    for (image_bytes[68..128]) |byte| {
        if (byte != 0) return error.BadImage;
    }
    if (try readU32(image_bytes, 8) != schema_version) return error.UnsupportedImage;
    if (try readU32(image_bytes, 12) != compiler_version) {
        return error.UnsupportedImage;
    }
    if (try readU32(image_bytes, 16) != portable_flag) return error.UnsupportedImage;
    if (try readU32(image_bytes, 20) != 0) return error.UnsupportedImage;

    var descriptors: [section_count]Descriptor = undefined;
    var previous_end = first_section_offset;
    for (0..section_count) |section_index| {
        const table_offset = std.math.add(
            u64,
            section_table_offset,
            std.math.mul(u64, section_index, descriptor_size) catch {
                return error.BadImage;
            },
        ) catch return error.BadImage;
        if (try readU32(image_bytes, table_offset) != section_index + 1) {
            return error.BadImage;
        }
        if (try readU32(image_bytes, table_offset + 4) != 0) return error.BadImage;
        const offset = try readU64(image_bytes, table_offset + 8);
        const length = try readU64(image_bytes, table_offset + 16);
        if (offset % section_alignment != 0) return error.BadImage;
        if (offset < previous_end) return error.BadImage;
        if (offset > file_len) return error.BadImage;
        const padding_start = std.math.cast(usize, previous_end) orelse {
            return error.BadImage;
        };
        const padding_end = std.math.cast(usize, offset) orelse return error.BadImage;
        for (image_bytes[padding_start..padding_end]) |byte| {
            if (byte != 0) return error.BadImage;
        }
        if (length > file_len - offset) return error.BadImage;
        const end = std.math.add(u64, offset, length) catch return error.BadImage;
        descriptors[section_index] = .{ .offset = offset, .length = length };
        previous_end = end;
    }
    if (descriptors[0].offset != first_section_offset) return error.BadImage;
    if (previous_end != file_len) return error.BadImage;
    if (descriptors[0].length != 32) return error.BadImage;

    // Every integer is decoded byte-by-byte. No untrusted address is ever cast
    // into a native struct, so host alignment and host endianness cannot matter.
    const meta_offset = descriptors[0].offset;
    const grammar: model_module.Grammar = switch (try readU32(image_bytes, meta_offset + 4)) {
        0 => .gpt2_split_byte_level,
        1 => .gpt2_plain_byte_level,
        2 => .llama3_split_byte_level,
        3 => .deepseek_v4_triple_split,
        else => return error.BadImage,
    };
    const normalizer: model_module.Normalizer = switch (try readU32(
        image_bytes,
        meta_offset + 24,
    )) {
        0 => .nfc,
        1 => .none,
        2 => .identity,
        else => return error.BadImage,
    };
    const config_flags = try readU32(image_bytes, meta_offset + 28);
    if (config_flags & ~@as(u32, 1) != 0) return error.BadImage;
    const ignore_merges = (config_flags & 1) != 0;
    switch (grammar) {
        .gpt2_split_byte_level => {
            if (normalizer != .nfc) return error.BadImage;
            if (ignore_merges) return error.BadImage;
        },
        .gpt2_plain_byte_level => {
            if (normalizer != .none) return error.BadImage;
            if (ignore_merges) return error.BadImage;
        },
        .llama3_split_byte_level => {
            if (normalizer != .none) return error.BadImage;
            if (!ignore_merges) return error.BadImage;
        },
        .deepseek_v4_triple_split => {
            if (normalizer != .identity) return error.BadImage;
            if (ignore_merges) return error.BadImage;
        },
    }
    const meta_bytes = try section(image_bytes, descriptors[0]);
    const meta: Meta = .{
        .unicode_version = meta_bytes[0..4].*,
        .grammar = grammar,
        .normalizer = normalizer,
        .ignore_merges = ignore_merges,
        .vocab_len = try readU32(image_bytes, meta_offset + 8),
        .merge_len = try readU32(image_bytes, meta_offset + 12),
        .added_len = try readU32(image_bytes, meta_offset + 16),
        .max_piece_len = try readU32(image_bytes, meta_offset + 20),
    };
    if (!std.mem.eql(u8, &meta.unicode_version, &model_module.default_unicode_version)) {
        return error.UnsupportedImage;
    }
    if (meta.vocab_len < 256) return error.BadImage;
    if (meta.merge_len >= index.NONE) return error.BadImage;

    const offset_count = std.math.add(u64, meta.vocab_len, 1) catch {
        return error.BadImage;
    };
    const offset_length = std.math.mul(u64, offset_count, 4) catch {
        return error.BadImage;
    };
    if (descriptors[2].length != offset_length) return error.BadImage;
    const merge_length = std.math.mul(u64, meta.merge_len, 12) catch {
        return error.BadImage;
    };
    if (descriptors[3].length != merge_length) return error.BadImage;
    if (descriptors[4].length != 256 * 4) return error.BadImage;
    const added_table_length = std.math.mul(u64, meta.added_len, 20) catch {
        return error.BadImage;
    };
    if (descriptors[5].length < added_table_length) return error.BadImage;
    return .{ .descriptors = descriptors, .meta = meta };
}

fn readOwnedData(
    allocator: std.mem.Allocator,
    image_bytes: []const u8,
    parsed: ParsedImage,
) LoadError!model_module.OwnedData {
    const descriptors = parsed.descriptors;
    const meta = parsed.meta;
    const pool = try section(image_bytes, descriptors[1]);
    const offset_bytes = try section(image_bytes, descriptors[2]);
    if (pool.len > std.math.maxInt(u32)) return error.BadImage;
    const vocab_count = std.math.cast(usize, meta.vocab_len) orelse {
        return error.BadImage;
    };
    const offset_count = std.math.add(usize, vocab_count, 1) catch {
        return error.BadImage;
    };
    const offset_size = std.math.mul(usize, offset_count, 4) catch {
        return error.BadImage;
    };
    if (offset_size != offset_bytes.len) return error.BadImage;
    if (try readU32(offset_bytes, 0) != 0) return error.BadImage;
    var previous_offset: u32 = 0;
    for (0..offset_count) |id| {
        const byte_offset = std.math.mul(usize, id, 4) catch return error.BadImage;
        const offset = try readU32(offset_bytes, byte_offset);
        if (offset < previous_offset) return error.BadImage;
        if (offset > pool.len) return error.BadImage;
        previous_offset = offset;
    }
    if (previous_offset != pool.len) return error.BadImage;

    const vocab_strings = try allocator.dupe(u8, pool);
    errdefer allocator.free(vocab_strings);
    const vocab_offsets = try allocator.alloc(u32, offset_count);
    errdefer allocator.free(vocab_offsets);
    for (vocab_offsets, 0..) |*offset, id| {
        offset.* = try readU32(offset_bytes, id * 4);
    }

    var byte_to_id: [256]u32 = undefined;
    const byte_bytes = try section(image_bytes, descriptors[4]);
    for (0..256) |byte_index| {
        const id = try readU32(byte_bytes, byte_index * 4);
        if (id >= meta.vocab_len) return error.BadImage;
        const bytes = try vocabString(vocab_strings, vocab_offsets, id);
        if (bytes.len != 1) return error.BadImage;
        if (bytes[0] != byte_index) return error.BadImage;
        byte_to_id[byte_index] = id;
    }
    var single_byte_count: usize = 0;
    for (0..vocab_count) |id| {
        const vocab_id = std.math.cast(u32, id) orelse return error.BadImage;
        const bytes = try vocabString(vocab_strings, vocab_offsets, vocab_id);
        if (bytes.len == 1) {
            single_byte_count += 1;
            if (byte_to_id[bytes[0]] != vocab_id) return error.BadImage;
        }
    }
    if (single_byte_count != 256) return error.BadImage;

    const merge_bytes = try section(image_bytes, descriptors[3]);
    const merge_count = std.math.cast(usize, meta.merge_len) orelse {
        return error.BadImage;
    };
    const merges = try allocator.alloc(model_module.Merge, merge_count);
    errdefer allocator.free(merges);
    for (merges, 0..) |*merge, rank| {
        const merge_offset = std.math.mul(usize, rank, 12) catch {
            return error.BadImage;
        };
        merge.* = .{
            .left_id = try readU32(merge_bytes, merge_offset),
            .right_id = try readU32(merge_bytes, merge_offset + 4),
            .result_id = try readU32(merge_bytes, merge_offset + 8),
        };
        if (merge.left_id >= meta.vocab_len) return error.BadImage;
        if (merge.right_id >= meta.vocab_len) return error.BadImage;
        if (merge.result_id >= meta.vocab_len) return error.BadImage;
        const left = try vocabString(vocab_strings, vocab_offsets, merge.left_id);
        const right = try vocabString(vocab_strings, vocab_offsets, merge.right_id);
        const result = try vocabString(vocab_strings, vocab_offsets, merge.result_id);
        if (left.len == 0) return error.BadImage;
        if (right.len == 0) return error.BadImage;
        if (!index.eqlConcat(result, left, right)) return error.BadImage;
    }

    const added_bytes = try section(image_bytes, descriptors[5]);
    const added_count = std.math.cast(usize, meta.added_len) orelse {
        return error.BadImage;
    };
    const added_table_size = std.math.mul(usize, added_count, 20) catch {
        return error.BadImage;
    };
    if (added_table_size > added_bytes.len) return error.BadImage;
    const content_pool = added_bytes[added_table_size..];
    const added = try allocator.alloc(model_module.AddedToken, added_count);
    var added_initialized: usize = 0;
    errdefer {
        for (added[0..added_initialized]) |added_token| {
            allocator.free(added_token.content);
        }
        allocator.free(added);
    }
    var expected_content_offset: usize = 0;
    for (added, 0..) |*added_token, added_index| {
        const record_offset = std.math.mul(usize, added_index, 20) catch {
            return error.BadImage;
        };
        const id = try readU32(added_bytes, record_offset);
        const content_offset = try readU32(added_bytes, record_offset + 4);
        const content_len = try readU32(added_bytes, record_offset + 8);
        const flags = try readU32(added_bytes, record_offset + 12);
        if (id < meta.vocab_len) {
            switch (meta.grammar) {
                .gpt2_plain_byte_level => {
                    if (id + 1 != meta.vocab_len) return error.BadImage;
                },
                .deepseek_v4_triple_split => {
                    if (id >= 3) return error.BadImage;
                },
                .gpt2_split_byte_level, .llama3_split_byte_level => {
                    return error.BadImage;
                },
            }
        }
        if (content_len == 0) return error.BadImage;
        if (flags & ~@as(u32, 1) != 0) return error.BadImage;
        if (content_offset != expected_content_offset) return error.BadImage;
        const content_start = std.math.cast(usize, content_offset) orelse {
            return error.BadImage;
        };
        const content_size = std.math.cast(usize, content_len) orelse {
            return error.BadImage;
        };
        const content_end = std.math.add(usize, content_start, content_size) catch {
            return error.BadImage;
        };
        if (content_end > content_pool.len) return error.BadImage;
        const content_bytes = content_pool[content_start..content_end];
        // Added-token contents originate as JSON strings, unlike vocabulary
        // pieces, which deliberately contain arbitrary byte-level symbols.
        if (!std.unicode.utf8ValidateSlice(content_bytes)) return error.BadImage;
        if (id < meta.vocab_len) {
            const vocabulary_bytes = try vocabString(vocab_strings, vocab_offsets, id);
            if (!std.mem.eql(u8, content_bytes, vocabulary_bytes)) {
                return error.BadImage;
            }
        }
        const content = try allocator.dupe(u8, content_bytes);
        added_token.* = .{
            .id = id,
            .content = content,
            .special = (flags & 1) != 0,
        };
        added_initialized += 1;
        expected_content_offset = content_end;
    }
    if (expected_content_offset != content_pool.len) return error.BadImage;
    std.sort.pdq(model_module.AddedToken, added, {}, addedIdLessThan);
    for (added, 0..) |added_token, added_index| {
        if (added_index > 0) {
            if (added[added_index - 1].id == added_token.id) return error.BadImage;
        }
    }

    var computed_max_piece_len: u32 = 0;
    for (0..vocab_count) |id| {
        const piece_len = vocab_offsets[id + 1] - vocab_offsets[id];
        computed_max_piece_len = @max(computed_max_piece_len, piece_len);
    }
    if (computed_max_piece_len != meta.max_piece_len) return error.BadImage;

    return .{
        .vocab_strings = vocab_strings,
        .vocab_offsets = vocab_offsets,
        .merges = merges,
        .byte_to_id = byte_to_id,
        .added = added,
        .unicode_version = meta.unicode_version,
        .grammar = meta.grammar,
        .normalizer = meta.normalizer,
        .ignore_merges = meta.ignore_merges,
    };
}

fn section(image_bytes: []const u8, descriptor: Descriptor) LoadError![]const u8 {
    const start = std.math.cast(usize, descriptor.offset) orelse return error.BadImage;
    const length = std.math.cast(usize, descriptor.length) orelse return error.BadImage;
    const end = std.math.add(usize, start, length) catch return error.BadImage;
    if (start > image_bytes.len) return error.BadImage;
    if (end > image_bytes.len) return error.BadImage;
    return image_bytes[start..end];
}

fn vocabString(
    vocab_strings: []const u8,
    vocab_offsets: []const u32,
    id: u32,
) LoadError![]const u8 {
    const index_value = std.math.cast(usize, id) orelse return error.BadImage;
    const next_index = std.math.add(usize, index_value, 1) catch {
        return error.BadImage;
    };
    if (next_index >= vocab_offsets.len) return error.BadImage;
    const start = std.math.cast(usize, vocab_offsets[index_value]) orelse {
        return error.BadImage;
    };
    const end = std.math.cast(usize, vocab_offsets[next_index]) orelse {
        return error.BadImage;
    };
    if (start > end) return error.BadImage;
    if (end > vocab_strings.len) return error.BadImage;
    return vocab_strings[start..end];
}

fn addedIdLessThan(_: void, left: model_module.AddedToken, right: model_module.AddedToken) bool {
    return left.id < right.id;
}

fn makeCrc32cTable() [256]u32 {
    @setEvalBranchQuota(10000);
    var table: [256]u32 = undefined;
    for (0..256) |table_index| {
        var value: u32 = @intCast(table_index);
        for (0..8) |_| {
            if ((value & 1) != 0) {
                value = (value >> 1) ^ 0x82f63b78;
            } else {
                value >>= 1;
            }
        }
        table[table_index] = value;
    }
    return table;
}

const crc32c_table = makeCrc32cTable();

pub fn crc32c(bytes: []const u8) u32 {
    var crc: u32 = 0xffffffff;
    for (bytes) |byte| {
        const table_index: u8 = @truncate(crc ^ byte);
        crc = crc32c_table[table_index] ^ (crc >> 8);
    }
    return ~crc;
}

fn readU32(bytes: []const u8, offset: anytype) LoadError!u32 {
    const index_value = std.math.cast(usize, offset) orelse return error.BadImage;
    const end = std.math.add(usize, index_value, 4) catch return error.BadImage;
    if (index_value > bytes.len) return error.BadImage;
    if (end > bytes.len) return error.BadImage;
    const p = bytes[index_value..end];
    return @as(u32, p[0]) |
        @as(u32, p[1]) << 8 |
        @as(u32, p[2]) << 16 |
        @as(u32, p[3]) << 24;
}

fn readU64(bytes: []const u8, offset: anytype) LoadError!u64 {
    const index_value = std.math.cast(usize, offset) orelse return error.BadImage;
    const high_offset = std.math.add(usize, index_value, 4) catch {
        return error.BadImage;
    };
    const low = try readU32(bytes, index_value);
    const high = try readU32(bytes, high_offset);
    return @as(u64, low) | @as(u64, high) << 32;
}

fn writeU32(bytes: []u8, offset: anytype, value: u32) void {
    const index_value: usize = @intCast(offset);
    bytes[index_value] = @truncate(value);
    bytes[index_value + 1] = @truncate(value >> 8);
    bytes[index_value + 2] = @truncate(value >> 16);
    bytes[index_value + 3] = @truncate(value >> 24);
}

fn writeU64(bytes: []u8, offset: anytype, value: u64) void {
    const index_value: usize = @intCast(offset);
    writeU32(bytes, index_value, @truncate(value));
    writeU32(bytes, index_value + 4, @truncate(value >> 32));
}

test "CRC-32C uses the Castagnoli polynomial" {
    // The standard check vector distinguishes CRC-32C from the IEEE CRC-32.
    try std.testing.expectEqual(@as(u32, 0xe3069283), crc32c("123456789"));
}

test "fixture image is deterministic, round-trips and rejects section corruption" {
    // The cwd is the repository root. Two independent compilations and a
    // serialize-load-serialize cycle must produce byte-identical images.
    const compiler = @import("../compiler/compile.zig");
    const allocator = std.testing.allocator;
    const source = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "models/qwen35-4b/tokenizer.json",
        allocator,
        .limited(32 * 1024 * 1024),
    );
    defer allocator.free(source);
    const first_model = try compiler.compileFromJson(allocator, source);
    defer first_model.deinit();
    const second_model = try compiler.compileFromJson(allocator, source);
    defer second_model.deinit();
    const digest: [32]u8 = @splat(0x5a);
    const first_image = try serialize(allocator, first_model, digest);
    defer allocator.free(first_image);
    const second_image = try serialize(allocator, second_model, digest);
    defer allocator.free(second_image);
    try std.testing.expectEqualSlices(u8, first_image, second_image);

    const loaded_model = try loadFromSlice(allocator, first_image);
    defer loaded_model.deinit();
    const round_trip = try serialize(allocator, loaded_model, digest);
    defer allocator.free(round_trip);
    try std.testing.expectEqualSlices(u8, first_image, round_trip);

    const mutations = [_]struct { section_index: usize, delta: u64, value: u32 }{
        .{ .section_index = 0, .delta = 4, .value = 1 },
        .{ .section_index = 1, .delta = 0, .value = 0xffffffff },
        .{ .section_index = 2, .delta = 0, .value = 1 },
        .{ .section_index = 3, .delta = 0, .value = 0xffffffff },
        .{ .section_index = 4, .delta = 0, .value = 0xffffffff },
        .{ .section_index = 5, .delta = 0, .value = 0 },
    };
    for (mutations) |mutation| {
        const corrupted = try allocator.dupe(u8, first_image);
        defer allocator.free(corrupted);
        const section_offset = try readU64(
            corrupted,
            section_table_offset + mutation.section_index * descriptor_size + 8,
        );
        writeU32(corrupted, section_offset + mutation.delta, mutation.value);
        try std.testing.expectError(
            error.BadImage,
            loadFromSlice(allocator, corrupted),
        );
    }
}
