const std = @import("std");
const kernel = @import("kernel.zig");

const assert = std.debug.assert;
const block_length = kernel.block_length;
const ByteVector = @Vector(block_length, u8);
const BoolVector = @Vector(block_length, bool);

pub export fn zztok_kernel_chunk_width_neon() callconv(.c) u32 {
    return kernel.block_length;
}

pub export fn zztok_kernel_classify_neon(
    block: [*c]const u8,
    classes: [*c]kernel.ChunkClass,
) callconv(.c) void {
    assert(block != null);
    assert(classes != null);
    classes.* = classifyBlockTbl(block);
}

const Property = enum(u3) {
    letter,
    mark,
    number,
    white_space,
    cr_lf,
};
const properties = [_]Property{
    .letter,
    .mark,
    .number,
    .white_space,
    .cr_lf,
};
const property_count = properties.len;

fn propertyBit(property: Property) u8 {
    return switch (property) {
        .letter => 1 << 0,
        .mark => 1 << 1,
        .number => 1 << 2,
        .white_space => 1 << 3,
        .cr_lf => 1 << 4,
    };
}

fn byteProperties(byte: u8) u8 {
    var result: u8 = 0;
    if (byte == '\r' or byte == '\n') result |= propertyBit(.cr_lf);
    if (byte < 0x80) {
        if ((byte >= 'A' and byte <= 'Z') or (byte >= 'a' and byte <= 'z')) {
            result |= propertyBit(.letter);
        }
        if (byte >= '0' and byte <= '9') result |= propertyBit(.number);
        if ((byte >= '\t' and byte <= '\r') or byte == ' ') {
            result |= propertyBit(.white_space);
        }
    }
    return result;
}

fn buildByteProperties() [256]u8 {
    @setEvalBranchQuota(1_000_000);
    var table: [256]u8 = @splat(0);
    for (0..256) |byte| table[byte] = byteProperties(@intCast(byte));
    return table;
}

const byte_properties = buildByteProperties();

const NibbleTables = struct {
    low: [block_length]u8,
    high: [block_length]u8,
    property_masks: [property_count]u8,
    pattern_count: u4,
};

/// Assign one packed bit to each distinct low-nibble row pattern. ANDing the
/// low and high lookups leaves a property bit only when both nibbles select a
/// row in that property. The construction fails at comptime if eight bits ever
/// become insufficient instead of silently truncating a property.
fn buildNibbleTables() NibbleTables {
    @setEvalBranchQuota(100_000);
    var result: NibbleTables = .{
        .low = @splat(0),
        .high = @splat(0),
        .property_masks = @splat(0),
        .pattern_count = 0,
    };
    var assigned_patterns: [property_count][block_length]u16 =
        @splat(@splat(0));
    var assigned_masks: [property_count][block_length]u8 =
        @splat(@splat(0));
    var assigned_counts: [property_count]usize = @splat(0);
    var next_bit: u4 = 0;

    for (properties) |property| {
        const property_index = @backingInt(property);
        const property_bit = propertyBit(property);
        for (0..block_length) |high| {
            var low_set: u16 = 0;
            for (0..block_length) |low| {
                if (byte_properties[high * block_length + low] & property_bit != 0) {
                    low_set |= @as(u16, 1) << @as(u4, @intCast(low));
                }
            }
            if (low_set == 0) continue;

            var row_mask: u8 = 0;
            var pattern_index: usize = 0;
            while (pattern_index < assigned_counts[property_index]) : (pattern_index += 1) {
                if (assigned_patterns[property_index][pattern_index] == low_set) {
                    row_mask = assigned_masks[property_index][pattern_index];
                    break;
                }
            }
            if (row_mask == 0) {
                assert(next_bit < 8);
                row_mask = @as(u8, 1) << @as(u3, @intCast(next_bit));
                const new_index = assigned_counts[property_index];
                assigned_patterns[property_index][new_index] = low_set;
                assigned_masks[property_index][new_index] = row_mask;
                assigned_counts[property_index] += 1;
                next_bit += 1;
            }

            result.high[high] |= row_mask;
            result.property_masks[property_index] |= row_mask;
            for (0..block_length) |low| {
                const low_bit = @as(u16, 1) << @as(u4, @intCast(low));
                if (low_set & low_bit != 0) result.low[low] |= row_mask;
            }
        }
    }
    result.pattern_count = next_bit;
    return result;
}

const nibble_tables = buildNibbleTables();

comptime {
    @setEvalBranchQuota(100_000);
    assert(nibble_tables.pattern_count <= 8);
    for (0..256) |byte| {
        const ascii = byte < 0x80;
        const expected_letter = ascii and
            ((byte >= 'A' and byte <= 'Z') or (byte >= 'a' and byte <= 'z'));
        const expected_number = ascii and byte >= '0' and byte <= '9';
        const expected_white_space = ascii and
            ((byte >= '\t' and byte <= '\r') or byte == ' ');
        const expected_cr_lf = byte == '\r' or byte == '\n';
        assert((byte_properties[byte] & propertyBit(.letter) != 0) == expected_letter);
        assert(byte_properties[byte] & propertyBit(.mark) == 0);
        assert((byte_properties[byte] & propertyBit(.number) != 0) == expected_number);
        assert(
            (byte_properties[byte] & propertyBit(.white_space) != 0) ==
                expected_white_space,
        );
        assert((byte_properties[byte] & propertyBit(.cr_lf) != 0) == expected_cr_lf);

        const matches = nibble_tables.low[byte & 0x0f] &
            nibble_tables.high[byte >> 4];
        for (properties) |property| {
            const property_index = @backingInt(property);
            const actual = matches & nibble_tables.property_masks[property_index] != 0;
            const expected = byte_properties[byte] & propertyBit(property) != 0;
            assert(actual == expected);
        }
    }
}

fn tableLookup(table: *const [block_length]u8, indices: ByteVector) ByteVector {
    const table_vector: ByteVector = table.*;
    // Zig has no runtime-indexed NEON table primitive. The two TBL instructions
    // are isolated here; their indices are guaranteed to be four-bit nibbles.
    return asm ("tbl %[result].16b, { %[table].16b }, %[indices].16b"
        : [result] "=&x" (-> ByteVector),
        : [table] "x" (table_vector),
          [indices] "x" (indices),
    );
}

fn predicateMask(predicate: BoolVector) u16 {
    return @bitCast(predicate);
}

fn classifyBlockTbl(block: [*c]const u8) kernel.ChunkClass {
    const bytes: ByteVector = block[0..block_length].*;
    const low = bytes & @as(ByteVector, @splat(0x0f));
    const high = bytes >> @as(@Vector(block_length, u3), @splat(4));
    const low_hits = tableLookup(&nibble_tables.low, low);
    const high_hits = tableLookup(&nibble_tables.high, high);
    const matches = low_hits & high_hits;

    var classes: kernel.ChunkClass = .{
        .ascii = .fromWord(predicateMask(bytes < @as(ByteVector, @splat(0x80)))),
        .letter = .empty,
        .mark = .empty,
        .number = .empty,
        .white_space = .empty,
        .cr_lf = .empty,
        .punct_like = .empty,
    };
    inline for (properties) |property| {
        const property_mask = nibble_tables.property_masks[@backingInt(property)];
        const present = kernel.ClassMask.fromWord(predicateMask(
            matches & @as(ByteVector, @splat(property_mask)) !=
                @as(ByteVector, @splat(0)),
        ));
        switch (property) {
            .letter => classes.letter = present,
            .mark => classes.mark = present,
            .number => classes.number = present,
            .white_space => classes.white_space = present,
            .cr_lf => classes.cr_lf = present,
        }
    }
    classes.punct_like = kernel.punctLikeMask(classes);
    return classes;
}

