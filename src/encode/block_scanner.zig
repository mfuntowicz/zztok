//! Bit-parallel GPT-2 pre-tokenization over 64-byte blocks.
//!
//! Full ASCII blocks use four sixteen-byte vector comparisons. Mixed blocks
//! decode Unicode scalars and fill each scalar's class over all of its bytes;
//! only the lead bit identifies a legal token start. Three class blocks and a
//! contraction carry are the entire cross-block scratch state.

const std = @import("std");
const categories = @import("../unicode/cat_tables.zig");
const scanner_simd = @import("scanner_simd.zig");

const block_bytes = 64;
const vector_bytes = 16;
const ByteVector = @Vector(vector_bytes, u8);

const ScalarClass = enum {
    letter,
    number,
    other,
    white_space,
};

/// Class streams are filled over continuation bytes, while lead and cont retain
/// the original UTF-8 geometry. An all-zero block is the sentinel before the
/// first block and after the last block.
const ClassBlock = struct {
    lead: u64 = 0,
    cont: u64 = 0,
    letter: u64 = 0,
    number: u64 = 0,
    other: u64 = 0,
    space: u64 = 0,
    white_space: u64 = 0,
    apostrophe: u64 = 0,
};

const BlockBuilder = struct {
    fill_class: ScalarClass = .other,
    fill_len: u8 = 0,

    fn build(
        self: *BlockBuilder,
        text: []const u8,
        base: usize,
        comptime decodeAt: anytype,
    ) !ClassBlock {
        std.debug.assert(base < text.len);
        const len = @min(block_bytes, text.len - base);
        if (len == block_bytes) {
            if (self.fill_len == 0) {
                if (asciiBlock(text, base)) |block| return block;
            }
        }

        var block: ClassBlock = .{};
        var lane: usize = 0;
        while (self.fill_len != 0) {
            // A UTF-8 scalar has at most three continuation bytes, so its carry
            // always fits at the start of the following 64-byte block.
            std.debug.assert(lane < len);
            const bit = bitAt(lane);
            block.cont |= bit;
            setScalar(&block, lane, self.fill_class, null);
            self.fill_len -= 1;
            lane += 1;
        }

        while (lane < len) {
            const byte_offset = base + lane;
            var code_point: u21 = text[byte_offset];
            var scalar_len: u8 = 1;
            if (text[byte_offset] >= 0x80) {
                const decoded = try decodeAt(text, byte_offset);
                code_point = decoded.code_point;
                scalar_len = decoded.len;
            }
            const class = scalarClass(code_point);
            const scalar_len_usize: usize = scalar_len;
            const consumed = @min(scalar_len_usize, len - lane);
            var scalar_offset: usize = 0;
            while (scalar_offset < consumed) : (scalar_offset += 1) {
                const scalar_lane = lane + scalar_offset;
                if (scalar_offset == 0) {
                    block.lead |= bitAt(scalar_lane);
                } else {
                    block.cont |= bitAt(scalar_lane);
                }
                setScalar(&block, scalar_lane, class, code_point);
            }
            if (consumed < scalar_len_usize) {
                self.fill_class = class;
                self.fill_len = scalar_len - @as(u8, @intCast(consumed));
            }
            lane += consumed;
        }
        std.debug.assert(lane == len);
        return block;
    }
};

const RuleResult = struct {
    starts: u64,
    previous_patch: u64,
};

const ContractionCarry = struct {
    opens: u64 = 0,
    inner: u64 = 0,
};

const LeadPatch = struct {
    current: u64,
    previous: u64,
};

const PendingBlock = struct {
    base: usize,
    starts: u64,
};

/// Append the same byte ranges as the scalar GPT-2 grammar without importing
/// scanner.zig. The caller supplies its decoder and a typed ArrayList pointer,
/// keeping this module independent of scanner.Split and avoiding a cycle.
pub fn splitGpt2(
    allocator: std.mem.Allocator,
    text: []const u8,
    out: anytype,
    comptime decodeAt: anytype,
) !void {
    std.debug.assert(text.len <= std.math.maxInt(u32));
    if (text.len == 0) return;

    var builder: BlockBuilder = .{};
    var previous: ClassBlock = .{};
    var current = try builder.build(text, 0, decodeAt);
    var pending: ?PendingBlock = null;
    var contractions: ContractionCarry = .{};
    var token_start: ?usize = null;

    var base: usize = 0;
    while (base < text.len) {
        const len = @min(block_bytes, text.len - base);
        const next = if (base + len == text.len)
            ClassBlock{}
        else
            try builder.build(text, base + len, decodeAt);
        const rule = startBoundaries(
            text,
            base,
            current,
            previous,
            next,
            &contractions,
        );

        if (pending) |prior| {
            // Whitespace give-back is stated at a scalar's last byte. Its lead
            // can therefore patch the block immediately before this one.
            var finalized = prior;
            finalized.starts |= rule.previous_patch;
            try emitBlock(allocator, finalized, out, &token_start);
        } else {
            std.debug.assert(rule.previous_patch == 0);
        }
        pending = .{ .base = base, .starts = rule.starts };

        previous = current;
        current = next;
        base += len;
    }

    try emitBlock(allocator, pending.?, out, &token_start);
    const final_start = token_start.?;
    std.debug.assert(final_start < text.len);
    try out.append(allocator, .{
        .start = @intCast(final_start),
        .end = @intCast(text.len),
    });
}

/// Derive every token start in one block. This is the exact leftmost-first
/// equation for the four class-run alternatives plus whitespace give-back.
fn startBoundaries(
    text: []const u8,
    base: usize,
    current: ClassBlock,
    previous: ClassBlock,
    next: ClassBlock,
    carry: *ContractionCarry,
) RuleResult {
    const len = @min(block_bytes, text.len - base);
    const valid = lowBits(len);
    const back_letter = (current.letter << 1) | (previous.letter >> 63);
    const back_number = (current.number << 1) | (previous.number >> 63);
    const back_other = (current.other << 1) | (previous.other >> 63);
    const back_space = (current.space << 1) | (previous.space >> 63);
    const back_white_space = (current.white_space << 1) |
        (previous.white_space >> 63);
    const forward_white_space = (current.white_space >> 1) |
        (next.white_space << 63);

    const eof = if (base + len == text.len) bitAt(len - 1) else 0;
    const last_scalar_byte = (((current.lead >> 1) |
        (next.lead << 63)) & valid) | eof;
    const steal_at_last_byte = current.white_space & last_scalar_byte & ~eof &
        ~forward_white_space;
    const steal = toLead(steal_at_last_byte, current.cont, previous.cont);

    var starts = ((current.letter & ~back_letter & ~back_space) |
        (current.number & ~back_number & ~back_space) |
        (current.other & ~back_other & ~back_space) |
        (current.white_space & ~back_white_space) |
        steal.current) & current.lead;

    const contraction = applyContractions(
        text,
        base,
        starts,
        current.apostrophe,
        carry,
    );
    starts = (starts & ~contraction.inner) | contraction.opens;
    starts &= current.lead;
    if (base == 0) starts |= 1;
    return .{ .starts = starts, .previous_patch = steal.previous };
}

/// Contractions outrank class runs only when their apostrophe is itself a
/// candidate token start. Interior starts are removed and the scalar following
/// the literal is opened, including when either effect crosses a block edge.
fn applyContractions(
    text: []const u8,
    base: usize,
    starts: u64,
    apostrophes: u64,
    carry: *ContractionCarry,
) ContractionCarry {
    var result = carry.*;
    carry.* = .{};
    var candidates = starts & apostrophes;
    while (candidates != 0) {
        const lane: usize = @ctz(candidates);
        candidates &= candidates - 1;
        const byte_offset = base + lane;
        const contraction_len = contractionLen(text, byte_offset);
        if (contraction_len == 0) continue;

        const end_lane = lane + contraction_len;
        if (lane + 1 < block_bytes) {
            const interior_end = @min(end_lane, block_bytes);
            const count = interior_end - (lane + 1);
            result.inner |= lowBits(count) << @as(u6, @intCast(lane + 1));
        }
        if (end_lane > block_bytes) {
            carry.inner |= lowBits(end_lane - block_bytes);
        }

        if (byte_offset + contraction_len < text.len) {
            if (end_lane < block_bytes) {
                result.opens |= bitAt(end_lane);
            } else {
                carry.opens |= bitAt(end_lane - block_bytes);
            }
        }
    }
    return result;
}

fn contractionLen(text: []const u8, index: usize) usize {
    std.debug.assert(index < text.len);
    std.debug.assert(text[index] == '\'');
    if (index + 1 == text.len) return 0;
    return switch (text[index + 1]) {
        's', 't', 'm', 'd' => 2,
        'r', 'v' => if (index + 2 < text.len and text[index + 2] == 'e')
            3
        else
            0,
        'l' => if (index + 2 < text.len and text[index + 2] == 'l')
            3
        else
            0,
        else => 0,
    };
}

/// Move markers from scalar-last bytes back to their lead bytes. The combined
/// u128 holds the previous block below the current one, so a straddling scalar
/// naturally produces a patch bit for the already pending previous block.
fn toLead(markers: u64, cont: u64, previous_cont: u64) LeadPatch {
    const continuations = (@as(u128, cont) << 64) | previous_cont;
    var positions = @as(u128, markers) << 64;
    inline for (0..3) |_| {
        const interior = positions & continuations;
        if (interior == 0) break;
        positions = (positions & ~continuations) | (interior >> 1);
    }
    return .{
        .current = @truncate(positions >> 64),
        .previous = @truncate(positions),
    };
}

fn emitBlock(
    allocator: std.mem.Allocator,
    pending: PendingBlock,
    out: anytype,
    token_start: *?usize,
) !void {
    var starts = pending.starts;
    while (starts != 0) {
        const lane: usize = @ctz(starts);
        starts &= starts - 1;
        const position = pending.base + lane;
        if (token_start.*) |start| {
            std.debug.assert(position > start);
            try out.append(allocator, .{
                .start = @intCast(start),
                .end = @intCast(position),
            });
        } else {
            std.debug.assert(position == 0);
        }
        token_start.* = position;
    }
}

fn asciiBlock(text: []const u8, base: usize) ?ClassBlock {
    std.debug.assert(base + block_bytes <= text.len);
    var block: ClassBlock = .{ .lead = std.math.maxInt(u64) };
    inline for (0..block_bytes / vector_bytes) |chunk_index| {
        const offset = chunk_index * vector_bytes;
        const bytes: ByteVector = text[base + offset ..][0..vector_bytes].*;
        const high = bytes >= @as(ByteVector, @splat(0x80));
        if (@reduce(.Or, high)) return null;

        const uppercase = (bytes >= @as(ByteVector, @splat('A'))) &
            (bytes <= @as(ByteVector, @splat('Z')));
        const lowercase = (bytes >= @as(ByteVector, @splat('a'))) &
            (bytes <= @as(ByteVector, @splat('z')));
        const digits = (bytes >= @as(ByteVector, @splat('0'))) &
            (bytes <= @as(ByteVector, @splat('9')));
        const controls = (bytes >= @as(ByteVector, @splat('\t'))) &
            (bytes <= @as(ByteVector, @splat('\r')));
        const spaces = bytes == @as(ByteVector, @splat(' '));
        const apostrophes = bytes == @as(ByteVector, @splat('\''));
        const shift: u6 = offset;

        block.letter |= @as(
            u64,
            scanner_simd.comparisonMask(uppercase | lowercase),
        ) << shift;
        block.number |= @as(u64, scanner_simd.comparisonMask(digits)) << shift;
        block.space |= @as(u64, scanner_simd.comparisonMask(spaces)) << shift;
        block.white_space |= @as(
            u64,
            scanner_simd.comparisonMask(controls | spaces),
        ) << shift;
        block.apostrophe |= @as(
            u64,
            scanner_simd.comparisonMask(apostrophes),
        ) << shift;
    }
    block.other = ~(block.letter | block.number | block.white_space);
    return block;
}

fn scalarClass(code_point: u21) ScalarClass {
    if (categories.isLetter(code_point)) return .letter;
    if (categories.isNumber(code_point)) return .number;
    if (categories.isWhiteSpace(code_point)) return .white_space;
    return .other;
}

fn setScalar(
    block: *ClassBlock,
    lane: usize,
    class: ScalarClass,
    code_point: ?u21,
) void {
    const bit = bitAt(lane);
    switch (class) {
        .letter => block.letter |= bit,
        .number => block.number |= bit,
        .other => block.other |= bit,
        .white_space => block.white_space |= bit,
    }
    if (code_point) |scalar| {
        if (scalar == ' ') block.space |= bit;
        if (scalar == '\'') block.apostrophe |= bit;
    }
}

fn bitAt(lane: usize) u64 {
    std.debug.assert(lane < block_bytes);
    return @as(u64, 1) << @as(u6, @intCast(lane));
}

fn lowBits(count: usize) u64 {
    std.debug.assert(count <= block_bytes);
    if (count == block_bytes) return std.math.maxInt(u64);
    return (@as(u64, 1) << @as(u6, @intCast(count))) - 1;
}
