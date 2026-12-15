//! ASCII-only run acceleration for the scanner's scalar Unicode state machine.
//! Every helper stops at the classifier's exact non-ASCII fallback position.

const std = @import("std");
const ascii = @import("../simd/ascii.zig");

/// Convert one sixteen-lane vector predicate directly to its lane bitmask.
/// Keeping this operation beside the scanner helpers avoids architecture-tier
/// dispatch in the GPT-2 block prototype's fixed-width ASCII path.
pub fn comparisonMask(predicate: @Vector(16, bool)) u16 {
    return @bitCast(predicate);
}

pub const RunClass = enum {
    letter,
    letter_or_mark,
    number,
    punct_like,
    white_space,
    cr_lf,
};

/// One transient N1 mask shared by all scalar decodes in a scanner block. The
/// mask is borrowed from Agent A's frozen candidate implementation; N2 is
/// queried only for flagged leads. No document-sized mask array is allocated.
pub fn CandidateBlock(comptime Candidate: type) type {
    return struct {
        candidate: *const Candidate,
        block_base: usize = std.math.maxInt(usize),
        mask: u16 = 0,
        masks_generated: u64 = 0,
        masks_reused: u64 = 0,
        candidate_confirmations: u64 = 0,
        n2_lookups_avoided: u64 = 0,

        const Self = @This();

        pub fn init(candidate: *const Candidate) Self {
            return .{ .candidate = candidate };
        }

        pub fn resetUnit(self: *Self) void {
            self.block_base = std.math.maxInt(usize);
            self.mask = 0;
        }

        /// Reuse the scanner's decoded scalar and absolute byte position. Tail
        /// padding is zero, which is not an N1 lead and is never classified as input.
        pub fn attention(
            self: *Self,
            text: []const u8,
            byte_offset: usize,
            code_point: u21,
            attention_table: anytype,
        ) bool {
            std.debug.assert(byte_offset < text.len);
            const block_base = byte_offset & ~@as(usize, 15);
            if (self.block_base == block_base) {
                self.masks_reused += 1;
            } else {
                const block_len = @min(@as(usize, 16), text.len - block_base);
                var padded: [16]u8 = @splat(0);
                @memcpy(padded[0..block_len], text[block_base..][0..block_len]);
                self.mask = self.candidate.candidateMask(&padded);
                self.block_base = block_base;
                self.masks_generated += 1;
            }
            const lane: u4 = @truncate(byte_offset);
            const flagged = (self.mask & (@as(u16, 1) << lane)) != 0;
            if (!flagged) {
                self.n2_lookups_avoided += 1;
                return false;
            }
            self.candidate_confirmations += 1;
            return attention_table.contains(code_point);
        }
    };
}

fn classMask(classes: ascii.ChunkClass, class: RunClass) ascii.ClassMask {
    return switch (class) {
        .letter => classes.letter,
        .letter_or_mark => classes.letter.bitOr(classes.mark),
        .number => classes.number,
        .punct_like => classes.punct_like,
        .white_space => classes.white_space,
        .cr_lf => classes.cr_lf,
    };
}

/// Return a mask for the low `len` lanes, including a full 256-byte chunk.
pub fn prefixMask(len: u16) ascii.ClassMask {
    return ascii.ClassMask.prefix(len);
}

/// Find the first byte outside an ASCII class run, capped at `end`. Non-ASCII
/// bytes are never consumed: the caller decodes that scalar and can re-enter
/// this helper on the following ASCII suffix. A class run crosses blocks only
/// when its mask reaches the actual end of each classified block.
pub fn runEnd(
    text: []const u8,
    start: usize,
    end: usize,
    class: RunClass,
) usize {
    std.debug.assert(start <= end);
    std.debug.assert(end <= text.len);

    var cursor = start;
    while (cursor < end) {
        if (text[cursor] >= 0x80) break;
        const classified = ascii.classifyAsciiRun(text, cursor, end);
        const ascii_prefix = classified.asciiPrefixLen();
        if (ascii_prefix == 0) break;

        const count = ascii.runEnd(classMask(classified.classes, class), 0);
        std.debug.assert(count <= ascii_prefix);
        cursor += count;
        if (count < classified.len) break;
    }
    return cursor;
}

test "ASCII class runs stop at nonmembers and exact scalar fallback" {
    // Block-straddling runs must include the final ASCII scalar before a
    // multibyte code point without consuming any byte of that code point.
    const text = "abcdefghABCDEFGHIJKLMNOPQRSTuvwxyz0123456789éxyz";
    const letters_end = std.mem.indexOfScalar(u8, text, '0').?;
    try std.testing.expectEqual(
        letters_end,
        runEnd(text, 0, text.len, .letter_or_mark),
    );
    const digit_start = letters_end;
    const digit_end = std.mem.indexOfScalar(u8, text, 0xC3).?;
    try std.testing.expectEqual(
        digit_end,
        runEnd(text, digit_start, text.len, .number),
    );
    try std.testing.expectEqual(
        digit_end,
        runEnd(text, digit_end, text.len, .letter_or_mark),
    );
}
