//! ASCII-only run acceleration for the scanner's scalar Unicode state machine.
//! Every helper stops at the classifier's exact non-ASCII fallback position.

const std = @import("std");
const ascii = @import("../simd/ascii.zig");

pub const RunClass = enum {
    letter,
    letter_or_mark,
    number,
    punct_like,
    white_space,
    cr_lf,
};

fn classMask(classes: ascii.BlockClass, class: RunClass) u16 {
    return switch (class) {
        .letter => classes.letter,
        .letter_or_mark => classes.letter | classes.mark,
        .number => classes.number,
        .punct_like => classes.punct_like,
        .white_space => classes.white_space,
        .cr_lf => classes.cr_lf,
    };
}

/// Return a mask for the low `len` lanes, including all sixteen at a block edge.
pub fn prefixMask(len: u5) u16 {
    std.debug.assert(len <= 16);
    if (len == 16) return std.math.maxInt(u16);
    return (@as(u16, 1) << @as(u4, @intCast(len))) - 1;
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
