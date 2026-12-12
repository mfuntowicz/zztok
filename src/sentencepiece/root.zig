pub const chars_map = @import("chars_map.zig");
pub const grapheme = @import("grapheme.zig");
pub const grapheme_tables = @import("grapheme_tables.zig");
pub const whitespace_split = @import("whitespace_split.zig");
pub const metaspace = @import("metaspace.zig");
pub const pre_tokenizer = @import("pre_tokenizer.zig");

pub const CharsMap = chars_map.CharsMap;

test {
    // Explicit references make standalone root tests register every module.
    _ = &chars_map;
    _ = &grapheme;
    _ = &grapheme_tables;
    _ = &whitespace_split;
    _ = &metaspace;
    _ = &pre_tokenizer;
}
