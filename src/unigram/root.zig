pub const unigram = @import("unigram.zig");
pub const viterbi = @import("viterbi.zig");
pub const sentencepiece = @import("../sentencepiece/root.zig");

pub const Model = unigram.Model;
pub const compileFromJson = unigram.compileFromJson;
pub const encode = unigram.encode;
pub const decode = unigram.decode;

test {
    // Force analysis so a standalone unigram root test registers all fixtures.
    _ = &unigram;
    _ = &viterbi;
    _ = &sentencepiece;
}
