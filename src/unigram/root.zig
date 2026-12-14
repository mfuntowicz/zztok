pub const unigram = @import("unigram.zig");
pub const viterbi = @import("viterbi.zig");
pub const sentencepiece = @import("../sentencepiece/root.zig");
pub const dominance = @import("dominance.zig");
pub const dominance_audit = @import("audit.zig");

pub const Model = unigram.Model;
pub const Kernel = viterbi.Kernel;
pub const compileFromJson = unigram.compileFromJson;
pub const compileFromJsonWithEnvironment = unigram.compileFromJsonWithEnvironment;
pub const BackendReport = unigram.BackendReport;
pub const selectKernel = unigram.selectKernel;
pub const selectDominance = unigram.selectDominance;
pub const ensureDominanceAudit = unigram.ensureDominanceAudit;
pub const encode = unigram.encode;
pub const decode = unigram.decode;

test {
    // Force analysis so a standalone unigram root test registers all fixtures.
    _ = &unigram;
    _ = &viterbi;
    _ = &sentencepiece;
}
