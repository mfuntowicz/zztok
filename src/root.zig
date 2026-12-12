const std = @import("std");

/// zztok — exact byte-level BPE tokenizer engine for Qwen3.5 and the
/// tokbench model matrix. Public API surface; wired at integration from
/// the per-track modules per docs/CONTRACT.md.
pub const abi_version: u32 = 1;

pub const model = @import("model/model.zig");
pub const index = @import("model/index.zig");
pub const image = @import("model/image.zig");
pub const worker = @import("model/worker.zig");

pub const compile = @import("compiler/compile.zig");
pub const compiler_json = @import("compiler/json.zig");

pub const nfc = @import("unicode/nfc.zig");
pub const conformance = @import("unicode/conformance.zig");
pub const nfc_tables = @import("unicode/nfc_tables.zig");
pub const cat_tables = @import("unicode/cat_tables.zig");

pub const scanner = @import("encode/scanner.zig");
pub const added = @import("encode/added.zig");
pub const bpe = @import("encode/bpe.zig");
pub const encode = @import("encode/encode.zig");

pub const decode = @import("decode/decode.zig");
pub const abi = @import("abi.zig");

// Generated normalization vectors (test-only content; imported so the test
// runner registers them).
pub const vectors = @import("unicode/vectors.zig");

// Zig 0.17 registers an imported file's test declarations only when the file
// is forced into analysis from a test block; pub-const imports alone do not
// trigger it. This block is what makes `zig build test` run every track's
// tests (verified empirically with a two-file reproduction).
test {
    _ = &model;
    _ = &index;
    _ = &image;
    _ = &worker;
    _ = &compile;
    _ = &compiler_json;
    _ = &nfc;
    _ = &conformance;
    _ = &nfc_tables;
    _ = &cat_tables;
    _ = &scanner;
    _ = &added;
    _ = &bpe;
    _ = &encode;
    _ = &decode;
    _ = &abi;
    _ = &vectors;
}

pub const Model = model.Model;
pub const Worker = worker.Worker;
pub const WorkerOptions = worker.WorkerOptions;
pub const Merge = model.Merge;
pub const AddedToken = model.AddedToken;
pub const Grammar = model.Grammar;
