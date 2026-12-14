const std = @import("std");

/// zztok — exact byte-level BPE tokenizer engine for Qwen3.5 and the
/// tokbench model matrix. Public API surface; wired at integration from
/// the per-track modules per docs/CONTRACT.md.
pub const abi_version: u32 = 1;

pub const engine = @import("engine.zig");
pub const model = @import("model/model.zig");
pub const index = @import("model/index.zig");
pub const image = @import("model/image.zig");
pub const worker = @import("model/worker.zig");
pub const session = @import("model/session.zig");

pub const compile = @import("compiler/compile.zig");
pub const compiler_json = @import("compiler/json.zig");
pub const wordpiece = @import("wordpiece/root.zig");
pub const unigram = @import("unigram/root.zig");
pub const sentencepiece = @import("sentencepiece/root.zig");

pub const nfc = @import("unicode/nfc.zig");
pub const conformance = @import("unicode/conformance.zig");
pub const nfc_tables = @import("unicode/nfc_tables.zig");
pub const cat_tables = @import("unicode/cat_tables.zig");
pub const nfc_scan = @import("unicode/nfc_scan.zig");
pub const nfc_pages = @import("unicode/nfc_pages.zig");
pub const nfc_gen = @import("unicode/nfc_gen.zig");
pub const nfc_attention_tables = @import("unicode/nfc_attention_tables.zig");
pub const nfc_regression = @import("unicode/nfc_regression.zig");
/// N3 remains experimental and disabled. The independent UCD parser is retained
/// solely for differential tests; production candidates use nfc_scan/nfc_pages.
pub const nfc_segment = @import("unicode/nfc_segment.zig");
pub const nfc_repair = @import("unicode/nfc_repair.zig");
pub const nfc_test_truth = @import("unicode/nfc_test_truth.zig");

pub const scanner = @import("encode/scanner.zig");
pub const added = @import("encode/added.zig");
pub const bpe = @import("encode/bpe.zig");
pub const bpe_proposal = @import("encode/bpe_proposal.zig");
pub const bpe_prefix = @import("encode/bpe_prefix.zig");
pub const encode = @import("encode/encode.zig");
pub const parallel = @import("encode/parallel.zig");
pub const pool = @import("threading/pool.zig");
pub const experimental_blocks = @import("experimental/blocks.zig");
/// Standalone research runners reuse these types when supplying tier stubs.
pub const simd_kernel = @import("simd/kernel.zig");
pub const simd_tier_scalar = @import("simd/tier_scalar.zig");

pub const decode = @import("decode/decode.zig");
pub const abi = @import("abi.zig");

// Generated normalization vectors (test-only content; imported so the test
// runner registers them).
pub const vectors = @import("unicode/vectors.zig");
pub const engine_differential = @import("engine_differential.zig");
pub const tier_differential = @import("simd/tier_differential_test.zig");
pub const simd_dispatch_test = @import("simd/dispatch_test.zig");
pub const nfc_gen = @import("unicode/nfc_gen.zig");
pub const nfc_scan = @import("unicode/nfc_scan.zig");
pub const nfc_pages = @import("unicode/nfc_pages.zig");
pub const nfc_attention_tables = @import("unicode/nfc_attention_tables.zig");
pub const nfc_regression = @import("unicode/nfc_regression.zig");

// Zig 0.17 registers an imported file's test declarations only when the file
// is forced into analysis from a test block; pub-const imports alone do not
// trigger it. This block is what makes `zig build test` run every track's
// tests (verified empirically with a two-file reproduction).
test {
    _ = &engine;
    _ = &model;
    _ = &index;
    _ = &image;
    _ = &worker;
    _ = &session;
    _ = &compile;
    _ = &compiler_json;
    _ = &wordpiece;
    _ = &unigram;
    _ = &sentencepiece;
    _ = &nfc;
    _ = &conformance;
    _ = &nfc_tables;
    _ = &cat_tables;
    _ = &scanner;
    _ = &added;
    _ = &bpe;
    _ = &bpe_proposal;
    _ = &bpe_prefix;
    _ = &encode;
    _ = &decode;
    _ = &abi;
    _ = &vectors;
    _ = &engine_differential;
    _ = &tier_differential;
    _ = &simd_dispatch_test;
    _ = &experimental_blocks;
    _ = &nfc_gen;
    _ = &nfc_scan;
    _ = &nfc_pages;
    _ = &nfc_attention_tables;
    _ = &nfc_regression;
    _ = &nfc_segment;
    _ = &nfc_repair;
    _ = &nfc_test_truth;
}

pub const Engine = engine.Engine;
pub const EngineKind = engine.Kind;
pub const Model = model.Model;
pub const Worker = worker.Worker;
pub const WorkerOptions = worker.WorkerOptions;
pub const Merge = model.Merge;
pub const AddedToken = model.AddedToken;
pub const Grammar = model.Grammar;
pub const Normalizer = model.Normalizer;
