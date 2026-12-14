// Offline E7 model-stage witness audit, corpus frequencies, and certificates.
const std = @import("std");
const zztok = @import("zztok");

const model_path = "vendor/tokbench/data/models/t5-base/tokenizer.json";
const corpus_paths = [_][]const u8{
    "fixtures/english.txt",
    "fixtures/chinese.txt",
    "fixtures/math-latex.txt",
};

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("audit_e7: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn run(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const source = try std.Io.Dir.cwd().readFileAlloc(
        io,
        model_path,
        gpa,
        .limited(32 * 1024 * 1024),
    );
    defer gpa.free(source);
    var model = try zztok.unigram.compileFromJson(gpa, source);
    defer model.deinit();
    try zztok.unigram.ensureDominanceAudit(&model);
    try model.vocabulary.setKernel(.ac_outputs);
    const frequencies = try gpa.alloc(u64, model.vocabulary.len());
    defer gpa.free(frequencies);
    @memset(frequencies, 0);
    const ac_frequencies = try gpa.alloc(u64, model.vocabulary.len());
    defer gpa.free(ac_frequencies);
    @memset(ac_frequencies, 0);
    var total_visited: u64 = 0;
    for (corpus_paths) |path| {
        total_visited += try auditCorpus(gpa, io, &model, path, frequencies, ac_frequencies);
    }
    try std.testing.expectEqualSlices(u64, frequencies, ac_frequencies);
    const audit = model.vocabulary.dominance_audit.?;
    for (audit.candidates) |*candidate| candidate.corpus_frequency = frequencies[candidate.id];
    std.debug.print(
        "SIMPLE ordinary={d} raw={d} eligible={d} proven={d} unsupported={d}\n",
        .{
            audit.ordinary_count,
            audit.raw_count,
            audit.eligible_count,
            audit.proven_count,
            audit.unsupported_count,
        },
    );
    try writeAuditJson(gpa, io, &model, audit, "e7-results/certificates.json", total_visited);

    const ordinary_words = try gpa.alloc(u64, (model.vocabulary.len() + 63) / 64);
    defer gpa.free(ordinary_words);
    @memset(ordinary_words, std.math.maxInt(u64));
    for (0..3) |id| clearBit(ordinary_words, @intCast(id));
    for (32000..32100) |id| clearBit(ordinary_words, @intCast(id));
    const recursive = try zztok.unigram.dominance_audit.build(&model.vocabulary, .{
        .ordinary_words = ordinary_words,
        .corpus_frequencies = frequencies,
        .recursive = true,
    });
    defer {
        recursive.deinit();
        gpa.destroy(recursive);
    }
    std.debug.print(
        "RECURSIVE ordinary={d} raw={d} eligible={d} proven={d} unsupported={d}\n",
        .{
            recursive.ordinary_count,
            recursive.raw_count,
            recursive.eligible_count,
            recursive.proven_count,
            recursive.unsupported_count,
        },
    );
    try writeAuditJson(
        gpa,
        io,
        &model,
        recursive,
        "e7-results/recursive-certificates.json",
        total_visited,
    );
}

fn clearBit(words: []u64, id: u32) void {
    const word = @as(usize, id) / 64;
    const bit: u6 = @intCast(id % 64);
    words[word] &= ~(@as(u64, 1) << bit);
}

fn auditCorpus(
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *zztok.unigram.Model,
    path: []const u8,
    frequencies: []u64,
    ac_frequencies: []u64,
) !u64 {
    const text = try std.Io.Dir.cwd().readFileAlloc(
        io,
        path,
        gpa,
        .limited(64 * 1024 * 1024),
    );
    defer gpa.free(text);
    var normalized: std.ArrayList(u8) = .empty;
    defer normalized.deinit(gpa);
    var packed_bytes: std.ArrayList(u8) = .empty;
    defer packed_bytes.deinit(gpa);
    var ranges: std.ArrayList(zztok.sentencepiece.pre_tokenizer.Range) = .empty;
    defer ranges.deinit(gpa);
    try model.chars_map.normalize(gpa, text, &normalized);
    try zztok.sentencepiece.pre_tokenizer.split(
        gpa,
        normalized.items,
        &packed_bytes,
        &ranges,
    );
    var scratch: zztok.unigram.viterbi.Scratch = .empty;
    defer scratch.deinit(gpa);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    var total_visited: u64 = 0;
    var ac_total: u64 = 0;
    for (ranges.items) |range| {
        const piece = packed_bytes.items[range.start..range.end];
        var current_trace: zztok.unigram.viterbi.Trace = .empty;
        defer current_trace.deinit(gpa);
        try model.vocabulary.traceCurrentLattice(gpa, &scratch, piece, &current_trace);
        var ac_trace: zztok.unigram.viterbi.Trace = .empty;
        defer ac_trace.deinit(gpa);
        ids.clearRetainingCapacity();
        try model.vocabulary.traceAcLattice(
            gpa,
            gpa,
            &scratch,
            piece,
            &ids,
            .ac_outputs,
            &ac_trace,
        );
        try zztok.unigram.viterbi.expectTracesEqual(gpa, &current_trace, &ac_trace);
        for (current_trace.edges.items) |edge| {
            if (edge.kind != .known) continue;
            frequencies[edge.id] += 1;
            total_visited += 1;
        }
        for (ac_trace.edges.items) |edge| {
            if (edge.kind != .known) continue;
            ac_frequencies[edge.id] += 1;
            ac_total += 1;
        }
    }
    try std.testing.expectEqual(total_visited, ac_total);
    std.debug.print("CORPUS path={s} pretokens={d} visited_edges={d}\n", .{
        path,
        ranges.items.len,
        total_visited,
    });
    return total_visited;
}

fn appendHex(out: *std.ArrayList(u8), gpa: std.mem.Allocator, bytes: []const u8) !void {
    for (bytes) |byte| try out.print(gpa, "{x:0>2}", .{byte});
}

fn appendDyadic(
    out: *std.ArrayList(u8),
    gpa: std.mem.Allocator,
    value: zztok.unigram.dominance.Dyadic,
) !void {
    try out.print(gpa, "{{\"coefficient\":\"{d}\",\"exponent\":{d}}}", .{
        value.coefficient,
        value.exponent,
    });
}

fn appendStep(
    out: *std.ArrayList(u8),
    gpa: std.mem.Allocator,
    step: zztok.unigram.dominance.ProofStep,
) !void {
    try out.print(
        gpa,
        "{{\"input_bound\":{d},\"input_bound_bits\":\"{x}\"," ++
            "\"sum_bound\":{d},\"sum_bound_bits\":\"{x}\"," ++
            "\"error_bound\":{d},\"error_bound_bits\":\"{x}\"}}",
        .{
            step.input_bound,
            @as(u64, @bitCast(step.input_bound)),
            step.sum_bound,
            @as(u64, @bitCast(step.sum_bound)),
            step.error_bound,
            @as(u64, @bitCast(step.error_bound)),
        },
    );
}

fn writeAuditJson(
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *const zztok.unigram.Model,
    audit: *const zztok.unigram.dominance.Audit,
    path: []const u8,
    total_visited: u64,
) !void {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    var raw_frequency: u64 = 0;
    var eligible_frequency: u64 = 0;
    var proven_frequency: u64 = 0;
    var raw_never_used: u32 = 0;
    var proven_never_used: u32 = 0;
    for (audit.candidates) |candidate| {
        raw_frequency += candidate.corpus_frequency;
        if (candidate.corpus_frequency == 0) raw_never_used += 1;
        if (candidate.suppression_eligible) eligible_frequency += candidate.corpus_frequency;
        if (candidate.static_proven) {
            proven_frequency += candidate.corpus_frequency;
            if (candidate.corpus_frequency == 0) proven_never_used += 1;
        }
    }
    try out.print(
        gpa,
        "{{\n\"experiment\":\"E7\",\"recursive\":{},\"model_digest\":\"",
        .{audit.recursive},
    );
    try appendHex(&out, gpa, &audit.model_digest);
    try out.print(
        gpa,
        "\",\"ordinary_count\":{d},\"raw_count\":{d},\"eligible_count\":{d}," ++
            "\"proven_count\":{d},\"unsupported_count\":{d}," ++
            "\"total_visited_edges\":{d},\"raw_visited_edges\":{d}," ++
            "\"eligible_visited_edges\":{d},\"proven_visited_edges\":{d}," ++
            "\"raw_never_used\":{d},\"proven_never_used\":{d}," ++
            "\"audit_bytes\":{d},\"domain\":{{\"input_bytes_max\":{d}," ++
            "\"steps_max\":{d},\"score_bound\":{d},\"score_bound_bits\":\"{x}\"," ++
            "\"min_weight_bits\":\"{x}\",\"max_weight_bits\":\"{x}\"," ++
            "\"unknown_weight_bits\":\"{x}\"}},\"candidates\":[\n",
        .{
            audit.ordinary_count,
            audit.raw_count,
            audit.eligible_count,
            audit.proven_count,
            audit.unsupported_count,
            total_visited,
            raw_frequency,
            eligible_frequency,
            proven_frequency,
            raw_never_used,
            proven_never_used,
            audit.staticBytes(),
            audit.domain.input_bytes_max,
            audit.domain.steps_max,
            audit.domain.score_bound,
            @as(u64, @bitCast(audit.domain.score_bound)),
            audit.domain.min_weight_bits,
            audit.domain.max_weight_bits,
            audit.domain.unknown_weight_bits,
        },
    );
    for (audit.candidates, 0..) |candidate, candidate_index| {
        try out.print(
            gpa,
            "{{\"id\":{d},\"surface_hex\":\"",
            .{candidate.id},
        );
        try appendHex(&out, gpa, model.vocabulary.string(candidate.id));
        try out.print(
            gpa,
            "\",\"unit_len\":{d},\"direct_score_bits\":\"{x}\"," ++
                "\"audit_score_bits\":\"{x}\",\"mathematical_margin\":",
            .{
                candidate.unit_len,
                candidate.direct_score_bits,
                candidate.audit_score_bits,
            },
        );
        try appendDyadic(&out, gpa, candidate.mathematical_margin);
        try out.appendSlice(gpa, ",\"margin_after_error\":");
        try appendDyadic(&out, gpa, candidate.margin_after_error);
        try out.print(
            gpa,
            ",\"exact_arithmetic\":{},\"suppression_eligible\":{}," ++
                "\"static_proven\":{},\"corpus_frequency\":{d}," ++
                "\"direct_step\":",
            .{
                candidate.exact_arithmetic,
                candidate.suppression_eligible,
                candidate.static_proven,
                candidate.corpus_frequency,
            },
        );
        try appendStep(&out, gpa, audit.direct_steps[candidate_index]);
        try out.appendSlice(gpa, ",\"proof_steps\":[");
        for (audit.steps(&candidate), 0..) |step, index| {
            if (index != 0) try out.appendSlice(gpa, ",");
            try appendStep(&out, gpa, step);
        }
        try out.appendSlice(gpa, "],\"witness\":[");
        for (audit.witness(&candidate), 0..) |span, index| {
            if (index != 0) try out.appendSlice(gpa, ",");
            try out.print(
                gpa,
                "{{\"id\":{d},\"begin\":{d},\"end\":{d},\"score_bits\":\"{x}\"}}",
                .{
                    span.id,
                    span.begin,
                    span.end,
                    @as(u64, @bitCast(model.vocabulary.scores[span.id])),
                },
            );
        }
        try out.appendSlice(gpa, "]}");
        if (candidate_index + 1 != audit.candidates.len) try out.appendSlice(gpa, ",");
        try out.appendSlice(gpa, "\n");
    }
    try out.appendSlice(gpa, "]}\n");
    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, out.items);
}
