const std = @import("std");
const zztok = @import("zztok");
const nfc_kernels = @import("nfc_kernels");
const nfc_pages = nfc_kernels.pages;

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const generator_revision = "nfc-workloads-v1";
pub const corpora_revision = "bafa2fb4795b3bff1ae0c883c9abcb016fdc5964";
pub const default_seed: u64 = 20261214;

pub const CorpusSpec = struct {
    name: []const u8,
    path: []const u8,
    primary: bool = true,
};

pub const corpus_specs = [_]CorpusSpec{
    .{ .name = "english", .path = "fixtures/english.txt" },
    .{ .name = "chinese", .path = "fixtures/chinese.txt" },
    .{ .name = "japanese", .path = "fixtures/japanese.txt" },
    .{ .name = "korean", .path = "fixtures/korean.txt" },
    .{ .name = "agentic-swe", .path = "fixtures/agentic-swe.txt" },
    .{ .name = "math-latex", .path = "fixtures/math-latex.txt" },
    .{ .name = "chat-chatml", .path = "fixtures/chat-chatml.txt" },
    .{ .name = "arabic", .path = "fixtures/arabic.txt" },
    .{ .name = "hebrew", .path = "fixtures/hebrew.txt" },
    .{ .name = "hindi", .path = "fixtures/hindi.txt" },
    .{ .name = "bengali", .path = "fixtures/bengali.txt" },
    .{ .name = "tamil", .path = "fixtures/tamil.txt" },
};

pub const Split = enum {
    tuning,
    warmup,
    held_out,

    pub fn name(self: Split) []const u8 {
        return switch (self) {
            .tuning => "tuning",
            .warmup => "warmup",
            .held_out => "held-out",
        };
    }
};

pub const DocumentRange = struct {
    document_index: usize,
    source_begin: usize,
    source_end: usize,
    slice_begin: usize,
    slice_end: usize,
};

pub const SliceOptions = struct {
    seed: u64 = default_seed,
    windows_per_class: usize = 4,
    complete_documents_per_split: usize = 4,
    corpus_filter: ?[]const u8 = null,
};

pub const SyntheticOptions = struct {
    seed: u64 = default_seed,
    byte_count: usize = 64 * 1024,
    series_filter: ?u8 = null,
};

pub const ManifestRecord = struct {
    record_type: []const u8,
    id: []const u8,
    corpus: []const u8,
    size_class: []const u8,
    split: []const u8,
    seed: u64,
    source_path: []const u8,
    source_sha256: []const u8,
    byte_begin: usize,
    byte_end: usize,
    document_ranges: []DocumentRange,
    original_bytes_hex: []const u8,
    sha256: []const u8,
    series: ?u8 = null,
    case_name: ?[]const u8 = null,
    layout: ?[]const u8 = null,
    attention_case: ?[]const u8 = null,
    position: ?[]const u8 = null,
    lane_boundary: ?usize = null,
    intended_collision_density: ?f64 = null,
    intended_attention_density: ?f64 = null,
    measured_collision_density: ?f64 = null,
    measured_attention_density: ?f64 = null,
    scalar_count: ?usize = null,
    n1_collision_count: ?usize = null,
    true_attention_count: ?usize = null,
    collision_block_count_16: ?usize = null,
    attention_block_count_16: ?usize = null,
    nfc_changed: ?bool = null,
    normalized_bytes: ?usize = null,
    normalized_sha256: ?[]const u8 = null,
    changed_input_bytes: ?usize = null,
    changed_normalized_bytes: ?usize = null,
    twin_of: ?[]const u8 = null,
    source_raw_bytes: ?usize = null,
    expected_n3a_replay_bytes: ?usize = null,
    expected_n3b_repair_bytes: ?usize = null,
};

const OutputRecord = struct {
    id: []const u8,
    corpus: []const u8,
    size_class: []const u8,
    split: []const u8,
    seed: u64,
    source_path: []const u8,
    source_sha256: []const u8,
    byte_begin: usize,
    byte_end: usize,
    document_ranges: []const DocumentRange,
    bytes: []const u8,
    series: ?u8 = null,
    case_name: ?[]const u8 = null,
    layout: ?[]const u8 = null,
    attention_case: ?[]const u8 = null,
    position: ?[]const u8 = null,
    lane_boundary: ?usize = null,
    intended_collision_density: ?f64 = null,
    intended_attention_density: ?f64 = null,
    twin_of: ?[]const u8 = null,
    source_raw_bytes: ?usize = null,
    expected_n3a_replay_bytes: ?usize = null,
    expected_n3b_repair_bytes: ?usize = null,
    emit_normalized_twin: bool = false,
};

const SourceDocument = struct {
    index: usize,
    source_begin: usize,
    source_end: usize,
    stream_begin: usize,
    stream_end: usize,
};

const SplitStream = struct {
    bytes: ArrayList(u8) = .empty,
    documents: ArrayList(SourceDocument) = .empty,

    fn deinit(self: *SplitStream, gpa: Allocator) void {
        self.bytes.deinit(gpa);
        self.documents.deinit(gpa);
    }
};

const Density = enum {
    zero,
    per_4096,
    per_256,
    per_16,
    per_4,
    dense,

    fn value(self: Density) f64 {
        return switch (self) {
            .zero => 0.0,
            .per_4096 => 1.0 / 4096.0,
            .per_256 => 1.0 / 256.0,
            .per_16 => 1.0 / 16.0,
            .per_4 => 1.0 / 4.0,
            .dense => 1.0,
        };
    }

    fn count(self: Density, scalar_count: usize) usize {
        return switch (self) {
            .zero => 0,
            .per_4096 => scalar_count / 4096,
            .per_256 => scalar_count / 256,
            .per_16 => scalar_count / 16,
            .per_4 => scalar_count / 4,
            .dense => scalar_count,
        };
    }

    fn name(self: Density) []const u8 {
        return switch (self) {
            .zero => "0",
            .per_4096 => "1_4096",
            .per_256 => "1_256",
            .per_16 => "1_16",
            .per_4 => "1_4",
            .dense => "dense",
        };
    }
};

const densities = [_]Density{ .zero, .per_4096, .per_256, .per_16, .per_4, .dense };
const layouts = [_][]const u8{ "scattered", "clustered" };
const attention_cases = [_][]const u8{ "unchanged-nfc", "real-change" };

const SlotKind = enum(u8) {
    ascii,
    collision,
    attention,
};

pub const CollisionClassifier = struct {
    lead: [256]bool,

    pub fn init() CollisionClassifier {
        var result: CollisionClassifier = .{ .lead = @splat(false) };
        var code_point: u32 = 0;
        while (code_point < 0x110000) : (code_point += 1) {
            if (code_point >= 0xD800 and code_point <= 0xDFFF) continue;
            const scalar: u21 = @intCast(code_point);
            if (!attentionScalar(scalar)) continue;
            var encoded: [4]u8 = undefined;
            const length = std.unicode.utf8Encode(scalar, &encoded) catch unreachable;
            std.debug.assert(length > 0);
            result.lead[encoded[0]] = true;
        }
        return result;
    }

    pub fn hits(self: *const CollisionClassifier, lead: u8) bool {
        return self.lead[lead];
    }
};

pub const Measurements = struct {
    scalar_count: usize,
    n1_collision_count: usize,
    true_attention_count: usize,
    collision_block_count_16: usize,
    attention_block_count_16: usize,
    collision_density: f64,
    attention_density: f64,
    nfc_changed: bool,
    normalized: ArrayList(u8),
    normalized_digest: [Sha256.digest_length]u8,
    changed_input_bytes: usize,
    changed_normalized_bytes: usize,

    fn deinit(self: *Measurements, gpa: Allocator) void {
        self.normalized.deinit(gpa);
    }
};

pub fn attentionScalar(code_point: u21) bool {
    return nfc_pages.direct_table.contains(code_point);
}

pub fn measure(
    gpa: Allocator,
    input: []const u8,
    classifier: *const CollisionClassifier,
) !Measurements {
    if (!std.unicode.utf8ValidateSlice(input)) return error.InvalidUtf8;
    var scalar_count: usize = 0;
    var collision_count: usize = 0;
    var attention_count: usize = 0;
    var collision_blocks: usize = 0;
    var attention_blocks: usize = 0;
    var collision_block_previous: ?usize = null;
    var attention_block_previous: ?usize = null;
    var byte_offset: usize = 0;
    while (byte_offset < input.len) {
        const sequence_length = try std.unicode.utf8ByteSequenceLength(input[byte_offset]);
        const length: usize = sequence_length;
        if (length > input.len - byte_offset) return error.InvalidUtf8;
        const code_point = try std.unicode.utf8Decode(input[byte_offset..][0..length]);
        const block_index = byte_offset / 16;
        const attention = attentionScalar(code_point);
        if (attention) {
            attention_count += 1;
            if (attention_block_previous != block_index) {
                attention_blocks += 1;
                attention_block_previous = block_index;
            }
        } else if (classifier.hits(input[byte_offset])) {
            collision_count += 1;
            if (collision_block_previous != block_index) {
                collision_blocks += 1;
                collision_block_previous = block_index;
            }
        }
        scalar_count += 1;
        byte_offset += length;
    }

    var normalized: ArrayList(u8) = .empty;
    errdefer normalized.deinit(gpa);
    try zztok.nfc.nfc(gpa, input, &normalized);
    var normalized_digest: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(normalized.items, &normalized_digest, .{});
    const changed = !std.mem.eql(u8, input, normalized.items);
    const common_prefix = commonPrefixLength(input, normalized.items);
    const common_suffix = commonSuffixLength(input, normalized.items, common_prefix);
    const scalar_denominator: f64 = @floatFromInt(@max(scalar_count, 1));
    return .{
        .scalar_count = scalar_count,
        .n1_collision_count = collision_count,
        .true_attention_count = attention_count,
        .collision_block_count_16 = collision_blocks,
        .attention_block_count_16 = attention_blocks,
        .collision_density = @as(f64, @floatFromInt(collision_count)) / scalar_denominator,
        .attention_density = @as(f64, @floatFromInt(attention_count)) / scalar_denominator,
        .nfc_changed = changed,
        .normalized = normalized,
        .normalized_digest = normalized_digest,
        .changed_input_bytes = input.len - common_prefix - common_suffix,
        .changed_normalized_bytes = normalized.items.len - common_prefix - common_suffix,
    };
}

fn commonPrefixLength(left: []const u8, right: []const u8) usize {
    const common_length = @min(left.len, right.len);
    var index: usize = 0;
    while (index < common_length and left[index] == right[index]) : (index += 1) {}
    return index;
}

fn commonSuffixLength(left: []const u8, right: []const u8, prefix: usize) usize {
    var suffix: usize = 0;
    while (suffix < left.len - prefix and suffix < right.len - prefix) : (suffix += 1) {
        if (left[left.len - suffix - 1] != right[right.len - suffix - 1]) break;
    }
    return suffix;
}

pub fn writeManifestHeader(
    gpa: Allocator,
    io: std.Io,
    file: std.Io.File,
    kind: []const u8,
    seed: u64,
) !void {
    var line: ArrayList(u8) = .empty;
    defer line.deinit(gpa);
    try line.print(
        gpa,
        "{{\"record_type\":\"manifest\",\"schema\":1,\"generator\":\"{s}\"," ++
            "\"kind\":\"{s}\",\"seed\":{d},\"corpora_revision\":\"{s}\"," ++
            "\"document_separator_hex\":\"0a0a\",\"utf8_boundaries\":true," ++
            "\"deduplicated_by_source_sha256\":true," ++
            "\"unavailable_corpora\":[\"vietnamese\"]}}\n",
        .{ generator_revision, kind, seed, corpora_revision },
    );
    try file.writeStreamingAll(io, line.items);
}

pub fn generateNatural(
    gpa: Allocator,
    io: std.Io,
    output_path: []const u8,
    options: SliceOptions,
) !void {
    if (options.windows_per_class == 0) return error.InvalidArguments;
    if (options.complete_documents_per_split == 0) return error.InvalidArguments;
    const output = try std.Io.Dir.cwd().createFile(io, output_path, .{});
    defer output.close(io);
    try writeManifestHeader(gpa, io, output, "natural", options.seed);

    var seen_documents: std.AutoHashMap([Sha256.digest_length]u8, void) = .init(gpa);
    defer seen_documents.deinit();
    var seen_slices: std.AutoHashMap([Sha256.digest_length]u8, void) = .init(gpa);
    defer seen_slices.deinit();
    const classifier = CollisionClassifier.init();

    for (corpus_specs) |spec| {
        if (options.corpus_filter) |filter| {
            if (!std.mem.eql(u8, filter, spec.name)) continue;
        }
        const source = try std.Io.Dir.cwd().readFileAlloc(
            io,
            spec.path,
            gpa,
            .limited(16 * 1024 * 1024),
        );
        defer gpa.free(source);
        if (!std.unicode.utf8ValidateSlice(source)) return error.InvalidUtf8;
        var source_digest: [Sha256.digest_length]u8 = undefined;
        Sha256.hash(source, &source_digest, .{});
        const source_hex = std.fmt.bytesToHex(source_digest, .lower);
        var streams: [3]SplitStream = .{ .{}, .{}, .{} };
        defer for (&streams) |*stream| stream.deinit(gpa);
        try splitSourceDocuments(gpa, source, options.seed, &seen_documents, &streams);
        for (&streams, 0..) |*stream, split_index| {
            const split: Split = @fromBackingInt(@as(u2, @intCast(split_index)));
            try emitCompleteDocuments(
                gpa,
                io,
                output,
                spec,
                source_hex,
                options,
                split,
                stream,
                &seen_slices,
                &classifier,
            );
            try emitSizeWindows(
                gpa,
                io,
                output,
                spec,
                source_hex,
                options,
                split,
                stream,
                &seen_slices,
                &classifier,
            );
        }
    }
}

fn splitSourceDocuments(
    gpa: Allocator,
    source: []const u8,
    seed: u64,
    seen_documents: *std.AutoHashMap([Sha256.digest_length]u8, void),
    streams: *[3]SplitStream,
) !void {
    const separator = "\n\n";
    var source_begin: usize = 0;
    var document_index: usize = 0;
    while (source_begin < source.len) : (document_index += 1) {
        const separator_offset = std.mem.indexOfPos(u8, source, source_begin, separator);
        const source_end = separator_offset orelse source.len;
        const document = source[source_begin..source_end];
        var digest: [Sha256.digest_length]u8 = undefined;
        Sha256.hash(document, &digest, .{});
        if (!seen_documents.contains(digest)) {
            try seen_documents.put(digest, {});
            const split_index: usize = @intCast((std.mem.readInt(u64, digest[0..8], .little) ^ seed) % 100);
            const split: Split = if (split_index < 15)
                .tuning
            else if (split_index < 30)
                .warmup
            else
                .held_out;
            const stream = &streams[@backingInt(split)];
            if (stream.bytes.items.len > 0) {
                try stream.bytes.appendSlice(gpa, separator);
            }
            const stream_begin = stream.bytes.items.len;
            try stream.bytes.appendSlice(gpa, document);
            try stream.documents.append(gpa, .{
                .index = document_index,
                .source_begin = source_begin,
                .source_end = source_end,
                .stream_begin = stream_begin,
                .stream_end = stream.bytes.items.len,
            });
        }
        if (separator_offset == null) break;
        source_begin = source_end + separator.len;
    }
}

fn emitCompleteDocuments(
    gpa: Allocator,
    io: std.Io,
    output: std.Io.File,
    spec: CorpusSpec,
    source_hex: [64]u8,
    options: SliceOptions,
    split: Split,
    stream: *const SplitStream,
    seen_slices: *std.AutoHashMap([Sha256.digest_length]u8, void),
    classifier: *const CollisionClassifier,
) !void {
    const document_count = stream.documents.items.len;
    if (document_count == 0) return;
    const emit_count = @min(document_count, options.complete_documents_per_split);
    var emit_index: usize = 0;
    while (emit_index < emit_count) : (emit_index += 1) {
        const document_position = emit_index * document_count / emit_count;
        const document = stream.documents.items[document_position];
        const bytes = stream.bytes.items[document.stream_begin..document.stream_end];
        var digest: [Sha256.digest_length]u8 = undefined;
        Sha256.hash(bytes, &digest, .{});
        if (seen_slices.contains(digest)) continue;
        try seen_slices.put(digest, {});
        const id = try gpa.print(
            "natural_{s}_{s}_document_{d}",
            .{ spec.name, split.name(), document.index },
        );
        defer gpa.free(id);
        const range = DocumentRange{
            .document_index = document.index,
            .source_begin = document.source_begin,
            .source_end = document.source_end,
            .slice_begin = 0,
            .slice_end = bytes.len,
        };
        const ranges = [_]DocumentRange{range};
        const record = OutputRecord{
            .id = id,
            .corpus = spec.name,
            .size_class = "document",
            .split = split.name(),
            .seed = options.seed,
            .source_path = spec.path,
            .source_sha256 = &source_hex,
            .byte_begin = document.stream_begin,
            .byte_end = document.stream_end,
            .document_ranges = &ranges,
            .bytes = bytes,
        };
        try writeOutputRecord(gpa, io, output, record, classifier);
    }
}

fn emitSizeWindows(
    gpa: Allocator,
    io: std.Io,
    output: std.Io.File,
    spec: CorpusSpec,
    source_hex: [64]u8,
    options: SliceOptions,
    split: Split,
    stream: *const SplitStream,
    seen_slices: *std.AutoHashMap([Sha256.digest_length]u8, void),
    classifier: *const CollisionClassifier,
) !void {
    const SizeClass = struct {
        name: []const u8,
        byte_count: usize,
        varied_short: bool = false,
    };
    const classes = [_]SizeClass{
        .{ .name = "16-128B", .byte_count = 16, .varied_short = true },
        .{ .name = "512B", .byte_count = 512 },
        .{ .name = "4KiB", .byte_count = 4 * 1024 },
        .{ .name = "64KiB", .byte_count = 64 * 1024 },
        .{ .name = "multi-MiB", .byte_count = 2 * 1024 * 1024 },
    };
    const short_lengths = [_]usize{ 16, 32, 64, 128 };
    for (classes) |size_class| {
        const multiplier: usize = if (size_class.varied_short) short_lengths.len else 1;
        const requested_count = options.windows_per_class * multiplier;
        const minimum_target = size_class.byte_count;
        const possible_count = stream.bytes.items.len / minimum_target;
        const emit_count = @min(requested_count, possible_count);
        if (emit_count == 0) continue;
        var emit_index: usize = 0;
        while (emit_index < emit_count) : (emit_index += 1) {
            const target = if (size_class.varied_short)
                short_lengths[emit_index % short_lengths.len]
            else
                size_class.byte_count;
            const cell_begin = emit_index * stream.bytes.items.len / emit_count;
            const cell_end = (emit_index + 1) * stream.bytes.items.len / emit_count;
            if (cell_end - cell_begin < target) continue;
            const selection_seed = options.seed ^ std.mem.readInt(u64, source_hex[0..8], .big) ^
                (@as(u64, @intCast(emit_index)) << 17) ^ @as(u64, target);
            const slack = cell_end - cell_begin - target;
            const selected_offset: usize = if (slack == 0) 0 else @intCast(selection_seed % (slack + 1));
            var byte_begin = cell_begin + selected_offset;
            while (byte_begin < cell_end and isContinuation(stream.bytes.items[byte_begin])) {
                byte_begin += 1;
            }
            var byte_end = @min(byte_begin + target, cell_end);
            while (byte_end > byte_begin and
                byte_end < stream.bytes.items.len and
                isContinuation(stream.bytes.items[byte_end]))
            {
                byte_end -= 1;
            }
            if (byte_end <= byte_begin) continue;
            const bytes = stream.bytes.items[byte_begin..byte_end];
            if (!std.unicode.utf8ValidateSlice(bytes)) return error.InvalidSliceBoundary;
            var digest: [Sha256.digest_length]u8 = undefined;
            Sha256.hash(bytes, &digest, .{});
            if (seen_slices.contains(digest)) continue;
            try seen_slices.put(digest, {});
            const id = try gpa.print(
                "natural_{s}_{s}_{s}_{d}",
                .{ spec.name, split.name(), size_class.name, emit_index },
            );
            defer gpa.free(id);
            const ranges = try intersectingRanges(gpa, stream, byte_begin, byte_end);
            defer gpa.free(ranges);
            const record = OutputRecord{
                .id = id,
                .corpus = spec.name,
                .size_class = size_class.name,
                .split = split.name(),
                .seed = options.seed,
                .source_path = spec.path,
                .source_sha256 = &source_hex,
                .byte_begin = byte_begin,
                .byte_end = byte_end,
                .document_ranges = ranges,
                .bytes = bytes,
            };
            try writeOutputRecord(gpa, io, output, record, classifier);
        }
    }
}

fn isContinuation(byte: u8) bool {
    return (byte & 0xC0) == 0x80;
}

fn intersectingRanges(
    gpa: Allocator,
    stream: *const SplitStream,
    byte_begin: usize,
    byte_end: usize,
) ![]DocumentRange {
    var ranges: ArrayList(DocumentRange) = .empty;
    errdefer ranges.deinit(gpa);
    for (stream.documents.items) |document| {
        if (document.stream_end <= byte_begin) continue;
        if (document.stream_begin >= byte_end) break;
        const slice_begin = @max(document.stream_begin, byte_begin);
        const slice_end = @min(document.stream_end, byte_end);
        try ranges.append(gpa, .{
            .document_index = document.index,
            .source_begin = document.source_begin + slice_begin - document.stream_begin,
            .source_end = document.source_begin + slice_end - document.stream_begin,
            .slice_begin = slice_begin - byte_begin,
            .slice_end = slice_end - byte_begin,
        });
    }
    return ranges.toOwnedSlice(gpa);
}

pub fn generateSynthetic(
    gpa: Allocator,
    io: std.Io,
    output_path: []const u8,
    options: SyntheticOptions,
) !void {
    if (options.byte_count < 1024) return error.InvalidArguments;
    const output = try std.Io.Dir.cwd().createFile(io, output_path, .{});
    defer output.close(io);
    try writeManifestHeader(gpa, io, output, "synthetic", options.seed);
    const classifier = CollisionClassifier.init();
    if (selected(options.series_filter, 1)) try generateSeries1(gpa, io, output, options, &classifier);
    if (selected(options.series_filter, 2)) try generateSeries2(gpa, io, output, options, &classifier);
    if (selected(options.series_filter, 3)) try generateSeries3(gpa, io, output, options, &classifier);
    if (selected(options.series_filter, 4)) try generateSeries4(gpa, io, output, options, &classifier);
    if (selected(options.series_filter, 5)) try generateSeries5(gpa, io, output, options, &classifier);
}

fn selected(filter: ?u8, series: u8) bool {
    return filter == null or filter.? == series;
}

fn generateSeries1(
    gpa: Allocator,
    io: std.Io,
    output: std.Io.File,
    options: SyntheticOptions,
    classifier: *const CollisionClassifier,
) !void {
    const Case = struct {
        name: []const u8,
        scalar: u21,
    };
    const cases = [_]Case{
        .{ .name = "ascii", .scalar = 'a' },
        .{ .name = "clear-nonascii", .scalar = 0x4E2D },
        .{ .name = "n1-n2-clear-check", .scalar = 0x2713 },
        .{ .name = "n1-n2-clear-emoji", .scalar = 0x1F600 },
    };
    for (cases) |case| {
        var input: ArrayList(u8) = .empty;
        defer input.deinit(gpa);
        var encoded: [4]u8 = undefined;
        const length = try std.unicode.utf8Encode(case.scalar, &encoded);
        while (input.items.len + length <= options.byte_count) {
            try input.appendSlice(gpa, encoded[0..length]);
        }
        const id = try gpa.print("synthetic_s1_{s}", .{case.name});
        defer gpa.free(id);
        try writeOutputRecord(gpa, io, output, .{
            .id = id,
            .corpus = "synthetic-series-1",
            .size_class = "synthetic",
            .split = "isolation",
            .seed = options.seed,
            .source_path = "generated",
            .source_sha256 = "",
            .byte_begin = 0,
            .byte_end = input.items.len,
            .document_ranges = &.{},
            .bytes = input.items,
            .series = 1,
            .case_name = case.name,
            .emit_normalized_twin = true,
        }, classifier);
    }
}

fn generateSeries2(
    gpa: Allocator,
    io: std.Io,
    output: std.Io.File,
    options: SyntheticOptions,
    classifier: *const CollisionClassifier,
) !void {
    const slot_count = options.byte_count;
    for (densities) |collision_density| {
        for (densities) |attention_density| {
            for (layouts) |layout| {
                for (attention_cases) |attention_case| {
                    const slots = try gpa.alloc(SlotKind, slot_count);
                    defer gpa.free(slots);
                    @memset(slots, .ascii);
                    placeEvents(slots, collision_density.count(slot_count), .collision, layout, options.seed ^ 0xC011);
                    placeEvents(slots, attention_density.count(slot_count), .attention, layout, options.seed ^ 0xA77E);
                    var input: ArrayList(u8) = .empty;
                    defer input.deinit(gpa);
                    for (slots, 0..) |slot, slot_index| {
                        switch (slot) {
                            .ascii => try input.append(gpa, 'a'),
                            .collision => {
                                const scalar: u21 = if (slot_index % 2 == 0) 0x2713 else 0x1F600;
                                try appendScalar(gpa, &input, scalar);
                            },
                            .attention => {
                                if (std.mem.eql(u8, attention_case, "real-change")) {
                                    try input.append(gpa, 'e');
                                    try appendScalar(gpa, &input, 0x0301);
                                } else {
                                    try appendScalar(gpa, &input, 0x0301);
                                }
                            },
                        }
                    }
                    const id = try gpa.print(
                        "synthetic_s2_c{s}_a{s}_{s}_{s}",
                        .{ collision_density.name(), attention_density.name(), layout, attention_case },
                    );
                    defer gpa.free(id);
                    try writeOutputRecord(gpa, io, output, .{
                        .id = id,
                        .corpus = "synthetic-series-2",
                        .size_class = "synthetic",
                        .split = "isolation",
                        .seed = options.seed,
                        .source_path = "generated",
                        .source_sha256 = "",
                        .byte_begin = 0,
                        .byte_end = input.items.len,
                        .document_ranges = &.{},
                        .bytes = input.items,
                        .series = 2,
                        .case_name = "independent-collision-attention",
                        .layout = layout,
                        .attention_case = attention_case,
                        .intended_collision_density = collision_density.value(),
                        .intended_attention_density = attention_density.value(),
                        .emit_normalized_twin = true,
                    }, classifier);
                }
            }
        }
    }
}

fn placeEvents(
    slots: []SlotKind,
    requested_count: usize,
    kind: SlotKind,
    layout: []const u8,
    seed: u64,
) void {
    if (requested_count == 0) return;
    var placed: usize = 0;
    const stride = if (std.mem.eql(u8, layout, "scattered")) coprimeStride(slots.len, seed) else 1;
    var position: usize = @intCast(seed % slots.len);
    var inspected: usize = 0;
    // A coprime stride visits every slot once, so one linear pass is sufficient
    // even when a dense second class cannot fit its requested event count.
    while (placed < requested_count and inspected < slots.len) : (inspected += 1) {
        if (slots[position] == .ascii) {
            slots[position] = kind;
            placed += 1;
        }
        position = (position + stride) % slots.len;
    }
}

fn coprimeStride(value: usize, seed: u64) usize {
    if (value <= 2) return 1;
    var stride: usize = @max(1, @as(usize, @intCast(seed % (value - 1))) + 1);
    var attempts: usize = 0;
    while (attempts < value) : (attempts += 1) {
        if (std.math.gcd(stride, value) == 1) return stride;
        stride = stride % (value - 1) + 1;
    }
    return 1;
}

fn generateSeries3(
    gpa: Allocator,
    io: std.Io,
    output: std.Io.File,
    options: SyntheticOptions,
    classifier: *const CollisionClassifier,
) !void {
    const positions = [_][]const u8{ "beginning", "middle", "end" };
    const lane_boundaries = [_]usize{ 16, 32, 64, 128, 256 };
    const deltas = [_]i64{ -1, 0, 1 };
    for (positions) |position| {
        for (lane_boundaries) |lane_boundary| {
            for (deltas) |delta| {
                var edit_offset: usize = undefined;
                if (std.mem.eql(u8, position, "beginning")) {
                    edit_offset = @intCast(@as(i64, @intCast(lane_boundary)) + delta);
                } else if (std.mem.eql(u8, position, "middle")) {
                    edit_offset = @intCast(@as(i64, @intCast(options.byte_count / 2 - lane_boundary)) + delta);
                } else {
                    edit_offset = @intCast(@as(i64, @intCast(options.byte_count - lane_boundary - 3)) + delta);
                }
                if (edit_offset + 3 > options.byte_count) return error.InvalidSyntheticOffset;
                var input: ArrayList(u8) = .empty;
                defer input.deinit(gpa);
                try input.appendNTimes(gpa, 'a', edit_offset);
                try input.append(gpa, 'e');
                try appendScalar(gpa, &input, 0x0301);
                try input.appendNTimes(gpa, 'a', options.byte_count - input.items.len);
                const id = try gpa.print(
                    "synthetic_s3_{s}_lane{d}_delta{d}",
                    .{ position, lane_boundary, delta },
                );
                defer gpa.free(id);
                try writeOutputRecord(gpa, io, output, .{
                    .id = id,
                    .corpus = "synthetic-series-3",
                    .size_class = "synthetic",
                    .split = "isolation",
                    .seed = options.seed,
                    .source_path = "generated",
                    .source_sha256 = "",
                    .byte_begin = 0,
                    .byte_end = input.items.len,
                    .document_ranges = &.{},
                    .bytes = input.items,
                    .series = 3,
                    .case_name = "single-0065-0301",
                    .position = position,
                    .lane_boundary = lane_boundary,
                    .expected_n3a_replay_bytes = edit_offset + 3,
                    .expected_n3b_repair_bytes = 3,
                    .emit_normalized_twin = true,
                }, classifier);
            }
        }
    }
}

fn generateSeries4(
    gpa: Allocator,
    io: std.Io,
    output: std.Io.File,
    options: SyntheticOptions,
    classifier: *const CollisionClassifier,
) !void {
    const cases = [_][]const u8{
        "clean-dirty-transitions",
        "long-combining-run",
        "ordered-marks",
        "reversed-marks",
        "hangul-chains",
    };
    var byte_count: usize = 1024;
    while (byte_count <= 1024 * 1024) : (byte_count *= 2) {
        for (cases) |case_name| {
            var input: ArrayList(u8) = .empty;
            defer input.deinit(gpa);
            if (std.mem.eql(u8, case_name, "clean-dirty-transitions")) {
                while (input.items.len + 64 <= byte_count) {
                    try input.appendNTimes(gpa, 'a', 61);
                    try input.append(gpa, 'e');
                    try appendScalar(gpa, &input, 0x0301);
                }
            } else if (std.mem.eql(u8, case_name, "long-combining-run")) {
                try input.append(gpa, 'e');
                while (input.items.len + 2 <= byte_count) try appendScalar(gpa, &input, 0x0301);
            } else if (std.mem.eql(u8, case_name, "ordered-marks")) {
                while (input.items.len + 5 <= byte_count) {
                    try input.append(gpa, 'x');
                    try appendScalar(gpa, &input, 0x0300);
                    try appendScalar(gpa, &input, 0x0315);
                }
            } else if (std.mem.eql(u8, case_name, "reversed-marks")) {
                while (input.items.len + 5 <= byte_count) {
                    try input.append(gpa, 'x');
                    try appendScalar(gpa, &input, 0x0315);
                    try appendScalar(gpa, &input, 0x0300);
                }
            } else {
                while (input.items.len + 9 <= byte_count) {
                    try appendScalar(gpa, &input, 0x1100);
                    try appendScalar(gpa, &input, 0x1161);
                    try appendScalar(gpa, &input, 0x11A8);
                }
            }
            const id = try gpa.print("synthetic_s4_{s}_{d}", .{ case_name, byte_count });
            defer gpa.free(id);
            try writeOutputRecord(gpa, io, output, .{
                .id = id,
                .corpus = "synthetic-series-4",
                .size_class = "synthetic",
                .split = "stress",
                .seed = options.seed,
                .source_path = "generated",
                .source_sha256 = "",
                .byte_begin = 0,
                .byte_end = input.items.len,
                .document_ranges = &.{},
                .bytes = input.items,
                .series = 4,
                .case_name = case_name,
                .emit_normalized_twin = true,
            }, classifier);
        }
    }
}

fn generateSeries5(
    gpa: Allocator,
    io: std.Io,
    output: std.Io.File,
    options: SyntheticOptions,
    classifier: *const CollisionClassifier,
) !void {
    // This explicit pair makes series 5 usable without generating the other series.
    // writeOutputRecord also creates a twin for every changed case in series 1-4.
    var input: ArrayList(u8) = .empty;
    defer input.deinit(gpa);
    while (input.items.len + 3 <= options.byte_count) {
        try input.append(gpa, 'e');
        try appendScalar(gpa, &input, 0x0301);
    }
    try writeOutputRecord(gpa, io, output, .{
        .id = "synthetic_s5_explicit-decomposed",
        .corpus = "synthetic-series-5",
        .size_class = "synthetic",
        .split = "diagnostic",
        .seed = options.seed,
        .source_path = "generated",
        .source_sha256 = "",
        .byte_begin = 0,
        .byte_end = input.items.len,
        .document_ranges = &.{},
        .bytes = input.items,
        .series = 5,
        .case_name = "explicit-pre-normalized-twin-source",
        .emit_normalized_twin = false,
    }, classifier);
    var measurements = try measure(gpa, input.items, classifier);
    defer measurements.deinit(gpa);
    try writeOutputRecord(gpa, io, output, .{
        .id = "synthetic_s5_explicit-pre-normalized",
        .corpus = "synthetic-series-5",
        .size_class = "synthetic",
        .split = "diagnostic",
        .seed = options.seed,
        .source_path = "generated",
        .source_sha256 = "",
        .byte_begin = 0,
        .byte_end = measurements.normalized.items.len,
        .document_ranges = &.{},
        .bytes = measurements.normalized.items,
        .series = 5,
        .case_name = "explicit-pre-normalized-twin",
        .twin_of = "synthetic_s5_explicit-decomposed",
        .source_raw_bytes = input.items.len,
    }, classifier);
}

fn appendScalar(gpa: Allocator, output: *ArrayList(u8), scalar: u21) !void {
    var encoded: [4]u8 = undefined;
    const length = try std.unicode.utf8Encode(scalar, &encoded);
    try output.appendSlice(gpa, encoded[0..length]);
}

fn writeOutputRecord(
    gpa: Allocator,
    io: std.Io,
    output: std.Io.File,
    record: OutputRecord,
    classifier: *const CollisionClassifier,
) !void {
    if (!std.unicode.utf8ValidateSlice(record.bytes)) return error.InvalidUtf8;
    var measurements = try measure(gpa, record.bytes, classifier);
    defer measurements.deinit(gpa);
    if (record.twin_of != null and measurements.nfc_changed) {
        return error.PreNormalizedTwinMismatch;
    }
    try writeMeasuredRecord(gpa, io, output, record, record.bytes, &measurements);
    if (record.emit_normalized_twin and measurements.nfc_changed) {
        const twin_id = try gpa.print("{s}__series5-nfc", .{record.id});
        defer gpa.free(twin_id);
        const twin_case = try gpa.print("{s}-pre-normalized-twin", .{record.case_name orelse record.id});
        defer gpa.free(twin_case);
        const twin = OutputRecord{
            .id = twin_id,
            .corpus = "synthetic-series-5",
            .size_class = record.size_class,
            .split = "diagnostic",
            .seed = record.seed,
            .source_path = "generated-twin",
            .source_sha256 = "",
            .byte_begin = 0,
            .byte_end = measurements.normalized.items.len,
            .document_ranges = record.document_ranges,
            .bytes = measurements.normalized.items,
            .series = 5,
            .case_name = twin_case,
            .layout = record.layout,
            .attention_case = record.attention_case,
            .position = record.position,
            .lane_boundary = record.lane_boundary,
            .twin_of = record.id,
            .source_raw_bytes = record.bytes.len,
            .expected_n3a_replay_bytes = record.expected_n3a_replay_bytes,
            .expected_n3b_repair_bytes = record.expected_n3b_repair_bytes,
        };
        try writeOutputRecord(gpa, io, output, twin, classifier);
    }
}

fn writeMeasuredRecord(
    gpa: Allocator,
    io: std.Io,
    output: std.Io.File,
    record: OutputRecord,
    bytes: []const u8,
    measurements: *const Measurements,
) !void {
    var digest: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(bytes, &digest, .{});
    const digest_hex = std.fmt.bytesToHex(digest, .lower);
    const normalized_hex = std.fmt.bytesToHex(measurements.normalized_digest, .lower);
    const bytes_hex = try gpa.alloc(u8, bytes.len * 2);
    defer gpa.free(bytes_hex);
    encodeHex(bytes, bytes_hex);
    var line: ArrayList(u8) = .empty;
    defer line.deinit(gpa);
    try line.print(
        gpa,
        "{{\"record_type\":\"slice\",\"id\":\"{s}\",\"corpus\":\"{s}\"," ++
            "\"size_class\":\"{s}\",\"split\":\"{s}\",\"seed\":{d}," ++
            "\"source_path\":\"{s}\",\"source_sha256\":\"{s}\"," ++
            "\"byte_begin\":{d},\"byte_end\":{d},\"document_ranges\":[",
        .{
            record.id,
            record.corpus,
            record.size_class,
            record.split,
            record.seed,
            record.source_path,
            record.source_sha256,
            record.byte_begin,
            record.byte_end,
        },
    );
    for (record.document_ranges, 0..) |range, range_index| {
        if (range_index > 0) try line.append(gpa, ',');
        try line.print(
            gpa,
            "{{\"document_index\":{d},\"source_begin\":{d},\"source_end\":{d}," ++
                "\"slice_begin\":{d},\"slice_end\":{d}}}",
            .{
                range.document_index,
                range.source_begin,
                range.source_end,
                range.slice_begin,
                range.slice_end,
            },
        );
    }
    try line.print(
        gpa,
        "],\"original_bytes_hex\":\"{s}\",\"sha256\":\"{s}\"," ++
            "\"series\":{?d},\"case_name\":",
        .{ bytes_hex, digest_hex, record.series },
    );
    try appendOptionalString(gpa, &line, record.case_name);
    try line.appendSlice(gpa, ",\"layout\":");
    try appendOptionalString(gpa, &line, record.layout);
    try line.appendSlice(gpa, ",\"attention_case\":");
    try appendOptionalString(gpa, &line, record.attention_case);
    try line.appendSlice(gpa, ",\"position\":");
    try appendOptionalString(gpa, &line, record.position);
    try line.print(
        gpa,
        ",\"lane_boundary\":{?d},\"intended_collision_density\":{?d:.17}," ++
            "\"intended_attention_density\":{?d:.17}," ++
            "\"measured_collision_density\":{d:.17},\"measured_attention_density\":{d:.17}," ++
            "\"scalar_count\":{d},\"n1_collision_count\":{d},\"true_attention_count\":{d}," ++
            "\"collision_block_count_16\":{d},\"attention_block_count_16\":{d}," ++
            "\"nfc_changed\":{},\"normalized_bytes\":{d},\"normalized_sha256\":\"{s}\"," ++
            "\"changed_input_bytes\":{d},\"changed_normalized_bytes\":{d},\"twin_of\":",
        .{
            record.lane_boundary,
            record.intended_collision_density,
            record.intended_attention_density,
            measurements.collision_density,
            measurements.attention_density,
            measurements.scalar_count,
            measurements.n1_collision_count,
            measurements.true_attention_count,
            measurements.collision_block_count_16,
            measurements.attention_block_count_16,
            measurements.nfc_changed,
            measurements.normalized.items.len,
            normalized_hex,
            measurements.changed_input_bytes,
            measurements.changed_normalized_bytes,
        },
    );
    try appendOptionalString(gpa, &line, record.twin_of);
    try line.print(
        gpa,
        ",\"source_raw_bytes\":{?d},\"expected_n3a_replay_bytes\":{?d}," ++
            "\"expected_n3b_repair_bytes\":{?d}}}\n",
        .{
            record.source_raw_bytes,
            record.expected_n3a_replay_bytes,
            record.expected_n3b_repair_bytes,
        },
    );
    try output.writeStreamingAll(io, line.items);
}

fn appendOptionalString(gpa: Allocator, output: *ArrayList(u8), value: ?[]const u8) !void {
    if (value) |text| {
        try output.print(gpa, "\"{s}\"", .{text});
    } else {
        try output.appendSlice(gpa, "null");
    }
}

fn encodeHex(input: []const u8, output: []u8) void {
    const alphabet = "0123456789abcdef";
    std.debug.assert(output.len == input.len * 2);
    for (input, 0..) |byte, index| {
        output[index * 2] = alphabet[byte >> 4];
        output[index * 2 + 1] = alphabet[byte & 15];
    }
}

pub fn decodeHex(gpa: Allocator, input: []const u8) ![]u8 {
    if (input.len % 2 != 0) return error.InvalidHex;
    const output = try gpa.alloc(u8, input.len / 2);
    errdefer gpa.free(output);
    for (output, 0..) |*byte, index| {
        const high = try hexNibble(input[index * 2]);
        const low = try hexNibble(input[index * 2 + 1]);
        byte.* = (high << 4) | low;
    }
    return output;
}

fn hexNibble(byte: u8) !u8 {
    return switch (byte) {
        '0'...'9' => byte - '0',
        'a'...'f' => byte - 'a' + 10,
        'A'...'F' => byte - 'A' + 10,
        else => error.InvalidHex,
    };
}

test "hex round trip preserves original bytes" {
    const allocator = std.testing.allocator;
    const original = [_]u8{ 0, 1, 0x7f, 0x80, 0xff };
    const encoded = try allocator.alloc(u8, original.len * 2);
    defer allocator.free(encoded);
    encodeHex(&original, encoded);
    const decoded = try decodeHex(allocator, encoded);
    defer allocator.free(decoded);
    try std.testing.expectEqualSlices(u8, &original, decoded);
}

test "scalar measurement separates collision and true attention" {
    const allocator = std.testing.allocator;
    const classifier = CollisionClassifier.init();
    var measurements = try measure(allocator, "\u{2713}\u{00e9}e\u{0301}", &classifier);
    defer measurements.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 4), measurements.scalar_count);
    try std.testing.expectEqual(@as(usize, 1), measurements.n1_collision_count);
    try std.testing.expectEqual(@as(usize, 1), measurements.true_attention_count);
    try std.testing.expect(measurements.nfc_changed);
}

test "unchanged attention example matches N2 truth and full NFC" {
    const allocator = std.testing.allocator;
    try std.testing.expect(!attentionScalar(0x00C0));
    try std.testing.expect(attentionScalar(0x0301));
    var normalized: ArrayList(u8) = .empty;
    defer normalized.deinit(allocator);
    try zztok.nfc.nfc(allocator, "\u{0301}", &normalized);
    try std.testing.expectEqualStrings("\u{0301}", normalized.items);
}

test "density placement is deterministic and bounded" {
    var first: [4096]SlotKind = @splat(.ascii);
    var second: [4096]SlotKind = @splat(.ascii);
    placeEvents(&first, 16, .collision, "scattered", 42);
    placeEvents(&second, 16, .collision, "scattered", 42);
    try std.testing.expectEqualSlices(SlotKind, &first, &second);
    var count: usize = 0;
    for (first) |slot| {
        if (slot == .collision) count += 1;
    }
    try std.testing.expectEqual(@as(usize, 16), count);
}
