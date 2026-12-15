const std = @import("std");
const engine_module = @import("engine.zig");
const image = @import("model/image.zig");
const nfc_module = @import("unicode/nfc.zig");
const worker_module = @import("model/worker.zig");

const Backend = worker_module.Backend;

const image_magic = image.image_magic;
const default_output_path = "model.zztokimg";
const max_input_bytes: usize = 2 * 1024 * 1024 * 1024;
const hex_digits = "0123456789abcdef";

const Command = enum {
    inspect,
    compile,
    encode,
    decode,
    verify,
};

const SourceMode = enum {
    auto,
    json,
    image,
};

const Options = struct {
    command: Command,
    model_path: []const u8,
    source_mode: SourceMode = .auto,
    input_path: []const u8 = "-",
    output_path: []const u8 = default_output_path,
    golden_path: ?[]const u8 = null,
    backend: Backend = .auto,
    cache_bytes: usize = 8 * 1024 * 1024,
    json: bool = false,
};

const GoldenSummary = struct {
    records: usize,
};

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("zztok: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn run(init: std.process.Init) !void {
    worker_module.useProcessEnvironment();
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len == 2) {
        if (std.mem.eql(u8, args[1], "--help") or
            std.mem.eql(u8, args[1], "-h") or
            std.mem.eql(u8, args[1], "help"))
        {
            try writeUsage(io);
            return;
        }
    }

    const options = try parseOptions(args);
    switch (options.command) {
        .inspect => try runInspect(gpa, io, options),
        .compile => try runCompile(gpa, io, options),
        .encode => try runEncode(gpa, io, options),
        .decode => try runDecode(gpa, io, options),
        .verify => try runVerify(gpa, io, options),
    }
}

fn parseOptions(args: []const [:0]const u8) !Options {
    if (args.len < 3) return error.InvalidArguments;
    const command = parseCommand(args[1]) orelse return error.InvalidArguments;
    var options = Options{
        .command = command,
        .model_path = args[2],
    };

    var index: usize = 3;
    while (index < args.len) {
        const argument = args[index];
        if (std.mem.eql(u8, argument, "--json")) {
            options.json = true;
            index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--source")) {
            if (command == .compile) return error.InvalidArguments;
            index += 1;
            if (index >= args.len) return error.InvalidArguments;
            options.source_mode = try parseSourceMode(args[index]);
            index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--backend")) {
            if (command != .encode and command != .decode and command != .verify) {
                return error.InvalidArguments;
            }
            index += 1;
            if (index >= args.len) return error.InvalidArguments;
            options.backend = try parseBackend(args[index]);
            index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--cache-bytes")) {
            if (command != .encode and command != .decode and command != .verify) {
                return error.InvalidArguments;
            }
            index += 1;
            if (index >= args.len) return error.InvalidArguments;
            options.cache_bytes = std.fmt.parseInt(usize, args[index], 10) catch {
                return error.InvalidArguments;
            };
            index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--input")) {
            if (command != .encode) return error.InvalidArguments;
            index += 1;
            if (index >= args.len) return error.InvalidArguments;
            options.input_path = args[index];
            index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--ids")) {
            if (command != .decode) return error.InvalidArguments;
            index += 1;
            if (index >= args.len) return error.InvalidArguments;
            options.input_path = args[index];
            index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--corpus")) {
            if (command != .verify) return error.InvalidArguments;
            index += 1;
            if (index >= args.len) return error.InvalidArguments;
            options.input_path = args[index];
            index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "--golden")) {
            if (command != .verify) return error.InvalidArguments;
            index += 1;
            if (index >= args.len) return error.InvalidArguments;
            options.golden_path = args[index];
            index += 1;
            continue;
        }
        if (std.mem.eql(u8, argument, "-o") or
            std.mem.eql(u8, argument, "--output"))
        {
            if (command != .compile) return error.InvalidArguments;
            index += 1;
            if (index >= args.len) return error.InvalidArguments;
            options.output_path = args[index];
            index += 1;
            continue;
        }
        return error.InvalidArguments;
    }
    return options;
}

fn parseCommand(argument: []const u8) ?Command {
    if (std.mem.eql(u8, argument, "inspect")) return .inspect;
    if (std.mem.eql(u8, argument, "compile")) return .compile;
    if (std.mem.eql(u8, argument, "encode")) return .encode;
    if (std.mem.eql(u8, argument, "decode")) return .decode;
    if (std.mem.eql(u8, argument, "verify")) return .verify;
    return null;
}

fn parseBackend(argument: []const u8) !Backend {
    if (std.mem.eql(u8, argument, "auto")) return .auto;
    if (std.mem.eql(u8, argument, "scalar")) return .scalar;
    if (std.mem.eql(u8, argument, "neon")) return .neon;
    return error.InvalidArguments;
}

fn parseSourceMode(argument: []const u8) !SourceMode {
    if (std.mem.eql(u8, argument, "auto")) return .auto;
    if (std.mem.eql(u8, argument, "json")) return .json;
    if (std.mem.eql(u8, argument, "image")) return .image;
    return error.InvalidArguments;
}

fn runInspect(gpa: std.mem.Allocator, io: std.Io, options: Options) !void {
    const source = try readPathAlloc(gpa, io, options.model_path);
    defer gpa.free(source);
    var engine = try loadEngine(gpa, source, options.source_mode);
    defer engine_module.destroy(&engine);

    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(source, &digest, .{});
    var output: std.ArrayList(u8) = .empty;
    defer output.deinit(gpa);
    try output.appendSlice(gpa, "{\"family\":");
    try appendJsonString(&output, gpa, @tagName(engine_module.kind(&engine)));
    try output.print(gpa, ",\"vocab_len\":{d},\"merge_len\":{d},\"added_len\":{d},\"added\":[", .{
        engine_module.vocabLen(&engine),
        engine_module.mergeLen(&engine),
        engine_module.addedLen(&engine),
    });
    switch (engine) {
        .bpe_byte_level => |bpe| {
            for (bpe.model.added_by_id, 0..) |added, index| {
                if (index != 0) try output.append(gpa, ',');
                try appendAddedJson(&output, gpa, added.id, added.special);
            }
        },
        .wordpiece => {
            const added_ids = [_]u32{ 0, 100, 101, 102, 103 };
            for (added_ids, 0..) |id, index| {
                if (index != 0) try output.append(gpa, ',');
                try appendAddedJson(&output, gpa, id, true);
            }
        },
        .unigram_sentencepiece => {
            for (0..103) |index| {
                if (index != 0) try output.append(gpa, ',');
                const id: u32 = if (index < 3)
                    @intCast(index)
                else
                    32000 + @as(u32, @intCast(index - 3));
                try appendAddedJson(&output, gpa, id, true);
            }
        },
    }
    try output.appendSlice(gpa, "],\"grammar\":");
    switch (engine) {
        .bpe_byte_level => |bpe| {
            try appendJsonString(&output, gpa, @tagName(bpe.model.grammar));
            try output.appendSlice(gpa, ",\"normalizer\":");
            try appendJsonString(&output, gpa, @tagName(bpe.model.normalizer));
            try output.print(gpa, ",\"ignore_merges\":{}", .{bpe.model.ignore_merges});
            try output.appendSlice(gpa, ",\"unicode_version\":");
            try appendJsonString(&output, gpa, &bpe.model.unicode_version);
        },
        .wordpiece => {
            try appendJsonString(&output, gpa, "bert_wordpiece");
            try output.appendSlice(gpa, ",\"normalizer\":null,\"unicode_version\":null");
        },
        .unigram_sentencepiece => {
            try appendJsonString(&output, gpa, "t5_unigram_sentencepiece");
            try output.appendSlice(gpa, ",\"normalizer\":null,\"unicode_version\":null");
        },
    }
    try output.appendSlice(gpa, ",\"sha256\":\"");
    try appendHex(&output, gpa, &digest);
    switch (engine) {
        .bpe_byte_level => |bpe| {
            try output.print(gpa, "\",\"max_piece_len\":{d}}}\n", .{
                bpe.model.max_piece_len,
            });
        },
        .wordpiece, .unigram_sentencepiece => {
            try output.appendSlice(gpa, "\",\"max_piece_len\":null}\n");
        },
    }
    try writeStdout(io, output.items);
}

fn appendAddedJson(
    output: *std.ArrayList(u8),
    gpa: std.mem.Allocator,
    id: u32,
    special: bool,
) !void {
    try output.print(gpa, "{{\"id\":{d},\"special\":{s}}}", .{
        id,
        if (special) "true" else "false",
    });
}

fn runCompile(gpa: std.mem.Allocator, io: std.Io, options: Options) !void {
    const source = try readPathAlloc(gpa, io, options.model_path);
    defer gpa.free(source);
    if (isImage(source)) return error.UnsupportedPipeline;
    var engine = try engine_module.compile(gpa, source);
    defer engine_module.destroy(&engine);
    const model = switch (engine) {
        .bpe_byte_level => |bpe| bpe.model,
        // No WordPiece or Unigram image schema exists in ABI v1.
        .wordpiece, .unigram_sentencepiece => return error.UnsupportedPipeline,
    };

    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(source, &digest, .{});
    const image_bytes = try image.serialize(gpa, model, digest);
    defer gpa.free(image_bytes);
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = options.output_path,
        .data = image_bytes,
    });

    var output: std.ArrayList(u8) = .empty;
    defer output.deinit(gpa);
    if (options.json) {
        try output.appendSlice(gpa, "{\"output\":");
        try appendJsonString(&output, gpa, options.output_path);
        try output.print(gpa, ",\"bytes\":{d},\"sha256\":\"", .{image_bytes.len});
        try appendHex(&output, gpa, &digest);
        try output.appendSlice(gpa, "\"}\n");
    } else {
        try output.print(gpa, "compiled {s} ({d} bytes)\n", .{
            options.output_path,
            image_bytes.len,
        });
    }
    try writeStdout(io, output.items);
}

fn runEncode(gpa: std.mem.Allocator, io: std.Io, options: Options) !void {
    const source = try readPathAlloc(gpa, io, options.model_path);
    defer gpa.free(source);
    var engine = try loadEngine(gpa, source, options.source_mode);
    defer engine_module.destroy(&engine);
    try engine_module.configureWorker(&engine, options.cache_bytes, options.backend);
    const text = try readPathAlloc(gpa, io, options.input_path);
    defer gpa.free(text);

    const ids = try encodeAlloc(gpa, &engine, text);
    defer gpa.free(ids);

    var output: std.ArrayList(u8) = .empty;
    defer output.deinit(gpa);
    if (options.json) {
        try output.appendSlice(gpa, "{\"ids\":[");
        for (ids, 0..) |id, index| {
            if (index != 0) try output.append(gpa, ',');
            try output.print(gpa, "{d}", .{id});
        }
        try output.appendSlice(gpa, "]}\n");
    } else {
        for (ids, 0..) |id, index| {
            if (index != 0) try output.append(gpa, ' ');
            try output.print(gpa, "{d}", .{id});
        }
        try output.append(gpa, '\n');
    }
    try writeStdout(io, output.items);
}

fn runDecode(gpa: std.mem.Allocator, io: std.Io, options: Options) !void {
    const source = try readPathAlloc(gpa, io, options.model_path);
    defer gpa.free(source);
    var engine = try loadEngine(gpa, source, options.source_mode);
    defer engine_module.destroy(&engine);
    try engine_module.configureWorker(&engine, options.cache_bytes, options.backend);
    const ids_text = try readPathAlloc(gpa, io, options.input_path);
    defer gpa.free(ids_text);
    const ids = try parseIdsAlloc(gpa, ids_text);
    defer gpa.free(ids);

    const bytes = try decodeAlloc(gpa, &engine, ids);
    defer gpa.free(bytes);

    if (!options.json) {
        try writeStdout(io, bytes);
        return;
    }
    var output: std.ArrayList(u8) = .empty;
    defer output.deinit(gpa);
    try output.appendSlice(gpa, "{\"hex\":\"");
    try appendHex(&output, gpa, bytes);
    try output.print(gpa, "\",\"length\":{d}}}\n", .{bytes.len});
    try writeStdout(io, output.items);
}

fn runVerify(gpa: std.mem.Allocator, io: std.Io, options: Options) !void {
    const source = try readPathAlloc(gpa, io, options.model_path);
    defer gpa.free(source);
    var engine = try loadEngine(gpa, source, options.source_mode);
    defer engine_module.destroy(&engine);
    try engine_module.configureWorker(&engine, options.cache_bytes, options.backend);
    const corpus = try readPathAlloc(gpa, io, options.input_path);
    defer gpa.free(corpus);

    const ids = try encodeAlloc(gpa, &engine, corpus);
    defer gpa.free(ids);
    const counted_ids = try engine_module.count(&engine, corpus);
    if (counted_ids != ids.len) return error.VerificationFailed;
    const decoded = try decodeAlloc(gpa, &engine, ids);
    defer gpa.free(decoded);

    var normalized: std.ArrayList(u8) = .empty;
    defer normalized.deinit(gpa);
    switch (engine) {
        .bpe_byte_level => |bpe| {
            const expected = switch (bpe.model.normalizer) {
                .nfc => blk: {
                    try nfc_module.nfc(gpa, corpus, &normalized);
                    break :blk normalized.items;
                },
                .none, .identity => corpus,
            };
            if (!std.mem.eql(u8, decoded, expected)) return error.VerificationFailed;
        },
        // WordPiece and SentencePiece normalization is intentionally lossy;
        // their exact round-trip gate is the optional oracle golden file.
        .wordpiece, .unigram_sentencepiece => {},
    }

    var golden_summary = GoldenSummary{ .records = 0 };
    if (options.golden_path) |path| {
        golden_summary = try verifyGoldenFile(gpa, io, &engine, path);
    }
    var output: std.ArrayList(u8) = .empty;
    defer output.deinit(gpa);
    if (options.json) {
        try output.print(
            gpa,
            "{{\"ok\":true,\"id_count\":{d},\"decoded_bytes\":{d},\"golden_records\":{d}}}\n",
            .{ ids.len, decoded.len, golden_summary.records },
        );
    } else {
        try output.print(gpa, "ok: {d} ids, {d} decoded bytes, {d} golden records\n", .{
            ids.len,
            decoded.len,
            golden_summary.records,
        });
    }
    try writeStdout(io, output.items);
}

fn loadEngine(
    gpa: std.mem.Allocator,
    source: []const u8,
    source_mode: SourceMode,
) !engine_module.Engine {
    const detected_image = isImage(source);
    switch (source_mode) {
        .auto => {},
        .json => {
            if (detected_image) return error.SourceTypeMismatch;
        },
        .image => {
            if (!detected_image) return error.SourceTypeMismatch;
        },
    }
    if (detected_image) {
        const model = try image.loadFromSlice(gpa, source);
        errdefer model.deinit();
        return engine_module.fromBpeModel(gpa, model);
    }
    return engine_module.compile(gpa, source);
}

fn isImage(source: []const u8) bool {
    if (source.len < image_magic.len) return false;
    return std.mem.eql(u8, source[0..image_magic.len], image_magic);
}

fn encodeAlloc(
    gpa: std.mem.Allocator,
    engine: *engine_module.Engine,
    text: []const u8,
) ![]u32 {
    if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(gpa);
    try engine_module.encode(engine, text, &ids);
    return ids.toOwnedSlice(gpa);
}

fn decodeAlloc(
    gpa: std.mem.Allocator,
    engine: *engine_module.Engine,
    ids: []const u32,
) ![]u8 {
    var bytes: std.ArrayList(u8) = .empty;
    errdefer bytes.deinit(gpa);
    try engine_module.decode(engine, ids, &bytes);
    return bytes.toOwnedSlice(gpa);
}

fn verifyGoldenFile(
    gpa: std.mem.Allocator,
    io: std.Io,
    engine: *engine_module.Engine,
    path: []const u8,
) !GoldenSummary {
    const source = try readPathAlloc(gpa, io, path);
    defer gpa.free(source);
    var lines = std.mem.splitScalar(u8, source, '\n');
    var records: usize = 0;
    var line_number: usize = 0;
    while (lines.next()) |untrimmed_line| {
        line_number += 1;
        const line = std.mem.trim(u8, untrimmed_line, " \t\r");
        if (line.len == 0) continue;
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, line, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidGolden;
        const input_value = parsed.value.object.get("input_hex") orelse {
            return error.InvalidGolden;
        };
        const ids_value = parsed.value.object.get("ids") orelse {
            return error.InvalidGolden;
        };
        const decoded_value = parsed.value.object.get("decoded_hex") orelse {
            return error.InvalidGolden;
        };
        if (input_value != .string) return error.InvalidGolden;
        if (ids_value != .array) return error.InvalidGolden;
        if (decoded_value != .string) return error.InvalidGolden;
        const input = try decodeHexAlloc(gpa, input_value.string);
        defer gpa.free(input);
        const expected_decoded = try decodeHexAlloc(gpa, decoded_value.string);
        defer gpa.free(expected_decoded);

        engine_module.reset(engine);
        const actual_ids = try encodeAlloc(gpa, engine, input);
        defer gpa.free(actual_ids);
        const expected_ids = ids_value.array.items;
        var matches = expected_ids.len == actual_ids.len;
        if (matches) {
            for (expected_ids, actual_ids) |expected, actual| {
                if (expected != .integer) return error.InvalidGolden;
                if (expected.integer < 0) return error.InvalidGolden;
                if (expected.integer > std.math.maxInt(u32)) return error.InvalidGolden;
                if (@as(u32, @intCast(expected.integer)) != actual) {
                    matches = false;
                }
            }
        }
        if (!matches) {
            std.debug.print("zztok: golden encode mismatch at line {d}\n", .{line_number});
            return error.GoldenMismatch;
        }
        const actual_decoded = try decodeAlloc(gpa, engine, actual_ids);
        defer gpa.free(actual_decoded);
        // The oracle is lossy only for invalid UTF-8; valid outputs must be exact.
        // Invalid byte streams remain the Rust adapter's explicit policy layer.
        if (std.unicode.utf8ValidateSlice(actual_decoded)) {
            if (!std.mem.eql(u8, actual_decoded, expected_decoded)) {
                std.debug.print("zztok: golden decode mismatch at line {d}\n", .{
                    line_number,
                });
                return error.GoldenMismatch;
            }
        }
        records += 1;
    }
    if (records == 0) return error.InvalidGolden;
    return .{ .records = records };
}

fn decodeHexAlloc(gpa: std.mem.Allocator, hex: []const u8) ![]u8 {
    if (hex.len % 2 != 0) return error.InvalidGolden;
    const bytes = try gpa.alloc(u8, hex.len / 2);
    errdefer gpa.free(bytes);
    var index: usize = 0;
    while (index < bytes.len) : (index += 1) {
        const high = hexDigit(hex[index * 2]) orelse return error.InvalidGolden;
        const low = hexDigit(hex[index * 2 + 1]) orelse return error.InvalidGolden;
        bytes[index] = (high << 4) | low;
    }
    return bytes;
}

fn hexDigit(char: u8) ?u8 {
    if (char >= '0' and char <= '9') return char - '0';
    if (char >= 'a' and char <= 'f') return char - 'a' + 10;
    if (char >= 'A' and char <= 'F') return char - 'A' + 10;
    return null;
}

fn parseIdsAlloc(gpa: std.mem.Allocator, source: []const u8) ![]u32 {
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(gpa);
    var index: usize = 0;
    skipIdWhitespace(source, &index);

    var closing = Closing.none;
    if (index < source.len and source[index] == '{') {
        index += 1;
        skipIdWhitespace(source, &index);
        if (!consumeLiteral(source, &index, "\"ids\"")) return error.InvalidIds;
        skipIdWhitespace(source, &index);
        if (!consumeLiteral(source, &index, ":")) return error.InvalidIds;
        skipIdWhitespace(source, &index);
        closing = .object;
    }
    if (index < source.len and source[index] == '[') {
        index += 1;
        if (closing == .object) {
            closing = .object_array;
        } else {
            closing = .array;
        }
    } else if (closing == .object) {
        return error.InvalidIds;
    }

    while (true) {
        skipIdSeparators(source, &index);
        if (index >= source.len) {
            if (closing != .none) return error.InvalidIds;
            break;
        }
        if (source[index] == ']') {
            if (closing == .none or closing == .object) return error.InvalidIds;
            index += 1;
            skipIdWhitespace(source, &index);
            if (closing == .object_array) {
                if (!consumeLiteral(source, &index, "}")) return error.InvalidIds;
            }
            skipIdWhitespace(source, &index);
            if (index != source.len) return error.InvalidIds;
            return ids.toOwnedSlice(gpa);
        }
        if (closing == .object_array or closing == .object) {
            if (source[index] == '}') return error.InvalidIds;
        }

        const digit_start = index;
        while (index < source.len and source[index] >= '0' and source[index] <= '9') {
            index += 1;
        }
        if (index == digit_start) return error.InvalidIds;
        const id = std.fmt.parseInt(u32, source[digit_start..index], 10) catch {
            return error.InvalidIds;
        };
        try ids.append(gpa, id);
        if (index < source.len and !isIdSeparator(source[index])) {
            if (source[index] != ']') return error.InvalidIds;
        }
    }
    return ids.toOwnedSlice(gpa);
}

const Closing = enum {
    none,
    array,
    object,
    object_array,
};

fn skipIdWhitespace(source: []const u8, index: *usize) void {
    while (index.* < source.len and std.ascii.isWhitespace(source[index.*])) {
        index.* += 1;
    }
}

fn skipIdSeparators(source: []const u8, index: *usize) void {
    while (index.* < source.len and isIdSeparator(source[index.*])) {
        index.* += 1;
    }
}

fn isIdSeparator(char: u8) bool {
    return char == ',' or std.ascii.isWhitespace(char);
}

fn consumeLiteral(source: []const u8, index: *usize, literal: []const u8) bool {
    if (index.* + literal.len > source.len) return false;
    if (!std.mem.eql(u8, source[index.*..][0..literal.len], literal)) return false;
    index.* += literal.len;
    return true;
}

fn readPathAlloc(
    gpa: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) ![]u8 {
    if (std.mem.eql(u8, path, "-")) {
        var reader = std.Io.File.stdin().readerStreaming(io, &.{});
        return reader.interface.allocRemaining(gpa, .limited(max_input_bytes));
    }
    return std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(max_input_bytes));
}

fn appendJsonString(
    output: *std.ArrayList(u8),
    gpa: std.mem.Allocator,
    string: []const u8,
) !void {
    try output.append(gpa, '"');
    for (string) |char| {
        switch (char) {
            '"', '\\' => {
                try output.append(gpa, '\\');
                try output.append(gpa, char);
            },
            '\n' => try output.appendSlice(gpa, "\\n"),
            '\r' => try output.appendSlice(gpa, "\\r"),
            '\t' => try output.appendSlice(gpa, "\\t"),
            0...0x08, 0x0b...0x0c, 0x0e...0x1f => {
                try output.print(gpa, "\\u00{x:0>2}", .{char});
            },
            else => try output.append(gpa, char),
        }
    }
    try output.append(gpa, '"');
}

fn appendHex(
    output: *std.ArrayList(u8),
    gpa: std.mem.Allocator,
    bytes: []const u8,
) !void {
    const product = @mulWithOverflow(bytes.len, @as(usize, 2));
    if (product[1] != 0) return error.OutOfMemory;
    try output.ensureUnusedCapacity(gpa, product[0]);
    for (bytes) |byte| {
        output.appendAssumeCapacity(hex_digits[byte >> 4]);
        output.appendAssumeCapacity(hex_digits[byte & 0x0f]);
    }
}

fn writeStdout(io: std.Io, bytes: []const u8) !void {
    try std.Io.File.stdout().writeStreamingAll(io, bytes);
}

fn writeUsage(io: std.Io) !void {
    try writeStdout(io, "usage:\n" ++
        "  zztok inspect <tokenizer.json|image> [--source auto|json|image] [--json]\n" ++
        "  zztok compile <tokenizer.json> [-o model.zztokimg] [--json]\n" ++
        "  zztok encode <tokenizer.json|image> [--input f|-] [--json]" ++
        " [--source auto|json|image] [--backend auto|scalar|neon]" ++
        " [--cache-bytes N]\n" ++
        "  zztok decode <tokenizer.json|image> [--ids f|-] [--json]" ++
        " [--source auto|json|image] [--backend auto|scalar|neon]" ++
        " [--cache-bytes N]\n" ++
        "  zztok verify <tokenizer.json|image> [--corpus f|-] [--golden jsonl]" ++
        " [--source auto|json|image] [--json] [--backend auto|scalar|neon]" ++
        " [--cache-bytes N]\n" ++
        "compile supports BPE images only; cache size (--cache-bytes, default 8 MiB) is a no-op for other families.\n" ++
        "NEON is unavailable. WordPiece and Unigram verify use --golden for exact text.\n");
}

test "CLI encode path matches core grammar golden fixtures" {
    // This exercises the same model/worker/encode helper used by the CLI. Missing
    // model or fixture files are hard test failures, never silent test skips.
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const source = try readPathAlloc(gpa, io, "models/qwen35-4b/tokenizer.json");
    defer gpa.free(source);
    var engine = try engine_module.compile(gpa, source);
    defer engine_module.destroy(&engine);
    try engine_module.configureWorker(&engine, 0, .scalar);

    const summary = try verifyGoldenFile(
        gpa,
        io,
        &engine,
        "tests/fixtures/golden/core_grammar.jsonl",
    );
    try std.testing.expect(summary.records > 0);
}
