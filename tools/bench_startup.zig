// Fresh-process JSON/image startup economics. Run from the repository root:
//   zig run -OReleaseFast --dep zztok -Mroot=tools/bench_startup.zig -Mzztok=src/root.zig
// Output is JSON Lines: one trial row per fresh child and one summary row. The
// filesystem cache state is always "unknown" because this tool cannot verify it.
const std = @import("std");
const zztok = @import("zztok");

const launches_max: usize = 10000;
const repeats_max: usize = 100;
const model_bytes_max: usize = 32 * 1024 * 1024;
const corpus_bytes_max: usize = 64 * 1024 * 1024;
const hex_digits = "0123456789abcdef";

const Variant = enum {
    json,
    image,
    auto_miss,
    auto_hit,

    fn mode(self: Variant) []const u8 {
        return switch (self) {
            .json => "json",
            .image => "image",
            .auto_miss, .auto_hit => "auto",
        };
    }

    fn resolved(self: Variant) []const u8 {
        return switch (self) {
            .json => "json",
            .image, .auto_hit => "image",
            .auto_miss => "json_write",
        };
    }

    fn usesImage(self: Variant) bool {
        return self == .image or self == .auto_hit;
    }
};

const variants = [_]Variant{ .json, .image, .auto_miss, .auto_hit };

const Options = struct {
    launches: usize = 30,
    rotate: bool = false,
    repeats: usize = 3,
    corpus_path: []const u8 = "fixtures/added-special-sparse.txt",
    model_path: []const u8 = "models/qwen35-4b/tokenizer.json",
    json_out_path: ?[]const u8 = null,
};

const ChildOptions = struct {
    variant: Variant,
    model_path: []const u8,
    corpus_path: []const u8,
    cache_path: []const u8,
    source_digest: [32]u8,
    trial_index: usize,
    order: usize,
    repeats: usize,
};

// parse_validation_ns is pipeline detection for JSON and structural/header
// validation for images. Full payload parsing and semantic validation remain
// inside model_construction_ns, so the phases partition work without repetition.
const Timings = struct {
    source_read_ns: u64 = 0,
    parse_validation_ns: u64 = 0,
    model_construction_ns: u64 = 0,
    image_serialize_ns: u64 = 0,
    image_write_ns: u64 = 0,
    first_encode_ns: u64 = 0,
    steady_encode_ns: u64 = 0,
};

const ChildRow = struct {
    record_type: []const u8,
    mode: []const u8,
    variant_requested: []const u8,
    variant_resolved: []const u8,
    bytes_raw: usize,
    ids: usize,
    elapsed_ns: u64,
    source_read_ns: u64,
    parse_validation_ns: u64,
    model_construction_ns: u64,
    image_serialize_ns: u64,
    image_write_ns: u64,
    first_encode_ns: u64,
    steady_encode_ns: u64,
    steady_repeats: usize,
    binary_hash: []const u8,
    trial_index: usize,
    order: usize,
    filesystem_cache: []const u8,
};

const Samples = struct {
    load: std.ArrayList(u64) = .empty,
    steady: std.ArrayList(u64) = .empty,
};

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("bench_startup: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn run(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len > 1) {
        if (std.mem.eql(u8, args[1], "--child")) {
            const options = try parseChildOptions(args);
            try runChild(init.gpa, init.io, options);
            return;
        }
    }
    try runParent(init, args);
}

fn runParent(init: std.process.Init, args: []const [:0]const u8) !void {
    const options = try parseOptions(args);
    const gpa = init.gpa;
    const io = init.io;
    try std.Io.Dir.cwd().createDirPath(io, ".zig-cache");

    // Preparation is outside every trial. It creates the hit image and pins the
    // expected source identity without carrying a JSON read into cache hits.
    const source = try std.Io.Dir.cwd().readFileAlloc(
        io,
        options.model_path,
        gpa,
        .limited(model_bytes_max),
    );
    defer gpa.free(source);
    var source_digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(source, &source_digest, .{});
    const detection = try zztok.compiler_json.detect(gpa, source);
    if (detection.family != .bpe_byte_level) return error.UnsupportedPipeline;
    const prepared_model = try zztok.compile.compileDetected(
        gpa,
        source,
        zztok.model.default_unicode_version,
        detection,
    );
    defer prepared_model.deinit();
    const prepared_image = try zztok.image.serialize(gpa, prepared_model, source_digest);
    defer gpa.free(prepared_image);

    const digest_hex = encodeDigest(source_digest);
    const cache_path = try gpa.print(".zig-cache/zztok-startup-{s}.img", .{
        digest_hex[0..],
    });
    defer gpa.free(cache_path);
    try writeImageAtomic(io, cache_path, prepared_image);
    const executable_path = try std.process.executablePathAlloc(io, gpa);
    defer gpa.free(executable_path);

    var samples: [variants.len]Samples = undefined;
    for (&samples) |*sample| sample.* = .{};
    defer {
        for (&samples) |*sample| {
            sample.load.deinit(gpa);
            sample.steady.deinit(gpa);
        }
    }
    var output: std.ArrayList(u8) = .empty;
    defer output.deinit(gpa);
    var expected_ids: ?usize = null;

    var order: usize = 0;
    for (0..options.launches) |trial_index| {
        for (0..variants.len) |slot| {
            const forward_index = (slot + trial_index) % variants.len;
            const reverse_index = (trial_index + 7 - slot) % variants.len;
            const variant_index = if (options.rotate)
                if (trial_index % 2 == 0) forward_index else reverse_index
            else
                slot;
            const variant = variants[variant_index];
            if (variant == .auto_miss) {
                std.Io.Dir.cwd().deleteFile(io, cache_path) catch |err| switch (err) {
                    error.FileNotFound => {},
                    else => return err,
                };
            }

            const trial_text = try gpa.print("{d}", .{trial_index});
            defer gpa.free(trial_text);
            const order_text = try gpa.print("{d}", .{order});
            defer gpa.free(order_text);
            const repeats_text = try gpa.print("{d}", .{options.repeats});
            defer gpa.free(repeats_text);
            const result = try std.process.run(gpa, io, .{
                .argv = &.{
                    executable_path,
                    "--child",
                    @tagName(variant),
                    "--model",
                    options.model_path,
                    "--corpus",
                    options.corpus_path,
                    "--cache",
                    cache_path,
                    "--source-digest",
                    &digest_hex,
                    "--trial-index",
                    trial_text,
                    "--order",
                    order_text,
                    "--repeats",
                    repeats_text,
                },
                .stdout_limit = .limited(64 * 1024),
                .stderr_limit = .limited(64 * 1024),
            });
            defer gpa.free(result.stdout);
            defer gpa.free(result.stderr);
            if (!result.term.success()) {
                std.debug.print("bench_startup child failed: {s}\n", .{result.stderr});
                return error.ChildFailed;
            }
            const row_text = std.mem.trim(u8, result.stdout, " \t\r\n");
            var parsed = try std.json.parseFromSlice(ChildRow, gpa, row_text, .{});
            defer parsed.deinit();
            if (!std.mem.eql(u8, parsed.value.record_type, "trial")) {
                return error.InvalidChildRow;
            }
            if (expected_ids) |expected| {
                if (parsed.value.ids != expected) return error.InconsistentOutput;
            } else {
                expected_ids = parsed.value.ids;
            }
            try samples[variant_index].load.append(gpa, parsed.value.elapsed_ns);
            try samples[variant_index].steady.append(gpa, parsed.value.steady_encode_ns);
            try output.appendSlice(gpa, row_text);
            try output.append(gpa, '\n');
            order += 1;
        }
    }

    try appendSummary(gpa, &output, &samples, options.launches);
    try std.Io.File.stdout().writeStreamingAll(io, output.items);
    if (options.json_out_path) |path| {
        try std.Io.Dir.cwd().writeFile(io, .{
            .sub_path = path,
            .data = output.items,
        });
    }
}

fn parseOptions(args: []const [:0]const u8) !Options {
    var options: Options = .{};
    var index: usize = 1;
    while (index < args.len) {
        const argument = args[index];
        if (std.mem.eql(u8, argument, "--rotate")) {
            options.rotate = true;
            index += 1;
            continue;
        }
        if (index + 1 >= args.len) return error.InvalidArguments;
        const value = args[index + 1];
        if (std.mem.eql(u8, argument, "--launches")) {
            options.launches = std.fmt.parseInt(usize, value, 10) catch {
                return error.InvalidArguments;
            };
        } else if (std.mem.eql(u8, argument, "--repeats")) {
            options.repeats = std.fmt.parseInt(usize, value, 10) catch {
                return error.InvalidArguments;
            };
        } else if (std.mem.eql(u8, argument, "--corpus")) {
            options.corpus_path = value;
        } else if (std.mem.eql(u8, argument, "--model")) {
            options.model_path = value;
        } else if (std.mem.eql(u8, argument, "--json-out")) {
            options.json_out_path = value;
        } else {
            return error.InvalidArguments;
        }
        index += 2;
    }
    if (options.launches == 0) return error.InvalidArguments;
    if (options.launches > launches_max) return error.InvalidArguments;
    if (options.repeats == 0) return error.InvalidArguments;
    if (options.repeats > repeats_max) return error.InvalidArguments;
    if (options.model_path.len == 0) return error.InvalidArguments;
    if (options.corpus_path.len == 0) return error.InvalidArguments;
    return options;
}

fn parseChildOptions(args: []const [:0]const u8) !ChildOptions {
    if (args.len < 3) return error.InvalidArguments;
    const variant = parseVariant(args[2]) orelse return error.InvalidArguments;
    var model_path: ?[]const u8 = null;
    var corpus_path: ?[]const u8 = null;
    var cache_path: ?[]const u8 = null;
    var source_digest: ?[32]u8 = null;
    var trial_index: ?usize = null;
    var order: ?usize = null;
    var repeats: ?usize = null;
    var index: usize = 3;
    while (index < args.len) {
        if (index + 1 >= args.len) return error.InvalidArguments;
        const argument = args[index];
        const value = args[index + 1];
        if (std.mem.eql(u8, argument, "--model")) {
            model_path = value;
        } else if (std.mem.eql(u8, argument, "--corpus")) {
            corpus_path = value;
        } else if (std.mem.eql(u8, argument, "--cache")) {
            cache_path = value;
        } else if (std.mem.eql(u8, argument, "--source-digest")) {
            source_digest = try decodeDigest(value);
        } else if (std.mem.eql(u8, argument, "--trial-index")) {
            trial_index = std.fmt.parseInt(usize, value, 10) catch {
                return error.InvalidArguments;
            };
        } else if (std.mem.eql(u8, argument, "--order")) {
            order = std.fmt.parseInt(usize, value, 10) catch {
                return error.InvalidArguments;
            };
        } else if (std.mem.eql(u8, argument, "--repeats")) {
            repeats = std.fmt.parseInt(usize, value, 10) catch {
                return error.InvalidArguments;
            };
        } else {
            return error.InvalidArguments;
        }
        index += 2;
    }
    const repeat_count = repeats orelse return error.InvalidArguments;
    if (repeat_count == 0) return error.InvalidArguments;
    if (repeat_count > repeats_max) return error.InvalidArguments;
    return .{
        .variant = variant,
        .model_path = model_path orelse return error.InvalidArguments,
        .corpus_path = corpus_path orelse return error.InvalidArguments,
        .cache_path = cache_path orelse return error.InvalidArguments,
        .source_digest = source_digest orelse return error.InvalidArguments,
        .trial_index = trial_index orelse return error.InvalidArguments,
        .order = order orelse return error.InvalidArguments,
        .repeats = repeat_count,
    };
}

fn parseVariant(argument: []const u8) ?Variant {
    inline for (variants) |variant| {
        if (std.mem.eql(u8, argument, @tagName(variant))) return variant;
    }
    return null;
}

fn runChild(gpa: std.mem.Allocator, io: std.Io, options: ChildOptions) !void {
    // Corpus I/O and output allocation are common to all variants and stay
    // outside J/M. Model reads and all model-to-first-encode work are included.
    const text = try std.Io.Dir.cwd().readFileAlloc(
        io,
        options.corpus_path,
        gpa,
        .limited(corpus_bytes_max),
    );
    defer gpa.free(text);
    if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;
    const output_capacity = std.math.add(usize, text.len, 64) catch {
        return error.OutOfMemory;
    };
    const output_ids = try gpa.alloc(u32, output_capacity);
    defer gpa.free(output_ids);

    var timings: Timings = .{};
    const source_path = if (options.variant.usesImage())
        options.cache_path
    else
        options.model_path;
    const read_started = std.Io.Clock.awake.now(io).nanoseconds;
    const source = try std.Io.Dir.cwd().readFileAlloc(
        io,
        source_path,
        gpa,
        .limited(model_bytes_max),
    );
    defer gpa.free(source);
    timings.source_read_ns = try elapsedNs(io, read_started);

    var engine = if (options.variant.usesImage())
        try loadImageEngine(gpa, io, source, options.source_digest, &timings)
    else
        try loadJsonEngine(
            gpa,
            io,
            source,
            options.source_digest,
            if (options.variant == .auto_miss) options.cache_path else null,
            &timings,
        );
    defer zztok.engine.destroy(&engine);

    const first_started = std.Io.Clock.awake.now(io).nanoseconds;
    const id_count = try encodeOnce(&engine, text, output_ids);
    timings.first_encode_ns = try elapsedNs(io, first_started);

    var steady_total_ns: u64 = 0;
    for (0..options.repeats) |_| {
        const started = std.Io.Clock.awake.now(io).nanoseconds;
        const repeated_count = try encodeOnce(&engine, text, output_ids);
        if (repeated_count != id_count) return error.InconsistentOutput;
        const repeated_ns = try elapsedNs(io, started);
        steady_total_ns = std.math.add(u64, steady_total_ns, repeated_ns) catch {
            return error.Overflow;
        };
    }
    timings.steady_encode_ns = steady_total_ns / options.repeats;

    var elapsed_ns = timings.source_read_ns;
    const load_phases = [_]u64{
        timings.parse_validation_ns,
        timings.model_construction_ns,
        timings.image_serialize_ns,
        timings.image_write_ns,
        timings.first_encode_ns,
    };
    for (load_phases) |phase_ns| {
        elapsed_ns = std.math.add(u64, elapsed_ns, phase_ns) catch return error.Overflow;
    }

    const row = try gpa.print(
        "{{\"record_type\":\"trial\",\"mode\":\"{s}\"," ++
            "\"variant_requested\":\"{s}\",\"variant_resolved\":\"{s}\"," ++
            "\"bytes_raw\":{d},\"ids\":{d},\"elapsed_ns\":{d}," ++
            "\"source_read_ns\":{d},\"parse_validation_ns\":{d}," ++
            "\"model_construction_ns\":{d},\"image_serialize_ns\":{d}," ++
            "\"image_write_ns\":{d},\"first_encode_ns\":{d}," ++
            "\"steady_encode_ns\":{d},\"steady_repeats\":{d}," ++
            "\"binary_hash\":\"placeholder\",\"trial_index\":{d}," ++
            "\"order\":{d},\"filesystem_cache\":\"unknown\"}}\n",
        .{
            options.variant.mode(),
            @tagName(options.variant),
            options.variant.resolved(),
            text.len,
            id_count,
            elapsed_ns,
            timings.source_read_ns,
            timings.parse_validation_ns,
            timings.model_construction_ns,
            timings.image_serialize_ns,
            timings.image_write_ns,
            timings.first_encode_ns,
            timings.steady_encode_ns,
            options.repeats,
            options.trial_index,
            options.order,
        },
    );
    defer gpa.free(row);
    try std.Io.File.stdout().writeStreamingAll(io, row);
}

fn loadJsonEngine(
    gpa: std.mem.Allocator,
    io: std.Io,
    source: []const u8,
    source_digest: [32]u8,
    cache_path: ?[]const u8,
    timings: *Timings,
) !zztok.Engine {
    const detect_started = std.Io.Clock.awake.now(io).nanoseconds;
    const detection = try zztok.compiler_json.detect(gpa, source);
    timings.parse_validation_ns = try elapsedNs(io, detect_started);
    if (detection.family != .bpe_byte_level) return error.UnsupportedPipeline;

    const construct_started = std.Io.Clock.awake.now(io).nanoseconds;
    const model = try zztok.compile.compileDetected(
        gpa,
        source,
        zztok.model.default_unicode_version,
        detection,
    );
    var model_owned = true;
    defer {
        if (model_owned) model.deinit();
    }
    timings.model_construction_ns = try elapsedNs(io, construct_started);

    if (cache_path) |path| {
        const serialize_started = std.Io.Clock.awake.now(io).nanoseconds;
        var actual_digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(source, &actual_digest, .{});
        if (!std.mem.eql(u8, &actual_digest, &source_digest)) return error.SourceChanged;
        const bytes = try zztok.image.serialize(gpa, model, source_digest);
        defer gpa.free(bytes);
        timings.image_serialize_ns = try elapsedNs(io, serialize_started);
        const write_started = std.Io.Clock.awake.now(io).nanoseconds;
        try writeImageAtomic(io, path, bytes);
        timings.image_write_ns = try elapsedNs(io, write_started);
    }

    const worker_started = std.Io.Clock.awake.now(io).nanoseconds;
    var engine = try zztok.engine.fromBpeModel(gpa, model);
    model_owned = false;
    errdefer zztok.engine.destroy(&engine);
    const worker_ns = try elapsedNs(io, worker_started);
    timings.model_construction_ns = std.math.add(
        u64,
        timings.model_construction_ns,
        worker_ns,
    ) catch return error.Overflow;
    return engine;
}

fn loadImageEngine(
    gpa: std.mem.Allocator,
    io: std.Io,
    source: []const u8,
    source_digest: [32]u8,
    timings: *Timings,
) !zztok.Engine {
    const validate_started = std.Io.Clock.awake.now(io).nanoseconds;
    const validated = try zztok.image.validateMatching(source, .{
        .source_sha256 = source_digest,
    });
    timings.parse_validation_ns = try elapsedNs(io, validate_started);
    const construct_started = std.Io.Clock.awake.now(io).nanoseconds;
    const model = try validated.load(gpa);
    var model_owned = true;
    defer {
        if (model_owned) model.deinit();
    }
    var engine = try zztok.engine.fromBpeModel(gpa, model);
    model_owned = false;
    errdefer zztok.engine.destroy(&engine);
    timings.model_construction_ns = try elapsedNs(io, construct_started);
    return engine;
}

fn encodeOnce(engine: *zztok.Engine, text: []const u8, output: []u32) !usize {
    return switch (try zztok.engine.encodeSlice(engine, text, output)) {
        .ok => |count| count,
        .space_left => return error.OutputTooSmall,
    };
}

fn elapsedNs(io: std.Io, started: i128) !u64 {
    const elapsed = std.Io.Clock.awake.now(io).nanoseconds - started;
    if (elapsed <= 0) return error.ClockUnavailable;
    return @intCast(elapsed);
}

fn writeImageAtomic(io: std.Io, path: []const u8, bytes: []const u8) !void {
    var atomic = try std.Io.Dir.cwd().createFileAtomic(io, path, .{ .replace = true });
    defer atomic.deinit(io);
    try atomic.file.writeStreamingAll(io, bytes);
    try atomic.replace(io);
}

fn appendSummary(
    gpa: std.mem.Allocator,
    output: *std.ArrayList(u8),
    samples: *const [variants.len]Samples,
    launches: usize,
) !void {
    const median_j = median(samples[0].load.items);
    const median_forced_image = median(samples[1].load.items);
    const median_miss = median(samples[2].load.items);
    const median_m = median(samples[3].load.items);
    const median_hit = median_m;
    std.debug.assert(samples[0].load.items.len == launches);
    std.debug.assert(samples[1].load.items.len == launches);
    std.debug.assert(samples[2].load.items.len == launches);
    std.debug.assert(samples[3].load.items.len == launches);
    const c_ns = @as(i128, median_miss) - @as(i128, median_j);
    var break_even_hits: ?u64 = null;
    if (c_ns <= 0) {
        break_even_hits = 0;
    } else if (median_j > median_m) {
        const saving_ns = @as(u128, median_j - median_m);
        const cost_ns = @as(u128, @intCast(c_ns));
        break_even_hits = @intCast(@divCeil(cost_ns, saving_ns));
    }
    const json_steady = median(samples[0].steady.items);
    const image_steady = median(samples[3].steady.items);
    if (json_steady == 0) return error.ClockUnavailable;
    const steady_ratio = @as(f64, @floatFromInt(image_steady)) /
        @as(f64, @floatFromInt(json_steady));

    try output.print(gpa,
        "{{\"record_type\":\"summary\",\"launches\":{d}," ++
            "\"median_j_ns\":{d},\"median_m_ns\":{d}," ++
            "\"median_forced_image_ns\":{d},\"median_auto_miss_ns\":{d}," ++
            "\"median_auto_hit_ns\":{d},\"c_ns\":{d},\"break_even_hits\":",
        .{ launches, median_j, median_m, median_forced_image, median_miss, median_hit, c_ns },
    );
    if (break_even_hits) |hits| {
        try output.print(gpa, "{d}", .{hits});
    } else {
        try output.appendSlice(gpa, "null");
    }
    try output.print(
        gpa,
        ",\"steady_state_ratio\":{d:.9},\"filesystem_cache\":\"unknown\"," ++
            "\"c_definition\":\"median(auto_miss)-median(json)\"," ++
            "\"j_definition\":\"json read through first encode\"," ++
            "\"m_definition\":\"auto cache-hit image read through first encode\"}}\n",
        .{steady_ratio},
    );
}

fn median(values: []u64) u64 {
    std.debug.assert(values.len > 0);
    std.sort.pdq(u64, values, {}, comptime std.sort.asc(u64));
    if (values.len % 2 != 0) return values[values.len / 2];
    const lower = values[values.len / 2 - 1];
    const upper = values[values.len / 2];
    return @intCast((@as(u128, lower) + @as(u128, upper)) / 2);
}

fn encodeDigest(digest: [32]u8) [64]u8 {
    var encoded: [64]u8 = undefined;
    for (digest, 0..) |byte, index| {
        encoded[index * 2] = hex_digits[byte >> 4];
        encoded[index * 2 + 1] = hex_digits[byte & 0x0f];
    }
    return encoded;
}

fn decodeDigest(text: []const u8) ![32]u8 {
    if (text.len != 64) return error.InvalidArguments;
    var digest: [32]u8 = undefined;
    for (0..digest.len) |index| {
        const high = hexDigit(text[index * 2]) orelse return error.InvalidArguments;
        const low = hexDigit(text[index * 2 + 1]) orelse return error.InvalidArguments;
        digest[index] = (high << 4) | low;
    }
    return digest;
}

fn hexDigit(char: u8) ?u8 {
    if (char >= '0' and char <= '9') return char - '0';
    if (char >= 'a' and char <= 'f') return char - 'a' + 10;
    if (char >= 'A' and char <= 'F') return char - 'A' + 10;
    return null;
}
