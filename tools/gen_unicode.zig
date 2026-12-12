// Regenerates zztok's committed Unicode tables and normalization vectors.
//
// Pins and provenance:
// - tokenizers 0.23.1 resolves unicode-normalization 0.1.25 in
//   vendor/tokbench/Cargo.lock. That crate's src/tables.rs declares
//   UNICODE_VERSION = (17, 0, 0), so NFC/NFD use Unicode 17.0.0.
//   Evidence: https://docs.rs/crate/unicode-normalization/0.1.25/source/src/tables.rs
// - The oracle's onig 6.5.3 / onig_sys 69.9.3 bundles Oniguruma 6.9.x,
//   whose README records Unicode 16.0. Scanner categories therefore use 16.0.0.
// - UCD inputs and SHA-256 (verified on every run):
//   https://www.unicode.org/Public/17.0.0/ucd/UnicodeData.txt
//     SHA-256 2e1efc1dcb59c575eedf5ccae60f95229f706ee6d031835247d843c11d96470c
//   https://www.unicode.org/Public/17.0.0/ucd/DerivedNormalizationProps.txt
//     SHA-256 71fd6a206a2c0cdd41feb6b7f656aa31091db45e9cedc926985d718397f9e488
//   https://www.unicode.org/Public/17.0.0/ucd/NormalizationTest.txt
//     SHA-256 5019ffd530751a741900c849c0e010332f142a3612234639bd200b82138a87db
//   https://www.unicode.org/Public/16.0.0/ucd/UnicodeData.txt
//     SHA-256 ff58e5823bd095166564a006e47d111130813dcf8bf234ef79fa51a870edb48f
//   https://www.unicode.org/Public/16.0.0/ucd/PropList.txt
//     SHA-256 53d614508e2a0b2305a8aa21cd60d993de9326cdf65993660dfcce4503548583
//
// Full_Composition_Exclusion is normatively stored in
// DerivedNormalizationProps.txt. There is no UCD file named Derivation.txt in
// either pinned release; using that spelling would produce a 404.
//
// Run from the repository root:
//   ~/.zig/latest/zig run tools/gen_unicode.zig
// The generator also runs python3 -c with the embedded vector source below.
// The vectors use unicodedata.normalize and record Python's UCD version.

const std = @import("std");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Io = std.Io;
const Sha256 = std.crypto.hash.sha2.Sha256;

const nfc_unicode_data_url =
    "https://www.unicode.org/Public/17.0.0/ucd/UnicodeData.txt";
const nfc_normalization_props_url =
    "https://www.unicode.org/Public/17.0.0/ucd/DerivedNormalizationProps.txt";
const nfc_normalization_test_url =
    "https://www.unicode.org/Public/17.0.0/ucd/NormalizationTest.txt";
const cat_unicode_data_url =
    "https://www.unicode.org/Public/16.0.0/ucd/UnicodeData.txt";
const cat_prop_list_url =
    "https://www.unicode.org/Public/16.0.0/ucd/PropList.txt";

const nfc_unicode_data_sha256: ?[]const u8 =
    "2e1efc1dcb59c575eedf5ccae60f95229f706ee6d031835247d843c11d96470c";
const nfc_normalization_props_sha256: ?[]const u8 =
    "71fd6a206a2c0cdd41feb6b7f656aa31091db45e9cedc926985d718397f9e488";
const nfc_normalization_test_sha256: ?[]const u8 =
    "5019ffd530751a741900c849c0e010332f142a3612234639bd200b82138a87db";
const cat_unicode_data_sha256: ?[]const u8 =
    "ff58e5823bd095166564a006e47d111130813dcf8bf234ef79fa51a870edb48f";
const cat_prop_list_sha256: ?[]const u8 =
    "53d614508e2a0b2305a8aa21cd60d993de9326cdf65993660dfcce4503548583";

const code_point_count: u32 = 0x110000;
const code_point_max: u21 = 0x10FFFF;
const letter_flag: u8 = 1 << 0;
const mark_flag: u8 = 1 << 1;
const number_flag: u8 = 1 << 2;
const white_space_flag: u8 = 1 << 3;

const Decomposition = struct {
    code_point: u21,
    values: [2]u21,
    length: u8,
};

const Composition = struct {
    pair: u64,
    composite: u21,
};

const CodePointRange = struct {
    start_cp: u21,
    end_cp: u21,
};

const PendingRange = struct {
    start_cp: u21,
    category_flags: u8,
    combining_class: u8,
};

const UnicodeDataOptions = struct {
    category_flags: ?[]u8,
    decompositions: ?*ArrayList(Decomposition),
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const io = init.io;
    const cwd = Io.Dir.cwd();

    try cwd.createDirPath(io, "src/unicode");
    try cwd.createDirPath(io, "tests");

    var client: std.http.Client = .{
        .allocator = init.gpa,
        .io = io,
    };
    defer client.deinit();
    try client.initDefaultProxies(allocator, init.environ_map);

    const nfc_unicode_data = try download(
        allocator,
        &client,
        nfc_unicode_data_url,
        nfc_unicode_data_sha256,
    );
    const nfc_normalization_props = try download(
        allocator,
        &client,
        nfc_normalization_props_url,
        nfc_normalization_props_sha256,
    );
    const nfc_normalization_test = try download(
        allocator,
        &client,
        nfc_normalization_test_url,
        nfc_normalization_test_sha256,
    );
    const cat_unicode_data = try download(
        allocator,
        &client,
        cat_unicode_data_url,
        cat_unicode_data_sha256,
    );
    const cat_prop_list = try download(
        allocator,
        &client,
        cat_prop_list_url,
        cat_prop_list_sha256,
    );

    const nfc_ccc = try allocator.alloc(u8, code_point_count);
    @memset(nfc_ccc, 0);
    var decompositions: ArrayList(Decomposition) = .empty;
    try parseUnicodeData(
        allocator,
        nfc_unicode_data,
        nfc_ccc,
        .{
            .category_flags = null,
            .decompositions = &decompositions,
        },
    );

    const exclusions = try allocator.alloc(bool, code_point_count);
    @memset(exclusions, false);
    try parseCompositionExclusions(nfc_normalization_props, exclusions);

    var compositions: ArrayList(Composition) = .empty;
    try buildCompositions(allocator, decompositions.items, exclusions, &compositions);
    const decomposition_depth = maxDecompositionDepth(decompositions.items);
    try emitNfcTables(
        allocator,
        io,
        cwd,
        decompositions.items,
        compositions.items,
        nfc_ccc,
        exclusions,
        decomposition_depth,
    );

    const category_flags = try allocator.alloc(u8, code_point_count);
    @memset(category_flags, 0);
    const unused_ccc = try allocator.alloc(u8, code_point_count);
    @memset(unused_ccc, 0);
    try parseUnicodeData(
        allocator,
        cat_unicode_data,
        unused_ccc,
        .{
            .category_flags = category_flags,
            .decompositions = null,
        },
    );
    try parseWhiteSpace(cat_prop_list, category_flags);
    try emitCatTables(allocator, io, cwd, category_flags);

    try generateVectors(
        allocator,
        io,
        cwd,
        nfc_normalization_test,
        nfc_normalization_props,
    );

    std.debug.print(
        "Generated {d} canonical decompositions, {d} compositions, " ++
            "and {d} Python normalization vectors.\n",
        .{ decompositions.items.len, compositions.items.len, vector_count },
    );
}

fn download(
    allocator: Allocator,
    client: *std.http.Client,
    url: []const u8,
    expected_sha256: ?[]const u8,
) ![]const u8 {
    var response: Io.Writer.Allocating = .init(allocator);
    const result = try client.fetch(.{
        .location = .{ .url = url },
        .response_writer = &response.writer,
    });
    if (result.status != .ok) {
        std.debug.print("GET {s} returned HTTP status {t}\n", .{ url, result.status });
        return error.DownloadFailed;
    }

    var digest: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(response.written(), &digest, .{});
    const digest_hex = std.fmt.bytesToHex(digest, .lower);
    if (expected_sha256) |expected| {
        if (!std.mem.eql(u8, expected, &digest_hex)) {
            std.debug.print(
                "SHA-256 mismatch for {s}: expected {s}, got {s}\n",
                .{ url, expected, digest_hex },
            );
            return error.DigestMismatch;
        }
    } else {
        std.debug.print("Downloaded {s}\n  SHA-256 {s}\n", .{ url, digest_hex });
    }
    return response.toOwnedSlice();
}

fn parseUnicodeData(
    allocator: Allocator,
    text: []const u8,
    combining_classes: []u8,
    options: UnicodeDataOptions,
) !void {
    std.debug.assert(combining_classes.len == code_point_count);
    if (options.category_flags) |flags| {
        std.debug.assert(flags.len == code_point_count);
    }

    var pending_range: ?PendingRange = null;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = dataLine(raw_line);
        if (line.len == 0) continue;

        var fields = std.mem.splitScalar(u8, line, ';');
        const code_point = try parseCodePoint(fields.next() orelse return error.InvalidUcd);
        const name = fields.next() orelse return error.InvalidUcd;
        const category = fields.next() orelse return error.InvalidUcd;
        const combining_class = try std.fmt.parseInt(
            u8,
            fields.next() orelse return error.InvalidUcd,
            10,
        );
        _ = fields.next() orelse return error.InvalidUcd;
        const decomposition_field = fields.next() orelse return error.InvalidUcd;
        const category_flags = categoryFlags(category);

        if (std.mem.endsWith(u8, name, ", First>")) {
            if (pending_range != null) return error.InvalidUcd;
            pending_range = .{
                .start_cp = code_point,
                .category_flags = category_flags,
                .combining_class = combining_class,
            };
            continue;
        }

        if (std.mem.endsWith(u8, name, ", Last>")) {
            const first = pending_range orelse return error.InvalidUcd;
            if (first.category_flags != category_flags) return error.InvalidUcd;
            if (first.combining_class != combining_class) return error.InvalidUcd;
            if (decomposition_field.len != 0) return error.InvalidUcd;
            try applyUnicodeDataRange(
                combining_classes,
                options.category_flags,
                .{ .start_cp = first.start_cp, .end_cp = code_point },
                category_flags,
                combining_class,
            );
            pending_range = null;
            continue;
        }

        if (pending_range != null) return error.InvalidUcd;
        try applyUnicodeDataRange(
            combining_classes,
            options.category_flags,
            .{ .start_cp = code_point, .end_cp = code_point },
            category_flags,
            combining_class,
        );

        if (decomposition_field.len == 0) continue;
        if (decomposition_field[0] == '<') continue;
        const decompositions = options.decompositions orelse continue;
        var decomposition: Decomposition = .{
            .code_point = code_point,
            .values = undefined,
            .length = 0,
        };
        var values = std.mem.tokenizeAny(u8, decomposition_field, " \t");
        while (values.next()) |value| {
            if (decomposition.length == decomposition.values.len) {
                return error.InvalidUcd;
            }
            decomposition.values[decomposition.length] = try parseCodePoint(value);
            decomposition.length += 1;
        }
        if (decomposition.length == 0) return error.InvalidUcd;
        try decompositions.append(allocator, decomposition);
    }
    if (pending_range != null) return error.InvalidUcd;
}

fn applyUnicodeDataRange(
    combining_classes: []u8,
    category_flags: ?[]u8,
    range: CodePointRange,
    flags: u8,
    combining_class: u8,
) !void {
    if (range.start_cp > range.end_cp) return error.InvalidUcd;
    if (range.end_cp > code_point_max) return error.InvalidUcd;
    var code_point: u32 = range.start_cp;
    const end_cp: u32 = range.end_cp;
    while (code_point <= end_cp) : (code_point += 1) {
        const index: usize = @intCast(code_point);
        combining_classes[index] = combining_class;
        if (category_flags) |property_flags| {
            property_flags[index] |= flags;
        }
    }
}

fn categoryFlags(category: []const u8) u8 {
    std.debug.assert(category.len == 2);
    return switch (category[0]) {
        'L' => letter_flag,
        'M' => mark_flag,
        'N' => number_flag,
        else => 0,
    };
}

fn parseCompositionExclusions(text: []const u8, exclusions: []bool) !void {
    std.debug.assert(exclusions.len == code_point_count);
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = dataLine(raw_line);
        if (line.len == 0) continue;
        var fields = std.mem.splitScalar(u8, line, ';');
        const range = try parseCodePointRange(
            std.mem.trim(u8, fields.next() orelse return error.InvalidUcd, " \t"),
        );
        const property = std.mem.trim(
            u8,
            fields.next() orelse return error.InvalidUcd,
            " \t",
        );
        if (!std.mem.eql(u8, property, "Full_Composition_Exclusion")) continue;
        var code_point: u32 = range.start_cp;
        const end_cp: u32 = range.end_cp;
        while (code_point <= end_cp) : (code_point += 1) {
            exclusions[@intCast(code_point)] = true;
        }
    }
}

fn parseWhiteSpace(text: []const u8, category_flags: []u8) !void {
    std.debug.assert(category_flags.len == code_point_count);
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = dataLine(raw_line);
        if (line.len == 0) continue;
        var fields = std.mem.splitScalar(u8, line, ';');
        const range = try parseCodePointRange(
            std.mem.trim(u8, fields.next() orelse return error.InvalidUcd, " \t"),
        );
        const property = std.mem.trim(
            u8,
            fields.next() orelse return error.InvalidUcd,
            " \t",
        );
        if (!std.mem.eql(u8, property, "White_Space")) continue;
        var code_point: u32 = range.start_cp;
        const end_cp: u32 = range.end_cp;
        while (code_point <= end_cp) : (code_point += 1) {
            category_flags[@intCast(code_point)] |= white_space_flag;
        }
    }
}

fn dataLine(raw_line: []const u8) []const u8 {
    const content = if (std.mem.indexOfScalar(u8, raw_line, '#')) |comment|
        raw_line[0..comment]
    else
        raw_line;
    return std.mem.trim(u8, content, " \t\r");
}

fn parseCodePoint(text: []const u8) !u21 {
    const code_point = try std.fmt.parseInt(u21, text, 16);
    if (code_point > code_point_max) return error.InvalidUcd;
    return code_point;
}

fn parseCodePointRange(text: []const u8) !CodePointRange {
    if (std.mem.indexOf(u8, text, "..")) |separator| {
        const range: CodePointRange = .{
            .start_cp = try parseCodePoint(text[0..separator]),
            .end_cp = try parseCodePoint(text[separator + 2 ..]),
        };
        if (range.start_cp > range.end_cp) return error.InvalidUcd;
        return range;
    }
    const code_point = try parseCodePoint(text);
    return .{ .start_cp = code_point, .end_cp = code_point };
}

fn buildCompositions(
    allocator: Allocator,
    decompositions: []const Decomposition,
    exclusions: []const bool,
    compositions: *ArrayList(Composition),
) !void {
    for (decompositions) |decomposition| {
        if (decomposition.length != 2) continue;
        if (exclusions[decomposition.code_point]) continue;
        const first: u64 = decomposition.values[0];
        const second: u64 = decomposition.values[1];
        try compositions.append(allocator, .{
            .pair = (first << 32) | second,
            .composite = decomposition.code_point,
        });
    }
    std.mem.sort(Composition, compositions.items, {}, compositionLessThan);
    if (compositions.items.len > 1) {
        var index: usize = 1;
        while (index < compositions.items.len) : (index += 1) {
            if (compositions.items[index - 1].pair == compositions.items[index].pair) {
                return error.InvalidUcd;
            }
        }
    }
}

fn compositionLessThan(_: void, left: Composition, right: Composition) bool {
    return left.pair < right.pair;
}

fn maxDecompositionDepth(decompositions: []const Decomposition) u8 {
    var maximum: u8 = 0;
    for (decompositions) |decomposition| {
        maximum = @max(maximum, decompositionDepth(decompositions, decomposition, 0));
    }
    return maximum;
}

fn decompositionDepth(
    decompositions: []const Decomposition,
    target: Decomposition,
    depth: u8,
) u8 {
    std.debug.assert(depth < 16);
    var maximum = depth + 1;
    var index: usize = 0;
    while (index < target.length) : (index += 1) {
        const child = target.values[index];
        if (findDecomposition(decompositions, child)) |child_decomposition| {
            maximum = @max(
                maximum,
                decompositionDepth(decompositions, child_decomposition, depth + 1),
            );
        }
    }
    return maximum;
}

fn findDecomposition(
    decompositions: []const Decomposition,
    code_point: u21,
) ?Decomposition {
    for (decompositions) |decomposition| {
        if (decomposition.code_point == code_point) return decomposition;
    }
    return null;
}

fn emitNfcTables(
    allocator: Allocator,
    io: Io,
    cwd: Io.Dir,
    decompositions: []const Decomposition,
    compositions: []const Composition,
    combining_classes: []const u8,
    exclusions: []const bool,
    decomposition_depth: u8,
) !void {
    var output: Io.Writer.Allocating = .init(allocator);
    defer output.deinit();
    const writer = &output.writer;

    try writer.writeAll(
        \\// GENERATED by tools/gen_unicode.zig; do not edit.
        \\// NFC/NFD: unicode-normalization 0.1.25, Unicode 17.0.0.
        \\
    );
    try writeDigestComments(writer);
    try writer.writeAll(
        \\
        \\pub const unicode_version: [4]u8 = "17.0";
        \\pub const unicode_version_major: u8 = 17;
        \\pub const unicode_version_minor: u8 = 0;
        \\
        \\pub const S_BASE: u21 = 0xAC00;
        \\pub const L_BASE: u21 = 0x1100;
        \\pub const V_BASE: u21 = 0x1161;
        \\pub const T_BASE: u21 = 0x11A7;
        \\pub const S_INDEX_OFFSET: u21 = S_BASE;
        \\pub const L_INDEX_OFFSET: u21 = L_BASE;
        \\pub const V_INDEX_OFFSET: u21 = V_BASE;
        \\pub const T_INDEX_OFFSET: u21 = T_BASE;
        \\pub const L_COUNT: u32 = 19;
        \\pub const V_COUNT: u32 = 21;
        \\pub const T_COUNT: u32 = 28;
        \\pub const N_COUNT: u32 = V_COUNT * T_COUNT;
        \\pub const S_COUNT: u32 = L_COUNT * N_COUNT;
        \\
        \\pub const CanonicalDecomposition = struct {
        \\    code_point: u21,
        \\    offset: u32,
        \\    length: u8,
        \\};
        \\
        \\pub const Composition = struct {
        \\    pair: u64,
        \\    composite: u21,
        \\};
        \\
        \\pub const CombiningClassRange = struct {
        \\    start_cp: u21,
        \\    end_cp: u21,
        \\    combining_class: u8,
        \\};
        \\
        \\
    );
    try writer.print(
        "pub const max_canonical_decomposition_depth: u8 = {d};\n\n",
        .{decomposition_depth},
    );

    try writer.writeAll("pub const canonical_decompositions = [_]CanonicalDecomposition{\n");
    var decomposition_offset: u32 = 0;
    for (decompositions) |decomposition| {
        try writer.print(
            "    .{{ .code_point = 0x{X}, .offset = {d}, .length = {d} }},\n",
            .{ decomposition.code_point, decomposition_offset, decomposition.length },
        );
        decomposition_offset += decomposition.length;
    }
    try writer.writeAll("};\n\npub const canonical_decomposition_data = [_]u21{\n");
    for (decompositions) |decomposition| {
        var index: usize = 0;
        while (index < decomposition.length) : (index += 1) {
            try writer.print("    0x{X},\n", .{decomposition.values[index]});
        }
    }
    try writer.writeAll("};\n\npub const compositions = [_]Composition{\n");
    for (compositions) |composition| {
        try writer.print(
            "    .{{ .pair = 0x{X}, .composite = 0x{X} }},\n",
            .{ composition.pair, composition.composite },
        );
    }
    try writer.writeAll("};\n\npub const combining_class_ranges = [_]CombiningClassRange{\n");
    var combining_class_range_count: usize = 0;
    var code_point: u32 = 0;
    while (code_point < code_point_count) {
        const combining_class = combining_classes[@intCast(code_point)];
        if (combining_class == 0) {
            code_point += 1;
            continue;
        }
        const start_cp = code_point;
        code_point += 1;
        while (code_point < code_point_count) : (code_point += 1) {
            if (combining_classes[@intCast(code_point)] != combining_class) break;
        }
        try writer.print(
            "    .{{ .start_cp = 0x{X}, .end_cp = 0x{X}, " ++
                ".combining_class = {d} }},\n",
            .{ start_cp, code_point - 1, combining_class },
        );
        combining_class_range_count += 1;
    }
    try writer.writeAll("};\n\npub const composition_exclusions = [_]u21{\n");
    var exclusion_count: usize = 0;
    for (exclusions, 0..) |excluded, index| {
        if (!excluded) continue;
        try writer.print("    0x{X},\n", .{index});
        exclusion_count += 1;
    }
    try writer.writeAll("};\n\n");
    try writer.print(
        "pub const canonical_decomposition_count: usize = {d};\n" ++
            "pub const canonical_decomposition_value_count: usize = {d};\n" ++
            "pub const composition_count: usize = {d};\n" ++
            "pub const combining_class_range_count: usize = {d};\n" ++
            "pub const composition_exclusion_count: usize = {d};\n\n",
        .{
            decompositions.len,
            decomposition_offset,
            compositions.len,
            combining_class_range_count,
            exclusion_count,
        },
    );
    try writer.writeAll(nfc_lookup_source);
    try cwd.writeFile(io, .{
        .sub_path = "src/unicode/nfc_tables.zig",
        .data = output.written(),
    });
}

fn writeDigestComments(writer: *Io.Writer) !void {
    try writer.writeAll("// Input SHA-256:\n");
    try writeDigestComment(writer, "Unicode 17 UnicodeData.txt", nfc_unicode_data_sha256);
    try writeDigestComment(
        writer,
        "Unicode 17 DerivedNormalizationProps.txt",
        nfc_normalization_props_sha256,
    );
    try writeDigestComment(writer, "Unicode 16 UnicodeData.txt", cat_unicode_data_sha256);
    try writeDigestComment(writer, "Unicode 16 PropList.txt", cat_prop_list_sha256);
    try writer.writeAll("\n");
}

fn writeDigestComment(
    writer: *Io.Writer,
    name: []const u8,
    digest: ?[]const u8,
) !void {
    try writer.print("//   {s}:\n//     {s}\n", .{ name, digest orelse "unverified" });
}

fn emitCatTables(
    allocator: Allocator,
    io: Io,
    cwd: Io.Dir,
    category_flags: []const u8,
) !void {
    var output: Io.Writer.Allocating = .init(allocator);
    defer output.deinit();
    const writer = &output.writer;
    try writer.writeAll(
        \\// GENERATED by tools/gen_unicode.zig; do not edit.
        \\// Scanner properties: Oniguruma 6.9.x, Unicode 16.0.0.
        \\
    );
    try writeDigestComments(writer);
    try writer.writeAll(
        \\pub const unicode_version: [4]u8 = "16.0";
        \\pub const unicode_version_major: u8 = 16;
        \\pub const unicode_version_minor: u8 = 0;
        \\
        \\pub const letter_flag: u8 = 1 << 0;
        \\pub const mark_flag: u8 = 1 << 1;
        \\pub const number_flag: u8 = 1 << 2;
        \\pub const white_space_flag: u8 = 1 << 3;
        \\
        \\pub const CategoryRange = struct {
        \\    start_cp: u21,
        \\    end_cp: u21,
        \\    flags: u8,
        \\};
        \\
        \\pub const category_ranges = [_]CategoryRange{
        \\
    );

    var range_count: usize = 0;
    var code_point: u32 = 0;
    while (code_point < code_point_count) {
        const flags = category_flags[@intCast(code_point)];
        if (flags == 0) {
            code_point += 1;
            continue;
        }
        const start_cp = code_point;
        code_point += 1;
        while (code_point < code_point_count) : (code_point += 1) {
            if (category_flags[@intCast(code_point)] != flags) break;
        }
        try writer.print(
            "    .{{ .start_cp = 0x{X}, .end_cp = 0x{X}, .flags = 0x{X} }},\n",
            .{ start_cp, code_point - 1, flags },
        );
        range_count += 1;
    }
    try writer.writeAll("};\n\n");
    try writer.print("pub const category_range_count: usize = {d};\n\n", .{range_count});
    try writer.writeAll(cat_lookup_source);
    try cwd.writeFile(io, .{
        .sub_path = "src/unicode/cat_tables.zig",
        .data = output.written(),
    });
}

fn generateVectors(
    allocator: Allocator,
    io: Io,
    cwd: Io.Dir,
    normalization_test: []const u8,
    normalization_props: []const u8,
) !void {
    const result = try std.process.run(allocator, io, .{
        .argv = &.{ "python3", "-c", python_vector_generator },
    });
    if (!result.term.success()) {
        std.debug.print("Vector generator failed: {s}\n", .{result.stderr});
        return error.VectorGenerationFailed;
    }

    var output: Io.Writer.Allocating = .init(allocator);
    defer output.deinit();
    const writer = &output.writer;
    try writer.writeAll(result.stdout);
    try writer.writeAll(
        \\
        \\// Official Unicode 17.0.0 conformance inputs; comments are stripped.
        \\// NormalizationTest.txt SHA-256:
        \\// 5019ffd530751a741900c849c0e010332f142a3612234639bd200b82138a87db.
        \\pub const normalization_test_data =
        \\
    );
    const normalization_case_count = try writeNormalizationTestData(
        writer,
        normalization_test,
    );
    try writer.print(
        ";\n\npub const normalization_test_case_count: usize = {d};\n\n" ++
            "pub const nfc_qc_data =\n",
        .{normalization_case_count},
    );
    try writeNfcQuickCheckData(writer, normalization_props);
    try writer.writeAll(";\n");

    try cwd.writeFile(io, .{
        .sub_path = "src/unicode/vectors.zig",
        .data = output.written(),
    });
}

fn writeNormalizationTestData(writer: *Io.Writer, text: []const u8) !usize {
    var case_count: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = dataLine(raw_line);
        if (line.len == 0) continue;
        if (line[0] == '@') continue;
        try writer.print("    \\\\{s}\n", .{line});
        case_count += 1;
    }
    return case_count;
}

fn writeNfcQuickCheckData(writer: *Io.Writer, text: []const u8) !void {
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = dataLine(raw_line);
        if (line.len == 0) continue;
        var fields = std.mem.splitScalar(u8, line, ';');
        _ = fields.next() orelse return error.InvalidUcd;
        const property = std.mem.trim(
            u8,
            fields.next() orelse return error.InvalidUcd,
            " \t",
        );
        if (!std.mem.eql(u8, property, "NFC_QC")) continue;
        _ = fields.next() orelse return error.InvalidUcd;
        try writer.print("    \\\\{s}\n", .{line});
    }
}

const vector_count = 43;

const nfc_lookup_source =
    \\pub fn canonicalDecomposition(code_point: u21) ?[]const u21 {
    \\    var low: usize = 0;
    \\    var high: usize = canonical_decompositions.len;
    \\    while (low < high) {
    \\        const middle = low + (high - low) / 2;
    \\        const entry = canonical_decompositions[middle];
    \\        if (code_point < entry.code_point) {
    \\            high = middle;
    \\        } else if (code_point > entry.code_point) {
    \\            low = middle + 1;
    \\        } else {
    \\            const start: usize = entry.offset;
    \\            const length: usize = entry.length;
    \\            return canonical_decomposition_data[start..][0..length];
    \\        }
    \\    }
    \\    return null;
    \\}
    \\
    \\pub fn composeCanonical(first: u21, second: u21) ?u21 {
    \\    const pair = (@as(u64, first) << 32) | @as(u64, second);
    \\    var low: usize = 0;
    \\    var high: usize = compositions.len;
    \\    while (low < high) {
    \\        const middle = low + (high - low) / 2;
    \\        const entry = compositions[middle];
    \\        if (pair < entry.pair) {
    \\            high = middle;
    \\        } else if (pair > entry.pair) {
    \\            low = middle + 1;
    \\        } else {
    \\            return entry.composite;
    \\        }
    \\    }
    \\    return null;
    \\}
    \\
    \\pub fn combiningClass(code_point: u21) u8 {
    \\    if (code_point < 0x80) return 0;
    \\    var low: usize = 0;
    \\    var high: usize = combining_class_ranges.len;
    \\    while (low < high) {
    \\        const middle = low + (high - low) / 2;
    \\        const entry = combining_class_ranges[middle];
    \\        if (code_point < entry.start_cp) {
    \\            high = middle;
    \\        } else if (code_point > entry.end_cp) {
    \\            low = middle + 1;
    \\        } else {
    \\            return entry.combining_class;
    \\        }
    \\    }
    \\    return 0;
    \\}
    \\
    \\pub fn isCompositionExcluded(code_point: u21) bool {
    \\    var low: usize = 0;
    \\    var high: usize = composition_exclusions.len;
    \\    while (low < high) {
    \\        const middle = low + (high - low) / 2;
    \\        const entry = composition_exclusions[middle];
    \\        if (code_point < entry) {
    \\            high = middle;
    \\        } else if (code_point > entry) {
    \\            low = middle + 1;
    \\        } else {
    \\            return true;
    \\        }
    \\    }
    \\    return false;
    \\}
    \\
    \\comptime {
    \\    std.debug.assert(L_COUNT == 19);
    \\    std.debug.assert(V_COUNT == 21);
    \\    std.debug.assert(T_COUNT == 28);
    \\    std.debug.assert(N_COUNT == 588);
    \\    std.debug.assert(S_COUNT == 11172);
    \\    std.debug.assert(canonical_decomposition_count == canonical_decompositions.len);
    \\    std.debug.assert(canonical_decomposition_value_count ==
    \\        canonical_decomposition_data.len);
    \\    std.debug.assert(composition_count == compositions.len);
    \\    std.debug.assert(combining_class_range_count == combining_class_ranges.len);
    \\    std.debug.assert(composition_exclusion_count == composition_exclusions.len);
    \\}
    \\
    \\const std = @import("std");
    \\
;

const cat_lookup_source =
    \\fn propertyFlags(code_point: u21) u8 {
    \\    var low: usize = 0;
    \\    var high: usize = category_ranges.len;
    \\    while (low < high) {
    \\        const middle = low + (high - low) / 2;
    \\        const entry = category_ranges[middle];
    \\        if (code_point < entry.start_cp) {
    \\            high = middle;
    \\        } else if (code_point > entry.end_cp) {
    \\            low = middle + 1;
    \\        } else {
    \\            return entry.flags;
    \\        }
    \\    }
    \\    return 0;
    \\}
    \\
    \\pub fn isLetter(code_point: u21) bool {
    \\    return propertyFlags(code_point) & letter_flag != 0;
    \\}
    \\
    \\pub fn isMark(code_point: u21) bool {
    \\    return propertyFlags(code_point) & mark_flag != 0;
    \\}
    \\
    \\pub fn isNumber(code_point: u21) bool {
    \\    return propertyFlags(code_point) & number_flag != 0;
    \\}
    \\
    \\pub fn isWhiteSpace(code_point: u21) bool {
    \\    return propertyFlags(code_point) & white_space_flag != 0;
    \\}
    \\
    \\comptime {
    \\    std.debug.assert(category_range_count == category_ranges.len);
    \\}
    \\
    \\test "category ranges cover representative property combinations" {
    \\    try std.testing.expect(isLetter(0x0041));
    \\    try std.testing.expect(isLetter(0x10000));
    \\    try std.testing.expect(!isLetter(0x0030));
    \\    try std.testing.expect(isMark(0x0301));
    \\    try std.testing.expect(isMark(0x20DD));
    \\    try std.testing.expect(!isMark(0x0041));
    \\    try std.testing.expect(isNumber(0x0030));
    \\    try std.testing.expect(isNumber(0x00B2));
    \\    try std.testing.expect(isNumber(0x2160));
    \\    try std.testing.expect(!isNumber(0x0041));
    \\    try std.testing.expect(isWhiteSpace(0x0020));
    \\    try std.testing.expect(isWhiteSpace(0x0085));
    \\    try std.testing.expect(isWhiteSpace(0x2029));
    \\    try std.testing.expect(isWhiteSpace(0x3000));
    \\    try std.testing.expect(!isWhiteSpace(0x200B));
    \\    try std.testing.expect(propertyFlags(0x110000) == 0);
    \\}
    \\
    \\const std = @import("std");
    \\
;

const python_vector_generator =
    \\import unicodedata
    \\
    \\PYTHON_UCD = unicodedata.unidata_version
    \\if PYTHON_UCD not in ("16.0.0", "17.0.0"):
    \\    raise RuntimeError(f"Expected Python UCD 16 or 17, got {PYTHON_UCD}")
    \\
    \\def S(code_points):
    \\    return "".join(chr(code_point) for code_point in code_points)
    \\
    \\cases = []
    \\
    \\def add(name, text):
    \\    cases.append((name, text))
    \\
    \\add("empty", "")
    \\add("ascii_identity", "ASCII 0123 xyz\n")
    \\add("precomposed_A_ring", S((0x00C5,)))
    \\add("decomposed_A_ring", S((0x0041, 0x030A)))
    \\add("nested_precomposed", S((0x01FA,)))
    \\add("nfd_input_latin", S((0x0061, 0x030A, 0x0301, 0x0327)))
    \\add("reorder_ccc", S((0x0061, 0x0315, 0x0300)))
    \\add("equal_ccc_stable", S((0x0061, 0x0301, 0x0300)))
    \\add("composition_blocked_equal_ccc", S((0x0061, 0x0305, 0x0301)))
    \\add("exclusion_0344", S((0x0344,)))
    \\add("exclusion_0958", S((0x0958,)))
    \\add("exclusion_0F73", S((0x0F73,)))
    \\add("exclusion_FB1D", S((0xFB1D,)))
    \\add("singleton_ohm", S((0x2126,)))
    \\add("singleton_angstrom", S((0x212B,)))
    \\add("hangul_precomposed_lv", S((0xAC00,)))
    \\add("hangul_jamo_lv", S((0x1100, 0x1161)))
    \\add("hangul_jamo_lvt", S((0x1100, 0x1161, 0x11A8)))
    \\add("hangul_lv_plus_t", S((0xAC00, 0x11A8)))
    \\add("hangul_multiple_syllables", S((0x1102, 0x1161, 0x11A8, 0x1100, 0x1162)))
    \\add("hangul_non_trailing_boundary", S((0x1100, 0x1161, 0x0041, 0x11A8)))
    \\add("arabic_reorder", S((0x0628, 0x0651, 0x064E)))
    \\add("arabic_marks", S((0x0627, 0x0653, 0x0654, 0x064B)))
    \\add("devanagari_exclusion_sequence", S((0x0915, 0x093C)))
    \\add("devanagari_consonant_marks", S((0x0915, 0x094D, 0x0937, 0x093F)))
    \\add("emoji_zwj", S((0x1F469, 0x200D, 0x1F4BB)))
    \\add("variation_selector_bmp", S((0x2764, 0xFE0F)))
    \\add("variation_selector_supplementary", S((0x1F469, 0xE0100)))
    \\add("leading_nonstarters", S((0x0315, 0x0300, 0x0041)))
    \\add("separate_starters", S((0x0041, 0x030A, 0x0043, 0x0301)))
    \\add("max_code_point", S((0x10FFFF,)))
    \\add("replacement_and_noncharacter", S((0xFFFD, 0xFDD0, 0xFFFE)))
    \\add("mark_at_byte_16", "x" * 15 + "A" + S((0x030A,)))
    \\add("mark_at_byte_17", "x" * 16 + "A" + S((0x030A,)))
    \\add("mark_chain_crosses_16_17", "x" * 14 + "A" + S((0x030A, 0x0301)))
    \\add("nfd_expansion_crosses_16_17", "x" * 15 + S((0x00C5,)))
    \\add("multibyte_prefix_boundary", S((0x1F600,)) * 3 + "A" + S((0x030A,)))
    \\add("long_equal_ccc_marks", "a" + S((0x0301, 0x0300)) * 8)
    \\add("ccc_zero_composition_odia", S((0x0B47, 0x0B3E)))
    \\add("ccc_zero_composition_odia_precomposed", S((0x0B4B,)))
    \\add("greek_composition", S((0x03B1, 0x0313, 0x0300)))
    \\add("cyrillic_composition", S((0x0415, 0x0300)))
    \\add("mixed_scripts", "A" + S((0x030A,)) + " عربى " + S((0xAC01,)) + " 🙂")
    \\
    \\assert len(cases) == 43
    \\assert cases[32][1].encode().index(S((0x030A,)).encode()) == 16
    \\assert cases[33][1].encode().index(S((0x030A,)).encode()) == 17
    \\assert unicodedata.normalize("NFC", S((0x0B47, 0x0B3E))) == S((0x0B4B,))
    \\
    \\quick_cases = [
    \\    ("empty", "", True),
    \\    ("ascii", "plain ASCII", True),
    \\    ("cjk", S((0x4E2D, 0x6587)), True),
    \\    ("emoji_zwj", S((0x1F469, 0x200D, 0x1F4BB)), True),
    \\    ("precomposed_has_decomposition", S((0x00C5,)), False),
    \\    ("decomposed_has_mark", S((0x0041, 0x030A)), False),
    \\    ("leading_mark", S((0x0301,)), False),
    \\    ("hangul_precomposed", S((0xAC00,)), False),
    \\    ("hangul_composable_jamo", S((0x1100, 0x1161)), False),
    \\    ("single_hangul_leading_jamo", S((0x1100,)), True),
    \\    ("ccc_zero_composable_pair", S((0x0B47, 0x0B3E)), False),
    \\    ("ccc_zero_precomposed", S((0x0B4B,)), False),
    \\    ("invalid_utf8", b"\xF0\x80\x80\x80", False),
    \\    ("noncharacter_identity", S((0x10FFFF,)), True),
    \\]
    \\
    \\def zig_bytes(value):
    \\    if isinstance(value, str):
    \\        value = value.encode("utf-8")
    \\    return '"' + "".join(f"\\x{byte:02X}" for byte in value) + '"'
    \\
    \\def print_bytes(field, value):
    \\    if isinstance(value, str):
    \\        value = value.encode("utf-8")
    \\    chunks = [value[index:index + 16] for index in range(0, len(value), 16)]
    \\    if not chunks:
    \\        chunks = [b""]
    \\    if len(chunks) == 1:
    \\        print(f"        .{field} = {zig_bytes(chunks[0])},")
    \\        return
    \\    print(f"        .{field} =")
    \\    for chunk in chunks[:-1]:
    \\        print(f"            {zig_bytes(chunk)} ++")
    \\    print(f"            {zig_bytes(chunks[-1])},")
    \\
    \\print("// GENERATED by tools/gen_unicode.zig; do not edit.")
    \\print("// Normalization expectations: Python unicodedata UCD " + PYTHON_UCD + ".")
    \\print("// NFC/NFD tables: Unicode 17.0.0. Inputs cover stable UAX #15 edge cases.")
    \\print()
    \\print('const std = @import("std");')
    \\print('const nfc = @import("nfc.zig");')
    \\print()
    \\print("pub const Vector = struct {")
    \\print("    name: []const u8,")
    \\print("    input: []const u8,")
    \\print("    expected_nfc: []const u8,")
    \\print("    expected_nfd: []const u8,")
    \\print("};")
    \\print()
    \\print("pub const vectors = [_]Vector{")
    \\for name, text in cases:
    \\    expected_nfc = unicodedata.normalize("NFC", text)
    \\    expected_nfd = unicodedata.normalize("NFD", text)
    \\    print("    .{")
    \\    print(f'        .name = "{name}",')
    \\    print_bytes("input", text)
    \\    print_bytes("expected_nfc", expected_nfc)
    \\    print_bytes("expected_nfd", expected_nfd)
    \\    print("    },")
    \\print("};")
    \\print()
    \\print(f"pub const vector_count: usize = {len(cases)};")
    \\print()
    \\print("pub const QuickCheckVector = struct {")
    \\print("    name: []const u8,")
    \\print("    input: []const u8,")
    \\print("    expected: bool,")
    \\print("};")
    \\print()
    \\print("pub const quick_check_vectors = [_]QuickCheckVector{")
    \\for name, text, expected in quick_cases:
    \\    print("    .{")
    \\    print(f'        .name = "{name}",')
    \\    print_bytes("input", text)
    \\    print(f"        .expected = {str(expected).lower()},")
    \\    print("    },")
    \\print("};")
    \\print(r'''
    \\fn checkVector(vector: Vector) !void {
    \\    const allocator = std.testing.allocator;
    \\    var actual_nfd: std.ArrayList(u8) = .empty;
    \\    defer actual_nfd.deinit(allocator);
    \\    try nfc.nfd(allocator, vector.input, &actual_nfd);
    \\    try std.testing.expectEqualStrings(vector.expected_nfd, actual_nfd.items);
    \\
    \\    var actual_nfc: std.ArrayList(u8) = .empty;
    \\    defer actual_nfc.deinit(allocator);
    \\    try nfc.nfc(allocator, vector.input, &actual_nfc);
    \\    try std.testing.expectEqualStrings(vector.expected_nfc, actual_nfc.items);
    \\
    \\    if (nfc.isNfcQuickCheck(vector.input)) {
    \\        try std.testing.expectEqualStrings(vector.expected_nfc, vector.input);
    \\    }
    \\}
    \\
    \\test "embedded Python vectors match NFC and NFD" {
    \\    // Each vector checks both directions and the quick-check soundness implication.
    \\    for (vectors) |vector| {
    \\        checkVector(vector) catch |err| {
    \\            std.debug.print("Unicode vector failed: {s}\n", .{vector.name});
    \\            return err;
    \\        };
    \\    }
    \\}
    \\
    \\test "NFC and NFD outputs are fixed points" {
    \\    // Re-normalizing each expected result detects incomplete expansion or composition.
    \\    const allocator = std.testing.allocator;
    \\    var actual: std.ArrayList(u8) = .empty;
    \\    defer actual.deinit(allocator);
    \\    for (vectors) |vector| {
    \\        actual.clearRetainingCapacity();
    \\        try nfc.nfc(allocator, vector.expected_nfc, &actual);
    \\        try std.testing.expectEqualStrings(vector.expected_nfc, actual.items);
    \\
    \\        actual.clearRetainingCapacity();
    \\        try nfc.nfd(allocator, vector.expected_nfd, &actual);
    \\        try std.testing.expectEqualStrings(vector.expected_nfd, actual.items);
    \\    }
    \\}
    \\
    \\test "hand-written quick-check vectors are exact and sound" {
    \\    // True results must survive full NFC unchanged; false remains conservative.
    \\    const allocator = std.testing.allocator;
    \\    for (quick_check_vectors) |vector| {
    \\        const actual = nfc.isNfcQuickCheck(vector.input);
    \\        std.testing.expectEqual(vector.expected, actual) catch |err| {
    \\            std.debug.print("Quick-check vector failed: {s}\n", .{vector.name});
    \\            return err;
    \\        };
    \\        if (actual) {
    \\            var normalized: std.ArrayList(u8) = .empty;
    \\            defer normalized.deinit(allocator);
    \\            try nfc.nfc(allocator, vector.input, &normalized);
    \\            try std.testing.expectEqualStrings(vector.input, normalized.items);
    \\        }
    \\    }
    \\}
    \\''')
    \\
;
