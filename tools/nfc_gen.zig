//! Generates the committed N1/N2 tables from the pinned Unicode 17 UCD files.
//!
//! Run from the repository root after `tools/unicode-data/fetch.sh`:
//!   ~/.zig/latest/zig run tools/nfc_gen.zig
//!   ~/.zig/latest/zig run tools/nfc_gen.zig -- --check

const std = @import("std");
const gen = @import("../src/unicode/nfc_gen.zig");
const nfc = @import("../src/unicode/nfc.zig");
const regression = @import("../src/unicode/nfc_regression.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Io = std.Io;
const Sha256 = std.crypto.hash.sha2.Sha256;

const output_path = "src/unicode/nfc_attention_tables.zig";
const generator_version: u32 = 1;

const Layout = struct {
    k: u8,
    index: []u16,
    rows: [][]const u64,
    rows_capacity: usize,
    owned_rows: ArrayList([]u64),
    total_bytes: usize,

    fn wordsPerRow(self: Layout) usize {
        return @as(usize, 1) << @intCast(self.k - 6);
    }

    fn rowId(self: Layout, scalar: u21) u16 {
        return self.index[@as(usize, scalar) >> @intCast(self.k)];
    }

    fn contains(self: Layout, scalar: u21) bool {
        const page_size = @as(u32, 1) << @intCast(self.k);
        const row = self.rows[self.rowId(scalar)];
        const word_index = (@as(usize, scalar) & (page_size - 1)) >> 6;
        const bit: u6 = @truncate(scalar);
        return (row[word_index] >> bit) & 1 != 0;
    }
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);
    const check = args.len == 2 and std.mem.eql(u8, args[1], "--check");
    if (args.len > 2 or (args.len == 2 and !check)) return error.InvalidArguments;

    const inputs = try readInputs(init.io, allocator);
    var data = try gen.parse(init.gpa, inputs);
    defer data.deinit();

    const source = try render(init.gpa, &data, inputs);
    defer init.gpa.free(source);
    if (check) {
        const existing = try Io.Dir.cwd().readFileAlloc(
            init.io,
            output_path,
            init.gpa,
            .limited(8 * 1024 * 1024),
        );
        defer init.gpa.free(existing);
        if (!std.mem.eql(u8, existing, source)) return error.GeneratedOutputDiffers;
    } else {
        try Io.Dir.cwd().writeFile(init.io, .{ .sub_path = output_path, .data = source });
    }

    std.debug.print(
        "NFC UCD {s}: leads={d} attention={d} No={d} Maybe={d} CCC!=0={d} " ++
            "valid={d} safe-before-violations={d}\n",
        .{
            gen.unicode_version,
            data.counts.leads,
            data.counts.attention,
            data.counts.no,
            data.counts.maybe,
            data.counts.nonzero_ccc,
            data.counts.valid_scalars,
            data.counts.safe_before_violations,
        },
    );
}

fn pinnedInputs() gen.Inputs {
    return .{
        .unicode_data = @embedFile("unicode-data/UnicodeData.txt"),
        .normalization_props = @embedFile("unicode-data/DerivedNormalizationProps.txt"),
        .normalization_test = @embedFile("unicode-data/NormalizationTest.txt"),
        .combining_class = @embedFile("unicode-data/DerivedCombiningClass.txt"),
    };
}

fn readInputs(io: Io, gpa: Allocator) !gen.Inputs {
    const directory = "tools/unicode-data/";
    return .{
        .unicode_data = try readInput(io, gpa, directory ++ "UnicodeData.txt"),
        .normalization_props = try readInput(
            io,
            gpa,
            directory ++ "DerivedNormalizationProps.txt",
        ),
        .normalization_test = try readInput(io, gpa, directory ++ "NormalizationTest.txt"),
        .combining_class = try readInput(io, gpa, directory ++ "DerivedCombiningClass.txt"),
    };
}

fn readInput(io: Io, gpa: Allocator, path: []const u8) ![]const u8 {
    return Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(16 * 1024 * 1024));
}

fn render(gpa: Allocator, data: *const gen.Data, inputs: gen.Inputs) ![]u8 {
    var layouts: [5]Layout = undefined;
    var initialized: usize = 0;
    defer {
        for (layouts[0..initialized]) |*layout| deinitLayout(gpa, layout);
    }
    for (&layouts, 6..11) |*layout, k| {
        layout.* = try buildLayout(gpa, data.attention, @intCast(k));
        initialized += 1;
    }
    try verifyLayouts(&layouts, data);

    var output: Io.Writer.Allocating = .init(gpa);
    defer output.deinit();
    const writer = &output.writer;
    try writeHeader(writer, data, inputs);
    try writeLeadTables(writer, data);
    try writeFlatTruth(writer, data.attention);
    try writeProperties(writer, data);
    for (&layouts) |*layout| try writeLayout(writer, layout);
    try writer.writeAll(
        "pub const layout_count: usize = 5;\n" ++
            "pub const direct_bitmap_bytes: usize = 139264;\n",
    );
    for (&layouts) |*layout| {
        try writer.print(
            "pub const layout_{d}_total_bytes: usize = {d};\n",
            .{ @as(usize, 1) << @intCast(layout.k), layout.total_bytes },
        );
    }
    return output.toOwnedSlice();
}

fn writeHeader(writer: *Io.Writer, data: *const gen.Data, inputs: gen.Inputs) !void {
    const digest = ucdDigest(inputs);
    try writer.print(
        "// GENERATED by tools/nfc_gen.zig v{d}; do not edit.\n" ++
            "// NFC oracle contract: Unicode {s}; scanner categories are Unicode 16 separately.\n" ++
            "// Input SHA-256:\n" ++
            "//   UnicodeData.txt: {s}\n" ++
            "//   DerivedNormalizationProps.txt: {s}\n" ++
            "//   DerivedCombiningClass.txt: {s}\n" ++
            "//   NormalizationTest.txt: {s}\n\n" ++
            "const gen = @import(\"nfc_gen.zig\");\n\n" ++
            "pub const unicode_version = \"{s}\";\n" ++
            "pub const generator_version: u32 = {d};\n" ++
            "pub const ucd_digest = \"{s}\";\n" ++
            "pub const valid_scalar_count: u32 = {d};\n" ++
            "pub const no_count: u32 = {d};\n" ++
            "pub const maybe_count: u32 = {d};\n" ++
            "pub const nonzero_ccc_count: u32 = {d};\n" ++
            "pub const attention_count: u32 = {d};\n" ++
            "pub const lead_count: u32 = {d};\n" ++
            "pub const safe_before_certificate_holds = {};\n" ++
            "pub const safe_before_violation_count: u32 = {d};\n\n",
        .{
            generator_version,
            gen.unicode_version,
            gen.unicode_data_sha256,
            gen.normalization_props_sha256,
            gen.combining_class_sha256,
            gen.normalization_test_sha256,
            gen.unicode_version,
            generator_version,
            digest,
            gen.valid_scalar_count,
            data.counts.no,
            data.counts.maybe,
            data.counts.nonzero_ccc,
            data.counts.attention,
            data.counts.leads,
            data.counts.safe_before_violations == 0,
            data.counts.safe_before_violations,
        },
    );
}

fn ucdDigest(inputs: gen.Inputs) [64]u8 {
    var hash = Sha256.init(.{});
    hash.update(inputs.unicode_data);
    hash.update(inputs.normalization_props);
    hash.update(inputs.combining_class);
    hash.update(inputs.normalization_test);
    var digest: [Sha256.digest_length]u8 = undefined;
    hash.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

fn writeLeadTables(writer: *Io.Writer, data: *const gen.Data) !void {
    try writer.writeAll("pub const lead_set = [_]bool{\n");
    for (data.lead_set, 0..) |present, byte| {
        if (byte % 16 == 0) try writer.writeAll("    ");
        try writer.writeAll(if (present) "true, " else "false, ");
        if (byte % 16 == 15) try writer.writeByte('\n');
    }
    try writer.writeAll("};\n\n");
    try writeByteArray("hi", &data.hi, writer);
    try writeByteArray("lo", &data.lo, writer);
    try writeByteArray("boundary_hi", &data.boundary_hi, writer);
    try writeByteArray("boundary_lo", &data.boundary_lo, writer);
    try writer.writeAll("pub const lookup = [_]u8{\n");
    for (0..256) |byte| {
        if (byte % 16 == 0) try writer.writeAll("    ");
        try writer.print("0x{X:0>2}, ", .{@as(u8, @intFromBool(data.lead_set[byte]))});
        if (byte % 16 == 15) try writer.writeByte('\n');
    }
    try writer.writeAll("};\n\npub const safe_before_violations = [_]u21{\n");
    for (0..gen.code_point_count) |scalar| {
        if (!gen.Data.isValidScalar(@intCast(scalar))) continue;
        if (!data.attention[scalar] and !data.safe_before[scalar]) {
            try writer.print("    0x{X},\n", .{scalar});
        }
    }
    try writer.writeAll("};\n\n");
}

fn writeByteArray(name: []const u8, values: *const [16]u8, writer: *Io.Writer) !void {
    try writer.print("pub const {s} = [16]u8{{ ", .{name});
    for (values) |value| try writer.print("0x{X}, ", .{value});
    try writer.writeAll("};\n");
}

fn writeFlatTruth(writer: *Io.Writer, attention: []const bool) !void {
    try writer.writeAll(
        "// Independent flat truth, one bit per code point; surrogates are zero.\n" ++
            "pub const direct_bits = [_]u64{\n",
    );
    var word: u64 = 0;
    for (0..gen.code_point_count) |scalar| {
        if (attention[scalar]) word |= @as(u64, 1) << @intCast(scalar & 63);
        if (scalar & 63 == 63) {
            try writer.print("    0x{X:0>16},\n", .{word});
            word = 0;
        }
    }
    try writer.writeAll("};\n\n");
}

fn writeProperties(writer: *Io.Writer, data: *const gen.Data) !void {
    try writer.writeAll(
        "pub const canonical_decompositions = [_]gen.CanonicalDecomposition{\n",
    );
    for (data.decompositions) |mapping| {
        try writer.print(
            "    .{{ .code_point = 0x{X}, .values = .{{ 0x{X}, 0x{X} }}, " ++
                ".length = {d} }},\n",
            .{
                mapping.code_point,
                mapping.values[0],
                mapping.values[1],
                mapping.length,
            },
        );
    }
    try writer.writeAll("};\n\npub const composition_exclusions = [_]u21{\n");
    for (data.exclusions, 0..) |excluded, scalar| {
        if (excluded) try writer.print("    0x{X},\n", .{scalar});
    }
    try writer.writeAll("};\n\npub const nonzero_ccc = [_]gen.CombiningClass{\n");
    for (data.combining_classes, 0..) |value, scalar| {
        if (value != 0 and gen.Data.isValidScalar(@intCast(scalar))) {
            try writer.print("    .{{ .code_point = 0x{X}, .value = {d} }},\n", .{ scalar, value });
        }
    }
    try writer.writeAll("};\n\npub const non_yes_quick_check = [_]gen.QuickCheckRecord{\n");
    for (data.quick_check, 0..) |value, scalar| {
        if (value != .yes and gen.Data.isValidScalar(@intCast(scalar))) {
            try writer.print(
                "    .{{ .code_point = 0x{X}, .value = .{s} }},\n",
                .{ scalar, @tagName(value) },
            );
        }
    }
    try writer.writeAll("};\n\n");
}

fn buildLayout(gpa: Allocator, attention: []const bool, k: u8) !Layout {
    std.debug.assert(k >= 6 and k <= 10);
    const page_size = @as(usize, 1) << @intCast(k);
    const page_count = gen.code_point_count / page_size;
    const words_per_row = page_size / 64;
    const index = try gpa.alloc(u16, page_count);
    var owned_rows: ArrayList([]u64) = .empty;
    var rows: ArrayList([]const u64) = .empty;
    const zero_row = try gpa.alloc(u64, words_per_row);
    @memset(zero_row, 0);
    try owned_rows.append(gpa, zero_row);
    try rows.append(gpa, zero_row);

    for (0..page_count) |page| {
        const row = try gpa.alloc(u64, words_per_row);
        @memset(row, 0);
        for (0..page_size) |offset| {
            const scalar = page * page_size + offset;
            if (attention[scalar]) row[offset >> 6] |= @as(u64, 1) << @intCast(offset & 63);
        }

        var row_id: ?u16 = null;
        for (rows.items, 0..) |existing, candidate| {
            if (std.mem.eql(u64, existing, row)) {
                row_id = @intCast(candidate);
                break;
            }
        }
        if (row_id) |existing| {
            index[page] = existing;
            gpa.free(row);
        } else {
            if (rows.items.len == std.math.maxInt(u8) + 1) return error.RowIndexTooWide;
            index[page] = @intCast(rows.items.len);
            try owned_rows.append(gpa, row);
            try rows.append(gpa, row);
        }
    }
    if (rows.items.len == 0) return error.EmptyRowPool;
    for (rows.items[0]) |word| {
        if (word != 0) return error.ZeroRowNotCanonical;
    }
    return .{
        .k = k,
        .index = index,
        .rows = rows.items,
        .rows_capacity = rows.capacity,
        .owned_rows = owned_rows,
        .total_bytes = page_count + rows.items.len * page_size / 8,
    };
}

fn deinitLayout(gpa: Allocator, layout: *Layout) void {
    for (layout.owned_rows.items) |row| gpa.free(row);
    layout.owned_rows.deinit(gpa);
    gpa.free(layout.index);
    gpa.free(layout.rows.ptr[0..layout.rows_capacity]);
}

fn verifyLayouts(layouts: *const [5]Layout, data: *const gen.Data) !void {
    var checked: u32 = 0;
    for (0..gen.code_point_count) |scalar| {
        if (!gen.Data.isValidScalar(@intCast(scalar))) {
            for (layouts) |layout| {
                if (layout.contains(@intCast(scalar))) return error.SurrogateBitSet;
            }
            continue;
        }
        checked += 1;
        for (layouts) |layout| {
            if (layout.rowId(@intCast(scalar)) >= layout.rows.len) return error.RowIndexOutOfBounds;
            if (layout.contains(@intCast(scalar)) != data.attention[scalar]) {
                return error.PageTruthMismatch;
            }
        }
    }
    if (checked != gen.valid_scalar_count) return error.ScalarDomainMismatch;
    for (layouts) |layout| {
        const page_size = @as(usize, 1) << @intCast(layout.k);
        if (gen.code_point_count % page_size != 0) return error.PageAlignmentMismatch;
        if (layout.index.len != gen.code_point_count / page_size) return error.PageCountMismatch;
        if (layout.rows[layout.rows.len - 1].len != layout.wordsPerRow()) {
            return error.HighestRowInvalid;
        }
    }
}

fn writeLayout(writer: *Io.Writer, layout: *const Layout) !void {
    const page_size = @as(usize, 1) << @intCast(layout.k);
    try writer.print(
        "// 2^{d} scalars/page; {d} pages, {d} unique rows, {d} bytes with u8 indices.\n" ++
            "pub const index_{d} = [_]u8{{\n",
        .{ layout.k, layout.index.len, layout.rows.len, layout.total_bytes, page_size },
    );
    for (layout.index, 0..) |row_id, page| {
        if (page % 16 == 0) try writer.writeAll("    ");
        try writer.print("{d}, ", .{row_id});
        if (page % 16 == 15) try writer.writeByte('\n');
    }
    if (layout.index.len % 16 != 0) try writer.writeByte('\n');
    try writer.print("}};\n\npub const rows_{d} = [_]u64{{\n", .{page_size});
    for (layout.rows) |row| {
        for (row) |word| try writer.print("    0x{X:0>16},\n", .{word});
    }
    try writer.print(
        "}};\n\npub const layout_{d}_unique_rows: usize = {d};\n\n",
        .{ page_size, layout.rows.len },
    );
}

test "nfc_generator_is_reproducible" {
    // Two independent parses and emissions must be byte-identical, including metadata.
    const inputs = pinnedInputs();
    var first = try gen.parse(std.testing.allocator, inputs);
    defer first.deinit();
    var second = try gen.parse(std.testing.allocator, inputs);
    defer second.deinit();
    const first_source = try render(std.testing.allocator, &first, inputs);
    defer std.testing.allocator.free(first_source);
    const second_source = try render(std.testing.allocator, &second, inputs);
    defer std.testing.allocator.free(second_source);
    try std.testing.expectEqualStrings(first_source, second_source);

    var corrupt = try std.testing.allocator.dupe(u8, inputs.unicode_data);
    defer std.testing.allocator.free(corrupt);
    corrupt[0] ^= 1;
    var mismatched = inputs;
    mismatched.unicode_data = corrupt;
    try std.testing.expectError(error.DigestMismatch, gen.verifyInputDigests(mismatched));
}

test "nfc_ucd_unlisted_scalars" {
    // Part 1 c1 membership is parsed from the original file, not inferred from
    // the stripped Zig vector representation. Every other assigned scalar is
    // required to be an NFC singleton through F, S, N1, and N2.
    const inputs = pinnedInputs();
    var data = try gen.parse(std.testing.allocator, inputs);
    defer data.deinit();
    const listed = try std.testing.allocator.alloc(bool, gen.code_point_count);
    defer std.testing.allocator.free(listed);
    @memset(listed, false);

    var in_part1 = false;
    var lines = std.mem.splitScalar(u8, inputs.normalization_test, '\n');
    while (lines.next()) |raw_line| {
        const content = if (std.mem.indexOfScalar(u8, raw_line, '#')) |comment|
            raw_line[0..comment]
        else
            raw_line;
        const line = std.mem.trim(u8, content, " \t\r");
        if (line.len == 0) continue;
        if (line[0] == '@') {
            in_part1 = std.mem.startsWith(u8, line, "@Part1");
            continue;
        }
        if (!in_part1) continue;
        const first_field = std.mem.sliceTo(line, ';');
        var scalars = std.mem.tokenizeAny(u8, first_field, " \t");
        while (scalars.next()) |text| {
            const scalar = try std.fmt.parseInt(u21, text, 16);
            if (gen.Data.isValidScalar(scalar)) listed[scalar] = true;
        }
    }

    var actual: ArrayList(u8) = .empty;
    defer actual.deinit(std.testing.allocator);
    var singleton_count: usize = 0;
    var attention_count: usize = 0;
    for (0..gen.code_point_count) |scalar| {
        if (!gen.Data.isValidScalar(@intCast(scalar))) continue;
        if (!data.assigned[scalar] or listed[scalar]) continue;
        singleton_count += 1;
        var encoded: [4]u8 = undefined;
        const length = try std.unicode.utf8Encode(@intCast(scalar), &encoded);
        const input = encoded[0..length];
        if (data.attention[scalar]) attention_count += 1;

        actual.clearRetainingCapacity();
        try nfc.nfc(std.testing.allocator, input, &actual);
        try std.testing.expectEqualStrings(input, actual.items);
        inline for (.{ regression.Filter.scalar, regression.Filter.n1, regression.Filter.n2 }) |filter| {
            actual.clearRetainingCapacity();
            try regression.normalizeFiltered(std.testing.allocator, input, filter, &actual);
            std.testing.expectEqualStrings(input, actual.items) catch |err| {
                std.debug.print("Unlisted singleton U+{X} failed under {s}.\n", .{
                    scalar, @tagName(filter),
                });
                return err;
            };
        }
    }
    try std.testing.expect(singleton_count > 100000);
    std.debug.print(
        "NFC17 unlisted assigned singletons: {d} (attention but unchanged: {d}).\n",
        .{ singleton_count, attention_count },
    );
}

test "nfc_safe_before_certificate" {
    // Re-check every clear scalar against full decomposition and reverse composition.
    var data = try gen.parse(std.testing.allocator, pinnedInputs());
    defer data.deinit();
    for (0..gen.code_point_count) |scalar| {
        if (!gen.Data.isValidScalar(@intCast(scalar))) continue;
        if (data.attention[scalar]) {
            try std.testing.expect(!data.safeBefore(@intCast(scalar)));
            continue;
        }
        const first = try data.firstDecomposedScalar(@intCast(scalar));
        const expected = data.combining_classes[first] == 0 and !data.second_operands[first];
        try std.testing.expectEqual(expected, data.safeBefore(@intCast(scalar)));
        if (!expected) try std.testing.expect(data.boundary_attention[scalar]);
    }
    std.debug.print(
        "Safe-before certificate: holds={} violations={d}.\n",
        .{ data.counts.safe_before_violations == 0, data.counts.safe_before_violations },
    );
}
