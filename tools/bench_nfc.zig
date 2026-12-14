// NFC variant runner and deterministic workload generator.
// Build from the repository root with Zig 0.17.1:
//   zig build-exe -OReleaseFast -mcpu=baseline --dep zztok \
//     --dep nfc_kernels -Mroot=tools/bench_nfc.zig \
//     -Mzztok=src/root.zig -Mnfc_kernels=.nfc_kernels_root.zig -lc \
//     -femit-bin=/tmp/bench_nfc
const std = @import("std");
const zztok = @import("zztok");
const nfc_kernels = @import("nfc_kernels");
const nfc_scan = nfc_kernels.scan;
const nfc_pages = nfc_kernels.pages;
const workloads = @import("nfc_manifest.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Sha256 = std.crypto.hash.sha2.Sha256;

const Variant = enum {
    R,
    R_no_identity,
    F,
    S,
    N1_scalar,
    N1_NEON,
    N1_SVE2,
    N1_AVX2,
    N1_AVX512,
    N2_64,
    N2_128,
    N2_256,
    N2_512,
    N2_1024,
    N2_direct,
    N3a,
    N3a_NEON,
    N3a_SVE2,
    N3a_AVX2,
    N3a_AVX512,
    N3b,
    N3b_NEON,
    N3b_SVE2,
    N3b_AVX2,
    N3b_AVX512,
    P,

    fn label(self: Variant) []const u8 {
        return switch (self) {
            .R => "R",
            .R_no_identity => "localized-R-variant",
            .F => "F",
            .S => "S",
            .N1_scalar => "N1(scalar)",
            .N1_NEON => "N1(NEON)",
            .N1_SVE2 => "N1(SVE2)",
            .N1_AVX2 => "N1(AVX2)",
            .N1_AVX512 => "N1(AVX512)",
            .N2_64 => "N2(page=64)",
            .N2_128 => "N2(page=128)",
            .N2_256 => "N2(page=256)",
            .N2_512 => "N2(page=512)",
            .N2_1024 => "N2(page=1024)",
            .N2_direct => "N2(direct-bitmap)",
            .N3a => "N3a",
            .N3a_NEON => "N3a(NEON)",
            .N3a_SVE2 => "N3a(SVE2)",
            .N3a_AVX2 => "N3a(AVX2)",
            .N3a_AVX512 => "N3a(AVX512)",
            .N3b => "N3b",
            .N3b_NEON => "N3b(NEON)",
            .N3b_SVE2 => "N3b(SVE2)",
            .N3b_AVX2 => "N3b(AVX2)",
            .N3b_AVX512 => "N3b(AVX512)",
            .P => "P",
        };
    }

    fn resolvedBackend(self: Variant) []const u8 {
        return switch (self) {
            .R => "production-localized-scalar",
            .R_no_identity => "production-R-no-identity-no-islands",
            .F => "pending:forced-full-NFC-on-every-independent-input",
            .S => "pending:independent-scalar-attention-exact-repair",
            .N1_scalar => "nfc_scan.scalar_nibble+production-R-unfused-prefilter",
            .N1_NEON => "nfc_scan.neon+production-R-unfused-prefilter",
            .N1_SVE2 => "nfc_scan.sve2+production-R-unfused-prefilter",
            .N1_AVX2 => "nfc_scan.avx2+production-R-unfused-prefilter",
            .N1_AVX512 => "nfc_scan.avx512+production-R-unfused-prefilter",
            .N2_64 => "nfc_scan.scalar_nibble+nfc_pages.k6+production-R-unfused-prefilter",
            .N2_128 => "nfc_scan.scalar_nibble+nfc_pages.k7+production-R-unfused-prefilter",
            .N2_256 => "nfc_scan.scalar_nibble+nfc_pages.k8+production-R-unfused-prefilter",
            .N2_512 => "nfc_scan.scalar_nibble+nfc_pages.k9+production-R-unfused-prefilter",
            .N2_1024 => "nfc_scan.scalar_nibble+nfc_pages.k10+production-R-unfused-prefilter",
            .N2_direct => "nfc_scan.scalar_nibble+nfc_pages.direct+production-R-unfused-prefilter",
            .N3a => "pending:nfc_scan.scalar+nfc_repair.replay",
            .N3a_NEON => "pending:nfc_scan.neon+nfc_repair.replay",
            .N3a_SVE2 => "pending:nfc_scan.sve2+nfc_repair.replay",
            .N3a_AVX2 => "pending:nfc_scan.avx2+nfc_repair.replay",
            .N3a_AVX512 => "pending:nfc_scan.avx512+nfc_repair.replay",
            .N3b => "pending:nfc_scan.scalar+nfc_repair.localized",
            .N3b_NEON => "pending:nfc_scan.neon+nfc_repair.localized",
            .N3b_SVE2 => "pending:nfc_scan.sve2+nfc_repair.localized",
            .N3b_AVX2 => "pending:nfc_scan.avx2+nfc_repair.localized",
            .N3b_AVX512 => "pending:nfc_scan.avx512+nfc_repair.localized",
            .P => "pre-normalized-production-scalar-diagnostic",
        };
    }

    fn available(self: Variant) bool {
        return switch (self) {
            .R, .R_no_identity, .P,
            .N1_scalar, .N1_NEON, .N1_SVE2, .N1_AVX2, .N1_AVX512,
            .N2_64, .N2_128, .N2_256, .N2_512, .N2_1024, .N2_direct,
            => true,
            .F, .S, .N3a, .N3a_NEON, .N3a_SVE2, .N3a_AVX2, .N3a_AVX512,
            .N3b, .N3b_NEON, .N3b_SVE2, .N3b_AVX2, .N3b_AVX512,
            => false,
        };
    }

    fn pendingReason(self: Variant) []const u8 {
        const x86 = switch (self) {
            .N1_AVX2, .N1_AVX512,
            .N3a_AVX2, .N3a_AVX512,
            .N3b_AVX2, .N3b_AVX512,
            => true,
            else => false,
        };
        if (x86 and @import("builtin").target.cpu.arch != .x86_64) {
            return "not_qualified_on_non_x86_host";
        }
        return switch (self) {
            .F => "true_forced_full_NFC_requires_a_production_stage_hook",
            .S => "independent_scalar_control_not_linked",
            else => "variant_not_linked_in_this_checkout",
        };
    }
};

const Command = enum {
    manifest,
    synthetic,
    run,
    variants,
    vector_length,
    help,
};

const Options = struct {
    command: Command = .help,
    variant: Variant = .R,
    output_path: []const u8 = "/tmp/zztok-bench-runs/nfc-results.jsonl",
    manifest_path: []const u8 = "/tmp/zztok-bench-runs/nfc-manifest.jsonl",
    warmup_manifest_path: ?[]const u8 = null,
    model_path: []const u8 = "models/qwen35-4b/tokenizer.json",
    ucd_manifest_path: []const u8 = "tools/unicode-data/MANIFEST.sha256",
    revision: []const u8 = "unknown",
    corpus_filter: ?[]const u8 = null,
    size_class_filter: ?[]const u8 = null,
    split_filter: []const u8 = "held-out",
    seed: u64 = workloads.default_seed,
    windows_per_class: usize = 4,
    complete_documents_per_split: usize = 4,
    synthetic_bytes: usize = 64 * 1024,
    series_filter: ?u8 = null,
    cache_capacity: usize = 0,
    inner_reps: usize = 1,
    warmup_reps: usize = 1,
    warmup_limit: usize = 4,
    record_limit: ?usize = null,
    trial_pair: u32 = 0,
    expected_cpu: ?usize = null,
    cpu_label: []const u8 = "unlabeled",
    cpu_midr: []const u8 = "unknown",
    vector_bytes_override: ?usize = null,
    cache_policy: []const u8 = "unknown",
    frequency_policy: []const u8 = "unknown",
    binary_digest: []const u8 = "unknown",
    build_role: []const u8 = "variant",
    diagnostic: bool = false,
};

const Environment = struct {
    variant: Variant,
    expected_cpu: ?usize,
    cpu_label: []const u8,
    cpu_midr: []const u8,
    vector_bytes: ?usize,
    cache_policy: []const u8,
    frequency_policy: []const u8,
    binary_digest: []const u8,
    build_role: []const u8,
    revision: []const u8,
    diagnostic: bool,
};

const RunContext = struct {
    options: Options,
    variant: Variant,
    revision: []const u8,
    fixture_digest: [64]u8,
    manifest_digest: [64]u8,
    ucd_digest: [64]u8,
    binary_digest: []const u8,
    build_role: []const u8,
    cpu_label: []const u8,
    cpu_midr: []const u8,
    expected_cpu: ?usize,
    vector_bytes: ?usize,
    cache_policy: []const u8,
    frequency_policy: []const u8,
};

const DispatchEvidence = struct {
    candidates: ?usize = null,
    attention: ?usize = null,
};

const N2Prefilter = struct {
    kernel: nfc_scan.Kernel,
    layout: nfc_pages.Layout,
};

const Prefilter = union(enum) {
    none,
    n1: nfc_scan.Kernel,
    n2: N2Prefilter,

    fn init(variant: Variant) !Prefilter {
        return switch (variant) {
            .R, .R_no_identity, .P => .none,
            .N1_scalar, .N1_NEON, .N1_SVE2, .N1_AVX2, .N1_AVX512 => .{
                .n1 = try nfc_scan.kernelForBackend(try n1Backend(variant)),
            },
            .N2_64, .N2_128, .N2_256, .N2_512, .N2_1024, .N2_direct => .{
                .n2 = .{
                    .kernel = try nfc_scan.kernelForBackend(.scalar_nibble),
                    .layout = n2Layout(variant),
                },
            },
            else => unreachable,
        };
    }

    fn scanOnly(self: @This(), input: []const u8) void {
        switch (self) {
            .none => {},
            .n1 => |kernel| {
                var iterator = nfc_scan.Iterator.initKernel(input, 0, kernel);
                var last_candidate = iterateCandidates(&iterator, null);
                std.mem.doNotOptimizeAway(&last_candidate);
            },
            .n2 => |configuration| {
                var iterator = nfc_scan.Iterator.initKernel(input, 0, configuration.kernel);
                var last_candidate = iterateCandidates(&iterator, configuration.layout);
                std.mem.doNotOptimizeAway(&last_candidate);
            },
        }
    }

    fn verify(self: @This(), input: []const u8) !DispatchEvidence {
        switch (self) {
            .none => return .{},
            .n1 => |kernel| {
                var selected = nfc_scan.Iterator.initKernel(input, 0, kernel);
                var reference = try nfc_scan.Iterator.initBackend(input, 0, .scalar_lookup);
                return verifyDispatch(&selected, &reference, null);
            },
            .n2 => |configuration| {
                var selected = nfc_scan.Iterator.initKernel(input, 0, configuration.kernel);
                var reference = try nfc_scan.Iterator.initBackend(input, 0, .scalar_lookup);
                return verifyDispatch(&selected, &reference, configuration.layout);
            },
        }
    }
};

fn n1Backend(variant: Variant) !nfc_scan.Backend {
    return switch (variant) {
        .N1_scalar, .N2_64, .N2_128, .N2_256, .N2_512, .N2_1024, .N2_direct => .scalar_nibble,
        .N1_NEON => .neon,
        .N1_SVE2 => .sve2,
        .N1_AVX2 => .avx2,
        .N1_AVX512 => .avx512,
        else => error.InvalidNfcVariant,
    };
}

fn n2Layout(variant: Variant) nfc_pages.Layout {
    return switch (variant) {
        .N2_64 => .{ .page64 = nfc_pages.table_64 },
        .N2_128 => .{ .page128 = nfc_pages.table_128 },
        .N2_256 => .{ .page256 = nfc_pages.table_256 },
        .N2_512 => .{ .page512 = nfc_pages.table_512 },
        .N2_1024 => .{ .page1024 = nfc_pages.table_1024 },
        .N2_direct => .{ .direct = nfc_pages.direct_table },
        else => unreachable,
    };
}

fn iterateCandidates(iterator: *nfc_scan.Iterator, layout: ?nfc_pages.Layout) ?usize {
    var last_candidate: ?usize = null;
    while (iterator.next()) |offset| {
        last_candidate = offset;
        if (layout) |selected_layout| {
            const scalar = nfc_pages.decodeAt(iterator.input, offset) catch unreachable;
            const attention = selected_layout.contains(scalar);
            std.mem.doNotOptimizeAway(attention);
        }
    }
    return last_candidate;
}

fn verifyDispatch(
    selected: *nfc_scan.Iterator,
    reference: *nfc_scan.Iterator,
    layout: ?nfc_pages.Layout,
) !DispatchEvidence {
    var candidate_count: usize = 0;
    var attention_count: usize = 0;
    while (true) {
        const selected_offset = selected.next();
        const reference_offset = reference.next();
        if (selected_offset == null or reference_offset == null) {
            if (selected_offset != reference_offset) return error.DispatchMismatch;
            break;
        }
        if (selected_offset.? != reference_offset.?) return error.DispatchMismatch;
        if (layout) |selected_layout| {
            const scalar = try nfc_pages.decodeAt(selected.input, selected_offset.?);
            const attention = selected_layout.contains(scalar);
            if (attention != nfc_pages.direct_table.contains(scalar)) return error.DispatchMismatch;
            if (attention) attention_count += 1;
        }
        candidate_count += 1;
    }
    return .{
        .candidates = candidate_count,
        .attention = if (layout == null) null else attention_count,
    };
}

const Verification = struct {
    expected_ids: []u32,
    timed_input: []u8,
    normalized_bytes_identical: ?bool,
    dispatch: DispatchEvidence = .{},

    fn deinit(self: *Verification, gpa: Allocator) void {
        gpa.free(self.expected_ids);
        gpa.free(self.timed_input);
    }
};

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("bench_nfc: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn run(init: std.process.Init) !void {
    const environment = try resolveEnvironment(init);
    const options = try parseOptions(init, environment);
    switch (options.command) {
        .help => try writeHelp(init.io),
        .variants => try writeVariants(init.io),
        .vector_length => try writeVectorLength(init.io),
        .manifest => try workloads.generateNatural(init.gpa, init.io, options.output_path, .{
            .seed = options.seed,
            .windows_per_class = options.windows_per_class,
            .complete_documents_per_split = options.complete_documents_per_split,
            .corpus_filter = options.corpus_filter,
        }),
        .synthetic => try workloads.generateSynthetic(init.gpa, init.io, options.output_path, .{
            .seed = options.seed,
            .byte_count = options.synthetic_bytes,
            .series_filter = options.series_filter,
        }),
        .run => try runTrials(init.gpa, init.io, options),
    }
}

fn resolveEnvironment(init: std.process.Init) !Environment {
    const map = init.environ_map;
    const variant_text = map.get("ZZTOK_NFC_VARIANT") orelse "R";
    return .{
        .variant = try parseVariant(variant_text),
        .expected_cpu = if (map.get("ZZTOK_NFC_CPU")) |value|
            try std.fmt.parseInt(usize, value, 10)
        else
            null,
        .cpu_label = map.get("ZZTOK_NFC_CPU_LABEL") orelse "unlabeled",
        .cpu_midr = map.get("ZZTOK_NFC_MIDR") orelse "unknown",
        .vector_bytes = if (map.get("ZZTOK_NFC_VECTOR_BYTES")) |value|
            try std.fmt.parseInt(usize, value, 10)
        else
            null,
        .cache_policy = map.get("ZZTOK_NFC_CACHE_TOPOLOGY") orelse "unknown",
        .frequency_policy = map.get("ZZTOK_NFC_FREQUENCY_POLICY") orelse "unknown",
        .binary_digest = map.get("ZZTOK_NFC_BINARY_DIGEST") orelse "unknown",
        .build_role = map.get("ZZTOK_NFC_BUILD_ROLE") orelse "variant",
        .revision = map.get("ZZTOK_NFC_REVISION") orelse "unknown",
        .diagnostic = if (map.get("ZZTOK_NFC_DIAGNOSTIC")) |value|
            std.mem.eql(u8, value, "1")
        else
            false,
    };
}

fn parseVariant(text: []const u8) !Variant {
    const Pair = struct { name: []const u8, variant: Variant };
    const pairs = [_]Pair{
        .{ .name = "R", .variant = .R },
        .{ .name = "R_QUICK_FULL", .variant = .R_no_identity },
        .{ .name = "LOCALIZED_R_VARIANT", .variant = .R_no_identity },
        .{ .name = "F", .variant = .F },
        .{ .name = "S", .variant = .S },
        .{ .name = "N1_SCALAR", .variant = .N1_scalar },
        .{ .name = "N1(scalar)", .variant = .N1_scalar },
        .{ .name = "N1_NEON", .variant = .N1_NEON },
        .{ .name = "N1(NEON)", .variant = .N1_NEON },
        .{ .name = "N1_SVE2", .variant = .N1_SVE2 },
        .{ .name = "N1(SVE2)", .variant = .N1_SVE2 },
        .{ .name = "N1_AVX2", .variant = .N1_AVX2 },
        .{ .name = "N1(AVX2)", .variant = .N1_AVX2 },
        .{ .name = "N1_AVX512", .variant = .N1_AVX512 },
        .{ .name = "N1(AVX512)", .variant = .N1_AVX512 },
        .{ .name = "N2_64", .variant = .N2_64 },
        .{ .name = "N2_128", .variant = .N2_128 },
        .{ .name = "N2_256", .variant = .N2_256 },
        .{ .name = "N2_512", .variant = .N2_512 },
        .{ .name = "N2_1024", .variant = .N2_1024 },
        .{ .name = "N2_DIRECT", .variant = .N2_direct },
        .{ .name = "N3A", .variant = .N3a },
        .{ .name = "N3a", .variant = .N3a },
        .{ .name = "N3A_SCALAR", .variant = .N3a },
        .{ .name = "N3A_NEON", .variant = .N3a_NEON },
        .{ .name = "N3A_SVE2", .variant = .N3a_SVE2 },
        .{ .name = "N3A_AVX2", .variant = .N3a_AVX2 },
        .{ .name = "N3A_AVX512", .variant = .N3a_AVX512 },
        .{ .name = "N3B", .variant = .N3b },
        .{ .name = "N3b", .variant = .N3b },
        .{ .name = "N3B_SCALAR", .variant = .N3b },
        .{ .name = "N3B_NEON", .variant = .N3b_NEON },
        .{ .name = "N3B_SVE2", .variant = .N3b_SVE2 },
        .{ .name = "N3B_AVX2", .variant = .N3b_AVX2 },
        .{ .name = "N3B_AVX512", .variant = .N3b_AVX512 },
        .{ .name = "P", .variant = .P },
    };
    inline for (pairs) |pair| {
        if (std.mem.eql(u8, text, pair.name)) return pair.variant;
    }
    return error.UnsupportedNfcVariant;
}

fn parseOptions(init: std.process.Init, environment: Environment) !Options {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var options: Options = .{
        .variant = environment.variant,
        .revision = environment.revision,
        .expected_cpu = environment.expected_cpu,
        .cpu_label = environment.cpu_label,
        .cpu_midr = environment.cpu_midr,
        .vector_bytes_override = environment.vector_bytes,
        .cache_policy = environment.cache_policy,
        .frequency_policy = environment.frequency_policy,
        .binary_digest = environment.binary_digest,
        .build_role = environment.build_role,
        .diagnostic = environment.diagnostic,
    };
    if (args.len < 2) return options;
    if (std.mem.eql(u8, args[1], "manifest")) {
        options.command = .manifest;
    } else if (std.mem.eql(u8, args[1], "synthetic")) {
        options.command = .synthetic;
    } else if (std.mem.eql(u8, args[1], "run")) {
        options.command = .run;
    } else if (std.mem.eql(u8, args[1], "variants")) {
        options.command = .variants;
    } else if (std.mem.eql(u8, args[1], "vector-length")) {
        options.command = .vector_length;
    } else if (std.mem.eql(u8, args[1], "help") or std.mem.eql(u8, args[1], "--help")) {
        options.command = .help;
    } else {
        return error.InvalidArguments;
    }
    var index: usize = 2;
    while (index < args.len) {
        const argument = args[index];
        if (std.mem.eql(u8, argument, "--output")) {
            options.output_path = try argumentValue(args, &index);
        } else if (std.mem.eql(u8, argument, "--manifest")) {
            options.manifest_path = try argumentValue(args, &index);
        } else if (std.mem.eql(u8, argument, "--warmup-manifest")) {
            options.warmup_manifest_path = try argumentValue(args, &index);
        } else if (std.mem.eql(u8, argument, "--model")) {
            options.model_path = try argumentValue(args, &index);
        } else if (std.mem.eql(u8, argument, "--ucd-manifest")) {
            options.ucd_manifest_path = try argumentValue(args, &index);
        } else if (std.mem.eql(u8, argument, "--revision")) {
            options.revision = try argumentValue(args, &index);
        } else if (std.mem.eql(u8, argument, "--corpus")) {
            options.corpus_filter = try argumentValue(args, &index);
        } else if (std.mem.eql(u8, argument, "--size-class")) {
            options.size_class_filter = try argumentValue(args, &index);
        } else if (std.mem.eql(u8, argument, "--split")) {
            options.split_filter = try argumentValue(args, &index);
        } else if (std.mem.eql(u8, argument, "--seed")) {
            options.seed = try parseNumber(u64, args, &index);
        } else if (std.mem.eql(u8, argument, "--windows")) {
            options.windows_per_class = try parseNumber(usize, args, &index);
        } else if (std.mem.eql(u8, argument, "--complete-documents")) {
            options.complete_documents_per_split = try parseNumber(usize, args, &index);
        } else if (std.mem.eql(u8, argument, "--bytes")) {
            options.synthetic_bytes = try parseNumber(usize, args, &index);
        } else if (std.mem.eql(u8, argument, "--series")) {
            options.series_filter = try parseNumber(u8, args, &index);
        } else if (std.mem.eql(u8, argument, "--cache")) {
            options.cache_capacity = try parseNumber(usize, args, &index);
        } else if (std.mem.eql(u8, argument, "--reps")) {
            options.inner_reps = try parseNumber(usize, args, &index);
        } else if (std.mem.eql(u8, argument, "--warmup-reps")) {
            options.warmup_reps = try parseNumber(usize, args, &index);
        } else if (std.mem.eql(u8, argument, "--warmup-limit")) {
            options.warmup_limit = try parseNumber(usize, args, &index);
        } else if (std.mem.eql(u8, argument, "--limit")) {
            options.record_limit = try parseNumber(usize, args, &index);
        } else if (std.mem.eql(u8, argument, "--trial-pair")) {
            options.trial_pair = try parseNumber(u32, args, &index);
        } else if (std.mem.eql(u8, argument, "--diagnostic")) {
            options.diagnostic = true;
            index += 1;
        } else if (std.mem.eql(u8, argument, "--help")) {
            options.command = .help;
            index += 1;
        } else {
            return error.InvalidArguments;
        }
    }
    if (options.inner_reps == 0 or options.warmup_reps == 0) return error.InvalidArguments;
    if (options.series_filter) |series| {
        if (series < 1 or series > 5) return error.InvalidArguments;
    }
    return options;
}

fn argumentValue(args: []const []const u8, index: *usize) ![]const u8 {
    if (index.* + 1 >= args.len) return error.InvalidArguments;
    const value = args[index.* + 1];
    index.* += 2;
    return value;
}

fn parseNumber(comptime T: type, args: []const []const u8, index: *usize) !T {
    const text = try argumentValue(args, index);
    return std.fmt.parseInt(T, text, 10) catch return error.InvalidArguments;
}

fn runTrials(gpa: Allocator, io: std.Io, options: Options) !void {
    var manifest_contents: []u8 = undefined;
    const manifest_digest = try digestFile(
        gpa,
        io,
        options.manifest_path,
        1024 * 1024 * 1024,
        &manifest_contents,
    );
    defer gpa.free(manifest_contents);
    var model_source: []u8 = undefined;
    const fixture_digest = try digestFile(
        gpa,
        io,
        options.model_path,
        32 * 1024 * 1024,
        &model_source,
    );
    defer gpa.free(model_source);
    const ucd_digest = try digestFile(gpa, io, options.ucd_manifest_path, 4096, null);
    const context = RunContext{
        .options = options,
        .variant = options.variant,
        .revision = options.revision,
        .fixture_digest = fixture_digest,
        .manifest_digest = manifest_digest,
        .ucd_digest = ucd_digest,
        .binary_digest = options.binary_digest,
        .build_role = options.build_role,
        .cpu_label = options.cpu_label,
        .cpu_midr = options.cpu_midr,
        .expected_cpu = options.expected_cpu,
        .vector_bytes = options.vector_bytes_override orelse variantVectorBytes(options.variant),
        .cache_policy = options.cache_policy,
        .frequency_policy = options.frequency_policy,
    };
    std.debug.print(
        "bench_nfc variant={s} resolved_backend={s} trial_pair={d} diagnostic={}\n",
        .{ options.variant.label(), options.variant.resolvedBackend(), options.trial_pair, options.diagnostic },
    );
    if (!options.variant.available()) {
        try emitPendingRecords(gpa, io, context, manifest_contents, options.variant.pendingReason());
        return;
    }
    const prefilter = Prefilter.init(options.variant) catch |err| {
        if (err == error.UnsupportedIsa) {
            try emitPendingRecords(gpa, io, context, manifest_contents, "isa_not_compiled_or_supported");
            return;
        }
        return err;
    };

    const model = try zztok.compile.compileFromJson(gpa, model_source);
    defer model.deinit();
    var timed_worker = try initWorker(model, options, options.variant);
    defer timed_worker.deinit();
    var verification_worker = try initWorker(model, options, options.variant);
    defer verification_worker.deinit();
    var reference_worker = try initWorker(model, options, .R);
    defer reference_worker.deinit();
    var full_worker = try initWorker(model, options, .R_no_identity);
    defer full_worker.deinit();

    var warmup_contents: []u8 = undefined;
    const warmup_path = options.warmup_manifest_path orelse options.manifest_path;
    const warmup_digest = try digestFile(
        gpa,
        io,
        warmup_path,
        1024 * 1024 * 1024,
        &warmup_contents,
    );
    defer gpa.free(warmup_contents);
    try warmTimedWorker(gpa, io, options, options.variant, &prefilter, &timed_worker, warmup_contents);
    if (options.diagnostic) {
        try emitDiagnosticRecords(
            gpa,
            io,
            context,
            manifest_contents,
            warmup_digest,
            &timed_worker,
            &verification_worker,
            &reference_worker,
            &full_worker,
            &prefilter,
        );
        return;
    }

    var emitted: usize = 0;
    var lines = std.mem.splitScalar(u8, manifest_contents, '\n');
    while (lines.next()) |line| {
        if (!isSliceLine(line)) continue;
        var parsed = try std.json.parseFromSlice(
            workloads.ManifestRecord,
            gpa,
            line,
            .{ .ignore_unknown_fields = true },
        );
        defer parsed.deinit();
        const record = parsed.value;
        if (!selectedRecord(record, options)) continue;
        if (options.record_limit) |limit| {
            if (emitted >= limit) break;
        }
        const raw_input = try workloads.decodeHex(gpa, record.original_bytes_hex);
        defer gpa.free(raw_input);
        var verification = try verifyWorkload(
            gpa,
            options.variant,
            raw_input,
            &verification_worker,
            &reference_worker,
            &full_worker,
            &prefilter,
        );
        defer verification.deinit(gpa);
        const output = try gpa.alloc(u32, verification.timed_input.len * 2 + 64);
        defer gpa.free(output);
        const cpu_start = currentCpu();
        var elapsed_ns: u64 = 0;
        var first_elapsed_ns: u64 = 0;
        var output_ids: usize = 0;
        var rep_index: usize = 0;
        while (rep_index < options.inner_reps) : (rep_index += 1) {
            timed_worker.reset();
            const started = std.Io.Clock.awake.now(io).nanoseconds;
            prefilter.scanOnly(verification.timed_input);
            const id_count = try encodeOnce(&timed_worker, verification.timed_input, output);
            const ended = std.Io.Clock.awake.now(io).nanoseconds;
            if (ended <= started) return error.ClockUnavailable;
            const rep_elapsed: u64 = @intCast(ended - started);
            if (rep_index == 0) first_elapsed_ns = rep_elapsed;
            elapsed_ns += rep_elapsed;
            if (id_count != verification.expected_ids.len) return error.ParityMismatch;
            if (!std.mem.eql(u32, output[0..id_count], verification.expected_ids)) {
                return error.ParityMismatch;
            }
            output_ids += id_count;
        }
        const cpu_end = currentCpu();
        const cpu_valid = cpuValid(context.expected_cpu, cpu_start, cpu_end);
        try emitTrialRecord(
            gpa,
            io,
            context,
            record,
            warmup_digest,
            verification.timed_input.len * options.inner_reps,
            raw_input.len * options.inner_reps,
            output_ids,
            elapsed_ns,
            first_elapsed_ns,
            verification.normalized_bytes_identical,
            verification.dispatch,
            cpu_start,
            cpu_end,
            if (cpu_valid) null else "cpu_affinity_mismatch",
        );
        emitted += 1;
    }
    if (emitted == 0) return error.NoMatchingWorkload;
}

fn hasUnfusedPrefilter(variant: Variant) bool {
    return switch (variant) {
        .N1_scalar, .N1_NEON, .N1_SVE2, .N1_AVX2, .N1_AVX512,
        .N2_64, .N2_128, .N2_256, .N2_512, .N2_1024, .N2_direct,
        => true,
        else => false,
    };
}

fn isShortSizeClass(size_class: []const u8) bool {
    return std.mem.eql(u8, size_class, "16-128B") or std.mem.eql(u8, size_class, "512B");
}

fn isSliceLine(line: []const u8) bool {
    return std.mem.startsWith(u8, line, "{\"record_type\":\"slice\"");
}

fn warmTimedWorker(
    gpa: Allocator,
    io: std.Io,
    options: Options,
    variant: Variant,
    prefilter: *const Prefilter,
    worker: *zztok.Worker,
    warmup_contents: []const u8,
) !void {
    _ = io;
    var warmed: usize = 0;
    var lines = std.mem.splitScalar(u8, warmup_contents, '\n');
    while (lines.next()) |line| {
        if (!isSliceLine(line)) continue;
        var parsed = try std.json.parseFromSlice(
            workloads.ManifestRecord,
            gpa,
            line,
            .{ .ignore_unknown_fields = true },
        );
        defer parsed.deinit();
        const record = parsed.value;
        if (!std.mem.eql(u8, record.split, "warmup")) continue;
        if (options.warmup_manifest_path == null) {
            if (options.corpus_filter) |corpus| {
                if (!std.mem.eql(u8, corpus, record.corpus)) continue;
            }
        }
        if (warmed >= options.warmup_limit) break;
        const raw_input = try workloads.decodeHex(gpa, record.original_bytes_hex);
        defer gpa.free(raw_input);
        var timed_input = try timedInputCopy(gpa, variant, raw_input);
        defer timed_input.deinit(gpa);
        const output = try gpa.alloc(u32, timed_input.items.len * 2 + 64);
        defer gpa.free(output);
        for (0..options.warmup_reps) |_| {
            worker.reset();
            prefilter.scanOnly(timed_input.items);
            _ = try encodeOnce(worker, timed_input.items, output);
        }
        warmed += 1;
    }
    if (warmed == 0) return error.NoDisjointWarmupWorkload;
}

fn timedInputCopy(gpa: Allocator, variant: Variant, raw_input: []const u8) !ArrayList(u8) {
    var result: ArrayList(u8) = .empty;
    errdefer result.deinit(gpa);
    if (variant == .P) {
        try zztok.nfc.nfc(gpa, raw_input, &result);
        var idempotence_check: ArrayList(u8) = .empty;
        defer idempotence_check.deinit(gpa);
        try zztok.nfc.nfc(gpa, result.items, &idempotence_check);
        if (!std.mem.eql(u8, result.items, idempotence_check.items)) {
            return error.PreNormalizedTwinMismatch;
        }
    } else {
        try result.appendSlice(gpa, raw_input);
    }
    return result;
}

fn encodeVerified(
    gpa: Allocator,
    worker: *zztok.Worker,
    input: []const u8,
) ![]u32 {
    var capacity = input.len * 2 + 64;
    var attempt: usize = 0;
    while (attempt < 2) : (attempt += 1) {
        worker.reset();
        const output = try gpa.alloc(u32, capacity);
        switch (try worker.encodeSlice(input, output)) {
            .ok => |count| {
                const result = try gpa.dupe(u32, output[0..count]);
                gpa.free(output);
                return result;
            },
            .space_left => |required| {
                gpa.free(output);
                capacity = required + 64;
            },
        }
    }
    return error.OutputTooSmall;
}

fn verifyWorkload(
    gpa: Allocator,
    variant: Variant,
    raw_input: []const u8,
    verification_worker: *zztok.Worker,
    reference_worker: *zztok.Worker,
    full_worker: *zztok.Worker,
    prefilter: *const Prefilter,
) !Verification {
    const dispatch = try prefilter.verify(raw_input);
    const reference_ids = try encodeVerified(gpa, reference_worker, raw_input);
    errdefer gpa.free(reference_ids);
    const full_ids = try encodeVerified(gpa, full_worker, raw_input);
    defer gpa.free(full_ids);
    if (!std.mem.eql(u32, reference_ids, full_ids)) return error.BaselineParityMismatch;
    var timed_input = try timedInputCopy(gpa, variant, raw_input);
    errdefer timed_input.deinit(gpa);
    const candidate_ids = try encodeVerified(gpa, verification_worker, timed_input.items);
    defer gpa.free(candidate_ids);
    if (!std.mem.eql(u32, reference_ids, candidate_ids)) return error.ParityMismatch;
    var normalized_bytes_identical: ?bool = null;
    if (variant == .P) {
        var full_normalized: ArrayList(u8) = .empty;
        defer full_normalized.deinit(gpa);
        try zztok.nfc.nfc(gpa, raw_input, &full_normalized);
        if (!std.mem.eql(u8, full_normalized.items, timed_input.items)) {
            return error.PreNormalizedTwinMismatch;
        }
        normalized_bytes_identical = true;
    }
    return .{
        .expected_ids = reference_ids,
        .timed_input = try timed_input.toOwnedSlice(gpa),
        .normalized_bytes_identical = normalized_bytes_identical,
        .dispatch = dispatch,
    };
}

fn emitPendingRecords(
    gpa: Allocator,
    io: std.Io,
    context: RunContext,
    manifest_contents: []const u8,
    reason: []const u8,
) !void {
    var emitted: usize = 0;
    var lines = std.mem.splitScalar(u8, manifest_contents, '\n');
    while (lines.next()) |line| {
        if (!isSliceLine(line)) continue;
        var parsed = try std.json.parseFromSlice(
            workloads.ManifestRecord,
            gpa,
            line,
            .{ .ignore_unknown_fields = true },
        );
        defer parsed.deinit();
        if (!selectedRecord(parsed.value, context.options)) continue;
        if (context.options.record_limit) |limit| {
            if (emitted >= limit) break;
        }
        try emitPendingRecord(gpa, io, context, parsed.value, reason);
        emitted += 1;
    }
    if (emitted == 0) return error.NoMatchingWorkload;
}

fn emitTrialRecord(
    gpa: Allocator,
    io: std.Io,
    context: RunContext,
    record: workloads.ManifestRecord,
    warmup_digest: [64]u8,
    raw_bytes: usize,
    source_raw_bytes: usize,
    output_ids: usize,
    elapsed_ns: u64,
    first_elapsed_ns: u64,
    normalized_bytes_identical: ?bool,
    dispatch: DispatchEvidence,
    cpu_start: ?usize,
    cpu_end: ?usize,
    exclusion_reason: ?[]const u8,
) !void {
    const seconds = @as(f64, @floatFromInt(elapsed_ns)) / std.time.ns_per_s;
    const mbps = @as(f64, @floatFromInt(raw_bytes)) / seconds / 1e6;
    const million_ids = @as(f64, @floatFromInt(output_ids)) / seconds / 1e6;
    const ns_per_byte = @as(f64, @floatFromInt(elapsed_ns)) / @as(f64, @floatFromInt(raw_bytes));
    var line: ArrayList(u8) = .empty;
    defer line.deinit(gpa);
    try appendRecordPrefix(gpa, &line, context, record, "trial", warmup_digest);
    try line.print(
        gpa,
        ",\"status\":\"{s}\",\"raw_bytes\":{d},\"source_raw_bytes\":{d}," ++
            "\"output_ids\":{d},\"elapsed_ns\":{d},\"first_elapsed_ns\":{d}," ++
            "\"request_count\":{d},\"independent_requests\":1,\"inner_reps\":{d}," ++
            "\"mbps\":{d:.9},\"million_ids_per_s\":{d:.9},\"ns_per_byte\":{d:.9}," ++
            "\"cycles_per_byte\":null,\"instructions_per_byte\":null," ++
            "\"branch_misses_per_kib\":null,\"cache_misses_per_kib\":null," ++
            "\"replayed_bytes\":null,\"exact_nfc_bytes\":null,\"parity\":\"pass\"," ++
            "\"parity_controls\":\"R+localized-R-variant\"," ++
            "\"dispatch_verified\":{s},\"dispatch_candidates\":{?d},\"dispatch_attention\":{?d}," ++
            "\"integration\":\"{s}\",\"normalized_bytes_identical\":{s}," ++
            "\"cpu_start\":{?d},\"cpu_end\":{?d}," ++
            "\"short_gate\":\"{s}\",\"ranking\":\"{s}\",\"fallback_reason\":{s}," ++
            "\"exclusion_reason\":",
        .{
            if (exclusion_reason == null) "ok" else "invalid",
            raw_bytes,
            source_raw_bytes,
            output_ids,
            elapsed_ns,
            first_elapsed_ns,
            context.options.inner_reps,
            context.options.inner_reps,
            mbps,
            million_ids,
            ns_per_byte,
            if (dispatch.candidates == null) "null" else "true",
            dispatch.candidates,
            dispatch.attention,
            if (hasUnfusedPrefilter(context.variant)) "unfused-prefilter" else "production",
            if (normalized_bytes_identical) |identical| if (identical) "true" else "false" else "null",
            cpu_start,
            cpu_end,
            if (isShortSizeClass(record.size_class)) "preliminary" else "not-short",
            if (context.variant == .P or hasUnfusedPrefilter(context.variant)) "diagnostic-only" else "raw-input",
            if (hasUnfusedPrefilter(context.variant)) "\"unfused-prefilter-not-a-bypass\"" else "null",
        },
    );
    try appendOptionalJsonString(gpa, &line, exclusion_reason);
    try line.appendSlice(gpa, "}\n");
    try std.Io.File.stdout().writeStreamingAll(io, line.items);
}

fn emitPendingRecord(
    gpa: Allocator,
    io: std.Io,
    context: RunContext,
    record: workloads.ManifestRecord,
    reason: []const u8,
) !void {
    var line: ArrayList(u8) = .empty;
    defer line.deinit(gpa);
    try appendRecordPrefix(gpa, &line, context, record, "trial", null);
    try line.print(
        gpa,
        ",\"status\":\"pending\",\"raw_bytes\":null,\"source_raw_bytes\":null," ++
            "\"output_ids\":null,\"elapsed_ns\":null,\"first_elapsed_ns\":null," ++
            "\"request_count\":0,\"independent_requests\":0,\"inner_reps\":0," ++
            "\"mbps\":null,\"million_ids_per_s\":null,\"ns_per_byte\":null," ++
            "\"cycles_per_byte\":null,\"instructions_per_byte\":null," ++
            "\"branch_misses_per_kib\":null,\"cache_misses_per_kib\":null," ++
            "\"replayed_bytes\":null,\"exact_nfc_bytes\":null,\"parity\":null," ++
            "\"normalized_bytes_identical\":null,\"cpu_start\":null,\"cpu_end\":null," ++
            "\"short_gate\":\"pending\",\"ranking\":\"unranked\",\"fallback_reason\":\"{s}\"," ++
            "\"exclusion_reason\":\"pending_variant\"}}\n",
        .{reason},
    );
    try std.Io.File.stdout().writeStreamingAll(io, line.items);
}

fn appendRecordPrefix(
    gpa: Allocator,
    line: *ArrayList(u8),
    context: RunContext,
    record: workloads.ManifestRecord,
    record_type: []const u8,
    warmup_digest: ?[64]u8,
) !void {
    try line.print(
        gpa,
        "{{\"record_type\":\"{s}\",\"schema\":\"8.2\",\"revision\":\"{s}\"," ++
            "\"variant\":\"{s}\",\"resolved_backend\":\"{s}\",\"ucd_digest\":\"{s}\"," ++
            "\"fixture_digest\":\"{s}\",\"manifest_digest\":\"{s}\"," ++
            "\"warmup_manifest_digest\":",
        .{
            record_type,
            context.revision,
            context.variant.label(),
            context.variant.resolvedBackend(),
            context.ucd_digest,
            context.fixture_digest,
            context.manifest_digest,
        },
    );
    if (warmup_digest) |digest| {
        try line.print(gpa, "\"{s}\"", .{digest});
    } else {
        try line.appendSlice(gpa, "null");
    }
    try line.print(
        gpa,
            ",\"binary_digest\":\"{s}\",\"build_role\":\"{s}\",\"cpu\":\"{d}/{s}/{s}\"," ++
            "\"vector_bytes\":{?d}," ++
            "\"cache_policy\":\"{s}\",\"hardware_topology\":\"{s}\",\"frequency_policy\":\"{s}\"," ++
            "\"os\":\"{s}\",\"compiler\":\"zig-0.17.1-{s}\"," ++
            "\"trial_pair\":{d},\"workload_id\":\"{s}\",\"corpus\":\"{s}\"," ++
            "\"size_class\":\"{s}\",\"split\":\"{s}\",\"series\":{?d}," ++
            "\"raw_bytes_per_request\":{d}",
        .{
            context.binary_digest,
            context.build_role,
            context.expected_cpu orelse std.math.maxInt(usize),
            context.cpu_label,
            context.cpu_midr,
            context.vector_bytes,
            if (context.options.cache_capacity == 0) "off" else "production-reset-per-request",
            context.cache_policy,
            context.frequency_policy,
            @tagName(@import("builtin").target.os.tag),
            @tagName(@import("builtin").mode),
            context.options.trial_pair,
            record.id,
            record.corpus,
            record.size_class,
            record.split,
            record.series,
            record.original_bytes_hex.len / 2,
        },
    );
}

fn appendOptionalJsonString(
    gpa: Allocator,
    line: *ArrayList(u8),
    value: ?[]const u8,
) !void {
    if (value) |text| {
        try line.print(gpa, "\"{s}\"", .{text});
    } else {
        try line.appendSlice(gpa, "null");
    }
}

fn emitDiagnosticRecords(
    gpa: Allocator,
    io: std.Io,
    context: RunContext,
    manifest_contents: []const u8,
    warmup_digest: [64]u8,
    timed_worker: *zztok.Worker,
    verification_worker: *zztok.Worker,
    reference_worker: *zztok.Worker,
    full_worker: *zztok.Worker,
    prefilter: *const Prefilter,
) !void {
    var emitted: usize = 0;
    var lines = std.mem.splitScalar(u8, manifest_contents, '\n');
    while (lines.next()) |line_text| {
        if (!isSliceLine(line_text)) continue;
        var parsed = try std.json.parseFromSlice(
            workloads.ManifestRecord,
            gpa,
            line_text,
            .{ .ignore_unknown_fields = true },
        );
        defer parsed.deinit();
        const record = parsed.value;
        if (!selectedRecord(record, context.options)) continue;
        if (context.options.record_limit) |limit| {
            if (emitted >= limit) break;
        }
        const raw_input = try workloads.decodeHex(gpa, record.original_bytes_hex);
        defer gpa.free(raw_input);
        var verification = try verifyWorkload(
            gpa,
            context.variant,
            raw_input,
            verification_worker,
            reference_worker,
            full_worker,
            prefilter,
        );
        defer verification.deinit(gpa);
        const output = try gpa.alloc(u32, verification.timed_input.len * 2 + 64);
        defer gpa.free(output);
        timed_worker.reset();
        prefilter.scanOnly(verification.timed_input);
        var stats: zztok.encode.ProfileStats = .{};
        const id_count = switch (try zztok.encode.encodeSliceProfiled(
            timed_worker,
            verification.timed_input,
            output,
            io,
            &stats,
            false,
            true,
        )) {
            .ok => |count| count,
            .space_left => return error.OutputTooSmall,
        };
        if (!std.mem.eql(u32, output[0..id_count], verification.expected_ids)) {
            return error.ParityMismatch;
        }
        var json: ArrayList(u8) = .empty;
        defer json.deinit(gpa);
        try appendRecordPrefix(gpa, &json, context, record, "diagnostic", warmup_digest);
        try json.print(
            gpa,
            ",\"status\":\"diagnostic\",\"raw_bytes\":{d},\"output_ids\":{d}," ++
                "\"elapsed_ns\":null,\"parity\":\"pass\",\"fallback_reason\":null," ++
                "\"normalization_units\":null,\"input_bytes\":{d},\"normalized_bytes\":null," ++
                "\"n1_bypassed_bytes\":null,\"n2_additional_bypassed_bytes\":null," ++
                "\"dirty_intervals\":null,\"changed_intervals\":null," ++
                "\"unresolved_suffix_max\":null,\"committed_bytes\":null,\"copied_bytes\":null," ++
                "\"exact_nfc_bytes\":null,\"changed_input_bytes\":{?d}," ++
                "\"changed_normalized_bytes\":{?d},\"replayed_bytes\":null," ++
                "\"reclassified_bytes\":null,\"utf8_decodes\":null,\"allocations\":null," ++
                "\"validation_ns\":{d},\"added_scan_ns\":{d},\"nfc_verdict_ns\":{d}," ++
                "\"nfc_normalize_ns\":{d},\"scanner_ns\":{d},\"pre_tokens_ns\":{d}," ++
                "\"output_copy_ns\":{d},\"profile_total_ns\":{d}}}\n",
            .{
                verification.timed_input.len,
                id_count,
                verification.timed_input.len,
                record.changed_input_bytes,
                record.changed_normalized_bytes,
                stats.elapsed_ns[@backingInt(zztok.encode.ProfileStage.validation)],
                stats.elapsed_ns[@backingInt(zztok.encode.ProfileStage.added_scan)],
                stats.elapsed_ns[@backingInt(zztok.encode.ProfileStage.nfc_verdict)],
                stats.elapsed_ns[@backingInt(zztok.encode.ProfileStage.nfc_normalize)],
                stats.elapsed_ns[@backingInt(zztok.encode.ProfileStage.scanner)],
                stats.elapsed_ns[@backingInt(zztok.encode.ProfileStage.pre_tokens)],
                stats.elapsed_ns[@backingInt(zztok.encode.ProfileStage.output_copy)],
                stats.elapsed_ns[@backingInt(zztok.encode.ProfileStage.total)],
            },
        );
        try std.Io.File.stdout().writeStreamingAll(io, json.items);
        emitted += 1;
    }
    if (emitted == 0) return error.NoMatchingWorkload;
}

fn currentCpu() ?usize {
    if (@import("builtin").target.os.tag != .linux) return null;
    var cpu: usize = 0;
    const result = std.os.linux.getcpu(&cpu, null);
    if (std.posix.errno(result) != .SUCCESS) return null;
    return cpu;
}

fn cpuValid(expected: ?usize, start: ?usize, end: ?usize) bool {
    if (expected) |expected_cpu| {
        if (start == null or end == null) return false;
        return start.? == expected_cpu and end.? == expected_cpu;
    }
    if (start == null or end == null) return true;
    return start.? == end.?;
}

fn variantVectorBytes(variant: Variant) ?usize {
    return switch (variant) {
        .N1_scalar, .N2_64, .N2_128, .N2_256, .N2_512, .N2_1024, .N2_direct => 1,
        .N1_NEON => 16,
        .N1_AVX2 => 32,
        .N1_AVX512 => 64,
        .N1_SVE2 => sveVectorBytes(),
        .R, .R_no_identity, .F, .S, .N3a, .N3b, .P => null,
        .N3a_NEON, .N3b_NEON => 16,
        .N3a_SVE2, .N3b_SVE2 => sveVectorBytes(),
        .N3a_AVX2, .N3b_AVX2 => 32,
        .N3a_AVX512, .N3b_AVX512 => 64,
    };
}

fn sveVectorBytes() ?usize {
    if (@import("builtin").target.cpu.arch != .aarch64) return null;
    if (@import("builtin").target.os.tag != .linux) return null;
    const result = std.os.linux.prctl(51, 0, 0, 0, 0);
    const signed: isize = @bitCast(result);
    if (signed <= 0) return null;
    return @as(usize, @intCast(signed)) & 0xFFFF;
}

fn digestFile(
    gpa: Allocator,
    io: std.Io,
    path: []const u8,
    limit: usize,
    contents: ?*[]u8,
) ![64]u8 {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(limit));
    if (contents) |destination| destination.* = bytes;
    defer if (contents == null) gpa.free(bytes);
    var digest: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

fn selectedRecord(record: workloads.ManifestRecord, options: Options) bool {
    if (options.corpus_filter) |corpus| {
        if (!std.mem.eql(u8, corpus, record.corpus)) return false;
    }
    if (options.size_class_filter) |size_class| {
        if (!std.mem.eql(u8, size_class, record.size_class)) return false;
    }
    return std.mem.eql(u8, options.split_filter, record.split);
}

fn configureWorker(worker: *zztok.Worker, variant: Variant) void {
    switch (variant) {
        .R_no_identity => {
            worker.use_nfc_identity_check = false;
            worker.use_nfc_islands = false;
        },
        .R, .P => {
            worker.use_nfc_identity_check = true;
            worker.use_nfc_islands = true;
        },
        else => unreachable,
    }
}

fn initWorker(model: *const zztok.Model, options: Options, variant: Variant) !zztok.Worker {
    var worker = try zztok.Worker.init(model, .{
        .cache_capacity = options.cache_capacity,
        .backend = .scalar,
        .thread_count = 1,
        .decode_scratch_bytes_max = 0,
        .bpe_kernel = null,
        .pair_check = null,
    });
    configureWorker(&worker, variant);
    return worker;
}

fn encodeOnce(worker: *zztok.Worker, input: []const u8, output: []u32) !usize {
    return switch (try worker.encodeSlice(input, output)) {
        .ok => |count| count,
        .space_left => return error.OutputTooSmall,
    };
}

fn writeHelp(io: std.Io) !void {
    try std.Io.File.stdout().writeStreamingAll(io,
        \\bench_nfc manifest --output PATH [--corpus NAME] [--seed N] [--windows N]
        \\bench_nfc synthetic --output PATH [--series 1..5] [--bytes N] [--seed N]
        \\ZZTOK_NFC_VARIANT=R bench_nfc run --manifest PATH --trial-pair N [options]
        \\bench_nfc variants
        \\
        \\Run options: --corpus NAME --size-class CLASS --split held-out --limit N
        \\  --reps N --warmup-reps N --warmup-limit N --cache N --revision HEX
        \\  --warmup-manifest PATH --diagnostic (separate diagnostic process)
        \\Timing records are JSONL on stdout. Generation uses --output PATH.
        \\Variants are selected once from ZZTOK_NFC_VARIANT before model loading.
        \\
    );
}

fn writeVectorLength(io: std.Io) !void {
    var line: [160]u8 = undefined;
    const text = try std.fmt.bufPrint(
        &line,
        "{{\"current_cpu\":{?d},\"sve_vector_bytes\":{?d}}}\n",
        .{ currentCpu(), sveVectorBytes() },
    );
    try std.Io.File.stdout().writeStreamingAll(io, text);
}

fn writeVariants(io: std.Io) !void {
    var stdout = std.Io.File.stdout();
    inline for (@typeInfo(Variant).@"enum".field_values) |field_value| {
        const variant: Variant = @fromBackingInt(field_value);
        var line: [256]u8 = undefined;
        const text = try std.fmt.bufPrint(&line, "{s}\t{s}\t{s}\n", .{
            variant.label(),
            variant.resolvedBackend(),
            if (variant.available()) "available" else variant.pendingReason(),
        });
        try stdout.writeStreamingAll(io, text);
    }
}

test "trial metadata prefix is valid JSON" {
    const allocator = std.testing.allocator;
    const digest: [64]u8 = @splat('a');
    const context = RunContext{
        .options = .{},
        .variant = .R,
        .revision = "revision",
        .fixture_digest = digest,
        .manifest_digest = digest,
        .ucd_digest = digest,
        .binary_digest = "binary",
        .build_role = "variant",
        .cpu_label = "Cortex-A725",
        .cpu_midr = "0x410fd871",
        .expected_cpu = 0,
        .vector_bytes = null,
        .cache_policy = "cache",
        .frequency_policy = "policy",
    };
    const record = workloads.ManifestRecord{
        .record_type = "slice",
        .id = "id",
        .corpus = "english",
        .size_class = "512B",
        .split = "held-out",
        .seed = 1,
        .source_path = "fixture",
        .source_sha256 = "source",
        .byte_begin = 0,
        .byte_end = 1,
        .document_ranges = &.{},
        .original_bytes_hex = "61",
        .sha256 = "digest",
    };
    var line: ArrayList(u8) = .empty;
    defer line.deinit(allocator);
    try appendRecordPrefix(allocator, &line, context, record, "trial", digest);
    try line.append(allocator, '}');
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, line.items, .{});
    defer parsed.deinit();
}
