const std = @import("std");
const builtin = @import("builtin");
const sentencepiece = @import("../sentencepiece/root.zig");
const added_filter = @import("../encode/added_filter.zig");
const viterbi = @import("viterbi.zig");
const dominance = @import("dominance.zig");
const dominance_audit = @import("audit.zig");
const piece_cache = @import("piece_cache.zig");
const ascii_frontend = @import("ascii_frontend.zig");

test {
    // Direct module tests also register the Viterbi and SentencePiece units.
    _ = &viterbi;
    _ = &sentencepiece;
    _ = &piece_cache;
    _ = &ascii_frontend;
}

const expected_vocab_len: usize = 32100;
const expected_added_len: usize = 103;
const first_extra_id: u32 = 32000;
const pretoken_cache_capacity = 256;
const PretokenCache = piece_cache.PieceCache(pretoken_cache_capacity);

pub const CacheSimulationStats = struct {
    capacity: u32,
    lookups: u64 = 0,
    hits: u64 = 0,
    reference_cpu_ns: u64 = 0,
    avoided_cpu_ns: u64 = 0,
};

/// Explicit test-only measurements. The cache simulations rerun the exact
/// reference DP, so their hit rates and avoided CPU time are cycle-weighted by
/// the work each pretoken actually required rather than by pretoken count.
pub const EncodeStats = struct {
    documents: u64 = 0,
    gaps: u64 = 0,
    scratch_allocations: u64 = 0,
    pretokens: u64 = 0,
    pretokens_over_64: u64 = 0,
    pretoken_buffer_high_water: u64 = 0,
    /// Bounds are 1, 2, 4, 8, 16, 32, and 64 bytes; the last bucket is larger.
    pretoken_length_histogram: [8]u64 = @splat(0),
    cache_hits: u64 = 0,
    cache_misses: u64 = 0,
    cache_simulations: [4]CacheSimulationStats = .{
        .{ .capacity = 16 },
        .{ .capacity = 64 },
        .{ .capacity = 256 },
        .{ .capacity = 1024 },
    },
    optimized_viterbi: viterbi.EncodeStats = .{},
    reference_viterbi: viterbi.EncodeStats = .{},
    vocabulary_terminals: u32 = 0,
    certified_terminals: u32 = 0,
};

const StatsParameter = if (builtin.is_test) ?*EncodeStats else void;

fn noStats() StatsParameter {
    return if (builtin.is_test) null else {};
}

fn testNow() i96 {
    std.debug.assert(builtin.is_test);
    return std.Io.Timestamp.now(std.testing.io, .cpu_thread).nanoseconds;
}

fn testElapsed(started_ns: i96) u64 {
    std.debug.assert(builtin.is_test);
    const elapsed_ns = testNow() - started_ns;
    std.debug.assert(elapsed_ns >= 0);
    return @intCast(elapsed_ns);
}

const EncodeScratch = struct {
    pretoken_bytes: std.ArrayList(u8) = .empty,
    viterbi: viterbi.Scratch = .empty,
    cache: PretokenCache = .empty,
    reference_ids: std.ArrayList(u32) = .empty,

    fn deinit(self: *EncodeScratch, allocator: std.mem.Allocator) void {
        self.reference_ids.deinit(allocator);
        self.viterbi.deinit(allocator);
        self.pretoken_bytes.deinit(allocator);
        self.* = undefined;
    }
};

const ShadowCaches = if (builtin.is_test) struct {
    cache_16: piece_cache.PieceCache(16) = .empty,
    cache_64: piece_cache.PieceCache(64) = .empty,
    cache_256: piece_cache.PieceCache(256) = .empty,
    cache_1024: piece_cache.PieceCache(1024) = .empty,

    fn simulate(
        self: *@This(),
        key: []const u8,
        reference_ids: []const u32,
        reference_cpu_ns: u64,
        stats: *EncodeStats,
    ) !void {
        try simulateCache(
            16,
            &self.cache_16,
            key,
            reference_ids,
            reference_cpu_ns,
            &stats.cache_simulations[0],
        );
        try simulateCache(
            64,
            &self.cache_64,
            key,
            reference_ids,
            reference_cpu_ns,
            &stats.cache_simulations[1],
        );
        try simulateCache(
            256,
            &self.cache_256,
            key,
            reference_ids,
            reference_cpu_ns,
            &stats.cache_simulations[2],
        );
        try simulateCache(
            1024,
            &self.cache_1024,
            key,
            reference_ids,
            reference_cpu_ns,
            &stats.cache_simulations[3],
        );
    }
} else struct {};

fn simulateCache(
    comptime capacity: usize,
    cache: *piece_cache.PieceCache(capacity),
    key: []const u8,
    reference_ids: []const u32,
    reference_cpu_ns: u64,
    stats: *CacheSimulationStats,
) !void {
    std.debug.assert(builtin.is_test);
    std.debug.assert(stats.capacity == @as(u32, @intCast(capacity)));
    stats.lookups += 1;
    stats.reference_cpu_ns += reference_cpu_ns;
    if (cache.get(key)) |cached_ids| {
        if (!std.mem.eql(u32, cached_ids, reference_ids)) {
            return error.CacheResultMismatch;
        }
        stats.hits += 1;
        stats.avoided_cpu_ns += reference_cpu_ns;
    } else {
        cache.put(key, reference_ids);
    }
}

/// Counts only the scratch allocator's actual alloc/remap requests. The
/// forwarding resize/free operations retain the parent's exact behavior.
const AllocationCounter = if (builtin.is_test) struct {
    parent: std.mem.Allocator,
    allocations: u64 = 0,

    const Self = @This();
    const vtable: std.mem.Allocator.VTable = .{
        .alloc = alloc,
        .resize = resize,
        .remap = remap,
        .free = free,
    };

    fn allocator(self: *Self) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &vtable };
    }

    fn fromPointer(context: *anyopaque) *Self {
        return @ptrCast(@alignCast(context));
    }

    fn alloc(
        context: *anyopaque,
        len: usize,
        alignment: std.mem.Alignment,
        return_address: usize,
    ) ?[*]u8 {
        const self = fromPointer(context);
        const result = self.parent.rawAlloc(len, alignment, return_address);
        if (result != null) self.allocations += 1;
        return result;
    }

    fn resize(
        context: *anyopaque,
        memory: []u8,
        alignment: std.mem.Alignment,
        new_len: usize,
        return_address: usize,
    ) bool {
        const self = fromPointer(context);
        return self.parent.rawResize(memory, alignment, new_len, return_address);
    }

    fn remap(
        context: *anyopaque,
        memory: []u8,
        alignment: std.mem.Alignment,
        new_len: usize,
        return_address: usize,
    ) ?[*]u8 {
        const self = fromPointer(context);
        const result = self.parent.rawRemap(memory, alignment, new_len, return_address);
        if (result != null) self.allocations += 1;
        return result;
    }

    fn free(
        context: *anyopaque,
        memory: []u8,
        alignment: std.mem.Alignment,
        return_address: usize,
    ) void {
        const self = fromPointer(context);
        self.parent.rawFree(memory, alignment, return_address);
    }
} else struct {};

fn pretokenLengthBucket(byte_len: usize) usize {
    const bounds = [_]usize{ 1, 2, 4, 8, 16, 32, 64 };
    for (bounds, 0..) |bound, bucket| {
        if (byte_len <= bound) return bucket;
    }
    return bounds.len;
}

pub const ResolvedBackend = struct {
    kernel: viterbi.Kernel = .current,
    dominance: dominance.Mode = .off,
};

pub const BackendReport = struct {
    kernel: viterbi.Kernel,
    dominance: dominance.Mode,
    input_bytes: u64,
    ac_input_bytes: u64,
    certified_input_bytes: u64,
    ac_fraction: ?f64,
    certified_fraction: ?f64,
};

fn environmentValue(environment: []const u8, key: []const u8) ?[]const u8 {
    var entries = std.mem.splitScalar(u8, environment, 0);
    while (entries.next()) |entry| {
        if (entry.len <= key.len or entry[key.len] != '=') continue;
        if (std.mem.eql(u8, entry[0..key.len], key)) return entry[key.len + 1 ..];
    }
    return null;
}

/// Freestanding environment read: /proc/self/environ without a libc
/// dependency (mirrors the wordpiece model pattern; std.c.getenv requires
/// link_libc, which the zztok library and test targets do not link).
fn readLinuxEnvironment(allocator: std.mem.Allocator) ![]u8 {
    const linux = std.os.linux;
    const open_result = linux.open("/proc/self/environ", .{ .CLOEXEC = true }, 0);
    if (std.posix.errno(open_result) != .SUCCESS) return error.EnvironmentUnavailable;
    const fd: linux.fd_t = @intCast(open_result);
    defer {
        const close_result = linux.close(fd);
        std.debug.assert(std.posix.errno(close_result) == .SUCCESS);
    }
    const buffer = try allocator.alloc(u8, 64 * 1024);
    errdefer allocator.free(buffer);
    var offset: usize = 0;
    while (offset < buffer.len) {
        const read_result = linux.read(fd, buffer[offset..].ptr, buffer.len - offset);
        if (std.posix.errno(read_result) != .SUCCESS) return error.EnvironmentUnavailable;
        if (read_result == 0) return allocator.realloc(buffer, offset);
        offset += read_result;
    }
    return error.EnvironmentUnavailable;
}

fn fraction(part: u64, total: u64) ?f64 {
    if (total == 0) return null;
    return @as(f64, @floatFromInt(part)) / @as(f64, @floatFromInt(total));
}

/// Resolves the research switch once, before encode. The public default stays
/// on the production kernel; benchmarks pass their environment values here.
pub fn selectKernel(model: *Model, kernel_name: []const u8, layout_name: []const u8) !void {
    if (std.mem.eql(u8, kernel_name, "current")) {
        if (!std.mem.eql(u8, layout_name, "full")) return error.InvalidKernelConfiguration;
        try model.vocabulary.setKernel(.current);
        model.resolved_backend.kernel = .current;
        return;
    }
    if (!std.mem.eql(u8, kernel_name, "ac_outputs")) return error.InvalidKernel;
    if (std.mem.eql(u8, layout_name, "full")) {
        try model.vocabulary.setKernel(.ac_outputs);
    } else if (std.mem.eql(u8, layout_name, "ring")) {
        try model.vocabulary.setKernel(.ac_outputs_ring);
    } else {
        return error.InvalidKernelConfiguration;
    }
    model.resolved_backend.kernel = model.vocabulary.kernel;
}

pub fn ensureDominanceAudit(model: *Model) !void {
    if (model.vocabulary.dominance_audit != null) return;
    const word_count = (model.vocabulary.scores.len + 63) / 64;
    const ordinary_words = try model.allocator.alloc(u64, word_count);
    defer model.allocator.free(ordinary_words);
    @memset(ordinary_words, std.math.maxInt(u64));
    for (0..expected_added_len) |added_index| {
        const id = addedIdAt(added_index);
        const word = @as(usize, id) / 64;
        const bit: u6 = @intCast(id % 64);
        ordinary_words[word] &= ~(@as(u64, 1) << bit);
    }
    const audit = try dominance_audit.build(&model.vocabulary, .{
        .ordinary_words = ordinary_words,
    });
    errdefer {
        audit.deinit();
        model.allocator.destroy(audit);
    }
    try model.vocabulary.installDominanceAudit(audit);
}

/// Resolves E7 independently of the current/AC choice. Audit mode performs no
/// suppression unless the separately selected runtime guard is enabled.
pub fn selectDominance(
    model: *Model,
    mode_name: []const u8,
    layout_name: []const u8,
    guard: bool,
) !void {
    const mode: dominance.Mode = if (std.mem.eql(u8, mode_name, "off"))
        .off
    else if (std.mem.eql(u8, mode_name, "audit"))
        .audit
    else if (std.mem.eql(u8, mode_name, "certified"))
        .certified
    else
        return error.InvalidDominance;
    const layout: dominance.MatcherLayout = if (std.mem.eql(u8, layout_name, "masked"))
        .masked
    else if (std.mem.eql(u8, layout_name, "compact"))
        .compact
    else
        return error.InvalidDominanceConfiguration;
    if (mode != .off) try ensureDominanceAudit(model);
    try model.vocabulary.setDominance(mode, layout, guard, .deterministic);
    model.resolved_backend.dominance = mode;
}

fn configureValues(
    model: *Model,
    kernel_name: []const u8,
    layout_name: []const u8,
    mode_name: []const u8,
) !void {
    const valid_kernel = std.mem.eql(u8, kernel_name, "current") or
        std.mem.eql(u8, kernel_name, "ac_outputs");
    if (!valid_kernel) return error.InvalidKernel;
    const valid_layout = std.mem.eql(u8, layout_name, "full") or
        std.mem.eql(u8, layout_name, "ring");
    if (!valid_layout) return error.InvalidKernelConfiguration;
    if (std.mem.eql(u8, kernel_name, "current") and
        !std.mem.eql(u8, layout_name, "full"))
    {
        return error.InvalidKernelConfiguration;
    }
    const valid_mode = std.mem.eql(u8, mode_name, "off") or
        std.mem.eql(u8, mode_name, "audit") or
        std.mem.eql(u8, mode_name, "certified");
    if (!valid_mode) return error.InvalidDominance;
    if (std.mem.eql(u8, mode_name, "certified") and
        !std.mem.eql(u8, kernel_name, "ac_outputs"))
    {
        return error.InvalidDominanceConfiguration;
    }
    try selectKernel(model, kernel_name, layout_name);
    try selectDominance(model, mode_name, "masked", false);
    model.metrics_enabled = model.vocabulary.kernel != .current or
        model.vocabulary.dominance_mode != .off;
    model.resetBackendMetrics();
    if (model.metrics_enabled) {
        std.log.info("unigram resolved kernel={s} layout={s} dominance={s}", .{
            kernel_name,
            layout_name,
            mode_name,
        });
    }
}

pub fn configureFromMap(model: *Model, environ: *const std.process.Environ.Map) !void {
    return configureValues(
        model,
        environ.get("ZZTOK_UNIGRAM_KERNEL") orelse "current",
        environ.get("ZZTOK_UNIGRAM_LAYOUT") orelse "full",
        environ.get("ZZTOK_DOMINANCE") orelse "off",
    );
}

fn configureProcessEnvironment(model: *Model) !void {
    // Fail open to the production defaults: the research switches must never
    // break model loading when /proc is unavailable.
    const environment = readLinuxEnvironment(model.allocator) catch {
        return configureValues(model, "current", "full", "off");
    };
    defer model.allocator.free(environment);
    const kernel_name = environmentValue(environment, "ZZTOK_UNIGRAM_KERNEL") orelse "current";
    const layout_name = environmentValue(environment, "ZZTOK_UNIGRAM_LAYOUT") orelse "full";
    const mode_name = environmentValue(environment, "ZZTOK_DOMINANCE") orelse "off";
    return configureValues(model, kernel_name, layout_name, mode_name);
}

pub const Model = struct {
    vocabulary: viterbi.Vocabulary,
    chars_map: sentencepiece.CharsMap,
    frontend: ascii_frontend.Table,
    added_tokens: []added_filter.Token,
    added_matcher: added_filter.Matcher(added_filter.Token),
    use_added_first_byte_skip: bool,
    allocator: std.mem.Allocator,
    resolved_backend: ResolvedBackend = .{},
    metrics_enabled: bool = false,
    backend_bytes_total: std.atomic.Value(u64) = .init(0),
    backend_bytes_ac: std.atomic.Value(u64) = .init(0),
    backend_bytes_certified: std.atomic.Value(u64) = .init(0),

    pub fn resetBackendMetrics(self: *Model) void {
        self.backend_bytes_total.store(0, .monotonic);
        self.backend_bytes_ac.store(0, .monotonic);
        self.backend_bytes_certified.store(0, .monotonic);
    }

    pub fn backendReport(self: *const Model) BackendReport {
        const total = self.backend_bytes_total.load(.monotonic);
        const ac = self.backend_bytes_ac.load(.monotonic);
        const certified = self.backend_bytes_certified.load(.monotonic);
        return .{
            .kernel = self.resolved_backend.kernel,
            .dominance = self.resolved_backend.dominance,
            .input_bytes = total,
            .ac_input_bytes = ac,
            .certified_input_bytes = certified,
            .ac_fraction = fraction(ac, total),
            .certified_fraction = fraction(certified, total),
        };
    }

    fn recordBackendInput(self: *const Model, byte_len: usize) void {
        if (!self.metrics_enabled) return;
        _ = @constCast(&self.backend_bytes_total).fetchAdd(@intCast(byte_len), .monotonic);
        if (self.vocabulary.kernel != .current) {
            _ = @constCast(&self.backend_bytes_ac).fetchAdd(@intCast(byte_len), .monotonic);
        }
        if (self.vocabulary.dominance_mode == .certified) {
            _ = @constCast(&self.backend_bytes_certified).fetchAdd(@intCast(byte_len), .monotonic);
        }
    }

    pub fn deinit(self: *Model) void {
        self.added_matcher.deinit(self.allocator);
        self.allocator.free(self.added_tokens);
        self.chars_map.deinit();
        self.vocabulary.deinit();
        self.* = undefined;
    }

    pub fn vocabLen(self: *const Model) u32 {
        return self.vocabulary.len();
    }

    pub fn vocabString(self: *const Model, id: u32) ![]const u8 {
        if (id >= self.vocabulary.len()) return error.InvalidId;
        return self.vocabulary.string(id);
    }
};

fn asObject(value: std.json.Value) !std.json.ObjectMap {
    return switch (value) {
        .object => |object| object,
        else => error.UnsupportedPipeline,
    };
}

fn asArray(value: std.json.Value) ![]const std.json.Value {
    return switch (value) {
        .array => |array| array.items,
        else => error.UnsupportedPipeline,
    };
}

fn asString(value: std.json.Value) ![]const u8 {
    return switch (value) {
        .string => |string| string,
        else => error.UnsupportedPipeline,
    };
}

fn asBool(value: std.json.Value) !bool {
    return switch (value) {
        .bool => |boolean| boolean,
        else => error.UnsupportedPipeline,
    };
}

fn asU32(value: std.json.Value) !u32 {
    return switch (value) {
        .number_string => |bytes| std.fmt.parseInt(u32, bytes, 10) catch {
            return error.UnsupportedPipeline;
        },
        else => error.UnsupportedPipeline,
    };
}

/// serde_json's default float parser first rounds the decimal significand to
/// f64 and then divides by a power of ten. That is observably different from a
/// correctly-rounded decimal-to-f64 conversion for 8,334 scores in this model.
fn asScore(value: std.json.Value) !f64 {
    const bytes = switch (value) {
        .number_string => |bytes| bytes,
        else => return error.InvalidVocab,
    };
    if (bytes.len == 0) return error.InvalidVocab;

    var index: usize = 0;
    const positive = bytes[0] != '-';
    if (!positive) {
        index = 1;
        if (index == bytes.len) return error.InvalidVocab;
    }

    var significand: u64 = 0;
    var integer_digits: usize = 0;
    var fraction_digits: u32 = 0;
    var decimal = false;
    while (index < bytes.len) : (index += 1) {
        const byte = bytes[index];
        if (byte >= '0' and byte <= '9') {
            const digit: u64 = byte - '0';
            if (significand > (std.math.maxInt(u64) - digit) / 10) {
                return error.InvalidVocab;
            }
            significand = significand * 10 + digit;
            if (decimal) {
                fraction_digits += 1;
            } else {
                integer_digits += 1;
            }
        } else if (byte == '.' and !decimal) {
            decimal = true;
        } else {
            // The pinned vocabulary contains only ordinary decimal scores.
            return error.InvalidVocab;
        }
    }
    if (integer_digits == 0) return error.InvalidVocab;
    if (decimal and fraction_digits == 0) return error.InvalidVocab;

    const scale: f64 = switch (fraction_digits) {
        0 => 1e0,
        1 => 1e1,
        2 => 1e2,
        3 => 1e3,
        4 => 1e4,
        5 => 1e5,
        6 => 1e6,
        7 => 1e7,
        8 => 1e8,
        9 => 1e9,
        10 => 1e10,
        11 => 1e11,
        12 => 1e12,
        13 => 1e13,
        14 => 1e14,
        15 => 1e15,
        16 => 1e16,
        else => return error.InvalidVocab,
    };
    const magnitude = @as(f64, @floatFromInt(significand)) / scale;
    return if (positive) magnitude else -magnitude;
}

fn required(object: std.json.ObjectMap, key: []const u8) !std.json.Value {
    return object.get(key) orelse return error.UnsupportedPipeline;
}

fn exactKeys(object: std.json.ObjectMap, keys: []const []const u8) !void {
    if (object.count() != keys.len) return error.UnsupportedPipeline;
    for (keys) |key| {
        if (!object.contains(key)) return error.UnsupportedPipeline;
    }
}

fn expectString(value: std.json.Value, expected: []const u8) !void {
    if (!std.mem.eql(u8, try asString(value), expected)) {
        return error.UnsupportedPipeline;
    }
}

fn expectBool(value: std.json.Value, expected: bool) !void {
    const actual = try asBool(value);
    if (actual != expected) return error.UnsupportedPipeline;
}

fn expectU32(value: std.json.Value, expected: u32) !void {
    if (try asU32(value) != expected) return error.UnsupportedPipeline;
}

fn expectNull(value: std.json.Value) !void {
    switch (value) {
        .null => {},
        else => return error.UnsupportedPipeline,
    }
}

fn validateMetaspace(value: std.json.Value, expected_type: []const u8) !void {
    const object = try asObject(value);
    try exactKeys(object, &.{ "type", "replacement", "str_rep", "add_prefix_space" });
    try expectString(try required(object, "type"), expected_type);
    try expectString(try required(object, "replacement"), "▁");
    try expectString(try required(object, "str_rep"), "▁");
    try expectBool(try required(object, "add_prefix_space"), true);
}

fn validatePreTokenizer(value: std.json.Value) !void {
    const sequence = try asObject(value);
    try exactKeys(sequence, &.{ "type", "pretokenizers" });
    try expectString(try required(sequence, "type"), "Sequence");
    const parts = try asArray(try required(sequence, "pretokenizers"));
    if (parts.len != 2) return error.UnsupportedPipeline;

    const split = try asObject(parts[0]);
    try exactKeys(split, &.{"type"});
    try expectString(try required(split, "type"), "WhitespaceSplit");
    try validateMetaspace(parts[1], "Metaspace");
}

fn validateTemplateItem(value: std.json.Value, sequence_id: ?[]const u8) !void {
    const wrapper = try asObject(value);
    if (sequence_id) |expected_id| {
        try exactKeys(wrapper, &.{"Sequence"});
        const item = try asObject(try required(wrapper, "Sequence"));
        try exactKeys(item, &.{ "id", "type_id" });
        try expectString(try required(item, "id"), expected_id);
        try expectU32(try required(item, "type_id"), 0);
    } else {
        try exactKeys(wrapper, &.{"SpecialToken"});
        const item = try asObject(try required(wrapper, "SpecialToken"));
        try exactKeys(item, &.{ "id", "type_id" });
        try expectString(try required(item, "id"), "</s>");
        try expectU32(try required(item, "type_id"), 0);
    }
}

fn validatePostProcessor(value: std.json.Value) !void {
    const processor = try asObject(value);
    try exactKeys(processor, &.{ "type", "single", "pair", "special_tokens" });
    try expectString(try required(processor, "type"), "TemplateProcessing");

    const single = try asArray(try required(processor, "single"));
    if (single.len != 2) return error.UnsupportedPipeline;
    try validateTemplateItem(single[0], "A");
    try validateTemplateItem(single[1], null);
    const pair = try asArray(try required(processor, "pair"));
    if (pair.len != 4) return error.UnsupportedPipeline;
    try validateTemplateItem(pair[0], "A");
    try validateTemplateItem(pair[1], null);
    try validateTemplateItem(pair[2], "B");
    try validateTemplateItem(pair[3], null);

    const specials = try asObject(try required(processor, "special_tokens"));
    try exactKeys(specials, &.{"</s>"});
    const eos = try asObject(try required(specials, "</s>"));
    try exactKeys(eos, &.{ "id", "ids", "tokens" });
    try expectString(try required(eos, "id"), "</s>");
    const ids = try asArray(try required(eos, "ids"));
    if (ids.len != 1) return error.UnsupportedPipeline;
    try expectU32(ids[0], 1);
    const tokens = try asArray(try required(eos, "tokens"));
    if (tokens.len != 1) return error.UnsupportedPipeline;
    try expectString(tokens[0], "</s>");
}

fn validateAddedToken(
    value: std.json.Value,
    expected_id: u32,
    vocabulary: *const viterbi.Vocabulary,
) !void {
    const added = asObject(value) catch return error.InvalidAdded;
    exactKeys(added, &.{
        "id",
        "special",
        "content",
        "single_word",
        "lstrip",
        "rstrip",
        "normalized",
    }) catch return error.InvalidAdded;
    expectU32(added.get("id").?, expected_id) catch return error.InvalidAdded;
    expectBool(added.get("special").?, true) catch return error.InvalidAdded;
    expectBool(added.get("single_word").?, false) catch return error.InvalidAdded;
    expectBool(added.get("lstrip").?, false) catch return error.InvalidAdded;
    expectBool(added.get("rstrip").?, false) catch return error.InvalidAdded;
    expectBool(added.get("normalized").?, false) catch return error.InvalidAdded;
    const content = asString(added.get("content").?) catch return error.InvalidAdded;
    if (!std.mem.eql(u8, content, vocabulary.string(expected_id))) {
        return error.InvalidAdded;
    }

    if (expected_id < 3) {
        const expected = switch (expected_id) {
            0 => "<pad>",
            1 => "</s>",
            2 => "<unk>",
            else => unreachable,
        };
        if (!std.mem.eql(u8, content, expected)) return error.InvalidAdded;
    } else {
        if (expected_id < first_extra_id) return error.InvalidAdded;
        if (expected_id >= first_extra_id + 100) return error.InvalidAdded;
        const extra_index = 99 - (expected_id - first_extra_id);
        var expected_buffer: [32]u8 = undefined;
        const expected = std.fmt.bufPrint(
            &expected_buffer,
            "<extra_id_{d}>",
            .{extra_index},
        ) catch return error.InvalidAdded;
        if (!std.mem.eql(u8, content, expected)) return error.InvalidAdded;
    }
}

fn validateAdded(root: std.json.ObjectMap, vocabulary: *const viterbi.Vocabulary) !void {
    const values = asArray(try required(root, "added_tokens")) catch {
        return error.InvalidAdded;
    };
    if (values.len != expected_added_len) return error.InvalidAdded;
    for (values, 0..) |value, added_index| {
        const expected_id: u32 = if (added_index < 3)
            @intCast(added_index)
        else
            first_extra_id + @as(u32, @intCast(added_index - 3));
        try validateAddedToken(value, expected_id, vocabulary);
    }
}

/// Parses and validates the complete pinned T5 pipeline. The legacy model has
/// no `type` or `byte_fallback`; exact-key validation deliberately accepts that
/// representation while rejecting BPE/WordPiece and altered pipeline options.
pub fn compileFromJson(allocator: std.mem.Allocator, json: []const u8) !Model {
    return compileFromJsonWithEnvironment(allocator, json, null);
}

pub fn compileFromJsonWithEnvironment(
    allocator: std.mem.Allocator,
    json: []const u8,
    environ: ?*const std.process.Environ.Map,
) !Model {
    var parsed = std.json.parseFromSlice(
        std.json.Value,
        allocator,
        json,
        .{ .parse_numbers = false },
    ) catch |err| {
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.InvalidJson,
        };
    };
    defer parsed.deinit();

    const root = try asObject(parsed.value);
    try exactKeys(root, &.{
        "version",
        "truncation",
        "padding",
        "added_tokens",
        "normalizer",
        "pre_tokenizer",
        "post_processor",
        "decoder",
        "model",
    });
    try expectString(try required(root, "version"), "1.0");
    try expectNull(try required(root, "truncation"));
    try expectNull(try required(root, "padding"));

    const normalizer = try asObject(try required(root, "normalizer"));
    try exactKeys(normalizer, &.{ "type", "precompiled_charsmap" });
    try expectString(try required(normalizer, "type"), "Precompiled");
    const encoded_map = try asString(try required(normalizer, "precompiled_charsmap"));
    try validatePreTokenizer(try required(root, "pre_tokenizer"));
    try validatePostProcessor(try required(root, "post_processor"));
    try validateMetaspace(try required(root, "decoder"), "Metaspace");

    const model_object = try asObject(try required(root, "model"));
    try exactKeys(model_object, &.{ "unk_id", "vocab" });
    const unk_id = asU32(try required(model_object, "unk_id")) catch {
        return error.InvalidVocab;
    };
    if (unk_id != 2) return error.InvalidVocab;
    const vocab_values = asArray(try required(model_object, "vocab")) catch {
        return error.InvalidVocab;
    };
    if (vocab_values.len != expected_vocab_len) return error.InvalidVocab;

    var model_owned = false;
    var chars_map = try sentencepiece.CharsMap.parse(allocator, encoded_map);
    errdefer if (!model_owned) chars_map.deinit();
    const frontend = try ascii_frontend.Table.init(allocator, &chars_map);
    const entries = try allocator.alloc(viterbi.Entry, vocab_values.len);
    defer allocator.free(entries);
    for (vocab_values, 0..) |value, entry_index| {
        const pair = asArray(value) catch return error.InvalidVocab;
        if (pair.len != 2) return error.InvalidVocab;
        const bytes = asString(pair[0]) catch return error.InvalidVocab;
        entries[entry_index] = .{
            .bytes = bytes,
            .score = try asScore(pair[1]),
        };
    }
    var vocabulary = try viterbi.Vocabulary.init(allocator, entries, unk_id);
    errdefer if (!model_owned) vocabulary.deinit();
    try validateAdded(root, &vocabulary);

    const added_tokens = try allocator.alloc(
        added_filter.Token,
        expected_added_len,
    );
    errdefer if (!model_owned) allocator.free(added_tokens);
    for (added_tokens, 0..) |*token, added_index| {
        const id = addedIdAt(added_index);
        token.* = .{
            .id = id,
            .content = vocabulary.string(id),
        };
    }
    std.sort.pdq(added_filter.Token, added_tokens, {}, addedMatcherLessThan);
    var added_matcher = try added_filter.Matcher(added_filter.Token).init(
        allocator,
        added_tokens,
    );
    errdefer if (!model_owned) added_matcher.deinit(allocator);

    var model: Model = .{
        .vocabulary = vocabulary,
        .chars_map = chars_map,
        .frontend = frontend,
        .added_tokens = added_tokens,
        .added_matcher = added_matcher,
        .use_added_first_byte_skip = true,
        .allocator = allocator,
    };
    model_owned = true;
    errdefer model.deinit();
    if (environ) |map| {
        try configureFromMap(&model, map);
    } else {
        try configureProcessEnvironment(&model);
    }
    return model;
}

fn addedMatcherLessThan(
    _: void,
    left: added_filter.Token,
    right: added_filter.Token,
) bool {
    if (left.content.len != right.content.len) {
        return left.content.len > right.content.len;
    }
    const order = std.mem.order(u8, left.content, right.content);
    if (order != .eq) return order == .lt;
    return left.id < right.id;
}

const AddedMatch = struct {
    id: u32,
    end: usize,
};

fn addedIdAt(index: usize) u32 {
    std.debug.assert(index < expected_added_len);
    if (index < 3) return @intCast(index);
    return first_extra_id + @as(u32, @intCast(index - 3));
}

fn matchAddedAt(model: *const Model, text: []const u8, index: usize) ?AddedMatch {
    std.debug.assert(index < text.len);
    if (text[index] != '<') return null;
    var best: ?AddedMatch = null;
    for (0..expected_added_len) |added_index| {
        const id = addedIdAt(added_index);
        const content = model.vocabulary.string(id);
        if (content.len > text.len - index) continue;
        if (!std.mem.eql(u8, content, text[index..][0..content.len])) continue;
        if (best) |current| {
            if (content.len + index <= current.end) continue;
        }
        best = .{ .id = id, .end = index + content.len };
    }
    return best;
}

fn encodeGap(
    model: *const Model,
    gap: []const u8,
    out: *std.ArrayList(u32),
    scratch: *EncodeScratch,
    shadows: *ShadowCaches,
    scratch_allocator: std.mem.Allocator,
    stats: StatsParameter,
) !void {
    std.debug.assert(gap.len > 0);
    if (comptime builtin.is_test) {
        if (stats) |measurements| measurements.gaps += 1;
    }
    var stream = ascii_frontend.Stream.init(&model.frontend, &model.chars_map, gap);
    while (try stream.next(scratch_allocator, &scratch.pretoken_bytes)) |piece| {
        if (comptime builtin.is_test) {
            if (stats) |measurements| {
                measurements.pretokens += 1;
                measurements.pretoken_length_histogram[pretokenLengthBucket(piece.len)] += 1;
                if (piece.len > 64) measurements.pretokens_over_64 += 1;
            }
        }

        const output_start = out.items.len;
        var cache_hit = false;
        if (scratch.cache.get(piece)) |ids| {
            // Emission starts with previous_unknown=false for every pretoken;
            // final ids are therefore independent of neighboring gap output.
            try out.appendSlice(model.allocator, ids);
            cache_hit = true;
            if (comptime builtin.is_test) {
                if (stats) |measurements| measurements.cache_hits += 1;
            }
        } else {
            if (comptime builtin.is_test) {
                if (stats) |measurements| measurements.cache_misses += 1;
            }
            const optimized_stats: viterbi.StatsParameter = if (builtin.is_test)
                (if (stats) |measurements| &measurements.optimized_viterbi else null)
            else {};
            // Production uses model.allocator for scratch too. Naming both
            // allocators keeps `out` owned by model.allocator on hits and
            // misses, even if scratch allocation changes later.
            try model.vocabulary.encodeWithScratch(
                scratch_allocator,
                model.allocator,
                &scratch.viterbi,
                piece,
                out,
                .{ .use_certified = true, .stats = optimized_stats },
            );
        }

        if (comptime builtin.is_test) {
            if (stats) |measurements| {
                // Shadow mode proves every optimized result against the exact
                // DP and measures what each simulated cache capacity would save.
                scratch.reference_ids.clearRetainingCapacity();
                const reference_started_ns = testNow();
                try model.vocabulary.encodeWithScratch(
                    model.allocator,
                    model.allocator,
                    &scratch.viterbi,
                    piece,
                    &scratch.reference_ids,
                    .{
                        .use_certified = false,
                        .stats = &measurements.reference_viterbi,
                    },
                );
                const reference_cpu_ns = testElapsed(reference_started_ns);
                if (!std.mem.eql(
                    u32,
                    out.items[output_start..],
                    scratch.reference_ids.items,
                )) {
                    return error.OptimizedResultMismatch;
                }
                try shadows.simulate(
                    piece,
                    scratch.reference_ids.items,
                    reference_cpu_ns,
                    measurements,
                );
            }
        }
        if (!cache_hit) scratch.cache.put(piece, out.items[output_start..]);
    }
    if (comptime builtin.is_test) {
        if (stats) |measurements| {
            measurements.pretoken_buffer_high_water = @max(
                measurements.pretoken_buffer_high_water,
                @as(u64, @intCast(scratch.pretoken_bytes.capacity)),
            );
        }
    }
}

fn encodeInternal(
    model: *const Model,
    text: []const u8,
    out: *std.ArrayList(u32),
    stats: StatsParameter,
) !void {
    if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;
    var scratch: EncodeScratch = .{};
    defer scratch.deinit(model.allocator);
    var shadows: ShadowCaches = .{};
    var allocation_counter: AllocationCounter = if (builtin.is_test)
        .{ .parent = model.allocator }
    else
        .{};
    _ = &allocation_counter;
    const scratch_allocator: std.mem.Allocator = if (builtin.is_test)
        (if (stats != null) allocation_counter.allocator() else model.allocator)
    else
        model.allocator;
    if (comptime builtin.is_test) {
        if (stats) |measurements| {
            measurements.documents += 1;
            measurements.vocabulary_terminals = model.vocabulary.len();
            measurements.certified_terminals = model.vocabulary.certifiedCount();
        }
    }
    defer {
        if (comptime builtin.is_test) {
            if (stats) |measurements| {
                measurements.scratch_allocations += allocation_counter.allocations;
            }
        }
    }

    if (model.use_added_first_byte_skip) {
        if (text.len <= std.math.maxInt(u32)) {
            return encodeFiltered(
                model,
                text,
                out,
                &scratch,
                &shadows,
                scratch_allocator,
                stats,
            );
        }
    }
    var gap_start: usize = 0;
    var index: usize = 0;
    while (index < text.len) {
        if (matchAddedAt(model, text, index)) |match| {
            if (index > gap_start) {
                try encodeGap(
                    model,
                    text[gap_start..index],
                    out,
                    &scratch,
                    &shadows,
                    scratch_allocator,
                    stats,
                );
            }
            try out.append(model.allocator, match.id);
            index = match.end;
            gap_start = match.end;
        } else {
            index += 1;
        }
    }
    if (gap_start < text.len) {
        try encodeGap(
            model,
            text[gap_start..],
            out,
            &scratch,
            &shadows,
            scratch_allocator,
            stats,
        );
    }
}

/// Encodes with add_special_tokens=false: raw added tokens remain active, but
/// TemplateProcessing inserts no automatic EOS. Ordinary gaps are independent
/// normalization boundaries around each raw added-token match.
pub fn encode(model: *const Model, text: []const u8, out: *std.ArrayList(u32)) !void {
    model.recordBackendInput(text.len);
    return encodeInternal(model, text, out, noStats());
}

fn encodeForTest(
    model: *const Model,
    text: []const u8,
    out: *std.ArrayList(u32),
    stats: *EncodeStats,
) !void {
    std.debug.assert(builtin.is_test);
    return encodeInternal(model, text, out, stats);
}

fn encodeFiltered(
    model: *const Model,
    text: []const u8,
    out: *std.ArrayList(u32),
    scratch: *EncodeScratch,
    shadows: *ShadowCaches,
    scratch_allocator: std.mem.Allocator,
    stats: StatsParameter,
) !void {
    var gap_start: usize = 0;
    var search_start: usize = 0;
    while (model.added_matcher.nextMatch(text, search_start)) |match| {
        if (match.start > gap_start) {
            try encodeGap(
                model,
                text[gap_start..match.start],
                out,
                scratch,
                shadows,
                scratch_allocator,
                stats,
            );
        }
        try out.append(model.allocator, match.id);
        search_start = match.end;
        gap_start = match.end;
    }
    if (gap_start < text.len) {
        try encodeGap(
            model,
            text[gap_start..],
            out,
            scratch,
            shadows,
            scratch_allocator,
            stats,
        );
    }
}

/// Decodes with skip_special_tokens=false. Validation is a separate first pass
/// so an invalid id cannot leave a partial byte suffix in the caller's output.
pub fn decode(model: *const Model, ids: []const u32, out: *std.ArrayList(u8)) !void {
    for (ids) |id| {
        if (id >= model.vocabulary.len()) return error.InvalidId;
    }
    for (ids, 0..) |id, id_index| {
        try sentencepiece.metaspace.appendDecoded(
            model.allocator,
            model.vocabulary.string(id),
            id_index == 0,
            out,
        );
    }
}

const GoldenRecord = struct {
    input_hex: []const u8,
    ids: []u32,
    decoded_hex: []const u8,
    note: []const u8,
};

fn hexNibble(byte: u8) !u8 {
    if (byte >= '0') {
        if (byte <= '9') return byte - '0';
    }
    if (byte >= 'a') {
        if (byte <= 'f') return byte - 'a' + 10;
    }
    if (byte >= 'A') {
        if (byte <= 'F') return byte - 'A' + 10;
    }
    return error.InvalidFixture;
}

fn appendHexDecoded(
    allocator: std.mem.Allocator,
    encoded: []const u8,
    out: *std.ArrayList(u8),
) !void {
    if (encoded.len % 2 != 0) return error.InvalidFixture;
    var index: usize = 0;
    while (index < encoded.len) : (index += 2) {
        const high = try hexNibble(encoded[index]);
        const low = try hexNibble(encoded[index + 1]);
        try out.append(allocator, (high << 4) | low);
    }
}

fn loadFixtureModel(allocator: std.mem.Allocator) !Model {
    const source = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "vendor/tokbench/data/models/t5-base/tokenizer.json",
        allocator,
        .limited(32 * 1024 * 1024),
    );
    defer allocator.free(source);
    return compileFromJson(allocator, source);
}

const FrontendReferenceScratch = struct {
    normalized: std.ArrayList(u8) = .empty,
    pretoken_bytes: std.ArrayList(u8) = .empty,
    pretokens: std.ArrayList(sentencepiece.pre_tokenizer.Range) = .empty,
    streamed: std.ArrayList(u8) = .empty,
    viterbi: viterbi.Scratch = .empty,

    fn deinit(self: *FrontendReferenceScratch, allocator: std.mem.Allocator) void {
        self.viterbi.deinit(allocator);
        self.streamed.deinit(allocator);
        self.pretokens.deinit(allocator);
        self.pretoken_bytes.deinit(allocator);
        self.normalized.deinit(allocator);
        self.* = undefined;
    }

    fn clear(self: *FrontendReferenceScratch) void {
        self.normalized.clearRetainingCapacity();
        self.pretoken_bytes.clearRetainingCapacity();
        self.pretokens.clearRetainingCapacity();
        self.streamed.clearRetainingCapacity();
    }
};

/// Compares the exact cache keys and pretoken order, independently of Viterbi.
fn expectFrontendMatchesReferenceLimit(
    model: *const Model,
    text: []const u8,
    scratch: *FrontendReferenceScratch,
    run_bytes_max: ?usize,
) !void {
    scratch.clear();
    try model.chars_map.normalize(
        std.testing.allocator,
        text,
        &scratch.normalized,
    );
    try sentencepiece.pre_tokenizer.split(
        std.testing.allocator,
        scratch.normalized.items,
        &scratch.pretoken_bytes,
        &scratch.pretokens,
    );

    var stream = ascii_frontend.Stream.init(&model.frontend, &model.chars_map, text);
    var pretoken_index: usize = 0;
    while (true) {
        const maybe_piece = if (run_bytes_max) |limit|
            try stream.nextChunkedForTest(std.testing.allocator, &scratch.streamed, limit)
        else
            try stream.next(std.testing.allocator, &scratch.streamed);
        const piece = maybe_piece orelse break;
        try std.testing.expect(pretoken_index < scratch.pretokens.items.len);
        const range = scratch.pretokens.items[pretoken_index];
        const expected = scratch.pretoken_bytes.items[range.start..range.end];
        try std.testing.expectEqualStrings(expected, piece);
        pretoken_index += 1;
    }
    try std.testing.expectEqual(scratch.pretokens.items.len, pretoken_index);
}

fn expectFrontendMatchesReference(
    model: *const Model,
    text: []const u8,
    scratch: *FrontendReferenceScratch,
) !void {
    return expectFrontendMatchesReferenceLimit(model, text, scratch, null);
}

fn encodeGapReferenceForTest(
    model: *const Model,
    gap: []const u8,
    out: *std.ArrayList(u32),
    scratch: *FrontendReferenceScratch,
) !void {
    scratch.clear();
    try model.chars_map.normalize(model.allocator, gap, &scratch.normalized);
    try sentencepiece.pre_tokenizer.split(
        model.allocator,
        scratch.normalized.items,
        &scratch.pretoken_bytes,
        &scratch.pretokens,
    );
    const reference_stats: viterbi.StatsParameter = if (builtin.is_test) null else {};
    for (scratch.pretokens.items) |range| {
        const piece = scratch.pretoken_bytes.items[range.start..range.end];
        try model.vocabulary.encodeWithScratch(
            model.allocator,
            model.allocator,
            &scratch.viterbi,
            piece,
            out,
            .{ .use_certified = true, .stats = reference_stats },
        );
    }
}

/// This is the pre-streaming pipeline, retained only as a differential oracle.
fn encodeReferenceForTest(
    model: *const Model,
    text: []const u8,
    out: *std.ArrayList(u32),
) !void {
    std.debug.assert(builtin.is_test);
    if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;
    var scratch: FrontendReferenceScratch = .{};
    defer scratch.deinit(model.allocator);

    var gap_start: usize = 0;
    var search_start: usize = 0;
    while (model.added_matcher.nextMatch(text, search_start)) |match| {
        if (match.start > gap_start) {
            try encodeGapReferenceForTest(
                model,
                text[gap_start..match.start],
                out,
                &scratch,
            );
        }
        try out.append(model.allocator, match.id);
        search_start = match.end;
        gap_start = match.end;
    }
    if (gap_start < text.len) {
        try encodeGapReferenceForTest(model, text[gap_start..], out, &scratch);
    }
}

fn expectEncodeMatchesReference(model: *const Model, text: []const u8) !void {
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(std.testing.allocator);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    try encodeReferenceForTest(model, text, &expected);
    try encode(model, text, &actual);
    try std.testing.expectEqualSlices(u32, expected.items, actual.items);
}

fn expectAcLatticeForPretoken(model: *Model, piece: []const u8) !u64 {
    var scratch: viterbi.Scratch = .empty;
    defer scratch.deinit(std.testing.allocator);
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(std.testing.allocator);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    const no_viterbi_stats: viterbi.StatsParameter = if (builtin.is_test) null else {};

    try model.vocabulary.setKernel(.current);
    try model.vocabulary.encodeWithScratch(
        std.testing.allocator,
        std.testing.allocator,
        &scratch,
        piece,
        &expected,
        .{ .use_certified = false, .stats = no_viterbi_stats },
    );
    var current_trace: viterbi.Trace = .empty;
    defer current_trace.deinit(std.testing.allocator);
    try model.vocabulary.traceCurrentLattice(
        std.testing.allocator,
        &scratch,
        piece,
        &current_trace,
    );
    try model.vocabulary.setKernel(.ac_outputs);

    for ([_]viterbi.Kernel{ .ac_outputs, .ac_outputs_ring }) |kernel| {
        actual.clearRetainingCapacity();
        var actual_trace: viterbi.Trace = .empty;
        defer actual_trace.deinit(std.testing.allocator);
        try model.vocabulary.traceAcLattice(
            std.testing.allocator,
            std.testing.allocator,
            &scratch,
            piece,
            &actual,
            kernel,
            &actual_trace,
        );
        try viterbi.expectTracesEqual(
            std.testing.allocator,
            &current_trace,
            &actual_trace,
        );
        try std.testing.expectEqualSlices(u32, expected.items, actual.items);
    }
    return current_trace.edges.items.len;
}

fn expectAcFrontendLattices(model: *Model, text: []const u8) !u64 {
    var normalized: std.ArrayList(u8) = .empty;
    defer normalized.deinit(std.testing.allocator);
    var packed_bytes: std.ArrayList(u8) = .empty;
    defer packed_bytes.deinit(std.testing.allocator);
    var ranges: std.ArrayList(sentencepiece.pre_tokenizer.Range) = .empty;
    defer ranges.deinit(std.testing.allocator);
    try model.chars_map.normalize(std.testing.allocator, text, &normalized);
    try sentencepiece.pre_tokenizer.split(
        std.testing.allocator,
        normalized.items,
        &packed_bytes,
        &ranges,
    );
    var edge_count: u64 = 0;
    for (ranges.items) |range| {
        edge_count += try expectAcLatticeForPretoken(
            model,
            packed_bytes.items[range.start..range.end],
        );
    }
    return edge_count;
}

fn expectAcPublicIds(model: *Model, text: []const u8) !void {
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(std.testing.allocator);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    try selectKernel(model, "current", "full");
    try encode(model, text, &expected);
    for ([_][]const u8{ "full", "ring" }) |layout| {
        actual.clearRetainingCapacity();
        try selectKernel(model, "ac_outputs", layout);
        try encode(model, text, &actual);
        try std.testing.expectEqualSlices(u32, expected.items, actual.items);
    }
    try selectKernel(model, "current", "full");
}

test "E6 T5 normalized lattices have identical edge multisets" {
    var model = try loadFixtureModel(std.testing.allocator);
    defer model.deinit();
    try selectKernel(&model, "ac_outputs", "full");
    const probes = [_][]const u8{
        "ordinary words with tokenization and internationalization",
        "a\u{0301}\u{0301} ▁a 🤖😀b क्क ＡＢＣ",
        "hello▁world punctuation-and-digits-0123456789",
        "a🤖b😀c ▁already x▁y",
    };
    var edge_count: u64 = 0;
    for (probes) |probe| edge_count += try expectAcFrontendLattices(&model, probe);

    const text = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "fixtures/english.txt",
        std.testing.allocator,
        .limited(64 * 1024 * 1024),
    );
    defer std.testing.allocator.free(text);
    var prefix_end = @min(text.len, 16 * 1024);
    while (prefix_end < text.len and (text[prefix_end] & 0xc0) == 0x80) prefix_end += 1;
    edge_count += try expectAcFrontendLattices(&model, text[0..prefix_end]);
    try std.testing.expect(edge_count > 1000);
    try selectKernel(&model, "current", "full");
}

test "E6 T5 full public ID arrays match current on fixtures" {
    var model = try loadFixtureModel(std.testing.allocator);
    defer model.deinit();
    try selectKernel(&model, "ac_outputs", "full");
    const probes = [_][]const u8{
        "",
        "hello world tokenization internationalization",
        "cafe\u{0301} re\u{0301}sume\u{0301} a\u{0301}\u{0301}",
        "🤖😀🚀 a🤖b😀c क्क ＡＢＣ",
        "a🤖<pad>b☃</s>c<extra_id_0>d",
    };
    for (probes) |probe| try expectAcPublicIds(&model, probe);
    const paths = [_][]const u8{
        "fixtures/english.txt",
        "fixtures/chinese.txt",
        "fixtures/math-latex.txt",
    };
    for (paths) |path| {
        const text = try std.Io.Dir.cwd().readFileAlloc(
            std.testing.io,
            path,
            std.testing.allocator,
            .limited(64 * 1024 * 1024),
        );
        defer std.testing.allocator.free(text);
        try expectAcPublicIds(&model, text);
    }
}

test "E6 T5 direct DP runs without cache or certified bypass" {
    var model = try loadFixtureModel(std.testing.allocator);
    defer model.deinit();
    try model.vocabulary.setKernel(.ac_outputs);
    const text = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "fixtures/english.txt",
        std.testing.allocator,
        .limited(64 * 1024 * 1024),
    );
    defer std.testing.allocator.free(text);
    var normalized: std.ArrayList(u8) = .empty;
    defer normalized.deinit(std.testing.allocator);
    var packed_bytes: std.ArrayList(u8) = .empty;
    defer packed_bytes.deinit(std.testing.allocator);
    var ranges: std.ArrayList(sentencepiece.pre_tokenizer.Range) = .empty;
    defer ranges.deinit(std.testing.allocator);
    try model.chars_map.normalize(std.testing.allocator, text[0 .. 16 * 1024], &normalized);
    try sentencepiece.pre_tokenizer.split(
        std.testing.allocator,
        normalized.items,
        &packed_bytes,
        &ranges,
    );
    var scratch: viterbi.Scratch = .empty;
    defer scratch.deinit(std.testing.allocator);
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(std.testing.allocator);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    var checked: u32 = 0;
    const no_viterbi_stats: viterbi.StatsParameter = if (builtin.is_test) null else {};
    for (ranges.items) |range| {
        const piece = packed_bytes.items[range.start..range.end];
        expected.clearRetainingCapacity();
        try model.vocabulary.encodeCurrentIsolated(
            std.testing.allocator,
            std.testing.allocator,
            &scratch,
            piece,
            &expected,
            .{ .use_certified = false, .stats = no_viterbi_stats },
        );
        for ([_]viterbi.Kernel{ .ac_outputs, .ac_outputs_ring }) |kernel| {
            actual.clearRetainingCapacity();
            var stats: viterbi.EncodeStats = .{};
            try model.vocabulary.encodeAcDiagnostic(
                std.testing.allocator,
                std.testing.allocator,
                &scratch,
                piece,
                &actual,
                kernel,
                false,
                &stats,
            );
            try std.testing.expectEqualSlices(u32, expected.items, actual.items);
            try std.testing.expect(stats.ac_candidate_edges > 0);
            try std.testing.expectEqual(@as(u64, 0), stats.ac_certified_bypasses);
        }
        checked += 1;
    }
    try std.testing.expect(checked > 100);
}

test "E6 current selection never constructs optional matcher state" {
    var model = try loadFixtureModel(std.testing.allocator);
    defer model.deinit();
    try std.testing.expectEqual(viterbi.Kernel.current, model.vocabulary.kernel);
    try std.testing.expect(model.vocabulary.ac_matcher == null);
    try std.testing.expect(model.vocabulary.ac_compact_matcher == null);
    try std.testing.expect(model.vocabulary.dominance_audit == null);
    try selectKernel(&model, "current", "full");
    try selectDominance(&model, "off", "masked", false);
    try std.testing.expect(model.vocabulary.ac_matcher == null);
    try std.testing.expect(model.vocabulary.ac_compact_matcher == null);
    try std.testing.expect(model.vocabulary.dominance_audit == null);
    try std.testing.expect(model.vocabulary.acCompilationStats() == null);
    try std.testing.expect(model.vocabulary.acCompactCompilationStats() == null);
}

test "E6 HF oracle golden IDs match both AC variants" {
    var model = try loadFixtureModel(std.testing.allocator);
    defer model.deinit();
    try std.testing.expectEqual(viterbi.Kernel.current, model.vocabulary.kernel);
    try std.testing.expectError(
        error.InvalidKernel,
        selectKernel(&model, "unknown", "full"),
    );
    try std.testing.expectError(
        error.InvalidKernelConfiguration,
        selectKernel(&model, "current", "ring"),
    );

    const categories = [_]struct { path: []const u8, count: usize }{
        .{ .path = "tests/fixtures/golden-t5-base/core_grammar.jsonl", .count = 1346 },
        .{ .path = "tests/fixtures/golden-t5-base/pathological.jsonl", .count = 20 },
        .{ .path = "tests/fixtures/golden-t5-base/corpus_sample.jsonl", .count = 40 },
    };
    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(std.testing.allocator);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    var expected_decoded: std.ArrayList(u8) = .empty;
    defer expected_decoded.deinit(std.testing.allocator);
    var actual_decoded: std.ArrayList(u8) = .empty;
    defer actual_decoded.deinit(std.testing.allocator);
    for (categories) |category| {
        const contents = try std.Io.Dir.cwd().readFileAlloc(
            std.testing.io,
            category.path,
            std.testing.allocator,
            .limited(64 * 1024 * 1024),
        );
        defer std.testing.allocator.free(contents);
        var record_count: usize = 0;
        var lines = std.mem.splitScalar(u8, contents, '\n');
        while (lines.next()) |line| {
            if (line.len == 0) continue;
            var parsed = try std.json.parseFromSlice(
                GoldenRecord,
                std.testing.allocator,
                line,
                .{},
            );
            defer parsed.deinit();
            input.clearRetainingCapacity();
            expected_decoded.clearRetainingCapacity();
            try appendHexDecoded(std.testing.allocator, parsed.value.input_hex, &input);
            try appendHexDecoded(
                std.testing.allocator,
                parsed.value.decoded_hex,
                &expected_decoded,
            );
            for ([_][]const u8{ "full", "ring" }) |layout| {
                actual.clearRetainingCapacity();
                actual_decoded.clearRetainingCapacity();
                try selectKernel(&model, "ac_outputs", layout);
                try encode(&model, input.items, &actual);
                try std.testing.expectEqualSlices(u32, parsed.value.ids, actual.items);
                try decode(&model, actual.items, &actual_decoded);
                try std.testing.expectEqualSlices(
                    u8,
                    expected_decoded.items,
                    actual_decoded.items,
                );
            }
            record_count += 1;
        }
        try std.testing.expectEqual(category.count, record_count);
    }
    try selectKernel(&model, "current", "full");
}

fn expectDominanceVocabularyIds(model: *Model, piece: []const u8) !void {
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(std.testing.allocator);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    var scratch: viterbi.Scratch = .empty;
    defer scratch.deinit(std.testing.allocator);
    const no_viterbi_stats: viterbi.StatsParameter = if (builtin.is_test) null else {};
    try selectDominance(model, "off", "masked", false);
    try model.vocabulary.setKernel(.current);
    try model.vocabulary.encodeWithScratch(
        std.testing.allocator,
        std.testing.allocator,
        &scratch,
        piece,
        &expected,
        .{ .use_certified = false, .stats = no_viterbi_stats },
    );
    const cases = [_]struct {
        kernel: viterbi.Kernel,
        layout: viterbi.DominanceLayout,
    }{
        .{ .kernel = .current, .layout = .masked },
        .{ .kernel = .ac_outputs, .layout = .masked },
        .{ .kernel = .ac_outputs, .layout = .compact },
        .{ .kernel = .ac_outputs_ring, .layout = .masked },
        .{ .kernel = .ac_outputs_ring, .layout = .compact },
    };
    for (cases) |case| {
        try model.vocabulary.setKernel(case.kernel);
        try model.vocabulary.setDominance(.certified, case.layout, false, .deterministic);
        actual.clearRetainingCapacity();
        try model.vocabulary.encodeWithScratch(
            std.testing.allocator,
            std.testing.allocator,
            &scratch,
            piece,
            &actual,
            .{ .use_certified = false, .stats = no_viterbi_stats },
        );
        try std.testing.expectEqualSlices(u32, expected.items, actual.items);
    }
}

fn expectDominancePublicIds(model: *Model, text: []const u8) !void {
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(std.testing.allocator);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    try selectDominance(model, "off", "masked", false);
    try selectKernel(model, "current", "full");
    try encode(model, text, &expected);
    const cases = [_]struct {
        kernel: viterbi.Kernel,
        layout: viterbi.DominanceLayout,
    }{
        .{ .kernel = .current, .layout = .masked },
        .{ .kernel = .ac_outputs, .layout = .masked },
        .{ .kernel = .ac_outputs, .layout = .compact },
        .{ .kernel = .ac_outputs_ring, .layout = .compact },
    };
    for (cases) |case| {
        try model.vocabulary.setKernel(case.kernel);
        try model.vocabulary.setDominance(.certified, case.layout, false, .deterministic);
        actual.clearRetainingCapacity();
        try encode(model, text, &actual);
        try std.testing.expectEqualSlices(u32, expected.items, actual.items);
    }
    try selectDominance(model, "off", "masked", false);
    try selectKernel(model, "current", "full");
}

test "E7 T5 certificates preserve current and AC lattices in context" {
    var model = try loadFixtureModel(std.testing.allocator);
    defer model.deinit();
    try ensureDominanceAudit(&model);
    const audit = model.vocabulary.dominance_audit.?;
    try std.testing.expectEqual(@as(u32, 31855), audit.ordinary_count);
    try std.testing.expectEqual(@as(u32, 2), audit.raw_count);
    try std.testing.expectEqual(@as(u32, 2), audit.proven_count);
    try std.testing.expect(audit.isStaticallySuppressed(6385));
    try std.testing.expect(audit.isStaticallySuppressed(8853));
    const original_minimum = model.vocabulary.min_score;
    const probes = [_][]const u8{
        "▁Its",
        "▁mes",
        "x▁Its",
        "▁Itsx",
        "x▁Its▁mesy",
        "▁Its▁Its▁mes▁mes",
        "🤖▁Its😀▁mes🚀",
        "a\u{0301}▁Its\u{0301}▁mes",
    };
    for ([_]viterbi.DominanceLayout{ .masked, .compact }) |layout| {
        try model.vocabulary.setDominance(.certified, layout, false, .deterministic);
        for (probes) |probe| {
            try expectDominanceVocabularyIds(&model, probe);
            try model.vocabulary.setDominance(.certified, layout, false, .deterministic);
            _ = try expectAcLatticeForPretoken(&model, probe);
        }
    }
    try std.testing.expectEqual(original_minimum, model.vocabulary.min_score);
    try selectDominance(&model, "off", "masked", false);
}

fn traceHasEdge(trace: *const viterbi.Trace, id: u32, begin: usize, end: usize) bool {
    for (trace.edges.items) |edge| {
        if (edge.id == id and edge.kind == .known and edge.begin == begin and edge.end == end) {
            return true;
        }
    }
    return false;
}

fn expectDominanceDomainBoundary(model: *Model, id: u32, byte_len: usize) !void {
    const surface = model.vocabulary.string(id);
    const input = try std.testing.allocator.alloc(u8, byte_len);
    defer std.testing.allocator.free(input);
    @memset(input, 'a');
    @memcpy(input[byte_len - surface.len ..], surface);
    var scratch: viterbi.Scratch = .empty;
    defer scratch.deinit(std.testing.allocator);
    var off_trace: viterbi.Trace = .empty;
    defer off_trace.deinit(std.testing.allocator);
    try selectDominance(model, "off", "masked", false);
    try model.vocabulary.traceCurrentLattice(
        std.testing.allocator,
        &scratch,
        input,
        &off_trace,
    );
    const direct_begin = byte_len - surface.len;
    try std.testing.expect(traceHasEdge(&off_trace, id, direct_begin, byte_len));
    var expected_ids: std.ArrayList(u32) = .empty;
    defer expected_ids.deinit(std.testing.allocator);
    const no_viterbi_stats: viterbi.StatsParameter = if (builtin.is_test) null else {};
    try model.vocabulary.encodeCurrentIsolated(
        std.testing.allocator,
        std.testing.allocator,
        &scratch,
        input,
        &expected_ids,
        .{ .use_certified = false, .stats = no_viterbi_stats },
    );

    for ([_]viterbi.DominanceLayout{ .masked, .compact }) |layout| {
        try model.vocabulary.setDominance(.certified, layout, false, .deterministic);
        var current_trace: viterbi.Trace = .empty;
        defer current_trace.deinit(std.testing.allocator);
        try model.vocabulary.traceCurrentLattice(
            std.testing.allocator,
            &scratch,
            input,
            &current_trace,
        );
        try std.testing.expectEqual(
            byte_len == 4097,
            traceHasEdge(&current_trace, id, direct_begin, byte_len),
        );
        for ([_]viterbi.Kernel{ .ac_outputs, .ac_outputs_ring }) |kernel| {
            try model.vocabulary.setKernel(kernel);
            var ac_trace: viterbi.Trace = .empty;
            defer ac_trace.deinit(std.testing.allocator);
            var actual_ids: std.ArrayList(u32) = .empty;
            defer actual_ids.deinit(std.testing.allocator);
            try model.vocabulary.traceAcLattice(
                std.testing.allocator,
                std.testing.allocator,
                &scratch,
                input,
                &actual_ids,
                kernel,
                &ac_trace,
            );
            try std.testing.expectEqual(
                byte_len == 4097,
                traceHasEdge(&ac_trace, id, direct_begin, byte_len),
            );
            try viterbi.expectTracesEqual(
                std.testing.allocator,
                &current_trace,
                &ac_trace,
            );
            try std.testing.expectEqualSlices(u32, expected_ids.items, actual_ids.items);
            if (byte_len == 4097) {
                try viterbi.expectTracesEqual(
                    std.testing.allocator,
                    &off_trace,
                    &current_trace,
                );
                try viterbi.expectTracesEqual(
                    std.testing.allocator,
                    &off_trace,
                    &ac_trace,
                );
            }
        }
    }
}

test "E7 exact domain boundary restores direct edges on every AC layout" {
    var model = try loadFixtureModel(std.testing.allocator);
    defer model.deinit();
    try ensureDominanceAudit(&model);
    for ([_]u32{ 6385, 8853 }) |id| {
        try expectDominanceDomainBoundary(&model, id, 4096);
        try expectDominanceDomainBoundary(&model, id, 4097);
    }
}

test "E7 domain fallback and every original decode ID remain unchanged" {
    var model = try loadFixtureModel(std.testing.allocator);
    defer model.deinit();
    try ensureDominanceAudit(&model);
    const input: [5000]u8 = @splat('a');
    try expectDominanceVocabularyIds(&model, &input);
    try model.vocabulary.setKernel(.current);
    try model.vocabulary.setDominance(.certified, .masked, false, .deterministic);
    var scratch: viterbi.Scratch = .empty;
    defer scratch.deinit(std.testing.allocator);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(std.testing.allocator);
    var stats: viterbi.EncodeStats = .{};
    try model.vocabulary.encodeWithScratch(
        std.testing.allocator,
        std.testing.allocator,
        &scratch,
        &input,
        &ids,
        .{ .use_certified = false, .stats = &stats },
    );
    try std.testing.expectEqual(@as(u64, 1), stats.e7_domain_fallbacks);

    var expected: std.ArrayList(u8) = .empty;
    defer expected.deinit(std.testing.allocator);
    var actual: std.ArrayList(u8) = .empty;
    defer actual.deinit(std.testing.allocator);
    try selectDominance(&model, "off", "masked", false);
    for (0..model.vocabulary.len()) |id_index| {
        const id: u32 = @intCast(id_index);
        try decode(&model, &.{id}, &expected);
    }
    try model.vocabulary.setDominance(.certified, .compact, false, .deterministic);
    for (0..model.vocabulary.len()) |id_index| {
        const id: u32 = @intCast(id_index);
        try decode(&model, &.{id}, &actual);
    }
    try std.testing.expectEqualSlices(u8, expected.items, actual.items);
}

test "E7 certified full fixture IDs match current on every kernel layout" {
    var model = try loadFixtureModel(std.testing.allocator);
    defer model.deinit();
    try ensureDominanceAudit(&model);
    const paths = [_][]const u8{
        "fixtures/english.txt",
        "fixtures/chinese.txt",
        "fixtures/math-latex.txt",
    };
    for (paths) |path| {
        const text = try std.Io.Dir.cwd().readFileAlloc(
            std.testing.io,
            path,
            std.testing.allocator,
            .limited(64 * 1024 * 1024),
        );
        defer std.testing.allocator.free(text);
        try expectDominancePublicIds(&model, text);
    }
}

test "E7 HF golden IDs and decode bytes match certified variants" {
    var model = try loadFixtureModel(std.testing.allocator);
    defer model.deinit();
    try ensureDominanceAudit(&model);
    const categories = [_][]const u8{
        "tests/fixtures/golden-t5-base/core_grammar.jsonl",
        "tests/fixtures/golden-t5-base/pathological.jsonl",
        "tests/fixtures/golden-t5-base/corpus_sample.jsonl",
    };
    const cases = [_]struct {
        kernel: viterbi.Kernel,
        layout: viterbi.DominanceLayout,
    }{
        .{ .kernel = .current, .layout = .masked },
        .{ .kernel = .ac_outputs, .layout = .masked },
        .{ .kernel = .ac_outputs, .layout = .compact },
    };
    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(std.testing.allocator);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    var expected_decoded: std.ArrayList(u8) = .empty;
    defer expected_decoded.deinit(std.testing.allocator);
    var actual_decoded: std.ArrayList(u8) = .empty;
    defer actual_decoded.deinit(std.testing.allocator);
    for (categories) |path| {
        const contents = try std.Io.Dir.cwd().readFileAlloc(
            std.testing.io,
            path,
            std.testing.allocator,
            .limited(64 * 1024 * 1024),
        );
        defer std.testing.allocator.free(contents);
        var lines = std.mem.splitScalar(u8, contents, '\n');
        while (lines.next()) |line| {
            if (line.len == 0) continue;
            var parsed = try std.json.parseFromSlice(
                GoldenRecord,
                std.testing.allocator,
                line,
                .{},
            );
            defer parsed.deinit();
            input.clearRetainingCapacity();
            expected_decoded.clearRetainingCapacity();
            try appendHexDecoded(std.testing.allocator, parsed.value.input_hex, &input);
            try appendHexDecoded(
                std.testing.allocator,
                parsed.value.decoded_hex,
                &expected_decoded,
            );
            for (cases) |case| {
                try model.vocabulary.setKernel(case.kernel);
                try model.vocabulary.setDominance(.certified, case.layout, false, .deterministic);
                actual.clearRetainingCapacity();
                actual_decoded.clearRetainingCapacity();
                try encode(&model, input.items, &actual);
                try std.testing.expectEqualSlices(u32, parsed.value.ids, actual.items);
                try decode(&model, actual.items, &actual_decoded);
                try std.testing.expectEqualSlices(u8, expected_decoded.items, actual_decoded.items);
            }
        }
    }
    try selectDominance(&model, "off", "masked", false);
}

test "production environment selects AC and certified backends with identical IDs" {
    const source = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "vendor/tokbench/data/models/t5-base/tokenizer.json",
        std.testing.allocator,
        .limited(32 * 1024 * 1024),
    );
    defer std.testing.allocator.free(source);
    var empty = std.process.Environ.Map.init(std.testing.allocator);
    defer empty.deinit();
    var control = try compileFromJsonWithEnvironment(std.testing.allocator, source, &empty);
    defer control.deinit();
    try std.testing.expectEqual(viterbi.Kernel.current, control.vocabulary.kernel);
    try std.testing.expectEqual(dominance.Mode.off, control.vocabulary.dominance_mode);
    try std.testing.expect(control.vocabulary.ac_matcher == null);
    try std.testing.expect(control.vocabulary.dominance_audit == null);

    var ac_environment = std.process.Environ.Map.init(std.testing.allocator);
    defer ac_environment.deinit();
    try ac_environment.put("ZZTOK_UNIGRAM_KERNEL", "ac_outputs");
    var ac_model = try compileFromJsonWithEnvironment(
        std.testing.allocator,
        source,
        &ac_environment,
    );
    defer ac_model.deinit();
    try std.testing.expectEqual(viterbi.Kernel.ac_outputs, ac_model.vocabulary.kernel);
    try std.testing.expect(ac_model.vocabulary.ac_matcher != null);

    const input = "hello ▁Its ▁mes 🤖";
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(std.testing.allocator);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    try encode(&control, input, &expected);
    try encode(&ac_model, input, &actual);
    try std.testing.expectEqualSlices(u32, expected.items, actual.items);
    var report = ac_model.backendReport();
    try std.testing.expectEqual(@as(?f64, 1.0), report.ac_fraction);

    var certified_environment = std.process.Environ.Map.init(std.testing.allocator);
    defer certified_environment.deinit();
    try certified_environment.put("ZZTOK_UNIGRAM_KERNEL", "ac_outputs");
    try certified_environment.put("ZZTOK_DOMINANCE", "certified");
    var certified = try compileFromJsonWithEnvironment(
        std.testing.allocator,
        source,
        &certified_environment,
    );
    defer certified.deinit();
    actual.clearRetainingCapacity();
    try encode(&certified, input, &actual);
    try std.testing.expectEqualSlices(u32, expected.items, actual.items);
    report = certified.backendReport();
    try std.testing.expectEqual(@as(?f64, 1.0), report.ac_fraction);
    try std.testing.expectEqual(@as(?f64, 1.0), report.certified_fraction);
    const audit = certified.vocabulary.dominance_audit.?;
    try std.testing.expect(audit.isStaticallySuppressed(6385));
    try std.testing.expect(audit.isStaticallySuppressed(8853));

    var scratch: viterbi.Scratch = .empty;
    defer scratch.deinit(std.testing.allocator);
    var trace: viterbi.Trace = .empty;
    defer trace.deinit(std.testing.allocator);
    var trace_ids: std.ArrayList(u32) = .empty;
    defer trace_ids.deinit(std.testing.allocator);
    try certified.vocabulary.traceAcLattice(
        std.testing.allocator,
        std.testing.allocator,
        &scratch,
        "▁Its",
        &trace_ids,
        .ac_outputs,
        &trace,
    );
    try std.testing.expect(!traceHasEdge(&trace, 6385, 0, "▁Its".len));

    var invalid_certified = std.process.Environ.Map.init(std.testing.allocator);
    defer invalid_certified.deinit();
    try invalid_certified.put("ZZTOK_DOMINANCE", "certified");
    try std.testing.expectError(
        error.InvalidDominanceConfiguration,
        compileFromJsonWithEnvironment(std.testing.allocator, source, &invalid_certified),
    );
    var invalid_ring = std.process.Environ.Map.init(std.testing.allocator);
    defer invalid_ring.deinit();
    try invalid_ring.put("ZZTOK_UNIGRAM_LAYOUT", "ring");
    try std.testing.expectError(
        error.InvalidKernelConfiguration,
        compileFromJsonWithEnvironment(std.testing.allocator, source, &invalid_ring),
    );
}

test "compileFromJson accepts the legacy fixture and rejects another pipeline" {
    // Loading the real 32K vocabulary verifies dense ids, scores, all 103
    // aliases, the chars map, and every serialized pipeline component.
    var model = try loadFixtureModel(std.testing.allocator);
    defer model.deinit();
    try std.testing.expectEqual(@as(u32, 32100), model.vocabLen());
    try std.testing.expectEqualStrings("<pad>", try model.vocabString(0));
    try std.testing.expectEqualStrings("▁", try model.vocabString(3));
    try std.testing.expectEqualStrings("<extra_id_0>", try model.vocabString(32099));

    const source = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "vendor/tokbench/data/models/t5-base/tokenizer.json",
        std.testing.allocator,
        .limited(32 * 1024 * 1024),
    );
    defer std.testing.allocator.free(source);
    const type_position = std.mem.indexOf(u8, source, "\"Precompiled\"").?;
    @memcpy(source[type_position + 1 ..][0.."Precompiled".len], "Unsupported");
    try std.testing.expectError(
        error.UnsupportedPipeline,
        compileFromJson(std.testing.allocator, source),
    );
    try std.testing.expectError(
        error.InvalidJson,
        compileFromJson(std.testing.allocator, "{"),
    );
}

test "ASCII actions and every ASCII pair match the materialized frontend" {
    // Model-load certification covers all 128 entries. Exhaustive pairs prove
    // the UAX #29 fast boundary, especially CR-LF, against the old pipeline.
    var model = try loadFixtureModel(std.testing.allocator);
    defer model.deinit();
    var scratch: FrontendReferenceScratch = .{};
    defer scratch.deinit(std.testing.allocator);

    try std.testing.expectEqual(
        @as(u16, 128),
        model.frontend.certifiedCount() + model.frontend.genericCount(),
    );
    try std.testing.expect(model.frontend.certifiedCount() > 0);
    try std.testing.expect(model.frontend.genericCount() >= 2);

    for (0..128) |first_index| {
        const first: u8 = @intCast(first_index);
        const first_scalar = [1]u8{first};
        scratch.normalized.clearRetainingCapacity();
        try model.chars_map.normalize(
            std.testing.allocator,
            &first_scalar,
            &scratch.normalized,
        );
        const action = model.frontend.actions[first_index];
        switch (action.kind) {
            .identity => try std.testing.expectEqualStrings(
                &first_scalar,
                scratch.normalized.items,
            ),
            .replacement => try std.testing.expectEqualStrings(
                action.bytes,
                scratch.normalized.items,
            ),
            .generic => {},
        }
        try expectFrontendMatchesReference(&model, &first_scalar, &scratch);

        for (0..128) |second_index| {
            const pair = [2]u8{ first, @intCast(second_index) };
            try expectFrontendMatchesReference(&model, &pair, &scratch);
        }
    }
}

test "streaming frontend matches benchmark corpus pretokens exactly" {
    // These are byte-level pretoken differentials, so even multi-megabyte
    // corpora do not spend test time recomputing an independent Viterbi DP.
    var model = try loadFixtureModel(std.testing.allocator);
    defer model.deinit();
    var scratch: FrontendReferenceScratch = .{};
    defer scratch.deinit(std.testing.allocator);
    const paths = [_][]const u8{
        "fixtures/english.txt",
        "fixtures/chinese.txt",
        "fixtures/agentic-swe.txt",
    };
    for (paths) |path| {
        const text = try std.Io.Dir.cwd().readFileAlloc(
            std.testing.io,
            path,
            std.testing.allocator,
            .limited(64 * 1024 * 1024),
        );
        defer std.testing.allocator.free(text);
        try expectFrontendMatchesReference(&model, text, &scratch);
    }
}

test "adversarial Unicode metaspace and added gaps match reference ids" {
    // Each probe crosses a normalization or pretoken boundary that an ASCII
    // shortcut could plausibly mishandle. Both pretoken bytes and final ids
    // are checked, with unknown fusion restarting at every pretoken.
    var model = try loadFixtureModel(std.testing.allocator);
    defer model.deinit();
    var scratch: FrontendReferenceScratch = .{};
    defer scratch.deinit(std.testing.allocator);
    const probes = [_][]const u8{
        "",
        "ordinary ASCII words, punctuation 12345 and symbols !@#$%^&*()",
        "cafe\u{0301} re\u{0301}sume\u{0301} Ａ\u{0301} Ａ\u{0301}\u{0301}",
        "\r\n\r\na\r\nb\ra\nb\r\r\n\n",
        "a\u{0009}b\u{000a}c\u{000b}d\u{000c}e\u{000d}f\u{0020}g\u{0085}h" ++
            "\u{00a0}i\u{1680}j\u{2000}k\u{2001}l\u{2002}m\u{2003}n" ++
            "\u{2004}o\u{2005}p\u{2006}q\u{2007}r\u{2008}s\u{2009}t" ++
            "\u{200a}u\u{2028}v\u{2029}w\u{202f}x\u{205f}y\u{3000}z",
        "hello▁world ▁ ▁▁ x▁y ▁already",
        "e\u{0301} \u{0301}e a\u{200d}🚀 👩\u{200d}🚀 🇷🇸🇮🇴 a\u{200b}b",
        "क्क क\u{094d}\u{200c}क क\u{094d}\u{200d}क",
        "🤖😀 🤖😀 🤖😀🚀",
        "a🤖<pad>b☃</s>c<extra_id_0>d",
        "<pad>e\u{0301}<unk>\r\nx<extra_id_99>▁y",
        "\x00\x01\x1f\x7f a\x00b\x7fc",
        "oœuf ﬁnance ＡＢＣ １２３ Привет мир",
    };
    for (probes) |probe| {
        try expectFrontendMatchesReference(&model, probe, &scratch);
        try expectEncodeMatchesReference(&model, probe);
    }
}

test "randomized ASCII run chunks preserve every materialized pretoken" {
    // Limits as small as one force arbitrary splits inside otherwise bulk-
    // copied runs, including transitions into decomposed clusters and markers.
    const text = "alpha beta gamma delta epsilon cafe\u{0301} x▁y " ++
        "punctuation-and-digits-0123456789 🤖emoji zeta";
    var model = try loadFixtureModel(std.testing.allocator);
    defer model.deinit();
    var scratch: FrontendReferenceScratch = .{};
    defer scratch.deinit(std.testing.allocator);
    var random_state: u64 = 0xd1b54a32d192ed03;
    for (0..64) |_| {
        random_state = random_state *% 6364136223846793005 +% 1442695040888963407;
        const limit = 1 + @as(usize, @intCast(random_state % 65));
        try expectFrontendMatchesReferenceLimit(&model, text, &scratch, limit);
    }
}

test "randomized whitespace chunk splits preserve the complete id stream" {
    // Public encode calls may only be split between WhitespaceSplit words;
    // splitting inside a word or grapheme intentionally changes SentencePiece
    // semantics. Randomized cuts on both sides of separators exercise carry
    // drainage and per-call finalization without changing that contract.
    const text = "alpha beta  gamma delta   epsilon zeta eta theta " ++
        "iota kappa lambda mu nu xi omicron pi rho sigma tau";
    var model = try loadFixtureModel(std.testing.allocator);
    defer model.deinit();
    var whole: std.ArrayList(u32) = .empty;
    defer whole.deinit(std.testing.allocator);
    var chunked: std.ArrayList(u32) = .empty;
    defer chunked.deinit(std.testing.allocator);
    try encodeReferenceForTest(&model, text, &whole);

    var random_state: u64 = 0x9e3779b97f4a7c15;
    for (0..64) |_| {
        chunked.clearRetainingCapacity();
        var chunk_start: usize = 0;
        while (chunk_start < text.len) {
            random_state = random_state *% 6364136223846793005 +% 1442695040888963407;
            var chunk_end = chunk_start + 1 + @as(
                usize,
                @intCast(random_state % (text.len - chunk_start)),
            );
            while (chunk_end < text.len and text[chunk_end] != ' ') {
                chunk_end += 1;
            }
            if (chunk_end < text.len and (random_state & 1) != 0) chunk_end += 1;
            try encode(&model, text[chunk_start..chunk_end], &chunked);
            chunk_start = chunk_end;
        }
        try std.testing.expectEqualSlices(u32, whole.items, chunked.items);
    }
}

test "streaming scratch high water is independent of document word count" {
    // Repeated short words previously allocated normalized, metaspace, and
    // range buffers proportional to the whole gap. Only the largest pretoken
    // now survives between cache/DP invocations.
    var model = try loadFixtureModel(std.testing.allocator);
    defer model.deinit();
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(std.testing.allocator);
    for (0..128) |_| try text.appendSlice(std.testing.allocator, "hello ");
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(std.testing.allocator);
    var stats: EncodeStats = .{};
    try encodeForTest(&model, text.items, &ids, &stats);
    try std.testing.expectEqual(@as(u64, 128), stats.pretokens);
    try std.testing.expect(stats.pretoken_buffer_high_water > 0);
    try std.testing.expect(
        stats.pretoken_buffer_high_water < @as(u64, @intCast(text.items.len)),
    );
}

test "T5 unit probes cover Viterbi unknowns whitespace specials and decode" {
    // These examples isolate semantics independently of the exhaustive golden
    // categories, including no-template EOS and fail-closed invalid ids.
    var model = try loadFixtureModel(std.testing.allocator);
    defer model.deinit();
    const probes = [_]struct { input: []const u8, ids: []const u32 }{
        .{ .input = "", .ids = &.{} },
        .{ .input = "hello", .ids = &.{21820} },
        .{ .input = "hello   world", .ids = &.{ 21820, 296 } },
        .{ .input = "tokenization", .ids = &.{ 14145, 1707 } },
        .{ .input = "internationalization", .ids = &.{ 1038, 1707 } },
        .{ .input = "🤖😀🚀", .ids = &.{ 3, 2 } },
        .{ .input = "a🤖b😀c", .ids = &.{ 3, 9, 2, 115, 2, 75 } },
        .{ .input = "hello▁world", .ids = &.{ 21820, 296 } },
        .{ .input = "before <pad> after", .ids = &.{ 274, 0, 227 } },
        .{ .input = "<pad></s><unk><extra_id_0>", .ids = &.{ 0, 1, 2, 32099 } },
        .{ .input = "ＡＢＣ １２３", .ids = &.{ 14213, 3, 14574 } },
        .{ .input = "cafe\u{0301} re\u{0301}sume\u{0301}", .ids = &.{ 11949, 1417, 4078, 154 } },
        .{ .input = "-------", .ids = &.{ 3, 14817, 14817, 18 } },
        .{ .input = "----------", .ids = &.{ 3, 14817, 14817, 18, 14817 } },
    };
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    for (probes) |probe| {
        actual.clearRetainingCapacity();
        try encode(&model, probe.input, &actual);
        try std.testing.expectEqualSlices(u32, probe.ids, actual.items);
    }
    try std.testing.expectError(error.InvalidUtf8, encode(&model, &.{0xff}, &actual));

    var decoded: std.ArrayList(u8) = .empty;
    defer decoded.deinit(std.testing.allocator);
    try decode(&model, &.{ 21820, 296, 1 }, &decoded);
    try std.testing.expectEqualStrings("hello world</s>", decoded.items);
    decoded.clearRetainingCapacity();
    try decode(&model, &.{ 3, 21820 }, &decoded);
    try std.testing.expectEqualStrings(" hello", decoded.items);
    decoded.clearRetainingCapacity();
    try decode(&model, &.{ 0, 1, 2, 32000, 32099 }, &decoded);
    try std.testing.expectEqualStrings(
        "<pad></s><unk><extra_id_99><extra_id_0>",
        decoded.items,
    );

    decoded.clearRetainingCapacity();
    try decoded.appendSlice(std.testing.allocator, "unchanged");
    try std.testing.expectError(error.InvalidId, decode(&model, &.{ 21820, 32100 }, &decoded));
    try std.testing.expectEqualStrings("unchanged", decoded.items);
}

test "cache hits and misses preserve output allocation ownership" {
    // One id of initial capacity forces growth across miss-to-hit and
    // hit-to-miss transitions in one multi-pretoken gap. A distinct arena makes
    // any scratch-allocator growth of the caller's list visible to the testing
    // allocator instead of relying on production allocator equality.
    var model = try loadFixtureModel(std.testing.allocator);
    defer model.deinit();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var scratch: EncodeScratch = .{};
    defer scratch.deinit(arena.allocator());
    var shadows: ShadowCaches = .{};
    var actual = try std.ArrayList(u32).initCapacity(std.testing.allocator, 1);
    defer actual.deinit(std.testing.allocator);

    try encodeGap(
        &model,
        "hello hello world world tokenization tokenization",
        &actual,
        &scratch,
        &shadows,
        arena.allocator(),
        noStats(),
    );

    try std.testing.expectEqualSlices(
        u32,
        &.{ 21820, 21820, 296, 296, 14145, 1707, 14145, 1707 },
        actual.items,
    );
}

test "cache and certification shadow the exact reference on repeated pretokens" {
    // Repeated ▁hello pieces exercise one cold certified miss followed by two
    // exact-key hits. Shadow mode compares every emitted span with reference DP.
    var model = try loadFixtureModel(std.testing.allocator);
    defer model.deinit();
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(std.testing.allocator);
    var stats: EncodeStats = .{};
    try encodeForTest(&model, "hello hello hello", &actual, &stats);

    try std.testing.expectEqualSlices(u32, &.{ 21820, 21820, 21820 }, actual.items);
    try std.testing.expectEqual(@as(u64, 1), stats.documents);
    try std.testing.expectEqual(@as(u64, 1), stats.gaps);
    try std.testing.expectEqual(@as(u64, 3), stats.pretokens);
    try std.testing.expectEqual(@as(u64, 1), stats.cache_misses);
    try std.testing.expectEqual(@as(u64, 2), stats.cache_hits);
    try std.testing.expectEqual(@as(u64, 1), stats.optimized_viterbi.calls);
    try std.testing.expectEqual(@as(u64, 1), stats.optimized_viterbi.certified_bypasses);
    try std.testing.expectEqual(@as(u64, 3), stats.reference_viterbi.calls);
    try std.testing.expectEqual(@as(u64, 3), stats.reference_viterbi.whole_terminal_hits);
    try std.testing.expectEqual(@as(u64, 3), stats.reference_viterbi.certified_terminal_hits);
    try std.testing.expectEqual(stats.cache_hits, stats.cache_simulations[2].hits);
    try std.testing.expect(stats.certified_terminals > 0);
    try std.testing.expectEqual(model.vocabulary.len(), stats.vocabulary_terminals);
}

test "all five T5 golden categories match encode ids and decode bytes" {
    // Paths are relative to the repository root. Every required category has
    // an exact nonzero record count, and every record also checks decode (a
    // stronger gate than the requested decoded_hex sample).
    var model = try loadFixtureModel(std.testing.allocator);
    defer model.deinit();
    const categories = [_]struct { path: []const u8, count: usize }{
        .{ .path = "tests/fixtures/golden-t5-base/core_grammar.jsonl", .count = 1346 },
        .{ .path = "tests/fixtures/golden-t5-base/added_tokens.jsonl", .count = 11742 },
        .{ .path = "tests/fixtures/golden-t5-base/pathological.jsonl", .count = 20 },
        .{ .path = "tests/fixtures/golden-t5-base/vocab_sample.jsonl", .count = 600 },
        .{ .path = "tests/fixtures/golden-t5-base/corpus_sample.jsonl", .count = 40 },
    };

    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(std.testing.allocator);
    var expected_decoded: std.ArrayList(u8) = .empty;
    defer expected_decoded.deinit(std.testing.allocator);
    var actual_ids: std.ArrayList(u32) = .empty;
    defer actual_ids.deinit(std.testing.allocator);
    var actual_decoded: std.ArrayList(u8) = .empty;
    defer actual_decoded.deinit(std.testing.allocator);

    for (categories) |category| {
        const contents = try std.Io.Dir.cwd().readFileAlloc(
            std.testing.io,
            category.path,
            std.testing.allocator,
            .limited(64 * 1024 * 1024),
        );
        defer std.testing.allocator.free(contents);
        var record_count: usize = 0;
        var lines = std.mem.splitScalar(u8, contents, '\n');
        while (lines.next()) |line| {
            if (line.len == 0) continue;
            var parsed = try std.json.parseFromSlice(
                GoldenRecord,
                std.testing.allocator,
                line,
                .{},
            );
            defer parsed.deinit();

            input.clearRetainingCapacity();
            expected_decoded.clearRetainingCapacity();
            actual_ids.clearRetainingCapacity();
            actual_decoded.clearRetainingCapacity();
            try appendHexDecoded(std.testing.allocator, parsed.value.input_hex, &input);
            try appendHexDecoded(
                std.testing.allocator,
                parsed.value.decoded_hex,
                &expected_decoded,
            );
            try encode(&model, input.items, &actual_ids);
            try std.testing.expectEqualSlices(u32, parsed.value.ids, actual_ids.items);
            try decode(&model, actual_ids.items, &actual_decoded);
            try std.testing.expectEqualSlices(u8, expected_decoded.items, actual_decoded.items);
            record_count += 1;
        }
        try std.testing.expectEqual(category.count, record_count);
    }
}
