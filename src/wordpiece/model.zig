const std = @import("std");
const builtin = @import("builtin");
const linmaxmatch = @import("linmaxmatch.zig");
const multibyte = @import("multibyte.zig");
const resolved = @import("resolved.zig");
const reverse_ac = @import("reverse_ac.zig");
const pipeline = @import("pipeline.zig");
const utf8 = @import("utf8.zig");

pub const CompileError = error{
    OutOfMemory,
    InvalidJson,
    UnsupportedPipeline,
    InvalidVocab,
    InvalidKernelConfig,
};

/// The fused front end provisions exactly enough storage for this configured
/// limit. Other limits are rejected during compilation rather than clamped.
pub const max_input_chars_per_word: u32 = 100;

pub const Kernel = enum {
    current,
    resolved,
    reverse_ac,
};

pub const AddedToken = struct {
    id: u32,
    content: []const u8,
};

// Matcher order is longest first. The contents are static because compilation
// accepts exactly these five entries and verifies their aliases in the vocab.
const pinned_added = [5]AddedToken{
    .{ .id = 103, .content = "[MASK]" },
    .{ .id = 0, .content = "[PAD]" },
    .{ .id = 100, .content = "[UNK]" },
    .{ .id = 101, .content = "[CLS]" },
    .{ .id = 102, .content = "[SEP]" },
};

const BytesIndex = struct {
    slots: []u32,
    prefix_len: u8,

    fn build(
        allocator: std.mem.Allocator,
        vocab_strings: []const u8,
        vocab_offsets: []const u32,
        prefix_len: u8,
    ) CompileError!BytesIndex {
        std.debug.assert(prefix_len == 0 or prefix_len == 2);
        const vocab_len = vocab_offsets.len - 1;
        var capacity: usize = 1;
        while (capacity / 2 < vocab_len) {
            if (capacity > std.math.maxInt(usize) / 2) return error.InvalidVocab;
            capacity *= 2;
        }
        const slots = try allocator.alloc(u32, capacity);
        errdefer allocator.free(slots);
        @memset(slots, 0);

        const result = BytesIndex{ .slots = slots, .prefix_len = prefix_len };
        for (0..vocab_len) |id| {
            const full_bytes = entryBytes(vocab_strings, vocab_offsets, 0, id);
            if (prefix_len == 2) {
                if (!std.mem.startsWith(u8, full_bytes, "##")) continue;
            }
            const bytes = entryBytes(vocab_strings, vocab_offsets, prefix_len, id);
            var slot = initialSlot(result.slots, bytes);
            var probes: usize = 0;
            var inserted = false;
            while (probes < result.slots.len) : (probes += 1) {
                const slot_value = result.slots[slot];
                if (slot_value == 0) {
                    result.slots[slot] = @intCast(id + 1);
                    inserted = true;
                    break;
                }
                const other_id: usize = slot_value - 1;
                const other = entryBytes(
                    vocab_strings,
                    vocab_offsets,
                    prefix_len,
                    other_id,
                );
                if (std.mem.eql(u8, bytes, other)) return error.InvalidVocab;
                slot = (slot + 1) & (result.slots.len - 1);
            }
            if (!inserted) return error.InvalidVocab;
        }
        return result;
    }

    fn deinit(self: *BytesIndex, allocator: std.mem.Allocator) void {
        allocator.free(self.slots);
        self.* = undefined;
    }

    fn get(
        self: *const BytesIndex,
        vocab_strings: []const u8,
        vocab_offsets: []const u32,
        bytes: []const u8,
    ) ?u32 {
        if (self.slots.len == 0) return null;
        var slot = initialSlot(self.slots, bytes);
        var probes: usize = 0;
        while (probes < self.slots.len) : (probes += 1) {
            const slot_value = self.slots[slot];
            if (slot_value == 0) return null;
            const id: usize = slot_value - 1;
            const candidate = entryBytes(
                vocab_strings,
                vocab_offsets,
                self.prefix_len,
                id,
            );
            if (std.mem.eql(u8, bytes, candidate)) return @intCast(id);
            slot = (slot + 1) & (self.slots.len - 1);
        }
        return null;
    }
};

fn initialSlot(slots: []const u32, bytes: []const u8) usize {
    std.debug.assert(slots.len > 0);
    const mask: u64 = slots.len - 1;
    return @intCast(std.hash.Wyhash.hash(0, bytes) & mask);
}

fn entryBytes(
    vocab_strings: []const u8,
    vocab_offsets: []const u32,
    prefix_len: u8,
    id: usize,
) []const u8 {
    std.debug.assert(id + 1 < vocab_offsets.len);
    const start = vocab_offsets[id] + prefix_len;
    const end = vocab_offsets[id + 1];
    std.debug.assert(start <= end);
    std.debug.assert(end <= vocab_strings.len);
    return vocab_strings[start..end];
}

pub const Model = struct {
    vocab_strings: []const u8,
    vocab_offsets: []const u32,
    vocab_len: u32,
    unk_id: u32,
    added: [5]AddedToken,
    base_index: BytesIndex,
    continuation_index: BytesIndex,
    automaton: linmaxmatch.Automaton,
    wp_kernel: Kernel,
    resolved_table: ?resolved.Table,
    reverse_table: ?reverse_ac.Automaton,
    reverse_mode: reverse_ac.Mode,
    reverse_scratch: reverse_ac.ScratchKind,
    multibyte_table: ?multibyte.Table,
    wp_stride: u8,
    multibyte_policy: multibyte.Policy,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *Model) void {
        const allocator = self.allocator;
        if (self.resolved_table) |*table| table.deinit(allocator);
        if (self.reverse_table) |*table| table.deinit(allocator);
        if (self.multibyte_table) |*table| table.deinit(allocator);
        self.automaton.deinit(allocator);
        self.continuation_index.deinit(allocator);
        self.base_index.deinit(allocator);
        allocator.free(self.vocab_offsets);
        allocator.free(self.vocab_strings);
        self.* = undefined;
    }

    pub fn vocabString(self: *const Model, id: u32) []const u8 {
        std.debug.assert(id < self.vocab_len);
        return entryBytes(self.vocab_strings, self.vocab_offsets, 0, id);
    }

    pub fn lookupBase(self: *const Model, bytes: []const u8) ?u32 {
        return self.base_index.get(self.vocab_strings, self.vocab_offsets, bytes);
    }

    pub fn lookupContinuation(self: *const Model, bytes: []const u8) ?u32 {
        return self.continuation_index.get(
            self.vocab_strings,
            self.vocab_offsets,
            bytes,
        );
    }
};

/// Packs an id-indexed vocabulary and builds exact base and continuation maps.
/// This is also the small-model construction primitive used by kernel tests.
pub fn initFromVocab(
    allocator: std.mem.Allocator,
    vocab: []const []const u8,
    unk_id: u32,
) CompileError!Model {
    if (vocab.len == 0) return error.InvalidVocab;
    if (vocab.len > std.math.maxInt(u32)) return error.InvalidVocab;
    if (unk_id >= vocab.len) return error.InvalidVocab;

    var pool_len: usize = 0;
    for (vocab) |bytes| {
        if (bytes.len == 0) return error.InvalidVocab;
        utf8.validate(bytes) catch return error.InvalidVocab;
        const sum = @addWithOverflow(pool_len, bytes.len);
        if (sum[1] != 0) return error.InvalidVocab;
        pool_len = sum[0];
        if (pool_len > std.math.maxInt(u32)) return error.InvalidVocab;
    }

    const vocab_strings = try allocator.alloc(u8, pool_len);
    errdefer allocator.free(vocab_strings);
    const vocab_offsets = try allocator.alloc(u32, vocab.len + 1);
    errdefer allocator.free(vocab_offsets);

    var pool_offset: usize = 0;
    for (vocab, 0..) |bytes, id| {
        vocab_offsets[id] = @intCast(pool_offset);
        @memcpy(vocab_strings[pool_offset..][0..bytes.len], bytes);
        pool_offset += bytes.len;
    }
    vocab_offsets[vocab.len] = @intCast(pool_offset);
    std.debug.assert(pool_offset == pool_len);

    var base_index = try BytesIndex.build(
        allocator,
        vocab_strings,
        vocab_offsets,
        0,
    );
    errdefer base_index.deinit(allocator);
    var continuation_index = try BytesIndex.build(
        allocator,
        vocab_strings,
        vocab_offsets,
        2,
    );
    errdefer continuation_index.deinit(allocator);
    var automaton = try linmaxmatch.build(
        allocator,
        vocab_strings,
        vocab_offsets,
    );
    errdefer automaton.deinit(allocator);
    const kernel_config = try KernelConfig.fromEnvironment(allocator);
    var resolved_table: ?resolved.Table = null;
    if (kernel_config.kernel == .resolved) {
        var profile = try resolved.Profile.collectVocabulary(
            allocator,
            &automaton,
            vocab_strings,
            vocab_offsets,
        );
        defer profile.deinit(allocator);
        resolved_table = try resolved.Table.build(
            allocator,
            &automaton,
            &profile,
            kernel_config.layout,
            kernel_config.budget_bytes,
        );
    }
    errdefer if (resolved_table) |*table| table.deinit(allocator);
    var reverse_table: ?reverse_ac.Automaton = null;
    if (kernel_config.kernel == .reverse_ac) {
        reverse_table = try reverse_ac.Automaton.buildVocab(
            allocator,
            vocab_strings,
            vocab_offsets,
            kernel_config.reverse_layout,
        );
    }
    errdefer if (reverse_table) |*table| table.deinit(allocator);
    var multibyte_table: ?multibyte.Table = null;
    if (kernel_config.wp_stride > 1) {
        var profile = multibyte.Profile.init(allocator);
        defer profile.deinit(allocator);
        for (0..vocab.len) |id| {
            profile.traceWord(allocator, &automaton, entryBytes(
                vocab_strings,
                vocab_offsets,
                0,
                id,
            )) catch |err| {
                return switch (err) {
                    error.OutOfMemory => error.OutOfMemory,
                    else => error.InvalidVocab,
                };
            };
        }
        multibyte_table = multibyte.Table.build(
            allocator,
            &automaton,
            &profile,
            kernel_config.multibyte_layout,
            kernel_config.multibyte_budget_bytes,
            .{ .max_width = kernel_config.wp_stride },
        ) catch |err| {
            return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                else => error.InvalidVocab,
            };
        };
    }
    errdefer if (multibyte_table) |*table| table.deinit(allocator);

    return .{
        .vocab_strings = vocab_strings,
        .vocab_offsets = vocab_offsets,
        .vocab_len = @intCast(vocab.len),
        .unk_id = unk_id,
        .added = pinned_added,
        .base_index = base_index,
        .continuation_index = continuation_index,
        .automaton = automaton,
        .wp_kernel = kernel_config.kernel,
        .resolved_table = resolved_table,
        .reverse_table = reverse_table,
        .reverse_mode = kernel_config.reverse_mode,
        .reverse_scratch = kernel_config.reverse_scratch,
        .multibyte_table = multibyte_table,
        .wp_stride = kernel_config.wp_stride,
        .multibyte_policy = kernel_config.multibyte_policy,
        .allocator = allocator,
    };
}

const ConfigValues = struct {
    kernel: ?[]const u8 = null,
    layout: ?[]const u8 = null,
    budget: ?[]const u8 = null,
    reverse_mode: ?[]const u8 = null,
    reverse_scratch: ?[]const u8 = null,
    reverse_layout: ?[]const u8 = null,
    stride: ?[]const u8 = null,
    multibyte_layout: ?[]const u8 = null,
    multibyte_budget: ?[]const u8 = null,
    multibyte_policy: ?[]const u8 = null,
};

const KernelConfig = struct {
    kernel: Kernel,
    layout: resolved.Layout,
    budget_bytes: usize,
    reverse_mode: reverse_ac.Mode,
    reverse_scratch: reverse_ac.ScratchKind,
    reverse_layout: reverse_ac.Layout,
    wp_stride: u8,
    multibyte_layout: multibyte.Layout,
    multibyte_budget_bytes: usize,
    multibyte_policy: multibyte.Policy,

    fn fromEnvironment(allocator: std.mem.Allocator) CompileError!KernelConfig {
        if (builtin.target.os.tag == .linux) {
            // Zig 0.17 passes environments through process.Init, while this
            // public model API intentionally has no Init parameter and no libc
            // requirement. Read only this process's environment on Linux.
            const environment = readLinuxEnvironment(allocator) catch |err| {
                if (err == error.OutOfMemory) return err;
                return fromValues(.{});
            };
            defer allocator.free(environment);
            return fromValues(.{
                .kernel = environmentValue(environment, "ZZTOK_WP_KERNEL"),
                .layout = environmentValue(environment, "ZZTOK_WP_LAYOUT"),
                .budget = environmentValue(environment, "ZZTOK_WP_BUDGET_KIB"),
                .reverse_mode = environmentValue(environment, "ZZTOK_WP_REVERSE"),
                .reverse_scratch = environmentValue(environment, "ZZTOK_WP_SCRATCH"),
                .reverse_layout = environmentValue(environment, "ZZTOK_WP_AC_LAYOUT"),
                .stride = environmentValue(environment, "ZZTOK_WP_STRIDE"),
                .multibyte_layout = environmentValue(environment, "ZZTOK_WP_E3_LAYOUT"),
                .multibyte_budget = environmentValue(environment, "ZZTOK_WP_E3_BUDGET_KIB"),
                .multibyte_policy = environmentValue(environment, "ZZTOK_WP_E3_POLICY"),
            });
        }
        if (comptime builtin.link_libc) {
            var environment_map = std.process.Environ.createMap(.{
                .block = switch (builtin.target.os.tag) {
                    .windows, .wasi, .freestanding, .other => .{ .use_global = true },
                    else => .{ .slice = std.mem.span(std.c.environ) },
                },
            }, allocator) catch return error.OutOfMemory;
            defer environment_map.deinit();
            return fromValues(.{
                .kernel = environment_map.get("ZZTOK_WP_KERNEL"),
                .layout = environment_map.get("ZZTOK_WP_LAYOUT"),
                .budget = environment_map.get("ZZTOK_WP_BUDGET_KIB"),
                .reverse_mode = environment_map.get("ZZTOK_WP_REVERSE"),
                .reverse_scratch = environment_map.get("ZZTOK_WP_SCRATCH"),
                .reverse_layout = environment_map.get("ZZTOK_WP_AC_LAYOUT"),
                .stride = environment_map.get("ZZTOK_WP_STRIDE"),
                .multibyte_layout = environment_map.get("ZZTOK_WP_E3_LAYOUT"),
                .multibyte_budget = environment_map.get("ZZTOK_WP_E3_BUDGET_KIB"),
                .multibyte_policy = environment_map.get("ZZTOK_WP_E3_POLICY"),
            });
        }
        return fromValues(.{});
    }

    fn fromValues(values: ConfigValues) CompileError!KernelConfig {
        const kernel_text = values.kernel orelse "current";
        const kernel: Kernel = if (std.mem.eql(u8, kernel_text, "current"))
            .current
        else if (std.mem.eql(u8, kernel_text, "resolved"))
            .resolved
        else if (std.mem.eql(u8, kernel_text, "reverse_ac"))
            .reverse_ac
        else
            return error.InvalidKernelConfig;
        const layout_text = values.layout orelse "exceptions";
        const layout: resolved.Layout = if (std.mem.eql(u8, layout_text, "dense"))
            .dense
        else if (std.mem.eql(u8, layout_text, "interned"))
            .interned
        else if (std.mem.eql(u8, layout_text, "exceptions"))
            .exceptions
        else if (std.mem.eql(u8, layout_text, "hybrid"))
            .hybrid
        else
            return error.InvalidKernelConfig;
        const budget_kib = std.fmt.parseInt(usize, values.budget orelse "128", 10) catch {
            return error.InvalidKernelConfig;
        };
        const valid_budget = budget_kib == 32 or budget_kib == 64 or
            budget_kib == 128 or budget_kib == 256 or budget_kib == 1024;
        if (!valid_budget) return error.InvalidKernelConfig;

        const reverse_mode_text = values.reverse_mode orelse "validity";
        const reverse_mode: reverse_ac.Mode = if (std.mem.eql(u8, reverse_mode_text, "validity"))
            .validity
        else if (std.mem.eql(u8, reverse_mode_text, "rollback"))
            .rollback
        else
            return error.InvalidKernelConfig;
        const reverse_scratch_text = values.reverse_scratch orelse "byte";
        const reverse_scratch: reverse_ac.ScratchKind = if (std.mem.eql(u8, reverse_scratch_text, "byte"))
            .byte
        else if (std.mem.eql(u8, reverse_scratch_text, "scalar"))
            .scalar
        else
            return error.InvalidKernelConfig;
        const reverse_layout_text = values.reverse_layout orelse "compact";
        const reverse_layout: reverse_ac.Layout = if (std.mem.eql(u8, reverse_layout_text, "compact"))
            .compact
        else if (std.mem.eql(u8, reverse_layout_text, "dense_root") or
            std.mem.eql(u8, reverse_layout_text, "dense-root"))
            .dense_root
        else
            return error.InvalidKernelConfig;
        const wp_stride = std.fmt.parseInt(u8, values.stride orelse "1", 10) catch {
            return error.InvalidKernelConfig;
        };
        const valid_stride = wp_stride == 1 or wp_stride == 2 or
            wp_stride == 4 or wp_stride == 8;
        if (!valid_stride) return error.InvalidKernelConfig;
        if (kernel == .reverse_ac and wp_stride != 1) return error.InvalidKernelConfig;
        const multibyte_layout_text = values.multibyte_layout orelse "sorted";
        const multibyte_layout: multibyte.Layout = if (std.mem.eql(u8, multibyte_layout_text, "sorted"))
            .sorted
        else if (std.mem.eql(u8, multibyte_layout_text, "direct"))
            .direct
        else if (std.mem.eql(u8, multibyte_layout_text, "open"))
            .open
        else
            return error.InvalidKernelConfig;
        const multibyte_budget_kib = std.fmt.parseInt(
            usize,
            values.multibyte_budget orelse "32",
            10,
        ) catch return error.InvalidKernelConfig;
        const valid_multibyte_budget = multibyte_budget_kib == 32 or
            multibyte_budget_kib == 64 or multibyte_budget_kib == 128;
        if (!valid_multibyte_budget) return error.InvalidKernelConfig;
        const multibyte_policy_text = values.multibyte_policy orelse "longest_first";
        const multibyte_policy: multibyte.Policy = if (std.mem.eql(u8, multibyte_policy_text, "longest_first"))
            .longest_first
        else if (std.mem.eql(u8, multibyte_policy_text, "one_probe"))
            .one_probe
        else
            return error.InvalidKernelConfig;
        return .{
            .kernel = kernel,
            .layout = layout,
            .budget_bytes = budget_kib * 1024,
            .reverse_mode = reverse_mode,
            .reverse_scratch = reverse_scratch,
            .reverse_layout = reverse_layout,
            .wp_stride = wp_stride,
            .multibyte_layout = multibyte_layout,
            .multibyte_budget_bytes = multibyte_budget_kib * 1024,
            .multibyte_policy = multibyte_policy,
        };
    }
};

fn environmentValue(environment: []const u8, key: []const u8) ?[]const u8 {
    var entries = std.mem.splitScalar(u8, environment, 0);
    while (entries.next()) |entry| {
        if (entry.len <= key.len or entry[key.len] != '=') continue;
        if (std.mem.eql(u8, entry[0..key.len], key)) return entry[key.len + 1 ..];
    }
    return null;
}

fn readLinuxEnvironment(allocator: std.mem.Allocator) CompileError![]u8 {
    const linux = std.os.linux;
    const open_result = linux.open("/proc/self/environ", .{ .CLOEXEC = true }, 0);
    if (std.posix.errno(open_result) != .SUCCESS) return error.InvalidKernelConfig;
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
        if (std.posix.errno(read_result) != .SUCCESS) return error.InvalidKernelConfig;
        if (read_result == 0) return allocator.realloc(buffer, offset);
        offset += read_result;
    }
    return error.InvalidKernelConfig;
}

pub fn compileFromJson(
    allocator: std.mem.Allocator,
    json: []const u8,
) CompileError!Model {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, json, .{}) catch |err| {
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.InvalidJson,
        };
    };
    defer parsed.deinit();
    if (parsed.value != .object) return error.UnsupportedPipeline;
    const root = parsed.value.object;
    try pipeline.validate(root);

    const model_object = root.get("model").?.object;
    const configured_limit = model_object.get("max_input_chars_per_word").?;
    std.debug.assert(configured_limit == .integer);
    if (configured_limit.integer != @as(i64, max_input_chars_per_word)) {
        return error.UnsupportedPipeline;
    }
    const vocab = model_object.get("vocab").?.object;
    std.debug.assert(vocab.count() == pipeline.pinned_vocab_len);

    const entries = try allocator.alloc([]const u8, vocab.count());
    defer allocator.free(entries);
    const seen = try allocator.alloc(bool, vocab.count());
    defer allocator.free(seen);
    @memset(seen, false);

    var iterator = vocab.iterator();
    var remaining = vocab.count();
    while (iterator.next()) |entry| {
        if (entry.value_ptr.* != .integer) return error.InvalidVocab;
        const integer = entry.value_ptr.*.integer;
        if (integer < 0) return error.InvalidVocab;
        if (integer >= @as(i64, @intCast(entries.len))) return error.InvalidVocab;
        const id: usize = @intCast(integer);
        if (seen[id]) return error.InvalidVocab;
        seen[id] = true;
        entries[id] = entry.key_ptr.*;
        remaining -= 1;
    }
    if (remaining != 0) return error.InvalidVocab;

    try expectVocabId(entries, "[PAD]", 0);
    try expectVocabId(entries, "[UNK]", 100);
    try expectVocabId(entries, "[CLS]", 101);
    try expectVocabId(entries, "[SEP]", 102);
    try expectVocabId(entries, "[MASK]", 103);

    const model = try initFromVocab(allocator, entries, 100);
    std.debug.assert(model.vocab_len == pipeline.pinned_vocab_len);
    return model;
}

fn expectVocabId(
    entries: []const []const u8,
    bytes: []const u8,
    expected_id: u32,
) CompileError!void {
    std.debug.assert(expected_id < entries.len);
    if (!std.mem.eql(u8, entries[expected_id], bytes)) return error.InvalidVocab;
}

test "vocabulary indexes distinguish base and continuation spellings" {
    // The continuation index strips ## only for lookup; vocabString retains it.
    const vocab = [_][]const u8{ "[UNK]", "play", "##ing" };
    var model = try initFromVocab(std.testing.allocator, &vocab, 0);
    defer model.deinit();
    try std.testing.expectEqual(@as(?u32, 1), model.lookupBase("play"));
    try std.testing.expectEqual(@as(?u32, 2), model.lookupBase("##ing"));
    try std.testing.expectEqual(@as(?u32, 2), model.lookupContinuation("ing"));
    try std.testing.expectEqual(@as(?u32, null), model.lookupContinuation("play"));
    try std.testing.expectEqualStrings("##ing", model.vocabString(2));
}

test {
    _ = &linmaxmatch;
    _ = &resolved;
    _ = &reverse_ac;
    _ = &multibyte;
}

test "duplicate vocabulary strings fail closed" {
    // Dense ids alone are insufficient: an exact byte index must be a bijection.
    const vocab = [_][]const u8{ "[UNK]", "same", "same" };
    try std.testing.expectError(
        error.InvalidVocab,
        initFromVocab(std.testing.allocator, &vocab, 0),
    );
}
