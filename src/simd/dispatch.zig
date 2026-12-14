//! Runtime ISA selection, native-width ladder construction, and the sole
//! indirect-call boundary for SIMD kernels.

const std = @import("std");
const builtin = @import("builtin");
const kernel = @import("kernel.zig");
const cost_model = @import("ladder.zig");

const assert = std.debug.assert;

const platform = switch (builtin.target.cpu.arch) {
    .aarch64 => if (builtin.target.os.tag == .linux)
        @import("dispatch_aarch64.zig")
    else
        @import("dispatch_portable.zig"),
    .x86_64 => @import("dispatch_x86_64.zig"),
    else => @import("dispatch_portable.zig"),
};

pub const Tier = kernel.Tier;
pub const Vtable = kernel.Vtable;

pub const max_ladder_steps = 2;

pub const Step = struct {
    table: *const kernel.Vtable,
    width: u16,
};

pub const Selection = struct {
    primary: *const kernel.Vtable,
    steps: [max_ladder_steps]Step,
    widths: [max_ladder_steps]u16,
    step_count: u8,
};

var selection_storage: Selection = undefined;
var selection_mutex: std.atomic.Mutex = .unlocked;
var active_selection = std.atomic.Value(?*const Selection).init(null);

/// Benchmark/diagnostic pin: the tier requested before the selection is first
/// published. Zero means "no pin"; otherwise a `kernel.Tier` backing integer.
const no_force: u32 = 0;
var forced_tier: std.atomic.Value(u32) = .init(no_force);

pub fn chunkWidth(table: *const kernel.Vtable) u16 {
    assert(table.abi_version == kernel.abi_version);
    const raw_width = table.chunk_width();
    assert(raw_width >= kernel.block_length);
    assert(raw_width <= kernel.chunk_capacity);
    assert(raw_width % kernel.block_length == 0);
    return @intCast(raw_width);
}

fn addStep(selection: *Selection, table: *const kernel.Vtable) void {
    const width = chunkWidth(table);
    const count: usize = selection.step_count;
    assert(count < max_ladder_steps);
    if (count > 0) assert(selection.widths[count - 1] > width);
    selection.steps[count] = .{ .table = table, .width = width };
    selection.widths[count] = width;
    selection.step_count += 1;
}

/// Build the ladder for one primary table. The widest available tier owns the
/// bulk. Only the immediately useful narrower tier is retained: AVX2 handles an
/// AVX512 remainder, while NEON handles an SVE remainder when it is strictly
/// narrower. All smaller tails use the shared scalar epilog, exactly as the
/// length-versus-width model says.
fn buildSelection(primary: *const kernel.Vtable) Selection {
    var selection: Selection = .{
        .primary = primary,
        .steps = undefined,
        .widths = @splat(0),
        .step_count = 0,
    };
    addStep(&selection, primary);

    switch (@as(kernel.Tier, @fromBackingInt(primary.tier))) {
        .avx512 => {
            if (platform.tableForTier(.avx2)) |table| addStep(&selection, table);
        },
        .sve, .sve2 => {
            if (selection.widths[0] > kernel.block_length) {
                if (platform.tableForTier(.neon)) |table| addStep(&selection, table);
            }
        },
        else => {},
    }
    return selection;
}

fn detectSelection() Selection {
    const forced = forced_tier.load(.acquire);
    const primary = if (forced != no_force)
        platform.tableForTier(@fromBackingInt(@intCast(forced))) orelse platform.autoVtable()
    else
        platform.autoVtable();
    return buildSelection(primary);
}

/// Publish one immutable process-wide selection. The mutex covers only first
/// use; the hot path is one acquire load followed by the tiny cost model.
fn activeSelection() *const Selection {
    if (active_selection.load(.acquire)) |selection| return selection;

    while (!selection_mutex.tryLock()) std.atomic.spinLoopHint();
    defer selection_mutex.unlock();
    if (active_selection.load(.acquire)) |selection| return selection;

    selection_storage = detectSelection();
    active_selection.store(&selection_storage, .release);
    return &selection_storage;
}

pub fn activeVtable() *const kernel.Vtable {
    return activeSelection().primary;
}

/// Expose the detected descending widths without exposing mutable ladder state.
pub fn activeWidths() []const u16 {
    const selection = activeSelection();
    return selection.widths[0..selection.step_count];
}

/// Pin the process-wide selection to one host-supported tier. The selection is
/// immutable once published, so a pin must be requested before library init or
/// the first worker; a later conflicting request is rejected. Returns true when
/// the effective selection uses `tier` (an unavailable tier never does).
pub fn requestTier(tier: kernel.Tier) bool {
    if (platform.tableForTier(tier) == null) return false;
    if (active_selection.load(.acquire) == null) {
        // First request wins; a racing different pin keeps the earlier one.
        _ = forced_tier.cmpxchgStrong(no_force, @backingInt(tier), .acq_rel, .acquire);
    }
    return activeSelection().primary.tier == @backingInt(tier);
}

/// Public library constructors call this before any worker can encode. Direct
/// Zig users are covered by the same lazy initialization in classifyNext.
pub fn initialize() void {
    _ = activeSelection();
}

pub fn selectedTier() Tier {
    return @fromBackingInt(activeVtable().tier);
}

/// Explicit backend requests fail closed when either the object or host support
/// is absent. Availability checks never change the automatic active selection.
pub fn tableForTier(tier: Tier) ?*const kernel.Vtable {
    return platform.tableForTier(tier);
}

pub fn tierAvailable(tier: Tier) bool {
    return tableForTier(tier) != null;
}

/// Classify one full native chunk through an explicitly selected, host-supported
/// table. The caller guarantees that `chunkWidth(table)` bytes are readable.
pub fn classifyChunk(
    table: *const kernel.Vtable,
    block: [*c]const u8,
    out_classes: [*c]kernel.ChunkClass,
) u16 {
    assert(block != null);
    assert(out_classes != null);
    const width = chunkWidth(table);
    table.classify_chunk(block, out_classes);
    return width;
}

/// Classify the next ladder chunk without reading outside [start, end). Repeated
/// calls use the widest kernel for the bulk, a narrower kernel for its remainder,
/// and the shared scalar oracle for the final sub-minimum-width range.
pub fn classifyNext(
    text: []const u8,
    start: usize,
    end: usize,
    out_classes: [*c]kernel.ChunkClass,
) u16 {
    assert(start <= end);
    assert(end <= text.len);
    assert(out_classes != null);
    if (start == end) {
        out_classes.* = .empty;
        return 0;
    }

    const selection = activeSelection();
    const choice = cost_model.choose(
        end - start,
        selection.widths[0..selection.step_count],
    );
    if (choice.step_index) |step_index| {
        const step = selection.steps[step_index];
        assert(choice.length == step.width);
        step.table.classify_chunk(text[start..].ptr, out_classes);
    } else {
        kernel.classifyChunkPortable(text[start..].ptr, choice.length, out_classes);
    }
    return choice.length;
}

test "runtime dispatch publishes a valid selected tier and width ladder" {
    initialize();
    const table = activeVtable();
    try std.testing.expectEqual(kernel.abi_version, table.abi_version);
    try std.testing.expectEqual(table.tier, @backingInt(selectedTier()));
    const widths = activeWidths();
    try std.testing.expect(widths.len > 0);
    try std.testing.expectEqual(chunkWidth(table), widths[0]);
    for (widths[1..], 1..) |width, index| {
        try std.testing.expect(widths[index - 1] > width);
    }
}
test "buildSelection keeps native descending widths for every available primary" {
    // Whatever the primary tier, the ladder stays native, strictly descending,
    // and within the chunk bounds — the invariant requestTier relies on.
    const tiers = [_]kernel.Tier{
        .scalar, .neon, .sve, .sve2, .avx2, .avx512, .sse2,
    };
    for (tiers) |tier| {
        const table = platform.tableForTier(tier) orelse continue;
        const selection = buildSelection(table);
        try std.testing.expectEqual(table, selection.primary);
        try std.testing.expect(selection.step_count <= max_ladder_steps);
        for (selection.widths[0..selection.step_count], 0..) |width, index| {
            try std.testing.expect(width >= kernel.block_length);
            try std.testing.expect(width <= kernel.chunk_capacity);
            try std.testing.expectEqual(@as(u16, 0), width % kernel.block_length);
            if (index > 0) try std.testing.expect(selection.widths[index - 1] > width);
        }
    }
}
