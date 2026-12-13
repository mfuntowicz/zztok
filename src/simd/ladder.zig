//! Tiny width-ladder cost model shared by runtime dispatch and synthetic tests.

const std = @import("std");

const assert = std.debug.assert;

pub const Choice = struct {
    /// Null selects the shared scalar epilog; otherwise this indexes `widths`.
    step_index: ?u8,
    length: u16,
};

/// Select the widest native chunk that fits, then rely on repeated calls to
/// consume the bulk. A final range shorter than every kernel goes to scalar.
/// Widths are positive, strictly descending, and at most 256 bytes.
pub fn choose(remaining: usize, widths: []const u16) Choice {
    for (widths, 0..) |width, step_index| {
        assert(width > 0);
        assert(width <= 256);
        if (step_index > 0) assert(widths[step_index - 1] > width);
        if (remaining >= width) {
            return .{
                .step_index = @intCast(step_index),
                .length = width,
            };
        }
    }
    assert(remaining <= std.math.maxInt(u16));
    return .{ .step_index = null, .length = @intCast(remaining) };
}
