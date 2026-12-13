const std = @import("std");
const sentencepiece = @import("../sentencepiece/root.zig");

const CharsMap = sentencepiece.CharsMap;
const ascii_alphabet_size = 128;

const Match = struct {
    byte_length: usize,
    value: u32,
};

fn unitAt(map: *const CharsMap, index: u32) !u32 {
    if (index >= map.units.len) return error.InvalidCharsMap;
    return map.units[index];
}

fn unitOffset(unit: u32) !u32 {
    const extended = (unit & 0x200) != 0;
    const shift: u6 = if (extended) 8 else 0;
    const offset = @as(u64, unit >> 10) << shift;
    if (offset > std.math.maxInt(u32)) return error.InvalidCharsMap;
    return @intCast(offset);
}

fn rootState(map: *const CharsMap) !u32 {
    if (map.units.len == 0) return error.InvalidCharsMap;
    return unitOffset(try unitAt(map, 0));
}

const Transition = struct {
    state: u32,
    value: ?u32,
};

fn advance(map: *const CharsMap, state: u32, byte: u8) !?Transition {
    const transition_state = state ^ @as(u32, byte);
    const unit = try unitAt(map, transition_state);
    if ((unit & 0x800000ff) != byte) return null;
    const next_state = transition_state ^ try unitOffset(unit);
    const value: ?u32 = if ((unit & 0x100) != 0)
        (try unitAt(map, next_state)) & 0x7fffffff
    else
        null;
    return .{ .state = next_state, .value = value };
}

/// This is the same first-leaf Darts walk as CharsMap.normalize. Keeping the
/// walk here lets certification inspect prefixes without exposing mutable map
/// internals or adding a second normalization implementation to SentencePiece.
fn firstPrefix(map: *const CharsMap, bytes: []const u8) !?Match {
    var state = try rootState(map);
    for (bytes, 0..) |byte, byte_index| {
        const next = (try advance(map, state, byte)) orelse return null;
        state = next.state;
        if (next.value) |value| {
            return .{ .byte_length = byte_index + 1, .value = value };
        }
    }
    return null;
}

fn replacement(map: *const CharsMap, value: u32) ![]const u8 {
    if (value >= map.table.len) return error.InvalidCharsMap;
    const suffix = map.table[value..];
    const end = std.mem.indexOfScalar(u8, suffix, 0) orelse {
        return error.InvalidCharsMap;
    };
    return suffix[0..end];
}

pub const ActionKind = enum(u8) {
    identity,
    replacement,
    generic,
};

pub const Action = struct {
    kind: ActionKind,
    bytes: []const u8,
};

const PrefixState = struct {
    state: u32,
    depth: usize,
};

/// Detects an actual replacement whose key contains two or more ASCII bytes.
/// Such a root is never admitted to the bulk path, even when ordinary UAX #29
/// ASCII boundaries would make that key unreachable. This conservative proof
/// also covers CR-LF and synthetic maps with unusual ASCII multi-scalar keys.
fn hasMultiScalarAsciiReplacement(
    map: *const CharsMap,
    first_byte: u8,
    stack: *std.ArrayList(PrefixState),
    allocator: std.mem.Allocator,
) !bool {
    stack.clearRetainingCapacity();
    const first = (try advance(map, try rootState(map), first_byte)) orelse return false;
    try stack.append(allocator, .{ .state = first.state, .depth = 1 });
    var visited_transitions: usize = 0;
    while (stack.items.len > 0) {
        const current = stack.items[stack.items.len - 1];
        stack.items.len -= 1;
        if (current.depth >= map.units.len) return error.InvalidCharsMap;

        for (0..ascii_alphabet_size) |byte_index| {
            const byte: u8 = @intCast(byte_index);
            const next = (try advance(map, current.state, byte)) orelse continue;
            visited_transitions += 1;
            if (visited_transitions > map.units.len) return error.InvalidCharsMap;
            const depth = current.depth + 1;
            if (depth > 1 and next.value != null) return true;
            try stack.append(allocator, .{ .state = next.state, .depth = depth });
        }
    }
    return false;
}

pub const Table = struct {
    actions: [ascii_alphabet_size]Action,
    certified_entries: u16,
    generic_entries: u16,

    /// Derives actions from the loaded map and verifies every non-generic
    /// action against CharsMap.normalize before making it available to encode.
    /// Replacement slices borrow the immutable map table and need no teardown.
    pub fn init(allocator: std.mem.Allocator, map: *const CharsMap) !Table {
        var table: Table = .{
            .actions = @splat(.{ .kind = .generic, .bytes = "" }),
            .certified_entries = 0,
            .generic_entries = ascii_alphabet_size,
        };
        var expected: std.ArrayList(u8) = .empty;
        defer expected.deinit(allocator);
        var stack: std.ArrayList(PrefixState) = .empty;
        defer stack.deinit(allocator);

        for (0..ascii_alphabet_size) |byte_index| {
            const byte: u8 = @intCast(byte_index);
            const scalar = [1]u8{byte};
            var action: Action = undefined;

            const maybe_match = firstPrefix(map, &scalar) catch {
                continue;
            };
            if (maybe_match) |match| {
                const mapped = replacement(map, match.value) catch {
                    continue;
                };
                action = if (std.mem.eql(u8, mapped, &scalar))
                    .{ .kind = .identity, .bytes = "" }
                else
                    .{ .kind = .replacement, .bytes = mapped };
            } else {
                action = .{ .kind = .identity, .bytes = "" };
            }

            expected.clearRetainingCapacity();
            map.normalize(allocator, &scalar, &expected) catch {
                continue;
            };
            const action_bytes: []const u8 = switch (action.kind) {
                .identity => &scalar,
                .replacement => action.bytes,
                .generic => unreachable,
            };
            if (!std.mem.eql(u8, expected.items, action_bytes)) continue;

            // CR-LF is the sole non-breaking ASCII pair. Sending both bytes
            // through the general scanner also preserves partial-cluster keys.
            if (byte == '\r' or byte == '\n') continue;
            const multi_scalar = hasMultiScalarAsciiReplacement(
                map,
                byte,
                &stack,
                allocator,
            ) catch {
                continue;
            };
            if (multi_scalar) continue;

            table.actions[byte_index] = action;
            table.certified_entries += 1;
            table.generic_entries -= 1;
        }
        return table;
    }

    pub fn certifiedCount(self: *const Table) u16 {
        return self.certified_entries;
    }

    pub fn genericCount(self: *const Table) u16 {
        return self.generic_entries;
    }

    fn isBulkIdentity(self: *const Table, byte: u8) bool {
        if (byte <= ' ' or byte >= 0x7f) return false;
        return self.actions[byte].kind == .identity;
    }
};

/// Produces exactly the pretokens of Sequence[WhitespaceSplit, Metaspace], but
/// retains only one output pretoken and one pending normalized scalar/action.
/// Input validation remains encodeInternal's responsibility.
pub const Stream = struct {
    table: *const Table,
    map: *const CharsMap,
    text: []const u8,
    index: usize = 0,
    generic_end: usize = 0,
    pending: []const u8 = "",
    in_word: bool = false,

    pub fn init(table: *const Table, map: *const CharsMap, text: []const u8) Stream {
        return .{ .table = table, .map = map, .text = text };
    }

    fn queueGenericScalar(self: *Stream) !void {
        std.debug.assert(self.generic_end > self.index);
        const scalar_start = self.index;
        const scalar_len = std.unicode.utf8ByteSequenceLength(self.text[scalar_start]) catch {
            return error.InvalidUtf8;
        };
        if (scalar_len > self.generic_end - scalar_start) return error.InvalidUtf8;
        const scalar_end = scalar_start + scalar_len;
        const scalar = self.text[scalar_start..scalar_end];
        self.index = scalar_end;
        if (try firstPrefix(self.map, scalar)) |match| {
            self.pending = try replacement(self.map, match.value);
        } else {
            self.pending = scalar;
        }
    }

    fn queueGenericCluster(self: *Stream) !void {
        const cluster_start = self.index;
        const cluster_end = try sentencepiece.grapheme.nextEnd(self.text, cluster_start);
        const cluster = self.text[cluster_start..cluster_end];
        if (cluster.len < 6) {
            if (try firstPrefix(self.map, cluster)) |match| {
                std.debug.assert(match.byte_length <= cluster.len);
                self.index = cluster_end;
                self.pending = try replacement(self.map, match.value);
                return;
            }
        }
        self.generic_end = cluster_end;
        try self.queueGenericScalar();
    }

    fn bulkRunEnd(self: *const Stream) usize {
        var end = self.index;
        while (end < self.text.len and self.table.isBulkIdentity(self.text[end])) {
            end += 1;
        }

        // The last ASCII scalar can join a following non-ASCII Extend, ZWJ,
        // SpacingMark, or InCB sequence. Leave it to the general scanner.
        if (end < self.text.len and self.text[end] >= 0x80 and end > self.index) {
            return end - 1;
        }
        return end;
    }

    /// Returns true when the output pretoken is complete. A marker is left in
    /// pending so the next call starts its own nonempty pretoken.
    fn consumePending(
        self: *Stream,
        allocator: std.mem.Allocator,
        piece: *std.ArrayList(u8),
    ) !bool {
        while (self.pending.len > 0) {
            const scalar_len = std.unicode.utf8ByteSequenceLength(self.pending[0]) catch {
                return error.InvalidUtf8;
            };
            if (scalar_len > self.pending.len) return error.InvalidUtf8;
            const scalar = self.pending[0..scalar_len];
            const code_point: u21 = if (scalar_len == 1)
                scalar[0]
            else
                (std.unicode.utf8Decode(scalar) catch return error.InvalidUtf8);

            if (sentencepiece.whitespace_split.isWhitespace(code_point)) {
                self.pending = self.pending[scalar_len..];
                if (self.in_word) {
                    self.in_word = false;
                    std.debug.assert(piece.items.len > 0);
                    return true;
                }
                continue;
            }

            if (!self.in_word) {
                self.in_word = true;
                if (!std.mem.startsWith(u8, self.pending, sentencepiece.metaspace.marker)) {
                    try piece.appendSlice(allocator, sentencepiece.metaspace.marker);
                }
            }

            if (std.mem.startsWith(u8, self.pending, sentencepiece.metaspace.marker)) {
                if (piece.items.len > 0) return true;
                try piece.appendSlice(allocator, sentencepiece.metaspace.marker);
                self.pending = self.pending[sentencepiece.metaspace.marker_bytes..];
                continue;
            }

            try piece.appendSlice(allocator, scalar);
            self.pending = self.pending[scalar_len..];
        }
        return false;
    }

    /// The returned slice aliases piece and remains valid only until the next
    /// call. This is the same borrow lifetime required by PieceCache.put.
    fn nextImpl(
        self: *Stream,
        allocator: std.mem.Allocator,
        piece: *std.ArrayList(u8),
        run_bytes_max: usize,
    ) !?[]const u8 {
        std.debug.assert(run_bytes_max > 0);
        piece.clearRetainingCapacity();
        while (true) {
            if (self.pending.len > 0) {
                if (try self.consumePending(allocator, piece)) return piece.items;
                continue;
            }

            if (self.generic_end != 0) {
                if (self.index < self.generic_end) {
                    try self.queueGenericScalar();
                    continue;
                }
                self.generic_end = 0;
            }

            if (self.index == self.text.len) {
                if (self.in_word) {
                    self.in_word = false;
                    std.debug.assert(piece.items.len > 0);
                    return piece.items;
                }
                return null;
            }

            const byte = self.text[self.index];
            if (byte < ascii_alphabet_size) {
                var run_end = self.bulkRunEnd();
                if (run_end - self.index > run_bytes_max) {
                    run_end = self.index + run_bytes_max;
                }
                if (run_end > self.index) {
                    if (!self.in_word) {
                        self.in_word = true;
                        try piece.appendSlice(allocator, sentencepiece.metaspace.marker);
                    }
                    try piece.appendSlice(allocator, self.text[self.index..run_end]);
                    self.index = run_end;
                    continue;
                }

                const action = self.table.actions[byte];
                const non_ascii_neighbor = self.index + 1 < self.text.len and
                    self.text[self.index + 1] >= 0x80;
                if (action.kind != .generic and !non_ascii_neighbor) {
                    self.pending = switch (action.kind) {
                        .identity => self.text[self.index..][0..1],
                        .replacement => action.bytes,
                        .generic => unreachable,
                    };
                    self.index += 1;
                    continue;
                }
            }

            try self.queueGenericCluster();
        }
    }

    pub fn next(
        self: *Stream,
        allocator: std.mem.Allocator,
        piece: *std.ArrayList(u8),
    ) !?[]const u8 {
        return self.nextImpl(allocator, piece, std.math.maxInt(usize));
    }

    pub fn nextChunkedForTest(
        self: *Stream,
        allocator: std.mem.Allocator,
        piece: *std.ArrayList(u8),
        run_bytes_max: usize,
    ) !?[]const u8 {
        std.debug.assert(@import("builtin").is_test);
        return self.nextImpl(allocator, piece, run_bytes_max);
    }
};

test "multi-scalar ASCII replacements force their root to generic" {
    // This hand-built Darts trie contains ab -> X. Ordinary grapheme rules
    // split the two letters, but certification must still reject a guessed
    // identity run at a rather than depending on that incidental reachability.
    var units: [160]u32 = @splat(0);
    units[0] = 32 << 10;
    const a_transition = 32 ^ @as(u32, 'a');
    units[a_transition] = (8 << 10) | 'a';
    const after_a = a_transition ^ 8;
    const b_transition = after_a ^ @as(u32, 'b');
    units[b_transition] = (8 << 10) | 0x100 | 'b';
    units[b_transition ^ 8] = 0;

    const map: CharsMap = .{
        .units = &units,
        .table = "X\x00",
        .allocator = std.testing.allocator,
    };
    const table = try Table.init(std.testing.allocator, &map);
    try std.testing.expectEqual(ActionKind.generic, table.actions['a'].kind);
    try std.testing.expectEqual(ActionKind.identity, table.actions['b'].kind);
    try std.testing.expectEqual(
        @as(u16, 128),
        table.certifiedCount() + table.genericCount(),
    );
}
