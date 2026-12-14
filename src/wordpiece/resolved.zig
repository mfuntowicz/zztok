const std = @import("std");
const linmaxmatch = @import("linmaxmatch.zig");

const row_symbol_count = @as(usize, linmaxmatch.end_symbol) + 1;
const reject_next = std.math.maxInt(u32);
const finish_base_next = std.math.maxInt(u32) - 1;
const finish_continuation_next = std.math.maxInt(u32) - 2;

pub const Layout = enum {
    dense,
    interned,
    exceptions,
    hybrid,
};

/// Eight-byte hot payload. The two-byte failure cost is stored separately so
/// exact failure-step attribution does not inflate every action with padding.
pub const Action = extern struct {
    next: u32,
    emit_ref: u32,
};

const EmitRef = extern struct {
    first: u32,
    count: u32,
};

const Cell = struct {
    action: Action,
    failure_steps: u16,
};

comptime {
    std.debug.assert(row_symbol_count == 257);
    std.debug.assert(@sizeOf(Action) == 8);
    std.debug.assert(@sizeOf(EmitRef) == 8);
    std.debug.assert(finish_continuation_next < finish_base_next);
    std.debug.assert(finish_base_next < reject_next);
}

pub const BuildError = error{
    OutOfMemory,
    InvalidVocab,
};

const PairStat = struct {
    visits: u64 = 0,
    misses: u64 = 0,
    failure_steps: u64 = 0,
    emitted: u64 = 0,
};

const RowStat = PairStat;

/// Training is separate from final corpus evaluation. The model-load policy
/// observes vocabulary spellings and deterministic one-byte mutations; benchmark
/// corpus bytes never tune rows. Mutations are essential because a successful
/// vocabulary spelling normally exercises only its direct edges and END pops.
pub const Profile = struct {
    pair_stats: std.AutoHashMap(u64, PairStat),
    row_stats: []RowStat,

    pub fn deinit(self: *Profile, allocator: std.mem.Allocator) void {
        self.pair_stats.deinit();
        allocator.free(self.row_stats);
        self.* = undefined;
    }

    pub fn collectVocabulary(
        allocator: std.mem.Allocator,
        automaton: *const linmaxmatch.Automaton,
        vocab_strings: []const u8,
        vocab_offsets: []const u32,
    ) BuildError!Profile {
        if (vocab_offsets.len < 2) return error.InvalidVocab;
        const row_stats = try allocator.alloc(RowStat, automaton.hot.check.len);
        errdefer allocator.free(row_stats);
        @memset(row_stats, .{});
        var profile = Profile{
            .pair_stats = std.AutoHashMap(u64, PairStat).init(allocator),
            .row_stats = row_stats,
        };
        errdefer profile.pair_stats.deinit();
        var emitted: std.ArrayList(u32) = .empty;
        defer emitted.deinit(allocator);

        for (0..vocab_offsets.len - 1) |id| {
            const start = vocab_offsets[id];
            const end = vocab_offsets[id + 1];
            if (start >= end or end > vocab_strings.len) return error.InvalidVocab;
            var state = automaton.base_root;
            for (vocab_strings[start..end]) |byte| {
                const question_probe: u8 = if (byte == '?') '!' else '?';
                _ = try profile.observe(
                    allocator,
                    automaton,
                    state,
                    question_probe,
                    &emitted,
                );
                if (std.ascii.isAlphabetic(byte)) {
                    _ = try profile.observe(
                        allocator,
                        automaton,
                        state,
                        byte ^ 0x20,
                        &emitted,
                    );
                }
                const step = try profile.observe(
                    allocator,
                    automaton,
                    state,
                    byte,
                    &emitted,
                );
                if (step.status != .step) return error.InvalidVocab;
                state = step.next_state;
            }
            for ([_]u8{ 'a', 'e', 'n', 's', 't', '?', '#' }) |probe| {
                _ = try profile.observe(
                    allocator,
                    automaton,
                    state,
                    probe,
                    &emitted,
                );
            }
            const step = try profile.observe(
                allocator,
                automaton,
                state,
                linmaxmatch.end_symbol,
                &emitted,
            );
            if (step.status != .finish) return error.InvalidVocab;
        }
        return profile;
    }

    /// Tiny-oracle construction materializes the complete transducer, including
    /// pairs no vocabulary word visits. Large models use synthetic vocabulary training.
    pub fn collectExhaustive(
        allocator: std.mem.Allocator,
        automaton: *const linmaxmatch.Automaton,
    ) BuildError!Profile {
        const row_stats = try allocator.alloc(RowStat, automaton.hot.check.len);
        errdefer allocator.free(row_stats);
        @memset(row_stats, .{});
        var profile = Profile{
            .pair_stats = std.AutoHashMap(u64, PairStat).init(allocator),
            .row_stats = row_stats,
        };
        errdefer profile.pair_stats.deinit();
        var emitted: std.ArrayList(u32) = .empty;
        defer emitted.deinit(allocator);
        for (0..automaton.hot.check.len) |state| {
            if (automaton.hot.check[state] == 0) continue;
            for (0..row_symbol_count) |symbol| {
                _ = try profile.observe(
                    allocator,
                    automaton,
                    @intCast(state),
                    @intCast(symbol),
                    &emitted,
                );
            }
        }
        return profile;
    }

    fn observe(
        self: *Profile,
        allocator: std.mem.Allocator,
        automaton: *const linmaxmatch.Automaton,
        state: u32,
        symbol: u16,
        emitted: *std.ArrayList(u32),
    ) BuildError!linmaxmatch.Step {
        const direct = symbol != linmaxmatch.end_symbol and
            linmaxmatch.transition(&automaton.hot, state, @intCast(symbol)) != null;
        emitted.clearRetainingCapacity();
        const step = try automaton.resolve(allocator, state, symbol, emitted);
        const key = pairKey(state, symbol);
        const pair_result = try self.pair_stats.getOrPut(key);
        if (!pair_result.found_existing) pair_result.value_ptr.* = .{};
        pair_result.value_ptr.visits += 1;
        pair_result.value_ptr.failure_steps += step.failure_steps;
        pair_result.value_ptr.emitted += emitted.items.len;
        self.row_stats[state].visits += 1;
        self.row_stats[state].failure_steps += step.failure_steps;
        self.row_stats[state].emitted += emitted.items.len;
        if (!direct) {
            pair_result.value_ptr.misses += 1;
            self.row_stats[state].misses += 1;
        }
        return step;
    }
};

fn pairKey(state: u32, symbol: u16) u64 {
    std.debug.assert(symbol <= linmaxmatch.end_symbol);
    return (@as(u64, state) << 9) | symbol;
}

fn keySymbol(key: u64) u16 {
    const symbol = key & 0x1ff;
    std.debug.assert(symbol <= linmaxmatch.end_symbol);
    return @intCast(symbol);
}

const SequenceCheckpoint = struct {
    sequences_len: usize,
    emitted_id_count: usize,
};

/// Hash keys own their bytes, so growing the flat output store never invalidates
/// an interned key. Rollback removes speculative sequences before freeing them.
const SequenceInterner = struct {
    allocator: std.mem.Allocator,
    sequences: std.ArrayList([]u8) = .empty,
    refs: std.ArrayList(EmitRef) = .empty,
    map: std.StringHashMap(u32),
    emitted_id_count: usize = 0,

    fn init(allocator: std.mem.Allocator) BuildError!SequenceInterner {
        var refs: std.ArrayList(EmitRef) = .empty;
        errdefer refs.deinit(allocator);
        try refs.append(allocator, .{ .first = 0, .count = 0 });
        return .{
            .allocator = allocator,
            .refs = refs,
            .map = std.StringHashMap(u32).init(allocator),
        };
    }

    fn deinit(self: *SequenceInterner) void {
        for (self.sequences.items) |bytes| self.allocator.free(bytes);
        self.sequences.deinit(self.allocator);
        self.refs.deinit(self.allocator);
        self.map.deinit();
    }

    fn checkpoint(self: *const SequenceInterner) SequenceCheckpoint {
        return .{
            .sequences_len = self.sequences.items.len,
            .emitted_id_count = self.emitted_id_count,
        };
    }

    fn rollback(self: *SequenceInterner, point: SequenceCheckpoint) void {
        std.debug.assert(point.sequences_len <= self.sequences.items.len);
        for (self.sequences.items[point.sequences_len..]) |bytes| {
            std.debug.assert(self.map.remove(bytes));
            self.allocator.free(bytes);
        }
        self.sequences.items.len = point.sequences_len;
        self.refs.items.len = point.sequences_len + 1;
        self.emitted_id_count = point.emitted_id_count;
    }

    fn intern(self: *SequenceInterner, ids: []const u32) BuildError!u32 {
        if (ids.len == 0) return 0;
        const source_bytes = std.mem.sliceAsBytes(ids);
        if (self.map.get(source_bytes)) |existing| return existing;
        if (ids.len > std.math.maxInt(u32)) return error.InvalidVocab;
        if (self.refs.items.len >= std.math.maxInt(u32)) return error.InvalidVocab;
        if (self.emitted_id_count > std.math.maxInt(u32) - ids.len) {
            return error.InvalidVocab;
        }

        const point = self.checkpoint();
        errdefer self.rollback(point);
        const owned_bytes = try self.allocator.dupe(u8, source_bytes);
        const first: u32 = @intCast(self.emitted_id_count);
        const ref_index: u32 = @intCast(self.refs.items.len);
        self.sequences.append(self.allocator, owned_bytes) catch |err| {
            self.allocator.free(owned_bytes);
            return err;
        };
        try self.refs.append(self.allocator, .{
            .first = first,
            .count = @intCast(ids.len),
        });
        try self.map.put(owned_bytes, ref_index);
        self.emitted_id_count += ids.len;
        return ref_index;
    }

    fn storageBytes(self: *const SequenceInterner) usize {
        return self.refs.items.len * @sizeOf(EmitRef) +
            self.emitted_id_count * @sizeOf(u32);
    }

    fn finish(
        self: *SequenceInterner,
        allocator: std.mem.Allocator,
    ) BuildError!struct { refs: []EmitRef, ids: []u32 } {
        const ids = try allocator.alloc(u32, self.emitted_id_count);
        errdefer allocator.free(ids);
        for (self.sequences.items, 1..) |bytes, sequence_index| {
            const descriptor = self.refs.items[sequence_index];
            const first: usize = descriptor.first;
            const count: usize = descriptor.count;
            std.debug.assert(count * @sizeOf(u32) == bytes.len);
            @memcpy(std.mem.sliceAsBytes(ids[first..][0..count]), bytes);
        }
        const refs = try self.refs.toOwnedSlice(self.allocator);
        return .{ .refs = refs, .ids = ids };
    }
};

const Dense = struct {
    states: []u32,
    actions: []Action,
    costs: []u16,
};

const Interned = struct {
    states: []u32,
    row_ids: []u32,
    actions: []Action,
    costs: []u16,
    unique_row_count: u32,
};

const ExceptionRow = extern struct {
    state: u32,
    first_exception: u32,
    exception_count: u32,
    default_action: Action,
    default_failure_steps: u16,
    _padding: u16,
};

const Exceptions = struct {
    rows: []ExceptionRow,
    symbols: []u16,
    actions: []Action,
    costs: []u16,
};

const Hybrid = struct {
    keys: []u64,
    actions: []Action,
    costs: []u16,
};

const Storage = union(Layout) {
    dense: Dense,
    interned: Interned,
    exceptions: Exceptions,
    hybrid: Hybrid,
};

pub const BuildStats = struct {
    budget_bytes: usize,
    table_bytes: usize,
    row_map_bytes: usize,
    exception_metadata_bytes: usize,
    action_bytes: usize,
    emitted_sequence_bytes: usize,
    stored_action_count: usize,
    represented_action_count: usize,
    end_action_count: usize,
    selected_state_count: usize,
    unique_row_count: usize,
    unique_sequence_count: usize,
    emitted_id_count: usize,
};

pub const EncodeStats = struct {
    words: u64 = 0,
    resolved_word_bytes: u64 = 0,
    fallback_word_bytes: u64 = 0,
    total_word_bytes: u64 = 0,
    consumed_bytes: u64 = 0,
    unscanned_bytes: u64 = 0,
    direct_transitions: u64 = 0,
    resolved_actions: u64 = 0,
    resolved_step_actions: u64 = 0,
    resolved_end_actions: u64 = 0,
    resolved_reject_actions: u64 = 0,
    fallback_actions: u64 = 0,
    fallback_step_actions: u64 = 0,
    fallback_end_actions: u64 = 0,
    fallback_reject_actions: u64 = 0,
    failure_steps_avoided: u64 = 0,
    fallback_failure_steps: u64 = 0,
    single_emission_actions: u64 = 0,
    multi_emission_actions: u64 = 0,
};

pub const Table = struct {
    storage: Storage,
    emit_refs: []EmitRef,
    emit_ids: []u32,
    stats: BuildStats,

    pub fn deinit(self: *Table, allocator: std.mem.Allocator) void {
        switch (self.storage) {
            .dense => |dense| {
                allocator.free(dense.costs);
                allocator.free(dense.actions);
                allocator.free(dense.states);
            },
            .interned => |interned| {
                allocator.free(interned.costs);
                allocator.free(interned.actions);
                allocator.free(interned.row_ids);
                allocator.free(interned.states);
            },
            .exceptions => |exceptions| {
                allocator.free(exceptions.costs);
                allocator.free(exceptions.actions);
                allocator.free(exceptions.symbols);
                allocator.free(exceptions.rows);
            },
            .hybrid => |hybrid| {
                allocator.free(hybrid.costs);
                allocator.free(hybrid.actions);
                allocator.free(hybrid.keys);
            },
        }
        allocator.free(self.emit_ids);
        allocator.free(self.emit_refs);
        self.* = undefined;
    }

    pub fn build(
        allocator: std.mem.Allocator,
        automaton: *const linmaxmatch.Automaton,
        profile: *const Profile,
        layout: Layout,
        budget_bytes: usize,
    ) BuildError!Table {
        try validateFailureRanks(allocator, automaton);
        var interner = try SequenceInterner.init(allocator);
        defer interner.deinit();
        var scratch: std.ArrayList(u32) = .empty;
        defer scratch.deinit(allocator);
        const storage: Storage = switch (layout) {
            .dense => .{ .dense = try buildDense(
                allocator,
                automaton,
                profile,
                budget_bytes,
                &interner,
                &scratch,
            ) },
            .interned => .{ .interned = try buildInterned(
                allocator,
                automaton,
                profile,
                budget_bytes,
                &interner,
                &scratch,
            ) },
            .exceptions => .{ .exceptions = try buildExceptions(
                allocator,
                automaton,
                profile,
                budget_bytes,
                &interner,
                &scratch,
            ) },
            .hybrid => .{ .hybrid = try buildHybrid(
                allocator,
                automaton,
                profile,
                budget_bytes,
                &interner,
                &scratch,
            ) },
        };
        errdefer freeStorage(allocator, storage);
        const shared = try interner.finish(allocator);
        errdefer allocator.free(shared.ids);
        errdefer allocator.free(shared.refs);
        const stats = measureStorage(
            storage,
            budget_bytes,
            shared.refs,
            shared.ids,
        );
        if (stats.table_bytes > budget_bytes) {
            // The incremental builders must prevent this; retain a hard fail at
            // the ownership boundary rather than silently exceeding the budget.
            return error.InvalidVocab;
        }
        return .{
            .storage = storage,
            .emit_refs = shared.refs,
            .emit_ids = shared.ids,
            .stats = stats,
        };
    }

    fn lookup(self: *const Table, state: u32, symbol: u16) ?Cell {
        std.debug.assert(symbol <= linmaxmatch.end_symbol);
        return switch (self.storage) {
            .dense => |dense| lookupDense(dense, state, symbol),
            .interned => |interned| lookupInterned(interned, state, symbol),
            .exceptions => |exceptions| lookupExceptions(exceptions, state, symbol),
            .hybrid => |hybrid| lookupHybrid(hybrid, state, symbol),
        };
    }

    pub fn emitted(self: *const Table, emit_ref: u32) []const u32 {
        std.debug.assert(emit_ref < self.emit_refs.len);
        const descriptor = self.emit_refs[emit_ref];
        const first: usize = descriptor.first;
        const count: usize = descriptor.count;
        std.debug.assert(first <= self.emit_ids.len);
        std.debug.assert(count <= self.emit_ids.len - first);
        return self.emit_ids[first..][0..count];
    }

    pub fn validate(
        self: *const Table,
        allocator: std.mem.Allocator,
        automaton: *const linmaxmatch.Automaton,
    ) BuildError!void {
        var expected: std.ArrayList(u32) = .empty;
        defer expected.deinit(allocator);
        switch (self.storage) {
            .dense => |dense| for (dense.states) |state| {
                try self.validateRow(allocator, automaton, state, &expected);
            },
            .interned => |interned| for (interned.states) |state| {
                try self.validateRow(allocator, automaton, state, &expected);
            },
            .exceptions => |exceptions| for (exceptions.rows) |row| {
                try self.validateRow(allocator, automaton, row.state, &expected);
            },
            .hybrid => |hybrid| for (hybrid.keys) |key| {
                const state: u32 = @intCast(key >> 9);
                const symbol = keySymbol(key);
                try self.validateOne(allocator, automaton, state, symbol, &expected);
            },
        }
    }

    fn validateRow(
        self: *const Table,
        allocator: std.mem.Allocator,
        automaton: *const linmaxmatch.Automaton,
        state: u32,
        expected: *std.ArrayList(u32),
    ) BuildError!void {
        for (0..row_symbol_count) |symbol| {
            try self.validateOne(allocator, automaton, state, @intCast(symbol), expected);
        }
    }

    fn validateOne(
        self: *const Table,
        allocator: std.mem.Allocator,
        automaton: *const linmaxmatch.Automaton,
        state: u32,
        symbol: u16,
        expected: *std.ArrayList(u32),
    ) BuildError!void {
        expected.clearRetainingCapacity();
        const step = try automaton.resolve(allocator, state, symbol, expected);
        const cell = self.lookup(state, symbol) orelse return error.InvalidVocab;
        const expected_action = try actionFromStep(automaton, step);
        if (cell.action.next != expected_action.next) return error.InvalidVocab;
        if (cell.failure_steps != step.failure_steps) return error.InvalidVocab;
        if (!std.mem.eql(u32, self.emitted(cell.action.emit_ref), expected.items)) {
            return error.InvalidVocab;
        }
    }

    /// Resolved-word encoding uses the existing direct DAT edge as the hot fast
    /// path. A miss consults only the selected action; an absent action invokes
    /// L on that same state/symbol. REJECT is semantic and never retries L.
    pub fn encode(
        self: *const Table,
        automaton: *const linmaxmatch.Automaton,
        allocator: std.mem.Allocator,
        word: []const u8,
        unk_id: u32,
        out: *std.ArrayList(u32),
        stats: ?*EncodeStats,
    ) !u32 {
        std.debug.assert(word.len > 0);
        std.debug.assert(unk_id < automaton.vocab_len);
        const first_new_id = out.items.len;
        var state = automaton.base_root;
        var offset: usize = 0;
        var piece_count: u32 = 0;
        var used_fallback = false;

        while (offset < word.len) {
            const byte = word[offset];
            if (linmaxmatch.transition(&automaton.hot, state, byte)) |next| {
                state = next;
                offset += 1;
                if (stats) |counters| counters.direct_transitions += 1;
                continue;
            }
            const first_emitted = out.items.len;
            const resolved = try self.resolveMiss(
                allocator,
                automaton,
                state,
                byte,
                out,
                stats,
            );
            used_fallback = used_fallback or !resolved.table_hit;
            piece_count += @intCast(out.items.len - first_emitted);
            if (resolved.cell.action.next == reject_next) {
                noteWord(stats, word.len, used_fallback, offset);
                return emitUnknown(allocator, first_new_id, unk_id, out);
            }
            std.debug.assert(resolved.cell.action.next < finish_continuation_next);
            state = resolved.cell.action.next;
            offset += 1;
        }

        const first_emitted = out.items.len;
        const resolved = try self.resolveMiss(
            allocator,
            automaton,
            state,
            linmaxmatch.end_symbol,
            out,
            stats,
        );
        used_fallback = used_fallback or !resolved.table_hit;
        piece_count += @intCast(out.items.len - first_emitted);
        if (resolved.cell.action.next == reject_next) {
            noteWord(stats, word.len, used_fallback, offset);
            return emitUnknown(allocator, first_new_id, unk_id, out);
        }
        std.debug.assert(resolved.cell.action.next == finish_base_next or
            resolved.cell.action.next == finish_continuation_next);
        if (piece_count == 0) {
            noteWord(stats, word.len, used_fallback, offset);
            if (resolved.cell.action.next != finish_continuation_next) {
                return emitUnknown(allocator, first_new_id, unk_id, out);
            }
            std.debug.assert(std.mem.eql(u8, word, "##"));
            return automaton.encodeBareSuffixMarker(allocator, unk_id, out);
        }
        noteWord(stats, word.len, used_fallback, offset);
        return piece_count;
    }

    /// One-symbol composition boundary for E3. It preserves the same table-hit
    /// and scalar-fallback semantics as whole-word E1 without duplicating the
    /// transducer representation or converting a REJECT into a retry.
    pub fn resolveStep(
        self: *const Table,
        allocator: std.mem.Allocator,
        automaton: *const linmaxmatch.Automaton,
        state: u32,
        symbol: u16,
        out: *std.ArrayList(u32),
        stats: ?*EncodeStats,
    ) !linmaxmatch.Step {
        const resolved_miss = try self.resolveMiss(
            allocator,
            automaton,
            state,
            symbol,
            out,
            stats,
        );
        const next = resolved_miss.cell.action.next;
        if (next == reject_next) {
            return .{
                .status = .reject,
                .next_state = state,
                .failure_steps = resolved_miss.cell.failure_steps,
            };
        }
        if (next == finish_base_next or next == finish_continuation_next) {
            return .{
                .status = .finish,
                .next_state = if (next == finish_base_next)
                    automaton.base_root
                else
                    automaton.continuation_root,
                .failure_steps = resolved_miss.cell.failure_steps,
            };
        }
        return .{
            .status = .step,
            .next_state = next,
            .failure_steps = resolved_miss.cell.failure_steps,
        };
    }

    const ResolvedMiss = struct {
        cell: Cell,
        table_hit: bool,
    };

    fn resolveMiss(
        self: *const Table,
        allocator: std.mem.Allocator,
        automaton: *const linmaxmatch.Automaton,
        state: u32,
        symbol: u16,
        out: *std.ArrayList(u32),
        stats: ?*EncodeStats,
    ) !ResolvedMiss {
        if (self.lookup(state, symbol)) |cell| {
            const sequence = self.emitted(cell.action.emit_ref);
            try out.appendSlice(allocator, sequence);
            if (stats) |counters| {
                counters.resolved_actions += 1;
                noteActionKind(counters, symbol, cell.action.next, true);
                counters.failure_steps_avoided += cell.failure_steps;
                if (sequence.len == 1) counters.single_emission_actions += 1;
                if (sequence.len > 1) counters.multi_emission_actions += 1;
            }
            return .{ .cell = cell, .table_hit = true };
        }

        const first_emitted = out.items.len;
        const step = try automaton.resolve(allocator, state, symbol, out);
        const action = try actionFromStep(automaton, step);
        if (stats) |counters| {
            const emission_count = out.items.len - first_emitted;
            counters.fallback_actions += 1;
            noteActionKind(counters, symbol, action.next, false);
            counters.fallback_failure_steps += step.failure_steps;
            if (emission_count == 1) counters.single_emission_actions += 1;
            if (emission_count > 1) counters.multi_emission_actions += 1;
        }
        return .{
            .cell = .{
                .action = action,
                .failure_steps = try checkedFailureSteps(step),
            },
            .table_hit = false,
        };
    }
};

fn noteActionKind(
    counters: *EncodeStats,
    symbol: u16,
    next: u32,
    table_hit: bool,
) void {
    if (table_hit) {
        if (next == reject_next) {
            counters.resolved_reject_actions += 1;
        } else if (symbol == linmaxmatch.end_symbol) {
            counters.resolved_end_actions += 1;
        } else {
            counters.resolved_step_actions += 1;
        }
    } else {
        if (next == reject_next) {
            counters.fallback_reject_actions += 1;
        } else if (symbol == linmaxmatch.end_symbol) {
            counters.fallback_end_actions += 1;
        } else {
            counters.fallback_step_actions += 1;
        }
    }
}

fn noteWord(
    stats: ?*EncodeStats,
    word_bytes: usize,
    used_fallback: bool,
    consumed: usize,
) void {
    if (stats) |counters| {
        std.debug.assert(consumed <= word_bytes);
        counters.words += 1;
        counters.total_word_bytes += word_bytes;
        counters.consumed_bytes += consumed;
        counters.unscanned_bytes += word_bytes - consumed;
        if (used_fallback) {
            counters.fallback_word_bytes += word_bytes;
        } else {
            counters.resolved_word_bytes += word_bytes;
        }
        std.debug.assert(counters.consumed_bytes + counters.unscanned_bytes ==
            counters.total_word_bytes);
        std.debug.assert(counters.resolved_word_bytes + counters.fallback_word_bytes ==
            counters.total_word_bytes);
        std.debug.assert(counters.consumed_bytes == counters.direct_transitions +
            counters.resolved_step_actions + counters.fallback_step_actions);
        std.debug.assert(counters.resolved_actions == counters.resolved_step_actions +
            counters.resolved_end_actions + counters.resolved_reject_actions);
        std.debug.assert(counters.fallback_actions == counters.fallback_step_actions +
            counters.fallback_end_actions + counters.fallback_reject_actions);
    }
}

fn emitUnknown(
    allocator: std.mem.Allocator,
    first_new_id: usize,
    unk_id: u32,
    out: *std.ArrayList(u32),
) !u32 {
    out.items.len = first_new_id;
    try out.append(allocator, unk_id);
    return 1;
}

fn checkedFailureSteps(step: linmaxmatch.Step) BuildError!u16 {
    if (step.failure_steps > std.math.maxInt(u16)) return error.InvalidVocab;
    return @intCast(step.failure_steps);
}

fn actionFromStep(
    automaton: *const linmaxmatch.Automaton,
    step: linmaxmatch.Step,
) BuildError!Action {
    if (step.status == .step and step.next_state >= finish_continuation_next) {
        return error.InvalidVocab;
    }
    return .{
        .next = switch (step.status) {
            .step => step.next_state,
            .reject => reject_next,
            .finish => if (step.next_state == automaton.base_root)
                finish_base_next
            else blk: {
                std.debug.assert(step.next_state == automaton.continuation_root);
                break :blk finish_continuation_next;
            },
        },
        .emit_ref = 0,
    };
}

fn resolveAction(
    automaton: *const linmaxmatch.Automaton,
    allocator: std.mem.Allocator,
    interner: *SequenceInterner,
    scratch: *std.ArrayList(u32),
    state: u32,
    symbol: u16,
) BuildError!Cell {
    scratch.clearRetainingCapacity();
    const step = try automaton.resolve(allocator, state, symbol, scratch);
    var action = try actionFromStep(automaton, step);
    action.emit_ref = try interner.intern(scratch.items);
    return .{ .action = action, .failure_steps = try checkedFailureSteps(step) };
}

fn resolveRow(
    automaton: *const linmaxmatch.Automaton,
    allocator: std.mem.Allocator,
    interner: *SequenceInterner,
    scratch: *std.ArrayList(u32),
    state: u32,
    actions: *[row_symbol_count]Action,
    costs: *[row_symbol_count]u16,
) BuildError!void {
    for (0..row_symbol_count) |symbol| {
        const cell = try resolveAction(
            automaton,
            allocator,
            interner,
            scratch,
            state,
            @intCast(symbol),
        );
        actions[symbol] = cell.action;
        costs[symbol] = cell.failure_steps;
    }
}

const StateCandidate = struct {
    state: u32,
    score: u64,
};

fn stateLessThan(_: void, left: StateCandidate, right: StateCandidate) bool {
    if (left.score != right.score) return left.score > right.score;
    return left.state < right.state;
}

fn stateCandidates(
    allocator: std.mem.Allocator,
    profile: *const Profile,
) BuildError!std.ArrayList(StateCandidate) {
    var candidates: std.ArrayList(StateCandidate) = .empty;
    errdefer candidates.deinit(allocator);
    for (profile.row_stats, 0..) |row, state| {
        if (row.misses == 0) continue;
        const score = std.math.add(u64, row.misses, row.failure_steps) catch {
            return error.InvalidVocab;
        };
        try candidates.append(allocator, .{
            .state = @intCast(state),
            .score = score,
        });
    }
    std.sort.pdq(StateCandidate, candidates.items, {}, stateLessThan);
    return candidates;
}

fn buildDense(
    allocator: std.mem.Allocator,
    automaton: *const linmaxmatch.Automaton,
    profile: *const Profile,
    budget_bytes: usize,
    interner: *SequenceInterner,
    scratch: *std.ArrayList(u32),
) BuildError!Dense {
    var candidates = try stateCandidates(allocator, profile);
    defer candidates.deinit(allocator);
    var states: std.ArrayList(u32) = .empty;
    errdefer states.deinit(allocator);
    var actions: std.ArrayList(Action) = .empty;
    errdefer actions.deinit(allocator);
    var costs: std.ArrayList(u16) = .empty;
    errdefer costs.deinit(allocator);
    var row_actions: [row_symbol_count]Action = undefined;
    var row_costs: [row_symbol_count]u16 = undefined;

    for (candidates.items) |candidate| {
        const point = interner.checkpoint();
        resolveRow(automaton, allocator, interner, scratch, candidate.state, &row_actions, &row_costs) catch |err| {
            interner.rollback(point);
            return err;
        };
        const layout_bytes = (states.items.len + 1) * @sizeOf(u32) +
            (actions.items.len + row_symbol_count) *
                (@sizeOf(Action) + @sizeOf(u16));
        if (layout_bytes + interner.storageBytes() > budget_bytes) {
            interner.rollback(point);
            continue;
        }
        try states.append(allocator, candidate.state);
        try actions.appendSlice(allocator, &row_actions);
        try costs.appendSlice(allocator, &row_costs);
    }
    sortDenseRows(states.items, actions.items, costs.items);
    return .{
        .states = try states.toOwnedSlice(allocator),
        .actions = try actions.toOwnedSlice(allocator),
        .costs = try costs.toOwnedSlice(allocator),
    };
}

fn sortDenseRows(states: []u32, actions: []Action, costs: []u16) void {
    // Selection is by score, lookup by state. A tiny insertion sort runs only at
    // model load and keeps all three arrays in the same deterministic order.
    for (1..states.len) |index| {
        const state = states[index];
        var target = index;
        while (target > 0 and states[target - 1] > state) : (target -= 1) {}
        if (target == index) continue;
        var saved_actions: [row_symbol_count]Action = undefined;
        var saved_costs: [row_symbol_count]u16 = undefined;
        const source = index * row_symbol_count;
        @memcpy(&saved_actions, actions[source..][0..row_symbol_count]);
        @memcpy(&saved_costs, costs[source..][0..row_symbol_count]);
        std.mem.copyBackwards(
            u32,
            states[target + 1 .. index + 1],
            states[target..index],
        );
        for (0..index - target) |shift| {
            const to = index - shift;
            const from = to - 1;
            @memcpy(
                actions[to * row_symbol_count ..][0..row_symbol_count],
                actions[from * row_symbol_count ..][0..row_symbol_count],
            );
            @memcpy(
                costs[to * row_symbol_count ..][0..row_symbol_count],
                costs[from * row_symbol_count ..][0..row_symbol_count],
            );
        }
        states[target] = state;
        @memcpy(
            actions[target * row_symbol_count ..][0..row_symbol_count],
            &saved_actions,
        );
        @memcpy(
            costs[target * row_symbol_count ..][0..row_symbol_count],
            &saved_costs,
        );
    }
}

fn buildInterned(
    allocator: std.mem.Allocator,
    automaton: *const linmaxmatch.Automaton,
    profile: *const Profile,
    budget_bytes: usize,
    interner: *SequenceInterner,
    scratch: *std.ArrayList(u32),
) BuildError!Interned {
    var candidates = try stateCandidates(allocator, profile);
    defer candidates.deinit(allocator);
    var states: std.ArrayList(u32) = .empty;
    errdefer states.deinit(allocator);
    var row_ids: std.ArrayList(u32) = .empty;
    errdefer row_ids.deinit(allocator);
    var actions: std.ArrayList(Action) = .empty;
    errdefer actions.deinit(allocator);
    var costs: std.ArrayList(u16) = .empty;
    errdefer costs.deinit(allocator);
    var row_actions: [row_symbol_count]Action = undefined;
    var row_costs: [row_symbol_count]u16 = undefined;

    for (candidates.items) |candidate| {
        const point = interner.checkpoint();
        resolveRow(automaton, allocator, interner, scratch, candidate.state, &row_actions, &row_costs) catch |err| {
            interner.rollback(point);
            return err;
        };
        var row_id: u32 = 0;
        var found = false;
        for (0..states.items.len) |map_index| {
            const candidate_id = row_ids.items[map_index];
            // Multiple states may name the same row; only unique rows need the
            // expensive content comparison.
            var already_compared = false;
            for (0..map_index) |previous| {
                if (row_ids.items[previous] == candidate_id) {
                    already_compared = true;
                    break;
                }
            }
            if (already_compared) continue;
            const first = @as(usize, candidate_id) * row_symbol_count;
            if (rowsEqual(
                actions.items[first..][0..row_symbol_count],
                costs.items[first..][0..row_symbol_count],
                &row_actions,
                &row_costs,
            )) {
                row_id = candidate_id;
                found = true;
                break;
            }
        }
        const unique_count: usize = if (found) uniqueRowCount(row_ids.items) else uniqueRowCount(row_ids.items) + 1;
        if (!found) row_id = @intCast(unique_count - 1);
        const layout_bytes = (states.items.len + 1) * 2 * @sizeOf(u32) +
            unique_count * row_symbol_count * (@sizeOf(Action) + @sizeOf(u16));
        if (layout_bytes + interner.storageBytes() > budget_bytes) {
            interner.rollback(point);
            continue;
        }
        try states.append(allocator, candidate.state);
        try row_ids.append(allocator, row_id);
        if (!found) {
            try actions.appendSlice(allocator, &row_actions);
            try costs.appendSlice(allocator, &row_costs);
        }
    }
    const unique_count = uniqueRowCount(row_ids.items);
    sortInternedMaps(states.items, row_ids.items);
    return .{
        .states = try states.toOwnedSlice(allocator),
        .row_ids = try row_ids.toOwnedSlice(allocator),
        .actions = try actions.toOwnedSlice(allocator),
        .costs = try costs.toOwnedSlice(allocator),
        .unique_row_count = @intCast(unique_count),
    };
}

fn uniqueRowCount(row_ids: []const u32) usize {
    var maximum: u32 = 0;
    if (row_ids.len == 0) return 0;
    for (row_ids) |row_id| maximum = @max(maximum, row_id);
    return @as(usize, maximum) + 1;
}

fn rowsEqual(
    left_actions: []const Action,
    left_costs: []const u16,
    right_actions: []const Action,
    right_costs: []const u16,
) bool {
    if (!std.mem.eql(u16, left_costs, right_costs)) return false;
    for (left_actions, right_actions) |left, right| {
        if (left.next != right.next or left.emit_ref != right.emit_ref) return false;
    }
    return true;
}

fn sortInternedMaps(states: []u32, row_ids: []u32) void {
    std.debug.assert(states.len == row_ids.len);
    for (1..states.len) |index| {
        const state = states[index];
        const row_id = row_ids[index];
        var target = index;
        while (target > 0 and states[target - 1] > state) : (target -= 1) {
            states[target] = states[target - 1];
            row_ids[target] = row_ids[target - 1];
        }
        states[target] = state;
        row_ids[target] = row_id;
    }
}

fn buildExceptions(
    allocator: std.mem.Allocator,
    automaton: *const linmaxmatch.Automaton,
    profile: *const Profile,
    budget_bytes: usize,
    interner: *SequenceInterner,
    scratch: *std.ArrayList(u32),
) BuildError!Exceptions {
    var candidates = try stateCandidates(allocator, profile);
    defer candidates.deinit(allocator);
    var rows: std.ArrayList(ExceptionRow) = .empty;
    errdefer rows.deinit(allocator);
    var symbols: std.ArrayList(u16) = .empty;
    errdefer symbols.deinit(allocator);
    var actions: std.ArrayList(Action) = .empty;
    errdefer actions.deinit(allocator);
    var costs: std.ArrayList(u16) = .empty;
    errdefer costs.deinit(allocator);
    var row_actions: [row_symbol_count]Action = undefined;
    var row_costs: [row_symbol_count]u16 = undefined;

    for (candidates.items) |candidate| {
        const point = interner.checkpoint();
        resolveRow(automaton, allocator, interner, scratch, candidate.state, &row_actions, &row_costs) catch |err| {
            interner.rollback(point);
            return err;
        };
        var default_index: usize = 0;
        var default_frequency: usize = 0;
        for (0..row_symbol_count) |index| {
            var frequency: usize = 0;
            for (0..row_symbol_count) |other| {
                if (cellEqualParts(row_actions[index], row_costs[index], row_actions[other], row_costs[other])) {
                    frequency += 1;
                }
            }
            if (frequency > default_frequency) {
                default_index = index;
                default_frequency = frequency;
            }
        }
        var exception_count: usize = 0;
        for (0..row_symbol_count) |index| {
            if (!cellEqualParts(
                row_actions[index],
                row_costs[index],
                row_actions[default_index],
                row_costs[default_index],
            )) exception_count += 1;
        }
        const layout_bytes = (rows.items.len + 1) * @sizeOf(ExceptionRow) +
            (actions.items.len + exception_count) *
                (@sizeOf(Action) + @sizeOf(u16)) +
            (symbols.items.len + exception_count) * @sizeOf(u16);
        if (layout_bytes + interner.storageBytes() > budget_bytes) {
            interner.rollback(point);
            continue;
        }
        try rows.append(allocator, .{
            .state = candidate.state,
            .first_exception = @intCast(symbols.items.len),
            .exception_count = @intCast(exception_count),
            .default_action = row_actions[default_index],
            .default_failure_steps = row_costs[default_index],
            ._padding = 0,
        });
        for (0..row_symbol_count) |index| {
            if (cellEqualParts(
                row_actions[index],
                row_costs[index],
                row_actions[default_index],
                row_costs[default_index],
            )) continue;
            try symbols.append(allocator, @intCast(index));
            try actions.append(allocator, row_actions[index]);
            try costs.append(allocator, row_costs[index]);
        }
    }
    const rowLessThan = struct {
        fn less(_: void, left: ExceptionRow, right: ExceptionRow) bool {
            return left.state < right.state;
        }
    }.less;
    std.sort.pdq(ExceptionRow, rows.items, {}, rowLessThan);
    return .{
        .rows = try rows.toOwnedSlice(allocator),
        .symbols = try symbols.toOwnedSlice(allocator),
        .actions = try actions.toOwnedSlice(allocator),
        .costs = try costs.toOwnedSlice(allocator),
    };
}

fn cellEqualParts(
    left_action: Action,
    left_cost: u16,
    right_action: Action,
    right_cost: u16,
) bool {
    return left_action.next == right_action.next and
        left_action.emit_ref == right_action.emit_ref and
        left_cost == right_cost;
}

fn buildHybrid(
    allocator: std.mem.Allocator,
    automaton: *const linmaxmatch.Automaton,
    profile: *const Profile,
    budget_bytes: usize,
    interner: *SequenceInterner,
    scratch: *std.ArrayList(u32),
) BuildError!Hybrid {
    const PairCandidate = struct {
        key: u64,
        score: u64,
    };
    const Context = struct {};
    const lessThan = struct {
        fn less(_: Context, left: PairCandidate, right: PairCandidate) bool {
            if (left.score != right.score) return left.score > right.score;
            return left.key < right.key;
        }
    }.less;
    var candidates: std.ArrayList(PairCandidate) = .empty;
    defer candidates.deinit(allocator);
    var iterator = profile.pair_stats.iterator();
    while (iterator.next()) |entry| {
        const pair = entry.value_ptr.*;
        if (pair.misses == 0) continue;
        const score = std.math.add(u64, pair.misses, pair.failure_steps) catch {
            return error.InvalidVocab;
        };
        try candidates.append(allocator, .{ .key = entry.key_ptr.*, .score = score });
    }
    std.sort.pdq(PairCandidate, candidates.items, Context{}, lessThan);

    const HybridEntry = struct {
        key: u64,
        action: Action,
        cost: u16,
    };
    const entryLessThan = struct {
        fn less(_: void, left: HybridEntry, right: HybridEntry) bool {
            return left.key < right.key;
        }
    }.less;
    var entries: std.ArrayList(HybridEntry) = .empty;
    errdefer entries.deinit(allocator);
    for (candidates.items) |candidate| {
        const point = interner.checkpoint();
        const cell = resolveAction(
            automaton,
            allocator,
            interner,
            scratch,
            @intCast(candidate.key >> 9),
            keySymbol(candidate.key),
        ) catch |err| {
            interner.rollback(point);
            return err;
        };
        const layout_bytes = (entries.items.len + 1) *
            (@sizeOf(u64) + @sizeOf(Action) + @sizeOf(u16));
        if (layout_bytes + interner.storageBytes() > budget_bytes) {
            interner.rollback(point);
            continue;
        }
        try entries.append(allocator, .{
            .key = candidate.key,
            .action = cell.action,
            .cost = cell.failure_steps,
        });
    }
    std.sort.pdq(HybridEntry, entries.items, {}, entryLessThan);
    const keys = try allocator.alloc(u64, entries.items.len);
    errdefer allocator.free(keys);
    const actions = try allocator.alloc(Action, entries.items.len);
    errdefer allocator.free(actions);
    const costs = try allocator.alloc(u16, entries.items.len);
    errdefer allocator.free(costs);
    for (entries.items, 0..) |entry, index| {
        keys[index] = entry.key;
        actions[index] = entry.action;
        costs[index] = entry.cost;
    }
    entries.deinit(allocator);
    return .{ .keys = keys, .actions = actions, .costs = costs };
}

fn findState(states: []const u32, state: u32) ?usize {
    var low: usize = 0;
    var high: usize = states.len;
    while (low < high) {
        const middle = low + (high - low) / 2;
        if (states[middle] < state) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    if (low < states.len and states[low] == state) return low;
    return null;
}

fn lookupDense(dense: Dense, state: u32, symbol: u16) ?Cell {
    const row = findState(dense.states, state) orelse return null;
    const index = row * row_symbol_count + symbol;
    return .{ .action = dense.actions[index], .failure_steps = dense.costs[index] };
}

fn lookupInterned(interned: Interned, state: u32, symbol: u16) ?Cell {
    const map_index = findState(interned.states, state) orelse return null;
    const index = @as(usize, interned.row_ids[map_index]) * row_symbol_count + symbol;
    return .{ .action = interned.actions[index], .failure_steps = interned.costs[index] };
}

fn lookupExceptions(exceptions: Exceptions, state: u32, symbol: u16) ?Cell {
    var row_low: usize = 0;
    var row_high: usize = exceptions.rows.len;
    while (row_low < row_high) {
        const middle = row_low + (row_high - row_low) / 2;
        if (exceptions.rows[middle].state < state) {
            row_low = middle + 1;
        } else {
            row_high = middle;
        }
    }
    if (row_low >= exceptions.rows.len or exceptions.rows[row_low].state != state) {
        return null;
    }
    const row = exceptions.rows[row_low];
    var low: usize = row.first_exception;
    var high: usize = row.first_exception + row.exception_count;
    while (low < high) {
        const middle = low + (high - low) / 2;
        if (exceptions.symbols[middle] < symbol) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    if (low < row.first_exception + row.exception_count and
        exceptions.symbols[low] == symbol)
    {
        return .{ .action = exceptions.actions[low], .failure_steps = exceptions.costs[low] };
    }
    return .{
        .action = row.default_action,
        .failure_steps = row.default_failure_steps,
    };
}

fn lookupHybrid(hybrid: Hybrid, state: u32, symbol: u16) ?Cell {
    const key = pairKey(state, symbol);
    var low: usize = 0;
    var high: usize = hybrid.keys.len;
    while (low < high) {
        const middle = low + (high - low) / 2;
        if (hybrid.keys[middle] < key) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    if (low >= hybrid.keys.len or hybrid.keys[low] != key) return null;
    return .{ .action = hybrid.actions[low], .failure_steps = hybrid.costs[low] };
}

fn measureStorage(
    storage: Storage,
    budget_bytes: usize,
    emit_refs: []const EmitRef,
    emit_ids: []const u32,
) BuildStats {
    var stats = BuildStats{
        .budget_bytes = budget_bytes,
        .table_bytes = 0,
        .row_map_bytes = 0,
        .exception_metadata_bytes = 0,
        .action_bytes = 0,
        .emitted_sequence_bytes = emit_refs.len * @sizeOf(EmitRef) +
            emit_ids.len * @sizeOf(u32),
        .stored_action_count = 0,
        .represented_action_count = 0,
        .end_action_count = 0,
        .selected_state_count = 0,
        .unique_row_count = 0,
        .unique_sequence_count = emit_refs.len - 1,
        .emitted_id_count = emit_ids.len,
    };
    switch (storage) {
        .dense => |dense| {
            stats.row_map_bytes = dense.states.len * @sizeOf(u32);
            stats.action_bytes = dense.actions.len * (@sizeOf(Action) + @sizeOf(u16));
            stats.stored_action_count = dense.actions.len;
            stats.represented_action_count = dense.actions.len;
            stats.end_action_count = dense.states.len;
            stats.selected_state_count = dense.states.len;
            stats.unique_row_count = dense.states.len;
        },
        .interned => |interned| {
            stats.row_map_bytes = interned.states.len * 2 * @sizeOf(u32);
            stats.action_bytes = interned.actions.len * (@sizeOf(Action) + @sizeOf(u16));
            stats.stored_action_count = interned.actions.len;
            stats.represented_action_count = interned.states.len * row_symbol_count;
            stats.end_action_count = interned.states.len;
            stats.selected_state_count = interned.states.len;
            stats.unique_row_count = interned.unique_row_count;
        },
        .exceptions => |exceptions| {
            stats.row_map_bytes = exceptions.rows.len * @sizeOf(ExceptionRow);
            stats.exception_metadata_bytes = exceptions.symbols.len * @sizeOf(u16);
            stats.action_bytes = exceptions.actions.len *
                (@sizeOf(Action) + @sizeOf(u16));
            stats.stored_action_count = exceptions.rows.len + exceptions.actions.len;
            stats.represented_action_count = exceptions.rows.len * row_symbol_count;
            stats.end_action_count = exceptions.rows.len;
            stats.selected_state_count = exceptions.rows.len;
            stats.unique_row_count = exceptions.rows.len;
        },
        .hybrid => |hybrid| {
            stats.row_map_bytes = hybrid.keys.len * @sizeOf(u64);
            stats.action_bytes = hybrid.actions.len * (@sizeOf(Action) + @sizeOf(u16));
            stats.stored_action_count = hybrid.actions.len;
            stats.represented_action_count = hybrid.actions.len;
            for (hybrid.keys) |key| {
                if (keySymbol(key) == linmaxmatch.end_symbol) stats.end_action_count += 1;
            }
            stats.unique_row_count = 0;
        },
    }
    stats.table_bytes = stats.row_map_bytes + stats.exception_metadata_bytes +
        stats.action_bytes + stats.emitted_sequence_bytes;
    return stats;
}

fn freeStorage(allocator: std.mem.Allocator, storage: Storage) void {
    switch (storage) {
        .dense => |dense| {
            allocator.free(dense.costs);
            allocator.free(dense.actions);
            allocator.free(dense.states);
        },
        .interned => |interned| {
            allocator.free(interned.costs);
            allocator.free(interned.actions);
            allocator.free(interned.row_ids);
            allocator.free(interned.states);
        },
        .exceptions => |exceptions| {
            allocator.free(exceptions.costs);
            allocator.free(exceptions.actions);
            allocator.free(exceptions.symbols);
            allocator.free(exceptions.rows);
        },
        .hybrid => |hybrid| {
            allocator.free(hybrid.costs);
            allocator.free(hybrid.actions);
            allocator.free(hybrid.keys);
        },
    }
}

fn validateFailureRanks(
    allocator: std.mem.Allocator,
    automaton: *const linmaxmatch.Automaton,
) BuildError!void {
    if (automaton.hot.check.len >= finish_continuation_next) return error.InvalidVocab;
    const ranks = try allocator.alloc(u32, automaton.hot.check.len);
    defer allocator.free(ranks);
    @memset(ranks, std.math.maxInt(u32));
    const queue = try allocator.alloc(u32, automaton.hot.check.len);
    defer allocator.free(queue);
    var queue_head: usize = 0;
    var queue_tail: usize = 0;
    ranks[automaton.base_root] = 0;
    queue[queue_tail] = automaton.base_root;
    queue_tail += 1;
    while (queue_head < queue_tail) {
        const state = queue[queue_head];
        queue_head += 1;
        for (0..256) |byte| {
            const next = linmaxmatch.transition(&automaton.hot, state, @intCast(byte)) orelse continue;
            if (ranks[next] != std.math.maxInt(u32)) continue;
            const rank = if (next == automaton.continuation_root)
                0
            else if (ranks[state] == std.math.maxInt(u32))
                return error.InvalidVocab
            else
                std.math.add(u32, ranks[state], 1) catch return error.InvalidVocab;
            ranks[next] = rank;
            queue[queue_tail] = next;
            queue_tail += 1;
        }
    }
    if (queue_tail != automaton.state_count) return error.InvalidVocab;
    if (ranks[automaton.continuation_root] != 0) return error.InvalidVocab;

    for (0..automaton.hot.check.len) |state| {
        if (automaton.hot.check[state] == 0) continue;
        if (ranks[state] == std.math.maxInt(u32)) return error.InvalidVocab;
        const failure_code = automaton.cold.failure[state];
        if (state == automaton.base_root or state == automaton.continuation_root) {
            if (failure_code != 0) return error.InvalidVocab;
            continue;
        }
        if (failure_code == 0) {
            if (automaton.cold.pop_counts[state] != 0) return error.InvalidVocab;
            continue;
        }
        if (automaton.cold.pop_counts[state] == 0) return error.InvalidVocab;
        const failure_state = failure_code - 1;
        if (failure_state >= ranks.len) return error.InvalidVocab;
        // A failure emits at least one complete token and leaves a strictly
        // shorter pending surface. The continuation root is rank zero, excluding
        // its two syntax bytes, so even a literal "#" terminal descends 1 -> 0.
        if (ranks[failure_state] >= ranks[state]) return error.InvalidVocab;
    }
}

const TestVocab = struct {
    strings: []u8,
    offsets: []u32,

    fn init(allocator: std.mem.Allocator, entries: []const []const u8) !TestVocab {
        var strings: std.ArrayList(u8) = .empty;
        defer strings.deinit(allocator);
        var offsets: std.ArrayList(u32) = .empty;
        defer offsets.deinit(allocator);
        try offsets.append(allocator, 0);
        for (entries) |entry| {
            try strings.appendSlice(allocator, entry);
            try offsets.append(allocator, @intCast(strings.items.len));
        }
        return .{
            .strings = try strings.toOwnedSlice(allocator),
            .offsets = try offsets.toOwnedSlice(allocator),
        };
    }

    fn deinit(self: *TestVocab, allocator: std.mem.Allocator) void {
        allocator.free(self.offsets);
        allocator.free(self.strings);
    }
};

const test_entries = [_][]const u8{
    "[UNK]", "a", "abcdx", "##b", "##c", "##cdy", "##dz",
    "##",    "#", "###",
    "é",
    "##é",
};

fn expectResolvedWord(
    allocator: std.mem.Allocator,
    automaton: *const linmaxmatch.Automaton,
    table: *const Table,
    word: []const u8,
    stats: ?*EncodeStats,
) !void {
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(allocator);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(allocator);
    try expected.append(allocator, 42);
    try actual.append(allocator, 42);
    const expected_count = try automaton.encode(allocator, word, 0, &expected);
    const actual_count = try table.encode(automaton, allocator, word, 0, &actual, stats);
    try std.testing.expectEqual(expected_count, actual_count);
    try std.testing.expectEqualSlices(u32, expected.items, actual.items);
}

test "resolved tiny transducers exhaustively match L including END and rejection" {
    // Every materialized state/symbol action and every END action is compared
    // with the scalar step oracle. Whole-word enumeration additionally proves
    // provisional-emission rollback, literal markers and multi-ID ordering.
    const allocator = std.testing.allocator;
    var vocab = try TestVocab.init(allocator, &test_entries);
    defer vocab.deinit(allocator);
    var automaton = try linmaxmatch.build(allocator, vocab.strings, vocab.offsets);
    defer automaton.deinit(allocator);
    var profile = try Profile.collectExhaustive(allocator, &automaton);
    defer profile.deinit(allocator);

    const alphabet = [_]u8{ 'a', 'b', 'c', '#', 'x' };
    for (std.meta.tags(Layout)) |layout| {
        var table = try Table.build(allocator, &automaton, &profile, layout, 1024 * 1024);
        defer table.deinit(allocator);
        try table.validate(allocator, &automaton);
        var stats: EncodeStats = .{};
        for (1..7) |word_len| {
            var word_count: usize = 1;
            for (0..word_len) |_| word_count *= alphabet.len;
            for (0..word_count) |word_code| {
                var remainder = word_code;
                var word: [6]u8 = undefined;
                for (0..word_len) |index| {
                    word[index] = alphabet[remainder % alphabet.len];
                    remainder /= alphabet.len;
                }
                try expectResolvedWord(
                    allocator,
                    &automaton,
                    &table,
                    word[0..word_len],
                    &stats,
                );
            }
        }
        try std.testing.expect(stats.resolved_actions > 0);
        try std.testing.expectEqual(@as(u64, 0), stats.fallback_actions);
        try std.testing.expect(stats.multi_emission_actions > 0);
    }
}

test "resolved table miss calls L but materialized rejection never retries" {
    // An empty hybrid table proves the miss contract. The full table proves the
    // disjoint rejection contract on a word that emits pieces before failing.
    const allocator = std.testing.allocator;
    var vocab = try TestVocab.init(allocator, &test_entries);
    defer vocab.deinit(allocator);
    var automaton = try linmaxmatch.build(allocator, vocab.strings, vocab.offsets);
    defer automaton.deinit(allocator);
    var profile = try Profile.collectExhaustive(allocator, &automaton);
    defer profile.deinit(allocator);

    var empty = try Table.build(allocator, &automaton, &profile, .hybrid, 8);
    defer empty.deinit(allocator);
    var fallback_stats: EncodeStats = .{};
    try expectResolvedWord(allocator, &automaton, &empty, "abcdz", &fallback_stats);
    try std.testing.expect(fallback_stats.fallback_actions > 0);

    var full = try Table.build(allocator, &automaton, &profile, .hybrid, 1024 * 1024);
    defer full.deinit(allocator);
    var rejected_stats: EncodeStats = .{};
    try expectResolvedWord(allocator, &automaton, &full, "abcd?", &rejected_stats);
    try std.testing.expect(rejected_stats.resolved_actions > 0);
    try std.testing.expectEqual(@as(u64, 0), rejected_stats.fallback_actions);
}

test "resolved construction rejects a failure cycle by rank" {
    // A self-link has equal pending-surface rank, so the well-founded proof
    // rejects it before any resolve loop or action materialization occurs.
    const allocator = std.testing.allocator;
    var vocab = try TestVocab.init(allocator, &test_entries);
    defer vocab.deinit(allocator);
    var automaton = try linmaxmatch.build(allocator, vocab.strings, vocab.offsets);
    defer automaton.deinit(allocator);
    var profile = try Profile.collectVocabulary(
        allocator,
        &automaton,
        vocab.strings,
        vocab.offsets,
    );
    defer profile.deinit(allocator);
    const terminal_state = linmaxmatch.transition(&automaton.hot, automaton.base_root, 'a').?;
    const failure = try allocator.dupe(u32, automaton.cold.failure);
    defer allocator.free(failure);
    failure[terminal_state] = terminal_state + 1;
    var corrupted = automaton;
    corrupted.cold.failure = failure;
    try std.testing.expectError(
        error.InvalidVocab,
        Table.build(allocator, &corrupted, &profile, .exceptions, 32 * 1024),
    );
}

test "resolved action construction is deterministic" {
    const allocator = std.testing.allocator;
    var vocab = try TestVocab.init(allocator, &test_entries);
    defer vocab.deinit(allocator);
    var automaton = try linmaxmatch.build(allocator, vocab.strings, vocab.offsets);
    defer automaton.deinit(allocator);
    var profile = try Profile.collectExhaustive(allocator, &automaton);
    defer profile.deinit(allocator);
    var first = try Table.build(allocator, &automaton, &profile, .exceptions, 32 * 1024);
    defer first.deinit(allocator);
    var second = try Table.build(allocator, &automaton, &profile, .exceptions, 32 * 1024);
    defer second.deinit(allocator);
    try std.testing.expectEqual(first.stats.table_bytes, second.stats.table_bytes);
    try std.testing.expectEqualSlices(u32, first.emit_ids, second.emit_ids);
    for (profile.row_stats, 0..) |row, state| {
        if (row.misses == 0) continue;
        for (0..row_symbol_count) |symbol| {
            const left = first.lookup(@intCast(state), @intCast(symbol));
            const right = second.lookup(@intCast(state), @intCast(symbol));
            try std.testing.expectEqual(left == null, right == null);
            if (left) |left_cell| {
                try std.testing.expectEqual(left_cell.action.next, right.?.action.next);
                try std.testing.expectEqual(left_cell.failure_steps, right.?.failure_steps);
                try std.testing.expectEqualSlices(
                    u32,
                    first.emitted(left_cell.action.emit_ref),
                    second.emitted(right.?.action.emit_ref),
                );
            }
        }
    }
}

fn followTestState(
    automaton: *const linmaxmatch.Automaton,
    initial: u32,
    bytes: []const u8,
) !u32 {
    var state = initial;
    for (bytes) |byte| {
        state = linmaxmatch.transition(&automaton.hot, state, byte) orelse {
            return error.MissingTestState;
        };
    }
    return state;
}

test "resolved actions match hand-computed transducer cases" {
    // Expected values are derived from the paper's pending-surface construction,
    // not from calling L.resolve. In particular, abcd + z performs one failure
    // link that pops a and ##b into ##cd, a second that pops ##c into ##d, then
    // consumes z into ##dz.
    const allocator = std.testing.allocator;
    var vocab = try TestVocab.init(allocator, &test_entries);
    defer vocab.deinit(allocator);
    var automaton = try linmaxmatch.build(allocator, vocab.strings, vocab.offsets);
    defer automaton.deinit(allocator);
    var profile = try Profile.collectExhaustive(allocator, &automaton);
    defer profile.deinit(allocator);
    const abcd = try followTestState(&automaton, automaton.base_root, "abcd");
    const abcdx = try followTestState(&automaton, automaton.base_root, "abcdx");
    const a_state = try followTestState(&automaton, automaton.base_root, "a");
    const base_ab = try followTestState(&automaton, automaton.base_root, "ab");
    const cont_d = try followTestState(&automaton, automaton.continuation_root, "d");
    const cont_dz = try followTestState(&automaton, automaton.continuation_root, "dz");
    const Case = struct {
        state: u32,
        symbol: u16,
        next: u32,
        emitted: []const u32,
        failure_steps: u16,
    };
    const cases = [_]Case{
        .{ .state = abcd, .symbol = 'z', .next = cont_dz, .emitted = &.{ 1, 3, 4 }, .failure_steps = 2 },
        .{ .state = cont_dz, .symbol = linmaxmatch.end_symbol, .next = finish_continuation_next, .emitted = &.{6}, .failure_steps = 1 },
        .{ .state = a_state, .symbol = 'd', .next = cont_d, .emitted = &.{1}, .failure_steps = 1 },
        .{ .state = abcdx, .symbol = 'z', .next = reject_next, .emitted = &.{2}, .failure_steps = 1 },
        .{ .state = automaton.base_root, .symbol = '?', .next = reject_next, .emitted = &.{}, .failure_steps = 0 },
        .{ .state = automaton.base_root, .symbol = linmaxmatch.end_symbol, .next = finish_base_next, .emitted = &.{}, .failure_steps = 0 },
        .{ .state = automaton.continuation_root, .symbol = linmaxmatch.end_symbol, .next = finish_continuation_next, .emitted = &.{}, .failure_steps = 0 },
    };
    // Direct-prefix priority is independently visible without a table: ab is
    // still live, so a + b has no failure pop and uses the DAT edge directly.
    try std.testing.expectEqual(
        base_ab,
        linmaxmatch.transition(&automaton.hot, a_state, 'b').?,
    );
    for (std.meta.tags(Layout)) |layout| {
        var table = try Table.build(allocator, &automaton, &profile, layout, 1024 * 1024);
        defer table.deinit(allocator);
        for (cases) |case| {
            const cell = table.lookup(case.state, case.symbol) orelse {
                return error.MissingMaterializedAction;
            };
            if (case.next != cell.action.next) {
                std.debug.print("hand case state={d} symbol={d} expected_next={d} actual_next={d}\n", .{
                    case.state, case.symbol, case.next, cell.action.next,
                });
            }
            try std.testing.expectEqual(case.next, cell.action.next);
            try std.testing.expectEqual(case.failure_steps, cell.failure_steps);
            try std.testing.expectEqualSlices(u32, case.emitted, table.emitted(cell.action.emit_ref));
        }
    }
}

test "resolved mixed table hits and scalar misses conserve bytes and rollback" {
    const allocator = std.testing.allocator;
    var vocab = try TestVocab.init(allocator, &test_entries);
    defer vocab.deinit(allocator);
    var automaton = try linmaxmatch.build(allocator, vocab.strings, vocab.offsets);
    defer automaton.deinit(allocator);
    var profile = try Profile.collectExhaustive(allocator, &automaton);
    defer profile.deinit(allocator);
    var table = try Table.build(allocator, &automaton, &profile, .exceptions, 1024);
    defer table.deinit(allocator);
    var stats: EncodeStats = .{};
    const words = [_][]const u8{
        "a",     "ab",     "abc", "abcd", "abcdz", "abcd?", "abcdx",
        "abcdy", "##",     "###",
        "é",
        "éé",
        "zzzz",  "abcdx?",
    };
    for (words) |word| {
        try expectResolvedWord(allocator, &automaton, &table, word, &stats);
    }
    try std.testing.expect(stats.resolved_actions > 0);
    try std.testing.expect(stats.fallback_actions > 0);
    try std.testing.expect(stats.resolved_reject_actions + stats.fallback_reject_actions > 0);
    try std.testing.expectEqual(stats.total_word_bytes, stats.consumed_bytes + stats.unscanned_bytes);
    try std.testing.expectEqual(stats.total_word_bytes, stats.resolved_word_bytes + stats.fallback_word_bytes);
}

test "resolved representation checks failure cost and reserved states" {
    const allocator = std.testing.allocator;
    var vocab = try TestVocab.init(allocator, &test_entries);
    defer vocab.deinit(allocator);
    var automaton = try linmaxmatch.build(allocator, vocab.strings, vocab.offsets);
    defer automaton.deinit(allocator);
    const at_max = linmaxmatch.Step{
        .status = .step,
        .next_state = automaton.base_root,
        .failure_steps = std.math.maxInt(u16),
    };
    try std.testing.expectEqual(std.math.maxInt(u16), try checkedFailureSteps(at_max));
    var too_deep = at_max;
    too_deep.failure_steps = @as(u32, std.math.maxInt(u16)) + 1;
    try std.testing.expectError(error.InvalidVocab, checkedFailureSteps(too_deep));
    const reserved = linmaxmatch.Step{
        .status = .step,
        .next_state = finish_continuation_next,
        .failure_steps = 0,
    };
    try std.testing.expectError(error.InvalidVocab, actionFromStep(&automaton, reserved));
    const rejection = linmaxmatch.Step{
        .status = .reject,
        .next_state = automaton.base_root,
        .failure_steps = 0,
    };
    try std.testing.expectEqual(reject_next, (try actionFromStep(&automaton, rejection)).next);
}

test "BERT resolved budget endpoints exhaustively match every materialized action" {
    // Real-vocabulary tables are trained without the evaluation corpus. The
    // action differential covers status, destination, exact IDs, failure depth,
    // and END independently; whole-corpus checks also reject all-fallback runs.
    const allocator = std.testing.allocator;
    const source = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "vendor/tokbench/data/models/bert-base-uncased/tokenizer.json",
        allocator,
        .limited(2 * 1024 * 1024),
    );
    defer allocator.free(source);
    const model_module = @import("model.zig");
    var model = try model_module.compileFromJson(allocator, source);
    defer model.deinit();
    var profile = try Profile.collectVocabulary(
        allocator,
        &model.automaton,
        model.vocab_strings,
        model.vocab_offsets,
    );
    defer profile.deinit(allocator);
    const english = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "fixtures/english.txt",
        allocator,
        .limited(8 * 1024 * 1024),
    );
    defer allocator.free(english);
    const normalizer = @import("normalizer.zig");
    const pretokenizer = @import("pretokenizer.zig");
    var normalized: std.ArrayList(u8) = .empty;
    defer normalized.deinit(allocator);
    var splits: std.ArrayList(pretokenizer.Range) = .empty;
    defer splits.deinit(allocator);
    try normalizer.normalize(allocator, english, &normalized);
    try pretokenizer.split(allocator, normalized.items, &splits);
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(allocator);
    for (splits.items) |range| {
        _ = try model.automaton.encode(
            allocator,
            normalized.items[range.start..range.end],
            model.unk_id,
            &expected,
        );
    }

    for (std.meta.tags(Layout)) |layout| {
        for ([_]usize{ 32 * 1024, 1024 * 1024 }) |budget| {
            var table = try Table.build(allocator, &model.automaton, &profile, layout, budget);
            defer table.deinit(allocator);
            try std.testing.expect(table.stats.table_bytes <= budget);
            try table.validate(allocator, &model.automaton);
            var actual: std.ArrayList(u32) = .empty;
            defer actual.deinit(allocator);
            var stats: EncodeStats = .{};
            for (splits.items) |range| {
                _ = try table.encode(
                    &model.automaton,
                    allocator,
                    normalized.items[range.start..range.end],
                    model.unk_id,
                    &actual,
                    &stats,
                );
            }
            try std.testing.expectEqualSlices(u32, expected.items, actual.items);
        }
    }
}
