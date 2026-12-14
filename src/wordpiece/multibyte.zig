const std = @import("std");
const linmaxmatch = @import("linmaxmatch.zig");
const resolved = @import("resolved.zig");

pub const Layout = enum {
    sorted,
    direct,
    open,
};

pub const Policy = enum {
    longest_first,
    one_probe,
};

pub const Key = extern struct {
    state: u32,
    width: u8,
    bytes: [8]u8,
    _padding: [3]u8 = .{ 0, 0, 0 },
};

pub const Action = extern struct {
    next: u32,
    emit_ref: u32,
    failure_steps: u16,
    flags: u16,
};

const EmitRef = extern struct {
    first: u32,
    count: u32,
};

const Entry = extern struct {
    key: Key,
    action: Action,
};

const Row = extern struct {
    state: u32,
    first_entry: u32,
    entry_count: u32,
};

const DirectMap = extern struct {
    state: u32,
    first_byte: u32,
    first_index: u32,
};

const Preference = extern struct {
    state: u32,
    first_byte: u8,
    width: u8,
    _padding: [2]u8 = .{ 0, 0 },
    score: i64,
};

const Slot = extern struct {
    key: Key,
    action: Action,
};

const reject_next = std.math.maxInt(u32);
const empty_state = std.math.maxInt(u32);
const status_reject: u16 = 1;
const no_entry = std.math.maxInt(u32);

comptime {
    std.debug.assert(@sizeOf(Key) == 16);
    std.debug.assert(@sizeOf(Action) == 12);
    std.debug.assert(@sizeOf(Entry) == 28);
    std.debug.assert(@sizeOf(Preference) == 16);
    std.debug.assert(@sizeOf(Slot) == 28);
}

pub const BuildError = error{
    OutOfMemory,
    InvalidVocab,
    InvalidProfile,
};

fn makeKey(state: u32, width: u8, bytes: []const u8) Key {
    std.debug.assert(width == 2 or width == 4 or width == 8);
    std.debug.assert(bytes.len >= width);
    var key = Key{
        .state = state,
        .width = width,
        .bytes = @splat(0),
    };
    @memcpy(key.bytes[0..width], bytes[0..width]);
    return key;
}

fn consumed(flags: u16) u8 {
    return @intCast(flags >> 8);
}

fn makeFlags(status: u16, consumed_bytes: u8) u16 {
    return (@as(u16, consumed_bytes) << 8) | status;
}

fn rejected(action: Action) bool {
    return action.flags & 0xff == status_reject;
}

const StateWidth = struct {
    state: u32,
    width: u8,
};

/// The profile owns only word references. The normalized training buffer must
/// outlive compilation and final replay; no evaluation document is retained.
pub const Profile = struct {
    visits: std.AutoHashMap(Key, u64),
    state_width_totals: std.AutoHashMap(StateWidth, u64),
    words: std.ArrayList([]const u8) = .empty,

    pub fn init(allocator: std.mem.Allocator) Profile {
        return .{
            .visits = std.AutoHashMap(Key, u64).init(allocator),
            .state_width_totals = std.AutoHashMap(StateWidth, u64).init(allocator),
        };
    }

    pub fn deinit(self: *Profile, allocator: std.mem.Allocator) void {
        self.words.deinit(allocator);
        self.state_width_totals.deinit();
        self.visits.deinit();
        self.* = undefined;
    }

    pub fn traceWord(
        self: *Profile,
        allocator: std.mem.Allocator,
        automaton: *const linmaxmatch.Automaton,
        word: []const u8,
    ) BuildError!void {
        if (word.len == 0) return;
        try self.words.append(allocator, word);
        var scratch: std.ArrayList(u32) = .empty;
        defer scratch.deinit(allocator);
        var state = automaton.base_root;
        var cursor: usize = 0;
        while (cursor < word.len) {
            for ([_]u8{ 2, 4, 8 }) |width| {
                if (cursor + width > word.len) continue;
                const key = makeKey(state, width, word[cursor..]);
                const visit = try self.visits.getOrPut(key);
                if (!visit.found_existing) visit.value_ptr.* = 0;
                visit.value_ptr.* += 1;
                const state_width = StateWidth{ .state = state, .width = width };
                const total = try self.state_width_totals.getOrPut(state_width);
                if (!total.found_existing) total.value_ptr.* = 0;
                total.value_ptr.* += 1;
            }
            scratch.clearRetainingCapacity();
            const step = try automaton.resolve(allocator, state, word[cursor], &scratch);
            if (step.status != .step) break;
            state = step.next_state;
            cursor += 1;
        }
    }
};

const RawAction = struct {
    next: u32,
    failure_steps: u16,
    flags: u16,
    emission_count: u32,
};

fn replayAction(
    allocator: std.mem.Allocator,
    automaton: *const linmaxmatch.Automaton,
    key: Key,
    emitted: *std.ArrayList(u32),
) BuildError!RawAction {
    if (key.state == empty_state or key.state >= automaton.hot.check.len) {
        return error.InvalidProfile;
    }
    if (key.width != 2 and key.width != 4 and key.width != 8) {
        return error.InvalidProfile;
    }
    emitted.clearRetainingCapacity();
    var state = key.state;
    var failure_steps: u32 = 0;
    for (0..key.width) |index| {
        const step = try automaton.resolve(allocator, state, key.bytes[index], emitted);
        failure_steps += step.failure_steps;
        if (failure_steps > std.math.maxInt(u16)) return error.InvalidVocab;
        switch (step.status) {
            .step => state = step.next_state,
            .reject => return .{
                .next = reject_next,
                .failure_steps = @intCast(failure_steps),
                .flags = makeFlags(status_reject, @intCast(index)),
                .emission_count = @intCast(emitted.items.len),
            },
            .finish => return error.InvalidProfile,
        }
    }
    return .{
        .next = state,
        .failure_steps = @intCast(failure_steps),
        .flags = makeFlags(0, key.width),
        .emission_count = @intCast(emitted.items.len),
    };
}

const Candidate = struct {
    key: Key,
    raw: RawAction,
    visits: u64,
    score: i64,
    selected_once: bool = false,
};

const EmitStore = struct {
    refs: std.ArrayList(EmitRef) = .empty,
    ids: std.ArrayList(u32) = .empty,

    fn init(allocator: std.mem.Allocator) BuildError!EmitStore {
        var refs: std.ArrayList(EmitRef) = .empty;
        errdefer refs.deinit(allocator);
        try refs.append(allocator, .{ .first = 0, .count = 0 });
        return .{ .refs = refs };
    }

    fn deinit(self: *EmitStore, allocator: std.mem.Allocator) void {
        self.ids.deinit(allocator);
        self.refs.deinit(allocator);
    }

    fn intern(self: *EmitStore, allocator: std.mem.Allocator, ids: []const u32) BuildError!u32 {
        if (ids.len == 0) return 0;
        for (self.refs.items[1..], 1..) |descriptor, ref_index| {
            const sequence = self.ids.items[descriptor.first..][0..descriptor.count];
            if (std.mem.eql(u32, sequence, ids)) return @intCast(ref_index);
        }
        if (self.refs.items.len >= no_entry) return error.InvalidVocab;
        if (ids.len > std.math.maxInt(u32)) return error.InvalidVocab;
        const ref_index: u32 = @intCast(self.refs.items.len);
        const first: u32 = @intCast(self.ids.items.len);
        try self.ids.appendSlice(allocator, ids);
        try self.refs.append(allocator, .{ .first = first, .count = @intCast(ids.len) });
        return ref_index;
    }

    fn bytes(self: *const EmitStore) usize {
        return self.refs.items.len * @sizeOf(EmitRef) + self.ids.items.len * @sizeOf(u32);
    }
};

pub const BuildStats = struct {
    budget_bytes: usize,
    table_bytes: usize,
    entry_bytes: usize,
    row_metadata_bytes: usize,
    preference_bytes: usize,
    emitted_sequence_bytes: usize,
    entry_count: usize,
    row_count: usize,
    open_slot_count: usize,
};

pub const EncodeStats = struct {
    words: u64 = 0,
    input_bytes: u64 = 0,
    visited_positions: u64 = 0,
    hits_2: u64 = 0,
    hits_4: u64 = 0,
    hits_8: u64 = 0,
    attempted_probes: u64 = 0,
    failed_probes: u64 = 0,
    insufficient_tail: u64 = 0,
    policy_skips: u64 = 0,
    secondary_probes: u64 = 0,
    consumed_wide_bytes: u64 = 0,
    consumed_fallback_bytes: u64 = 0,
    rejected_wide_bytes: u64 = 0,
    rejected_unscanned_bytes: u64 = 0,
    provisional_emissions: u64 = 0,
    rollback_emissions: u64 = 0,
    fallback_steps: u64 = 0,
    end_steps: u64 = 0,
    reject_steps: u64 = 0,
};

pub const Options = struct {
    forced_slot_count: ?usize = null,
    prune_zero_hits: bool = true,
    max_width: u8 = 8,
};

pub const Table = struct {
    layout: Layout,
    max_width: u8,
    entries: []Entry,
    rows: []Row,
    direct_maps: []DirectMap,
    direct_indices: []u32,
    slots: []Slot,
    preferences: []Preference,
    emit_refs: []EmitRef,
    emit_ids: []u32,
    stats: BuildStats,

    pub fn deinit(self: *Table, allocator: std.mem.Allocator) void {
        allocator.free(self.emit_ids);
        allocator.free(self.emit_refs);
        allocator.free(self.preferences);
        allocator.free(self.slots);
        allocator.free(self.direct_indices);
        allocator.free(self.direct_maps);
        allocator.free(self.rows);
        allocator.free(self.entries);
        self.* = undefined;
    }

    pub fn build(
        allocator: std.mem.Allocator,
        automaton: *const linmaxmatch.Automaton,
        profile: *const Profile,
        layout: Layout,
        budget_bytes: usize,
        options: Options,
    ) BuildError!Table {
        if (options.max_width != 2 and options.max_width != 4 and options.max_width != 8) {
            return error.InvalidVocab;
        }
        var candidates = try makeCandidates(allocator, automaton, profile, layout);
        defer candidates.deinit(allocator);
        sortCandidates(candidates.items);
        var first = try buildOne(
            allocator,
            automaton,
            candidates.items,
            layout,
            budget_bytes,
            options.forced_slot_count,
            options.max_width,
        );
        if (options.prune_zero_hits and first.stats.entry_count > 0) {
            var hits = std.AutoHashMap(Key, u64).init(allocator);
            defer hits.deinit();
            var replay_stats: EncodeStats = .{};
            try first.replayProfile(allocator, automaton, profile, &replay_stats, &hits);
            for (candidates.items) |*candidate| {
                if (!candidate.selected_once) continue;
                if (hits.get(candidate.key)) |count| {
                    if (count > 0) {
                        candidate.score = std.math.maxInt(i64) / 4;
                        continue;
                    }
                }
                candidate.score = std.math.minInt(i64) / 4;
            }
            sortCandidates(candidates.items);
            first.deinit(allocator);
            return buildOne(
                allocator,
                automaton,
                candidates.items,
                layout,
                budget_bytes,
                options.forced_slot_count,
                options.max_width,
            );
        }
        return first;
    }

    fn buildOne(
        allocator: std.mem.Allocator,
        automaton: *const linmaxmatch.Automaton,
        candidates: []Candidate,
        layout: Layout,
        budget_bytes: usize,
        forced_slot_count: ?usize,
        options_max_width: u8,
    ) BuildError!Table {
        var store = try EmitStore.init(allocator);
        defer store.deinit(allocator);
        var selected: std.ArrayList(Entry) = .empty;
        defer selected.deinit(allocator);
        var scratch: std.ArrayList(u32) = .empty;
        defer scratch.deinit(allocator);
        var row_count: usize = 0;
        var direct_count: usize = 0;
        var preference_count: usize = 0;

        for (candidates) |*candidate| {
            if (candidate.score <= 0) continue;
            if (layout == .direct and candidate.key.width != 2) continue;
            if (candidate.key.width > options_max_width) continue;
            const next_count = selected.items.len + 1;
            const entry_bytes = next_count * @sizeOf(Entry);
            const minimum_metadata = switch (layout) {
                .sorted => row_count * @sizeOf(Row),
                .direct => direct_count * (@sizeOf(DirectMap) + 256 * @sizeOf(u32)),
                .open => entry_bytes + openCapacity(next_count, forced_slot_count) * @sizeOf(Slot),
            };
            if (entry_bytes + minimum_metadata + preference_count * @sizeOf(Preference) +
                store.bytes() > budget_bytes)
            {
                break;
            }
            const rows_needed = layout == .sorted and
                countNewState(selected.items, candidate.key.state);
            const direct_needed = layout == .direct and
                countNewDirect(selected.items, candidate.key);
            const preference_needed = countNewPreference(selected.items, candidate.key);
            const next_rows = row_count + @intFromBool(rows_needed);
            const next_direct = direct_count + @intFromBool(direct_needed);
            const next_preferences = preference_count + @intFromBool(preference_needed);
            const ref_checkpoint = store.refs.items.len;
            const id_checkpoint = store.ids.items.len;
            scratch.clearRetainingCapacity();
            const raw = try replayAction(allocator, automaton, candidate.key, &scratch);
            const emit_ref = try store.intern(allocator, scratch.items);
            const metadata_bytes = switch (layout) {
                .sorted => next_rows * @sizeOf(Row),
                .direct => next_direct * (@sizeOf(DirectMap) + 256 * @sizeOf(u32)),
                .open => entry_bytes + openCapacity(next_count, forced_slot_count) * @sizeOf(Slot),
            };
            if (entry_bytes + metadata_bytes + next_preferences * @sizeOf(Preference) +
                store.bytes() > budget_bytes)
            {
                store.refs.items.len = ref_checkpoint;
                store.ids.items.len = id_checkpoint;
                continue;
            }
            try selected.append(allocator, .{
                .key = candidate.key,
                .action = .{
                    .next = raw.next,
                    .emit_ref = emit_ref,
                    .failure_steps = raw.failure_steps,
                    .flags = raw.flags,
                },
            });
            row_count = next_rows;
            direct_count = next_direct;
            preference_count = next_preferences;
            candidate.selected_once = true;
        }

        std.sort.pdq(Entry, selected.items, {}, entryLessThan);
        const entries = try selected.toOwnedSlice(allocator);
        errdefer allocator.free(entries);
        const rows = if (layout == .sorted)
            try makeRows(allocator, entries)
        else
            try allocator.alloc(Row, 0);
        errdefer allocator.free(rows);
        const direct = if (layout == .direct)
            try makeDirectIndices(allocator, entries)
        else
            DirectIndices{ .maps = try allocator.alloc(DirectMap, 0), .indices = try allocator.alloc(u32, 0) };
        errdefer direct.deinit(allocator);
        const slots = if (layout == .open)
            try makeOpenSlots(allocator, entries, forced_slot_count)
        else
            try allocator.alloc(Slot, 0);
        errdefer allocator.free(slots);
        const preferences = try makePreferences(allocator, entries, candidates);
        errdefer allocator.free(preferences);
        const refs = try store.refs.toOwnedSlice(allocator);
        errdefer allocator.free(refs);
        const ids = try store.ids.toOwnedSlice(allocator);
        errdefer allocator.free(ids);
        const entry_bytes = entries.len * @sizeOf(Entry) + slots.len * @sizeOf(Slot);
        const row_metadata_bytes = switch (layout) {
            .sorted => rows.len * @sizeOf(Row),
            .direct => direct.maps.len * @sizeOf(DirectMap) +
                direct.indices.len * @sizeOf(u32),
            .open => 0,
        };
        const stats = BuildStats{
            .budget_bytes = budget_bytes,
            .table_bytes = entry_bytes + row_metadata_bytes +
                preferences.len * @sizeOf(Preference) + refs.len * @sizeOf(EmitRef) +
                ids.len * @sizeOf(u32),
            .entry_bytes = entry_bytes,
            .row_metadata_bytes = row_metadata_bytes,
            .preference_bytes = preferences.len * @sizeOf(Preference),
            .emitted_sequence_bytes = refs.len * @sizeOf(EmitRef) + ids.len * @sizeOf(u32),
            .entry_count = entries.len,
            .row_count = if (layout == .direct) direct.maps.len else rows.len,
            .open_slot_count = slots.len,
        };
        if (stats.table_bytes > budget_bytes) return error.InvalidVocab;
        return .{
            .layout = layout,
            .max_width = options_max_width,
            .entries = entries,
            .rows = rows,
            .direct_maps = direct.maps,
            .direct_indices = direct.indices,
            .slots = slots,
            .preferences = preferences,
            .emit_refs = refs,
            .emit_ids = ids,
            .stats = stats,
        };
    }

    pub fn emitted(self: *const Table, emit_ref: u32) []const u32 {
        const descriptor = self.emit_refs[emit_ref];
        return self.emit_ids[descriptor.first..][0..descriptor.count];
    }

    pub fn validate(
        self: *const Table,
        allocator: std.mem.Allocator,
        automaton: *const linmaxmatch.Automaton,
    ) BuildError!void {
        var expected: std.ArrayList(u32) = .empty;
        defer expected.deinit(allocator);
        if (self.layout == .open) {
            for (self.slots) |slot| {
                if (slot.key.state == empty_state) continue;
                try validateAction(allocator, automaton, slot.key, slot.action, self, &expected);
            }
        } else {
            for (self.entries) |entry| {
                try validateAction(allocator, automaton, entry.key, entry.action, self, &expected);
            }
        }
    }

    pub fn encode(
        self: *const Table,
        automaton: *const linmaxmatch.Automaton,
        resolved_table: ?*const resolved.Table,
        allocator: std.mem.Allocator,
        word: []const u8,
        unk_id: u32,
        out: *std.ArrayList(u32),
        policy: Policy,
        stats: ?*EncodeStats,
    ) !u32 {
        return self.encodeWithProbes(
            automaton,
            resolved_table,
            allocator,
            word,
            unk_id,
            out,
            policy,
            true,
            stats,
        );
    }

    /// Uses the exact E3 loop with every table probe disabled. This isolates
    /// probe and selection cost from the scalar fallback implementation.
    pub fn encodeWithProbes(
        self: *const Table,
        automaton: *const linmaxmatch.Automaton,
        resolved_table: ?*const resolved.Table,
        allocator: std.mem.Allocator,
        word: []const u8,
        unk_id: u32,
        out: *std.ArrayList(u32),
        policy: Policy,
        probes_enabled: bool,
        stats: ?*EncodeStats,
    ) !u32 {
        if (word.len == 0) return 0;
        if (stats) |counters| {
            counters.words += 1;
            counters.input_bytes += word.len;
        }
        const first_new_id = out.items.len;
        var state = automaton.base_root;
        var cursor: usize = 0;
        var piece_count: u32 = 0;
        while (cursor < word.len) {
            if (stats) |counters| counters.visited_positions += 1;
            const action = if (probes_enabled)
                self.lookupPolicy(state, word[cursor..], policy, stats)
            else
                null;
            if (action) |entry| {
                const sequence = self.emitted(entry.action.emit_ref);
                try out.appendSlice(allocator, sequence);
                if (stats) |counters| counters.provisional_emissions += sequence.len;
                piece_count += @intCast(sequence.len);
                if (rejected(entry.action)) {
                    const reject_position = cursor + consumed(entry.action.flags);
                    if (stats) |counters| {
                        counters.reject_steps += 1;
                        counters.rejected_wide_bytes += consumed(entry.action.flags);
                    }
                    return rejectWord(
                        allocator,
                        word,
                        reject_position,
                        first_new_id,
                        unk_id,
                        out,
                        stats,
                    );
                }
                if (stats) |counters| counters.consumed_wide_bytes += entry.key.width;
                state = entry.action.next;
                cursor += entry.key.width;
                continue;
            }
            const before_step = out.items.len;
            const step = if (resolved_table) |table|
                try table.resolveStep(allocator, automaton, state, word[cursor], out, null)
            else
                try automaton.resolve(allocator, state, word[cursor], out);
            if (stats) |counters| {
                counters.fallback_steps += 1;
                counters.provisional_emissions += out.items.len - before_step;
            }
            if (step.status == .reject) {
                if (stats) |counters| counters.reject_steps += 1;
                return rejectWord(
                    allocator,
                    word,
                    cursor,
                    first_new_id,
                    unk_id,
                    out,
                    stats,
                );
            }
            std.debug.assert(step.status == .step);
            if (stats) |counters| counters.consumed_fallback_bytes += 1;
            state = step.next_state;
            cursor += 1;
            piece_count += @intCast(out.items.len - before_step);
        }
        const before_end = out.items.len;
        const end_step = if (resolved_table) |table|
            try table.resolveStep(allocator, automaton, state, linmaxmatch.end_symbol, out, null)
        else
            try automaton.resolve(allocator, state, linmaxmatch.end_symbol, out);
        if (stats) |counters| counters.end_steps += 1;
        if (end_step.status == .reject) {
            return rejectWord(
                allocator,
                word,
                cursor,
                first_new_id,
                unk_id,
                out,
                stats,
            );
        }
        std.debug.assert(end_step.status == .finish);
        piece_count += @intCast(out.items.len - before_end);
        assertByteConservation(stats);
        if (piece_count == 0) {
            if (end_step.next_state != automaton.continuation_root) {
                return emitUnknown(allocator, first_new_id, unk_id, out);
            }
            std.debug.assert(std.mem.eql(u8, word, "##"));
            return automaton.encodeBareSuffixMarker(allocator, unk_id, out);
        }
        return piece_count;
    }

    fn lookupPolicy(
        self: *const Table,
        state: u32,
        remaining: []const u8,
        policy: Policy,
        stats: ?*EncodeStats,
    ) ?Entry {
        switch (policy) {
            .longest_first => for ([_]u8{ 8, 4, 2 }) |width| {
                if (width > self.max_width) {
                    if (stats) |counters| counters.policy_skips += 1;
                    continue;
                }
                if (remaining.len < width) {
                    if (stats) |counters| counters.insufficient_tail += 1;
                    continue;
                }
                if (self.lookup(makeKey(state, width, remaining), stats)) |entry| {
                    noteHit(stats, width);
                    return entry;
                }
            },
            .one_probe => {
                if (self.preferredWidth(state, remaining[0])) |width| {
                    if (width > self.max_width) {
                        if (stats) |counters| counters.policy_skips += 1;
                    } else if (remaining.len < width) {
                        if (stats) |counters| counters.insufficient_tail += 1;
                    } else if (self.lookup(makeKey(state, width, remaining), stats)) |entry| {
                        noteHit(stats, width);
                        return entry;
                    }
                } else if (stats) |counters| counters.policy_skips += 1;
            },
        }
        return null;
    }

    fn preferredWidth(self: *const Table, state: u32, first_byte: u8) ?u8 {
        var low: usize = 0;
        var high: usize = self.preferences.len;
        while (low < high) {
            const middle = low + (high - low) / 2;
            const preference = self.preferences[middle];
            if (preference.state < state or
                (preference.state == state and preference.first_byte < first_byte))
            {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        if (low < self.preferences.len and self.preferences[low].state == state and
            self.preferences[low].first_byte == first_byte)
        {
            return self.preferences[low].width;
        }
        return null;
    }

    fn lookup(self: *const Table, key: Key, stats: ?*EncodeStats) ?Entry {
        if (stats) |counters| counters.attempted_probes += 1;
        const result = switch (self.layout) {
            .sorted => self.lookupSorted(key),
            .direct => self.lookupDirect(key),
            .open => self.lookupOpen(key, stats),
        };
        if (result == null and stats != null) stats.?.failed_probes += 1;
        return result;
    }

    fn lookupSorted(self: *const Table, key: Key) ?Entry {
        var row_low: usize = 0;
        var row_high: usize = self.rows.len;
        while (row_low < row_high) {
            const middle = row_low + (row_high - row_low) / 2;
            if (self.rows[middle].state < key.state) {
                row_low = middle + 1;
            } else {
                row_high = middle;
            }
        }
        if (row_low >= self.rows.len or self.rows[row_low].state != key.state) return null;
        const row = self.rows[row_low];
        for (self.entries[row.first_entry..][0..row.entry_count]) |entry| {
            if (entry.key.state == key.state and entry.key.width == key.width and
                std.mem.eql(u8, entry.key.bytes[0..key.width], key.bytes[0..key.width]))
            {
                return entry;
            }
        }
        return null;
    }

    fn lookupDirect(self: *const Table, key: Key) ?Entry {
        if (key.width != 2) return null;
        var low: usize = 0;
        var high: usize = self.direct_maps.len;
        while (low < high) {
            const middle = low + (high - low) / 2;
            const map = self.direct_maps[middle];
            if (map.state < key.state or
                (map.state == key.state and map.first_byte < key.bytes[0]))
            {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        if (low >= self.direct_maps.len) return null;
        const map = self.direct_maps[low];
        if (map.state != key.state or map.first_byte != key.bytes[0]) return null;
        const entry_index = self.direct_indices[map.first_index + key.bytes[1]];
        if (entry_index == no_entry) return null;
        const entry = self.entries[entry_index];
        if (entry.key.state == key.state and entry.key.width == 2 and
            std.mem.eql(u8, entry.key.bytes[0..2], key.bytes[0..2]))
        {
            return entry;
        }
        return null;
    }

    fn lookupOpen(self: *const Table, key: Key, stats: ?*EncodeStats) ?Entry {
        if (self.slots.len == 0) return null;
        const slot_index = hashKey(key) & (self.slots.len - 1);
        var probe: usize = 0;
        while (probe < self.slots.len) : (probe += 1) {
            if (probe > 0 and stats != null) stats.?.secondary_probes += 1;
            const slot = self.slots[slot_index + probe & (self.slots.len - 1)];
            if (slot.key.state == empty_state) return null;
            if (slot.key.state == key.state and slot.key.width == key.width and
                std.mem.eql(u8, slot.key.bytes[0..key.width], key.bytes[0..key.width]))
            {
                return .{ .key = slot.key, .action = slot.action };
            }
        }
        return null;
    }

    pub fn replayProfile(
        self: *const Table,
        allocator: std.mem.Allocator,
        automaton: *const linmaxmatch.Automaton,
        profile: *const Profile,
        stats: ?*EncodeStats,
        hits: ?*std.AutoHashMap(Key, u64),
    ) BuildError!void {
        var fallback_emitted: std.ArrayList(u32) = .empty;
        defer fallback_emitted.deinit(allocator);
        for (profile.words.items) |word| {
            var state = automaton.base_root;
            var cursor: usize = 0;
            while (cursor < word.len) {
                if (stats) |counters| counters.visited_positions += 1;
                if (self.lookupPolicy(state, word[cursor..], .longest_first, stats)) |entry| {
                    if (hits) |hit_map| {
                        const result = try hit_map.getOrPut(entry.key);
                        if (!result.found_existing) result.value_ptr.* = 0;
                        result.value_ptr.* += 1;
                    }
                    if (rejected(entry.action)) break;
                    state = entry.action.next;
                    cursor += entry.key.width;
                    continue;
                }
                fallback_emitted.clearRetainingCapacity();
                const step = try automaton.resolve(allocator, state, word[cursor], &fallback_emitted);
                if (step.status != .step) break;
                state = step.next_state;
                cursor += 1;
            }
        }
    }
};

fn validateAction(
    allocator: std.mem.Allocator,
    automaton: *const linmaxmatch.Automaton,
    key: Key,
    action: Action,
    table: *const Table,
    expected: *std.ArrayList(u32),
) BuildError!void {
    const raw = try replayAction(allocator, automaton, key, expected);
    if (raw.next != action.next or raw.flags != action.flags or
        raw.failure_steps != action.failure_steps)
    {
        return error.InvalidVocab;
    }
    if (!std.mem.eql(u32, table.emitted(action.emit_ref), expected.items)) {
        return error.InvalidVocab;
    }
}

fn rejectWord(
    allocator: std.mem.Allocator,
    word: []const u8,
    reject_position: usize,
    first_new_id: usize,
    unk_id: u32,
    out: *std.ArrayList(u32),
    stats: ?*EncodeStats,
) !u32 {
    std.debug.assert(reject_position <= word.len);
    if (stats) |counters| {
        counters.rejected_unscanned_bytes += word.len - reject_position;
        counters.rollback_emissions += out.items.len - first_new_id;
    }
    assertByteConservation(stats);
    return emitUnknown(allocator, first_new_id, unk_id, out);
}

fn assertByteConservation(stats: ?*EncodeStats) void {
    if (stats) |counters| {
        std.debug.assert(counters.consumed_wide_bytes + counters.consumed_fallback_bytes +
            counters.rejected_wide_bytes + counters.rejected_unscanned_bytes == counters.input_bytes);
        std.debug.assert(counters.attempted_probes == counters.failed_probes +
            counters.hits_2 + counters.hits_4 + counters.hits_8);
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

fn noteHit(stats: ?*EncodeStats, width: u8) void {
    if (stats) |counters| {
        switch (width) {
            2 => counters.hits_2 += 1,
            4 => counters.hits_4 += 1,
            8 => counters.hits_8 += 1,
            else => unreachable,
        }
    }
}

fn makeCandidates(
    allocator: std.mem.Allocator,
    automaton: *const linmaxmatch.Automaton,
    profile: *const Profile,
    layout: Layout,
) BuildError!std.ArrayList(Candidate) {
    var candidates: std.ArrayList(Candidate) = .empty;
    errdefer candidates.deinit(allocator);
    var scratch: std.ArrayList(u32) = .empty;
    defer scratch.deinit(allocator);
    var iterator = profile.visits.iterator();
    while (iterator.next()) |visit| {
        const key = visit.key_ptr.*;
        if (layout == .direct and key.width != 2) continue;
        const visits = visit.value_ptr.*;
        const raw = try replayAction(allocator, automaton, key, &scratch);
        const total = profile.state_width_totals.get(.{
            .state = key.state,
            .width = key.width,
        }) orelse visits;
        // A table probe is cheaper than a full scalar step. Score in
        // quarter-step units, charging one unit for each estimated hit or miss
        // probe instead of incorrectly charging a full step per probe. This
        // keeps failure-free width-2 entries viable while still charging misses.
        const saved_steps: u128 = @as(u128, visits) *
            (4 * (key.width - 1 + raw.failure_steps));
        const score_signed = @as(i128, @intCast(saved_steps)) - @as(i128, @intCast(total));
        if (score_signed <= 0) continue;
        if (score_signed > std.math.maxInt(i64)) return error.InvalidVocab;
        try candidates.append(allocator, .{
            .key = key,
            .raw = raw,
            .visits = visits,
            .score = @intCast(score_signed),
        });
    }
    return candidates;
}

fn sortCandidates(candidates: []Candidate) void {
    std.sort.pdq(Candidate, candidates, {}, struct {
        fn less(_: void, left: Candidate, right: Candidate) bool {
            if (left.score != right.score) return left.score > right.score;
            return keyLessThan(left.key, right.key);
        }
    }.less);
}

fn keyLessThan(left: Key, right: Key) bool {
    if (left.state != right.state) return left.state < right.state;
    if (left.width != right.width) return left.width < right.width;
    return std.mem.order(u8, &left.bytes, &right.bytes) == .lt;
}

fn entryLessThan(_: void, left: Entry, right: Entry) bool {
    return keyLessThan(left.key, right.key);
}

fn countNewState(entries: []const Entry, state: u32) bool {
    for (entries) |entry| {
        if (entry.key.state == state) return false;
    }
    return true;
}

fn countNewDirect(entries: []const Entry, key: Key) bool {
    for (entries) |entry| {
        if (entry.key.state == key.state and entry.key.bytes[0] == key.bytes[0]) return false;
    }
    return true;
}

fn countNewPreference(entries: []const Entry, key: Key) bool {
    return countNewDirect(entries, key);
}

fn countDirectRows(entries: []const Entry) usize {
    var count: usize = 0;
    for (entries, 0..) |entry, index| {
        if (countNewDirect(entries[0..index], entry.key)) count += 1;
    }
    return count;
}

fn makeRows(allocator: std.mem.Allocator, entries: []const Entry) BuildError![]Row {
    var rows: std.ArrayList(Row) = .empty;
    errdefer rows.deinit(allocator);
    for (entries, 0..) |entry, index| {
        if (index > 0 and entries[index - 1].key.state == entry.key.state) continue;
        var end = index + 1;
        while (end < entries.len and entries[end].key.state == entry.key.state) end += 1;
        try rows.append(allocator, .{
            .state = entry.key.state,
            .first_entry = @intCast(index),
            .entry_count = @intCast(end - index),
        });
    }
    return rows.toOwnedSlice(allocator);
}

const DirectIndices = struct {
    maps: []DirectMap,
    indices: []u32,

    fn deinit(self: DirectIndices, allocator: std.mem.Allocator) void {
        allocator.free(self.indices);
        allocator.free(self.maps);
    }
};

fn makeDirectIndices(allocator: std.mem.Allocator, entries: []const Entry) BuildError!DirectIndices {
    const row_count = countDirectRows(entries);
    const maps = try allocator.alloc(DirectMap, row_count);
    errdefer allocator.free(maps);
    const indices = try allocator.alloc(u32, row_count * 256);
    errdefer allocator.free(indices);
    @memset(indices, no_entry);
    var row_index: usize = 0;
    for (entries, 0..) |entry, entry_index| {
        if (!countNewDirect(entries[0..entry_index], entry.key)) continue;
        maps[row_index] = .{
            .state = entry.key.state,
            .first_byte = entry.key.bytes[0],
            .first_index = @intCast(row_index * 256),
        };
        row_index += 1;
    }
    for (entries, 0..) |entry, entry_index| {
        for (maps) |map| {
            if (map.state == entry.key.state and map.first_byte == entry.key.bytes[0]) {
                indices[map.first_index + entry.key.bytes[1]] = @intCast(entry_index);
                break;
            }
        }
    }
    return .{ .maps = maps, .indices = indices };
}

fn openCapacity(entry_count: usize, forced: ?usize) usize {
    if (forced) |count| return count;
    var capacity: usize = 1;
    while (capacity < entry_count * 2) capacity *= 2;
    return capacity;
}

fn makeOpenSlots(
    allocator: std.mem.Allocator,
    entries: []const Entry,
    forced: ?usize,
) BuildError![]Slot {
    const slots = try allocator.alloc(Slot, openCapacity(entries.len, forced));
    errdefer allocator.free(slots);
    for (slots) |*slot| slot.key.state = empty_state;
    for (entries) |entry| {
        if (slots.len == 0) return error.InvalidVocab;
        var probe: usize = 0;
        while (probe < slots.len) : (probe += 1) {
            const index = (hashKey(entry.key) + probe) & (slots.len - 1);
            if (slots[index].key.state != empty_state) continue;
            slots[index] = .{ .key = entry.key, .action = entry.action };
            break;
        }
        if (probe == slots.len) return error.InvalidVocab;
    }
    return slots;
}

fn makePreferences(
    allocator: std.mem.Allocator,
    entries: []const Entry,
    candidates: []const Candidate,
) BuildError![]Preference {
    var preferences: std.ArrayList(Preference) = .empty;
    errdefer preferences.deinit(allocator);
    var scores = std.AutoHashMap(Key, i64).init(allocator);
    defer scores.deinit();
    for (candidates) |candidate| try scores.put(candidate.key, candidate.score);
    for (entries) |entry| {
        const score = scores.get(entry.key) orelse 0;
        for (preferences.items) |*preference| {
            if (preference.state == entry.key.state and preference.first_byte == entry.key.bytes[0]) {
                if (entry.key.width > preference.width or
                    (entry.key.width == preference.width and score > preference.score))
                {
                    preference.score = score;
                    preference.width = entry.key.width;
                }
                break;
            }
        } else {
            try preferences.append(allocator, .{
                .state = entry.key.state,
                .first_byte = entry.key.bytes[0],
                .width = entry.key.width,
                .score = score,
            });
        }
    }
    std.sort.pdq(Preference, preferences.items, {}, struct {
        fn less(_: void, left: Preference, right: Preference) bool {
            if (left.state != right.state) return left.state < right.state;
            return left.first_byte < right.first_byte;
        }
    }.less);
    return preferences.toOwnedSlice(allocator);
}

fn hashKey(key: Key) usize {
    return @intCast(std.hash.Wyhash.hash(0, std.mem.asBytes(&key)) & std.math.maxInt(u32));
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

fn buildToyProfile(
    allocator: std.mem.Allocator,
    automaton: *const linmaxmatch.Automaton,
    profile: *Profile,
) !void {
    const words = [_][]const u8{
        "abcdz", "abcdx",  "abcd?",     "abcdy", "a", "ab", "abc", "abcd",
        "##",    "###",
        "é",
        "éé",
        "zzzz",  "abcdx?", "ab\x00cdz",
    };
    for (words) |word| try profile.traceWord(allocator, automaton, word);
}

test "multi-byte mutations truncations and forced open-address collisions" {
    const allocator = std.testing.allocator;
    const entries = [_][]const u8{
        "[UNK]", "a", "abcdx", "##b", "##c", "##cdy", "##dz",
        "##",    "#", "###",
        "é",
        "##é",
    };
    var vocab = try TestVocab.init(allocator, &entries);
    defer vocab.deinit(allocator);
    var automaton = try linmaxmatch.build(allocator, vocab.strings, vocab.offsets);
    defer automaton.deinit(allocator);
    var profile = Profile.init(allocator);
    defer profile.deinit(allocator);
    try buildToyProfile(allocator, &automaton, &profile);
    var saw_any_multi = false;
    var saw_any_reject = false;

    for (std.meta.tags(Layout)) |layout| {
        var table = try Table.build(allocator, &automaton, &profile, layout, 1024 * 1024, .{});
        defer table.deinit(allocator);
        var saw_multi = false;
        var saw_reject = false;
        for (table.entries) |entry| {
            if (table.emitted(entry.action.emit_ref).len > 1) saw_multi = true;
            if (rejected(entry.action) and consumed(entry.action.flags) < entry.key.width) {
                saw_reject = true;
            }
            for (0..entry.key.width) |index| {
                var mutated = entry.key;
                mutated.bytes[index] ^= 1;
                if (table.lookup(mutated, null)) |found| {
                    var expected: std.ArrayList(u32) = .empty;
                    defer expected.deinit(allocator);
                    try validateAction(allocator, &automaton, mutated, found.action, &table, &expected);
                }
                var nul = entry.key;
                nul.bytes[index] = 0;
                if (table.lookup(nul, null)) |found| {
                    var expected: std.ArrayList(u32) = .empty;
                    defer expected.deinit(allocator);
                    try validateAction(allocator, &automaton, nul, found.action, &table, &expected);
                }
            }
            var wrong_state = entry.key;
            wrong_state.state += 1;
            if (table.lookup(wrong_state, null)) |found| {
                var expected: std.ArrayList(u32) = .empty;
                defer expected.deinit(allocator);
                try validateAction(allocator, &automaton, wrong_state, found.action, &table, &expected);
            }
            for ([_]u8{ 2, 4, 8 }) |width| {
                if (width == entry.key.width) continue;
                var wrong_width = entry.key;
                wrong_width.width = width;
                if (table.lookup(wrong_width, null)) |found| {
                    var expected: std.ArrayList(u32) = .empty;
                    defer expected.deinit(allocator);
                    try validateAction(allocator, &automaton, wrong_width, found.action, &table, &expected);
                }
            }
        }
        saw_any_multi = saw_any_multi or saw_multi;
        saw_any_reject = saw_any_reject or saw_reject;
        for (profile.words.items) |word| {
            for (1..word.len + 1) |tail| {
                var expected: std.ArrayList(u32) = .empty;
                defer expected.deinit(allocator);
                var actual: std.ArrayList(u32) = .empty;
                defer actual.deinit(allocator);
                _ = try automaton.encode(allocator, word[0..tail], 0, &expected);
                _ = try table.encode(
                    &automaton,
                    null,
                    allocator,
                    word[0..tail],
                    0,
                    &actual,
                    .longest_first,
                    null,
                );
                try std.testing.expectEqualSlices(u32, expected.items, actual.items);
            }
        }
    }

    try std.testing.expect(saw_any_multi);
    try std.testing.expect(saw_any_reject);

    const first = makeKey(1, 2, "ab");
    const second = makeKey(2, 2, "cd");
    const parity = hashKey(first) & 1;
    var collision = second;
    var found = false;
    for (2..10000) |state| {
        collision.state = @intCast(state);
        if (hashKey(collision) & 1 == parity) {
            found = true;
            break;
        }
    }
    try std.testing.expect(found);
    const collision_entries = [_]Entry{
        .{ .key = first, .action = .{ .next = 0, .emit_ref = 0, .failure_steps = 0, .flags = makeFlags(0, 2) } },
        .{ .key = collision, .action = .{ .next = 1, .emit_ref = 0, .failure_steps = 0, .flags = makeFlags(0, 2) } },
    };
    const slots = try makeOpenSlots(allocator, &collision_entries, 2);
    var table = Table{
        .layout = .open,
        .max_width = 2,
        .entries = try allocator.alloc(Entry, 0),
        .rows = try allocator.alloc(Row, 0),
        .direct_maps = try allocator.alloc(DirectMap, 0),
        .direct_indices = try allocator.alloc(u32, 0),
        .slots = slots,
        .preferences = try allocator.alloc(Preference, 0),
        .emit_refs = try allocator.alloc(EmitRef, 0),
        .emit_ids = try allocator.alloc(u32, 0),
        .stats = std.mem.zeroes(BuildStats),
    };
    defer table.deinit(allocator);
    var collision_stats: EncodeStats = .{};
    try std.testing.expect(table.lookupOpen(first, &collision_stats) != null);
    try std.testing.expect(table.lookupOpen(collision, &collision_stats) != null);
    try std.testing.expect(collision_stats.secondary_probes > 0);
}

test "BERT multi-byte layouts and stride bounds match L and E1" {
    const allocator = std.testing.allocator;
    const model_module = @import("model.zig");
    const source = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "vendor/tokbench/data/models/bert-base-uncased/tokenizer.json",
        allocator,
        .limited(2 * 1024 * 1024),
    );
    defer allocator.free(source);
    var model = try model_module.compileFromJson(allocator, source);
    defer model.deinit();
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
    var profile = Profile.init(allocator);
    defer profile.deinit(allocator);
    for (splits.items[0..@min(256, splits.items.len)]) |range| {
        try profile.traceWord(allocator, &model.automaton, normalized.items[range.start..range.end]);
    }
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
    var e1_profile = try resolved.Profile.collectVocabulary(
        allocator,
        &model.automaton,
        model.vocab_strings,
        model.vocab_offsets,
    );
    defer e1_profile.deinit(allocator);
    var e1_table = try resolved.Table.build(
        allocator,
        &model.automaton,
        &e1_profile,
        .exceptions,
        128 * 1024,
    );
    defer e1_table.deinit(allocator);

    for (std.meta.tags(Layout)) |layout| {
        var table = try Table.build(allocator, &model.automaton, &profile, layout, 128 * 1024, .{});
        defer table.deinit(allocator);
        try table.validate(allocator, &model.automaton);
        for (std.meta.tags(Policy)) |policy| {
            for ([_]bool{ false, true }) |use_e1| {
                var actual: std.ArrayList(u32) = .empty;
                defer actual.deinit(allocator);
                for (splits.items) |range| {
                    _ = try table.encode(
                        &model.automaton,
                        if (use_e1) &e1_table else null,
                        allocator,
                        normalized.items[range.start..range.end],
                        model.unk_id,
                        &actual,
                        policy,
                        null,
                    );
                }
                try std.testing.expectEqualSlices(u32, expected.items, actual.items);
            }
        }
    }
    for ([_]u8{ 2, 4 }) |max_width| {
        var table = try Table.build(
            allocator,
            &model.automaton,
            &profile,
            .sorted,
            128 * 1024,
            .{ .max_width = max_width },
        );
        defer table.deinit(allocator);
        var actual: std.ArrayList(u32) = .empty;
        defer actual.deinit(allocator);
        for (splits.items) |range| {
            _ = try table.encode(
                &model.automaton,
                null,
                allocator,
                normalized.items[range.start..range.end],
                model.unk_id,
                &actual,
                .longest_first,
                null,
            );
        }
        try std.testing.expectEqualSlices(u32, expected.items, actual.items);
    }
}

test "multi-byte actual dispatch hits rollback and END completion are non-vacuous" {
    const allocator = std.testing.allocator;
    const entries = [_][]const u8{
        "[UNK]", "a",        "abcdx",    "##b",  "##c", "##cdy", "##dz",
        "cdef",  "ijklmnop", "abcdefgh", "##gh", "##",  "#",     "###",
        "é",
        "##é",
    };
    var vocab = try TestVocab.init(allocator, &entries);
    defer vocab.deinit(allocator);
    var automaton = try linmaxmatch.build(allocator, vocab.strings, vocab.offsets);
    defer automaton.deinit(allocator);
    var profile = Profile.init(allocator);
    defer profile.deinit(allocator);
    const words = [_][]const u8{
        "ab",   "cdef",   "ijklmnop",  "abcdz", "abcdx", "abcd?", "abcdefgh",
        "a",    "abc",    "abcd",      "##",    "###",
        "é",
        "éé",
        "zzzz", "abcdx?", "ab\x00cdz",
    };
    for (0..8) |_| {
        for (words) |word| try profile.traceWord(allocator, &automaton, word);
    }
    var e1_profile = try resolved.Profile.collectExhaustive(allocator, &automaton);
    defer e1_profile.deinit(allocator);
    var e1_table = try resolved.Table.build(
        allocator,
        &automaton,
        &e1_profile,
        .exceptions,
        1024 * 1024,
    );
    defer e1_table.deinit(allocator);

    for (std.meta.tags(Layout)) |layout| {
        var table = try Table.build(
            allocator,
            &automaton,
            &profile,
            layout,
            1024 * 1024,
            .{ .prune_zero_hits = false },
        );
        defer table.deinit(allocator);
        try table.validate(allocator, &automaton);
        for (std.meta.tags(Policy)) |policy| {
            for ([_]bool{ false, true }) |use_e1| {
                var stats: EncodeStats = .{};
                for (words) |word| {
                    var expected: std.ArrayList(u32) = .empty;
                    defer expected.deinit(allocator);
                    var actual: std.ArrayList(u32) = .empty;
                    defer actual.deinit(allocator);
                    _ = try automaton.encode(allocator, word, 0, &expected);
                    _ = try table.encode(
                        &automaton,
                        if (use_e1) &e1_table else null,
                        allocator,
                        word,
                        0,
                        &actual,
                        policy,
                        &stats,
                    );
                    try std.testing.expectEqualSlices(u32, expected.items, actual.items);
                }
                if (layout == .direct) {
                    try std.testing.expect(stats.hits_2 > 0);
                } else {
                    if (stats.hits_2 == 0 or stats.hits_4 == 0 or stats.hits_8 == 0) {
                        std.debug.print("E3 coverage layout={s} policy={s} use_e1={} hits={d}/{d}/{d} entries={d}\n", .{
                            @tagName(layout),        @tagName(policy), use_e1,
                            stats.hits_2,            stats.hits_4,     stats.hits_8,
                            table.stats.entry_count,
                        });
                        std.debug.print("preferred i={any} direct8={any}\n", .{
                            table.preferredWidth(automaton.base_root, 'i'),
                            table.lookup(makeKey(automaton.base_root, 8, "ijklmnop"), null) != null,
                        });
                        for (table.preferences) |preference| {
                            if (preference.state == automaton.base_root and preference.first_byte == 'i') {
                                std.debug.print("preference width={d} score={d}\n", .{
                                    preference.width, preference.score,
                                });
                            }
                        }
                    }
                    try std.testing.expect(stats.hits_2 > 0);
                    try std.testing.expect(stats.hits_4 > 0);
                    try std.testing.expect(stats.hits_8 > 0);
                }
                try std.testing.expectEqual(stats.failed_probes + stats.hits_2 +
                    stats.hits_4 + stats.hits_8, stats.attempted_probes);

                var rollback: std.ArrayList(u32) = .empty;
                defer rollback.deinit(allocator);
                try rollback.append(allocator, 42);
                try rollback.append(allocator, 43);
                _ = try table.encode(
                    &automaton,
                    if (use_e1) &e1_table else null,
                    allocator,
                    "abcdz?",
                    0,
                    &rollback,
                    policy,
                    &stats,
                );
                try std.testing.expectEqualSlices(u32, &.{ 42, 43, 0 }, rollback.items);
                try std.testing.expect(stats.rollback_emissions > 0);
                try std.testing.expect(stats.rejected_unscanned_bytes > 0);

                var unresolved: std.ArrayList(u32) = .empty;
                defer unresolved.deinit(allocator);
                _ = try table.encode(
                    &automaton,
                    if (use_e1) &e1_table else null,
                    allocator,
                    "abcd",
                    0,
                    &unresolved,
                    policy,
                    &stats,
                );
                try std.testing.expectEqualSlices(u32, &.{0}, unresolved.items);
                try std.testing.expect(stats.end_steps > 0);

                var exact: std.ArrayList(u32) = .empty;
                defer exact.deinit(allocator);
                _ = try table.encode(
                    &automaton,
                    if (use_e1) &e1_table else null,
                    allocator,
                    "abcdz",
                    0,
                    &exact,
                    policy,
                    &stats,
                );
                try std.testing.expectEqualSlices(u32, &.{ 1, 3, 4, 6 }, exact.items);

                var disabled_stats: EncodeStats = .{};
                var disabled: std.ArrayList(u32) = .empty;
                defer disabled.deinit(allocator);
                _ = try table.encodeWithProbes(
                    &automaton,
                    if (use_e1) &e1_table else null,
                    allocator,
                    "abcdz",
                    0,
                    &disabled,
                    policy,
                    false,
                    &disabled_stats,
                );
                try std.testing.expectEqualSlices(u32, &.{ 1, 3, 4, 6 }, disabled.items);
                try std.testing.expectEqual(@as(u64, 0), disabled_stats.attempted_probes);
                try std.testing.expectEqual(@as(u64, 0), disabled_stats.hits_2);
                try std.testing.expectEqual(@as(u64, 0), disabled_stats.hits_4);
                try std.testing.expectEqual(@as(u64, 0), disabled_stats.hits_8);
            }
        }
    }
}

fn greedyMarkedReference(
    allocator: std.mem.Allocator,
    vocab: *const TestVocab,
    word: []const u8,
    out: *std.ArrayList(u32),
) !bool {
    const first_new_id = out.items.len;
    var start: usize = 0;
    while (start < word.len) {
        var end = word.len;
        var matched: ?struct { id: u32, len: usize } = null;
        while (end > start) {
            for (0..vocab.offsets.len - 1) |id| {
                const full = vocab.strings[vocab.offsets[id]..vocab.offsets[id + 1]];
                const candidate = if (start == 0)
                    full
                else if (std.mem.startsWith(u8, full, "##"))
                    full[2..]
                else
                    continue;
                if (std.mem.eql(u8, candidate, word[start..end])) {
                    matched = .{ .id = @intCast(id), .len = end - start };
                    break;
                }
            }
            if (matched != null) break;
            end -= 1;
        }
        if (matched) |pick| {
            try out.append(allocator, pick.id);
            start += pick.len;
        } else {
            out.items.len = first_new_id;
            try out.append(allocator, 0);
            return true;
        }
    }
    return false;
}

test "Appendix A forward E1 and E3 differential against marked greedy" {
    const allocator = std.testing.allocator;
    const pool = [_][]const u8{ "a", "b", "aa", "ab", "ba", "bb" };
    var checked: usize = 0;
    var unknown: usize = 0;
    for (0..4096) |mask| {
        var entries: [13][]const u8 = undefined;
        var marked: [12][]const u8 = undefined;
        var marked_storage: [12][8]u8 = undefined;
        entries[0] = "[UNK]";
        var initial_len: usize = 0;
        var continuation_len: usize = 0;
        for (pool, 0..) |spelling, index| {
            if ((mask & (@as(usize, 1) << @intCast(index))) != 0) {
                entries[1 + initial_len] = spelling;
                initial_len += 1;
            }
        }
        for (pool, 0..) |spelling, index| {
            if ((mask & (@as(usize, 1) << @intCast(index + 6))) == 0) continue;
            marked_storage[continuation_len][0] = '#';
            marked_storage[continuation_len][1] = '#';
            @memcpy(marked_storage[continuation_len][2..][0..spelling.len], spelling);
            marked[continuation_len] = marked_storage[continuation_len][0 .. spelling.len + 2];
            entries[1 + initial_len + continuation_len] = marked[continuation_len];
            continuation_len += 1;
        }
        const entries_slice = entries[0 .. 1 + initial_len + continuation_len];
        var vocab = try TestVocab.init(allocator, entries_slice);
        defer vocab.deinit(allocator);
        var automaton = linmaxmatch.build(allocator, vocab.strings, vocab.offsets) catch |err| {
            std.debug.print("Appendix automaton build failed mask={d} initial={d} continuation={d}\n", .{
                mask, initial_len, continuation_len,
            });
            return err;
        };
        defer automaton.deinit(allocator);
        var e1_profile = try resolved.Profile.collectExhaustive(allocator, &automaton);
        defer e1_profile.deinit(allocator);
        var e1_table = resolved.Table.build(
            allocator,
            &automaton,
            &e1_profile,
            .hybrid,
            256 * 1024,
        ) catch |err| {
            std.debug.print("Appendix E1 build failed mask={d}\n", .{mask});
            return err;
        };
        defer e1_table.deinit(allocator);
        var profile = Profile.init(allocator);
        defer profile.deinit(allocator);
        for (entries_slice) |spelling| try profile.traceWord(allocator, &automaton, spelling);
        var e3_table = Table.build(
            allocator,
            &automaton,
            &profile,
            .open,
            256 * 1024,
            .{ .prune_zero_hits = false },
        ) catch |err| {
            std.debug.print("Appendix E3 build failed mask={d}\n", .{mask});
            return err;
        };
        defer e3_table.deinit(allocator);
        var expected: std.ArrayList(u32) = .empty;
        defer expected.deinit(allocator);
        var e1_actual: std.ArrayList(u32) = .empty;
        defer e1_actual.deinit(allocator);
        var e3_actual: std.ArrayList(u32) = .empty;
        defer e3_actual.deinit(allocator);
        var scalar_actual: std.ArrayList(u32) = .empty;
        defer scalar_actual.deinit(allocator);
        for (1..10) |word_len| {
            const word_count = @as(usize, 1) << @intCast(word_len);
            for (0..word_count) |word_code| {
                var word: [9]u8 = undefined;
                for (0..word_len) |index| {
                    word[index] = if ((word_code & (@as(usize, 1) << @intCast(index))) == 0)
                        'a'
                    else
                        'b';
                }
                const bytes = word[0..word_len];
                expected.clearRetainingCapacity();
                const was_unknown = try greedyMarkedReference(allocator, &vocab, bytes, &expected);
                if (was_unknown) unknown += 1;
                e1_actual.clearRetainingCapacity();
                _ = e1_table.encode(&automaton, allocator, bytes, 0, &e1_actual, null) catch |err| {
                    std.debug.print("Appendix E1 encode failed mask={d} word={s}\n", .{ mask, bytes });
                    return err;
                };
                try std.testing.expectEqualSlices(u32, expected.items, e1_actual.items);
                e3_actual.clearRetainingCapacity();
                _ = try e3_table.encode(
                    &automaton,
                    null,
                    allocator,
                    bytes,
                    0,
                    &e3_actual,
                    .longest_first,
                    null,
                );
                try std.testing.expectEqualSlices(u32, expected.items, e3_actual.items);
                scalar_actual.clearRetainingCapacity();
                _ = try automaton.encode(allocator, bytes, 0, &scalar_actual);
                try std.testing.expectEqualSlices(u32, expected.items, scalar_actual.items);
                checked += 1;
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 4_186_112), checked);
    try std.testing.expectEqual(@as(usize, 2_788_608), unknown);
}

test "multi-byte layouts replay stored keys and match L and E1" {
    const allocator = std.testing.allocator;
    const entries = [_][]const u8{
        "[UNK]", "a", "abcdx", "##b", "##c", "##cdy", "##dz",
        "##",    "#", "###",
        "é",
        "##é",
    };
    var vocab = try TestVocab.init(allocator, &entries);
    defer vocab.deinit(allocator);
    var automaton = try linmaxmatch.build(allocator, vocab.strings, vocab.offsets);
    defer automaton.deinit(allocator);
    var profile = Profile.init(allocator);
    defer profile.deinit(allocator);
    const words = [_][]const u8{
        "abcdz", "abcdx",  "abcd?", "abcdy", "a", "ab", "abc", "abcd",
        "##",    "###",
        "é",
        "éé",
        "zzzz",  "abcdx?",
    };
    for (words) |word| try profile.traceWord(allocator, &automaton, word);
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(allocator);
    for (words) |word| _ = try automaton.encode(allocator, word, 0, &expected);

    var e1_profile = try resolved.Profile.collectExhaustive(allocator, &automaton);
    defer e1_profile.deinit(allocator);
    var e1_table = try resolved.Table.build(
        allocator,
        &automaton,
        &e1_profile,
        .exceptions,
        1024 * 1024,
    );
    defer e1_table.deinit(allocator);

    for (std.meta.tags(Layout)) |layout| {
        var table = try Table.build(allocator, &automaton, &profile, layout, 1024 * 1024, .{});
        defer table.deinit(allocator);
        try table.validate(allocator, &automaton);
        for (std.meta.tags(Policy)) |policy| {
            for ([_]bool{ false, true }) |use_e1| {
                var actual: std.ArrayList(u32) = .empty;
                defer actual.deinit(allocator);
                for (words) |word| {
                    _ = try table.encode(
                        &automaton,
                        if (use_e1) &e1_table else null,
                        allocator,
                        word,
                        0,
                        &actual,
                        policy,
                        null,
                    );
                }
                try std.testing.expectEqualSlices(u32, expected.items, actual.items);
            }
        }
    }
}
