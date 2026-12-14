const std = @import("std");
const builtin = @import("builtin");
const model_module = @import("model.zig");
const worker_module = @import("worker.zig");
const added_module = @import("../encode/added.zig");

pub const SessionError = error{
    AppendAfterFinish,
    IncompleteUtf8,
    InvalidUtf8,
    IncompatibleCheckpoint,
    Unsupported,
};

pub const Chunk = struct {
    refs: usize,
    len: u32,
    ids: []u32,

    fn init(allocator: std.mem.Allocator, capacity: u32) !*Chunk {
        const self = try allocator.create(Chunk);
        errdefer allocator.destroy(self);
        const ids = try allocator.alloc(u32, capacity);
        self.* = .{ .refs = 1, .len = 0, .ids = ids };
        return self;
    }

    fn retain(self: *Chunk) void {
        std.debug.assert(self.refs > 0);
        self.refs += 1;
    }

    fn release(self: *Chunk, allocator: std.mem.Allocator) void {
        std.debug.assert(self.refs > 0);
        self.refs -= 1;
        if (self.refs == 0) {
            allocator.free(self.ids);
            allocator.destroy(self);
        }
    }
};

/// Persistent ID history. Shared chunks are immutable; a shared mutable tail is
/// never written, and a new private chunk starts at the logical prefix end.
pub const History = struct {
    allocator: std.mem.Allocator,
    chunk_size: u32,
    chunks: std.ArrayList(*Chunk) = .empty,
    token_count: usize = 0,

    pub fn init(allocator: std.mem.Allocator, chunk_size: u32) History {
        std.debug.assert(chunk_size == 64 or chunk_size == 256 or chunk_size == 1024);
        return .{ .allocator = allocator, .chunk_size = chunk_size };
    }

    pub fn deinit(self: *History) void {
        for (self.chunks.items) |chunk| chunk.release(self.allocator);
        self.chunks.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn clone(self: *const History) !History {
        var result: History = .init(self.allocator, self.chunk_size);
        errdefer result.deinit();
        try result.chunks.ensureTotalCapacity(self.allocator, self.chunks.items.len);
        for (self.chunks.items) |chunk| {
            chunk.retain();
            result.chunks.appendAssumeCapacity(chunk);
        }
        result.token_count = self.token_count;
        return result;
    }

    /// Share whole chunks up to a logical token prefix. A partial final chunk
    /// remains immutable and is hidden by token_count, so no existing view changes.
    pub fn prefix(self: *const History, count: usize) !History {
        if (count > self.token_count) return error.InvalidPrefix;
        var result: History = .init(self.allocator, self.chunk_size);
        errdefer result.deinit();
        if (count == 0) return result;
        try result.chunks.ensureTotalCapacity(self.allocator, self.chunks.items.len);
        var covered: usize = 0;
        for (self.chunks.items) |chunk| {
            chunk.retain();
            result.chunks.appendAssumeCapacity(chunk);
            covered += chunk.len;
            if (covered >= count) break;
        }
        if (covered < count) return error.InvalidPrefix;
        result.token_count = count;
        return result;
    }

    fn logicalLastLen(self: *const History) usize {
        if (self.chunks.items.len == 0) return 0;
        var previous_count: usize = 0;
        for (self.chunks.items[0 .. self.chunks.items.len - 1]) |chunk| {
            previous_count += chunk.len;
        }
        std.debug.assert(previous_count <= self.token_count);
        const logical = self.token_count - previous_count;
        std.debug.assert(logical <= self.chunks.items[self.chunks.items.len - 1].len);
        return logical;
    }

    /// Prepare every allocation before changing any ID or logical length. On
    /// allocation failure the observable history remains unchanged.
    pub fn appendSlice(self: *History, ids: []const u32) !void {
        if (ids.len == 0) return;
        const last_logical = self.logicalLastLen();
        if (self.chunks.items.len != 0) {
            const last_index = self.chunks.items.len - 1;
            const last = self.chunks.items[last_index];
            if (last_logical < last.len) {
                if (last.refs == 1) {
                    last.len = @intCast(last_logical);
                } else {
                    // A truncated shared tail needs copy-on-write in place, not
                    // a new chunk after the old physical length. This preserves
                    // contiguous logical chunk offsets for later range reads.
                    const replacement = try Chunk.init(self.allocator, self.chunk_size);
                    @memcpy(replacement.ids[0..last_logical], last.ids[0..last_logical]);
                    replacement.len = @intCast(last_logical);
                    last.release(self.allocator);
                    self.chunks.items[last_index] = replacement;
                }
            }
        }
        const reusable = if (self.chunks.items.len != 0 and
            self.chunks.items[self.chunks.items.len - 1].refs == 1)
            self.chunk_size - last_logical
        else
            0;
        const remaining = ids.len -| reusable;
        const new_chunk_count = if (remaining == 0)
            0
        else
            (remaining + self.chunk_size - 1) / self.chunk_size;
        try self.chunks.ensureUnusedCapacity(self.allocator, new_chunk_count);
        const new_chunks = try self.allocator.alloc(*Chunk, new_chunk_count);
        defer self.allocator.free(new_chunks);
        var initialized: usize = 0;
        errdefer for (new_chunks[0..initialized]) |chunk| {
            chunk.release(self.allocator);
        };
        for (new_chunks) |*chunk| {
            chunk.* = try Chunk.init(self.allocator, self.chunk_size);
            initialized += 1;
        }
        self.chunks.appendSliceAssumeCapacity(new_chunks);

        var source_offset: usize = 0;
        if (reusable != 0) {
            const last = self.chunks.items[self.chunks.items.len - 1 - new_chunk_count];
            const copy_count = @min(reusable, ids.len);
            @memcpy(last.ids[last_logical..][0..copy_count], ids[0..copy_count]);
            last.len = @intCast(last_logical + copy_count);
            source_offset = copy_count;
        }
        for (new_chunks) |chunk| {
            const copy_count = @min(self.chunk_size, ids.len - source_offset);
            @memcpy(chunk.ids[0..copy_count], ids[source_offset..][0..copy_count]);
            chunk.len = @intCast(copy_count);
            source_offset += copy_count;
        }
        std.debug.assert(source_offset == ids.len);
        self.token_count += ids.len;
    }

    pub fn appendRange(self: *const History, first: usize, last: usize, out: *std.ArrayList(u32)) !void {
        if (first > last or last > self.token_count) return error.InvalidPrefix;
        try out.ensureUnusedCapacity(self.allocator, last - first);
        var chunk_start: usize = 0;
        for (self.chunks.items) |chunk| {
            const logical_end = @min(chunk_start + chunk.len, self.token_count);
            if (logical_end <= first) {
                chunk_start += chunk.len;
                continue;
            }
            if (chunk_start >= last) break;
            const begin = @max(first, chunk_start);
            const end = @min(last, logical_end);
            out.appendSliceAssumeCapacity(chunk.ids[begin - chunk_start .. end - chunk_start]);
            chunk_start += chunk.len;
        }
    }

    pub fn retainedByteCount(self: *const History) usize {
        var total = self.chunks.capacity * @sizeOf(*Chunk);
        for (self.chunks.items) |chunk| {
            total += @sizeOf(Chunk) + chunk.ids.len * @sizeOf(u32);
        }
        return total;
    }

    pub fn sharedByteCount(self: *const History, other: *const History) usize {
        var total: usize = 0;
        for (self.chunks.items) |chunk| {
            for (other.chunks.items) |candidate| {
                if (chunk == candidate) {
                    total += @sizeOf(Chunk) + chunk.ids.len * @sizeOf(u32);
                    break;
                }
            }
        }
        return total;
    }

    /// Physical sharing after copy-on-write, measured independently of the
    /// logical prefix used to construct a branch.
    pub fn sharedPhysicalIdCount(self: *const History, other: *const History) usize {
        var total: usize = 0;
        for (self.chunks.items) |chunk| {
            for (other.chunks.items) |candidate| {
                if (chunk == candidate) {
                    total += chunk.ids.len;
                    break;
                }
            }
        }
        return total;
    }

    pub fn sharedChunkCount(self: *const History, other: *const History) usize {
        var total: usize = 0;
        for (self.chunks.items) |chunk| {
            for (other.chunks.items) |candidate| {
                if (chunk == candidate) {
                    total += 1;
                    break;
                }
            }
        }
        return total;
    }
};

/// Only the production literal, length-descending, non-overlapping matcher is
/// eligible. Normalized/strip/context-sensitive added-token flags do not exist
/// in this immutable Model representation and cannot opt into Session commits.
pub fn eligible(model: *const model_module.Model) bool {
    for (model.added) |token| {
        if (token.content.len == 0) return false;
    }
    return true;
}

pub const Checkpoint = struct {
    model: *const model_module.Model,
    chunk_size: u32,
    history: History,
    raw_pending: []u8,
    incomplete_start: usize,
    committed_raw_bytes: u64,
    input_bytes: u64,
    finished: bool,

    pub fn deinit(self: *Checkpoint, allocator: std.mem.Allocator) void {
        self.history.deinit();
        allocator.free(self.raw_pending);
        self.* = undefined;
    }
};

pub const AppendResult = struct {
    newly_committed_start: usize,
    newly_committed_count: usize,
    committed_token_count: usize,
    committed_byte_count: u64,
    pending_byte_count: usize,
    incomplete_utf8: bool,
    pending_added_prefix: bool,
};

/// Conservative persistent text session. Ordinary uncommitted gaps retain raw
/// bytes until END or a proven added-token boundary; they are never guessed to
/// be normalized/split final. This may defer ordinary IDs indefinitely, but it
/// cannot commit through upstream uncertainty.
pub const Session = struct {
    allocator: std.mem.Allocator,
    model: *const model_module.Model,
    worker: worker_module.Worker,
    history: History,
    raw_pending: std.ArrayList(u8) = .empty,
    incomplete_start: usize = 0,
    committed_raw_bytes: u64 = 0,
    input_bytes: u64 = 0,
    finished: bool = false,
    commit_ids: std.ArrayList(u32) = .empty,
    added_events: std.ArrayList(added_module.Event) = .empty,

    pub fn init(
        allocator: std.mem.Allocator,
        model: *const model_module.Model,
        chunk_size: u32,
    ) !Session {
        if (chunk_size != 64 and chunk_size != 256 and chunk_size != 1024) {
            return error.Unsupported;
        }
        if (!eligible(model)) return error.Unsupported;
        var worker = try worker_module.Worker.init(model, .{
            .cache_capacity = 0,
            .bpe_kernel = .ranked,
        });
        errdefer worker.deinit();
        return .{
            .allocator = allocator,
            .model = model,
            .worker = worker,
            .history = .init(allocator, chunk_size),
        };
    }

    /// Environment-gated construction is additive and does not alter Worker or
    /// the production encode path. `ZZTOK_E5_SESSION=1` enables it; absence/0 off.
    pub fn initFromEnvironment(
        allocator: std.mem.Allocator,
        model: *const model_module.Model,
        chunk_size: u32,
    ) !?Session {
        if (!builtin.link_libc) return null;
        const enabled = std.c.getenv("ZZTOK_E5_SESSION") orelse return null;
        const value = std.mem.span(enabled);
        if (std.mem.eql(u8, value, "0")) return null;
        if (!std.mem.eql(u8, value, "1")) return error.Unsupported;
        return try init(allocator, model, chunk_size);
    }

    pub fn deinit(self: *Session) void {
        self.worker.deinit();
        self.history.deinit();
        self.raw_pending.deinit(self.allocator);
        self.commit_ids.deinit(self.allocator);
        self.added_events.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn checkpoint(self: *const Session) !Checkpoint {
        const raw_pending = try self.allocator.dupe(u8, self.raw_pending.items);
        errdefer self.allocator.free(raw_pending);
        var history = try self.history.clone();
        errdefer history.deinit();
        return .{
            .model = self.model,
            .chunk_size = self.history.chunk_size,
            .history = history,
            .raw_pending = raw_pending,
            .incomplete_start = self.incomplete_start,
            .committed_raw_bytes = self.committed_raw_bytes,
            .input_bytes = self.input_bytes,
            .finished = self.finished,
        };
    }

    pub fn fork(allocator: std.mem.Allocator, saved: *const Checkpoint) !Session {
        var result = try init(allocator, saved.model, saved.chunk_size);
        errdefer result.deinit();
        const pending = try allocator.dupe(u8, saved.raw_pending);
        errdefer allocator.free(pending);
        try result.raw_pending.ensureTotalCapacity(allocator, pending.len);
        var history = try saved.history.clone();
        errdefer history.deinit();
        result.history.deinit();
        result.history = history;
        history = .init(allocator, saved.chunk_size);
        result.raw_pending.appendSliceAssumeCapacity(pending);
        allocator.free(pending);
        result.incomplete_start = saved.incomplete_start;
        result.committed_raw_bytes = saved.committed_raw_bytes;
        result.input_bytes = saved.input_bytes;
        result.finished = saved.finished;
        return result;
    }

    pub fn rollback(self: *Session, saved: *const Checkpoint) !void {
        if (self.model != saved.model) return error.IncompatibleCheckpoint;
        if (self.history.chunk_size != saved.chunk_size) {
            return error.IncompatibleCheckpoint;
        }
        const pending = try self.allocator.dupe(u8, saved.raw_pending);
        errdefer self.allocator.free(pending);
        try self.raw_pending.ensureTotalCapacity(self.allocator, pending.len);
        var history = try saved.history.clone();
        errdefer history.deinit();
        self.history.deinit();
        self.history = history;
        history = .init(self.allocator, saved.chunk_size);
        self.raw_pending.clearRetainingCapacity();
        self.raw_pending.appendSliceAssumeCapacity(pending);
        self.allocator.free(pending);
        self.incomplete_start = saved.incomplete_start;
        self.committed_raw_bytes = saved.committed_raw_bytes;
        self.input_bytes = saved.input_bytes;
        self.finished = saved.finished;
        self.commit_ids.clearRetainingCapacity();
        self.worker.reset();
    }

    /// Append arbitrary input bytes and append only newly committed IDs to out.
    /// An incomplete scalar stays in raw_pending and is not passed to NFC.
    pub fn append(self: *Session, input: []const u8, out: *std.ArrayList(u32)) !AppendResult {
        if (self.finished) return error.AppendAfterFinish;
        const committed_start = self.history.token_count;
        const output_start = out.items.len;
        errdefer out.items.len = output_start;
        const old_pending_len = self.raw_pending.items.len;
        const old_input_bytes = self.input_bytes;
        const old_incomplete_start = self.incomplete_start;
        try self.raw_pending.appendSlice(self.allocator, input);
        self.input_bytes += input.len;
        const validation_start = self.incomplete_start;
        const complete = completeUtf8Prefix(self.raw_pending.items[validation_start..]) catch |err| {
            self.raw_pending.items.len = old_pending_len;
            self.input_bytes = old_input_bytes;
            self.incomplete_start = old_incomplete_start;
            return err;
        };
        self.incomplete_start = validation_start + complete;
        try self.commitSafeAddedBoundaries(out);
        const added_prefix = self.pendingAddedPrefix();
        return .{
            .newly_committed_start = committed_start,
            .newly_committed_count = self.history.token_count - committed_start,
            .committed_token_count = self.history.token_count,
            .committed_byte_count = self.committed_raw_bytes,
            .pending_byte_count = self.raw_pending.items.len,
            .incomplete_utf8 = self.incomplete_start < self.raw_pending.items.len,
            .pending_added_prefix = added_prefix,
        };
    }

    fn commitSafeAddedBoundaries(self: *Session, out: *std.ArrayList(u32)) !void {
        if (self.model.added.len == 0 or self.raw_pending.items.len == 0) return;
        self.added_events.clearRetainingCapacity();
        try self.worker.added_matcher.scan(
            self.allocator,
            self.raw_pending.items,
            &self.added_events,
        );
        var safe_limit = self.incomplete_start;
        const pending_start = self.pendingAddedStart();
        safe_limit = @min(safe_limit, pending_start);
        if (safe_limit == 0) return;

        self.commit_ids.clearRetainingCapacity();
        var commit_end: usize = 0;
        for (self.added_events.items) |event| {
            if (event.end > safe_limit) break;
            if (event.start < commit_end) return error.InvalidAddedEvent;
            if (event.start > commit_end) {
                // A matched added token is a hard normalization boundary, so
                // finalizing this gap cannot be changed by any future append.
                try self.worker.encodeAppend(
                    self.raw_pending.items[commit_end..event.start],
                    &self.commit_ids,
                );
            }
            try self.commit_ids.append(self.allocator, event.id);
            commit_end = event.end;
        }
        if (commit_end == 0) return;
        std.debug.assert(commit_end <= self.incomplete_start);
        try out.ensureUnusedCapacity(self.allocator, self.commit_ids.items.len);
        try self.history.appendSlice(self.commit_ids.items);
        out.appendSliceAssumeCapacity(self.commit_ids.items);
        const remaining = self.raw_pending.items.len - commit_end;
        std.mem.copyForwards(
            u8,
            self.raw_pending.items[0..remaining],
            self.raw_pending.items[commit_end..],
        );
        self.raw_pending.items.len = remaining;
        self.incomplete_start -= commit_end;
        self.committed_raw_bytes += commit_end;
    }

    fn pendingAddedStart(self: *const Session) usize {
        const bytes = self.raw_pending.items;
        var earliest = bytes.len;
        for (bytes, 0..) |_, start| {
            const remaining = bytes[start..];
            for (self.model.added) |token| {
                if (token.content.len <= remaining.len) continue;
                if (std.mem.eql(u8, token.content[0..remaining.len], remaining)) {
                    earliest = @min(earliest, start);
                }
            }
        }
        return earliest;
    }

    fn pendingAddedPrefix(self: *const Session) bool {
        return self.pendingAddedStart() < self.raw_pending.items.len;
    }

    /// Replace out with the exact complete prefix encoding at END without
    /// changing subsequent appends. Incomplete UTF-8 is explicitly not a
    /// complete text prefix and returns an error.
    pub fn snapshot(self: *Session, out: *std.ArrayList(u32)) !void {
        out.clearRetainingCapacity();
        if (self.incomplete_start < self.raw_pending.items.len) {
            return error.IncompleteUtf8;
        }
        try self.history.appendRange(0, self.history.token_count, out);
        if (self.finished) {
            std.debug.assert(self.raw_pending.items.len == 0);
            return;
        }
        self.commit_ids.clearRetainingCapacity();
        try self.worker.encodeAppend(self.raw_pending.items, &self.commit_ids);
        try out.appendSlice(self.allocator, self.commit_ids.items);
    }

    /// Flush exactly once. Repeated finish copies the same committed history;
    /// append-after-finish is a distinct error. Invalid final UTF-8 never marks
    /// the session finished and never publishes a partial suffix.
    pub fn finish(self: *Session, out: *std.ArrayList(u32)) !void {
        if (self.finished) return self.snapshot(out);
        if (self.incomplete_start < self.raw_pending.items.len) {
            return error.IncompleteUtf8;
        }
        self.commit_ids.clearRetainingCapacity();
        try self.worker.encodeAppend(self.raw_pending.items, &self.commit_ids);
        try self.history.appendSlice(self.commit_ids.items);
        self.raw_pending.clearRetainingCapacity();
        self.incomplete_start = 0;
        self.committed_raw_bytes = self.input_bytes;
        self.finished = true;
        return self.snapshot(out);
    }

    pub fn retainedByteCount(self: *const Session) usize {
        return self.history.retainedByteCount() +
            self.raw_pending.capacity +
            self.commit_ids.capacity * @sizeOf(u32) +
            self.added_events.capacity * @sizeOf(added_module.Event);
    }
};

/// Return the valid scalar prefix and the start of a plausible incomplete
/// trailing scalar. Malformed complete input is rejected immediately.
fn completeUtf8Prefix(bytes: []const u8) SessionError!usize {
    var index: usize = 0;
    while (index < bytes.len) {
        const sequence_len = std.unicode.utf8ByteSequenceLength(bytes[index]) catch {
            return error.InvalidUtf8;
        };
        if (sequence_len > bytes.len - index) {
            for (bytes[index + 1 ..]) |continuation| {
                if (continuation & 0xc0 != 0x80) return error.InvalidUtf8;
            }
            return index;
        }
        _ = std.unicode.utf8Decode(bytes[index..][0..sequence_len]) catch {
            return error.InvalidUtf8;
        };
        index += sequence_len;
    }
    return index;
}

fn createTestModel(
    allocator: std.mem.Allocator,
    merges: []const model_module.Merge,
    added_tokens: []const model_module.AddedToken,
) !*model_module.Model {
    var pool: std.ArrayList(u8) = .empty;
    defer pool.deinit(allocator);
    var offsets: std.ArrayList(u32) = .empty;
    defer offsets.deinit(allocator);
    var byte_to_id: [256]u32 = undefined;
    for (0..256) |byte| {
        byte_to_id[byte] = @intCast(byte);
        try offsets.append(allocator, @intCast(pool.items.len));
        try pool.append(allocator, @intCast(byte));
    }
    try offsets.append(allocator, @intCast(pool.items.len));
    for (merges) |merge| {
        const left = pool.items[offsets.items[merge.left_id]..offsets.items[merge.left_id + 1]];
        const right = pool.items[offsets.items[merge.right_id]..offsets.items[merge.right_id + 1]];
        try pool.appendSlice(allocator, left);
        try pool.appendSlice(allocator, right);
        try offsets.append(allocator, @intCast(pool.items.len));
    }
    const owned_pool = try allocator.dupe(u8, pool.items);
    errdefer allocator.free(owned_pool);
    const owned_offsets = try allocator.dupe(u32, offsets.items);
    errdefer allocator.free(owned_offsets);
    const owned_merges = try allocator.dupe(model_module.Merge, merges);
    errdefer allocator.free(owned_merges);
    const owned_added = try allocator.alloc(model_module.AddedToken, added_tokens.len);
    var added_init: usize = 0;
    errdefer {
        for (owned_added[0..added_init]) |token| allocator.free(token.content);
        allocator.free(owned_added);
    }
    for (added_tokens, 0..) |token, index| {
        owned_added[index] = .{
            .id = token.id,
            .content = try allocator.dupe(u8, token.content),
            .special = token.special,
        };
        added_init += 1;
    }
    return model_module.Model.createOwned(allocator, .{
        .vocab_strings = owned_pool,
        .vocab_offsets = owned_offsets,
        .merges = owned_merges,
        .byte_to_id = byte_to_id,
        .added = owned_added,
        .unicode_version = model_module.default_unicode_version,
    });
}

fn expectFullEncode(
    control: *worker_module.Worker,
    text: []const u8,
    expected: *std.ArrayList(u32),
) !void {
    expected.clearRetainingCapacity();
    try control.encodeAppend(text, expected);
}

test "E5 session every-prefix snapshot, finish, and fixed UTF-8 frontier" {
    const allocator = std.testing.allocator;
    const added_tokens = [_]model_module.AddedToken{
        .{ .id = 256, .content = "<x>", .special = true },
    };
    const model = try createTestModel(allocator, &.{}, &added_tokens);
    defer model.deinit();
    var control = try worker_module.Worker.init(model, .{
        .cache_capacity = 0,
        .bpe_kernel = .ranked,
    });
    defer control.deinit();
    var session = try Session.init(allocator, model, 64);
    defer session.deinit();
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(allocator);
    var snapshot: std.ArrayList(u32) = .empty;
    defer snapshot.deinit(allocator);
    var committed: std.ArrayList(u32) = .empty;
    defer committed.deinit(allocator);
    var scratch: std.ArrayList(u32) = .empty;
    defer scratch.deinit(allocator);

    const text = "e\xcc\x81 <x>\xe4\xb8\xad";
    for (0..text.len + 1) |prefix_len| {
        if (prefix_len > 0) {
            _ = try session.append(text[prefix_len - 1 .. prefix_len], &committed);
        }
        if (std.unicode.utf8ValidateSlice(text[0..prefix_len])) {
            try expectFullEncode(&control, text[0..prefix_len], &expected);
            try session.snapshot(&snapshot);
            try std.testing.expectEqualSlices(u32, expected.items, snapshot.items);
            try std.testing.expect(snapshot.items.len >= committed.items.len);
            try std.testing.expectEqualSlices(
                u32,
                committed.items,
                snapshot.items[0..committed.items.len],
            );
        } else {
            try std.testing.expectError(error.IncompleteUtf8, session.snapshot(&scratch));
        }
    }
    try session.finish(&snapshot);
    try std.testing.expectEqualSlices(u32, expected.items, snapshot.items);
    const first_finish = try allocator.dupe(u32, snapshot.items);
    defer allocator.free(first_finish);
    try session.finish(&snapshot);
    try std.testing.expectEqualSlices(u32, first_finish, snapshot.items);
    try std.testing.expectError(error.AppendAfterFinish, session.append("x", &scratch));
}

test "E5 checkpoints fork rollback and chunk ownership survive destruction" {
    const allocator = std.testing.allocator;
    const added_tokens = [_]model_module.AddedToken{
        .{ .id = 256, .content = "<x>", .special = true },
    };
    const model = try createTestModel(allocator, &.{}, &added_tokens);
    defer model.deinit();
    var control = try worker_module.Worker.init(model, .{
        .cache_capacity = 0,
        .bpe_kernel = .ranked,
    });
    defer control.deinit();
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(allocator);
    var left_ids: std.ArrayList(u32) = .empty;
    defer left_ids.deinit(allocator);
    var right_ids: std.ArrayList(u32) = .empty;
    defer right_ids.deinit(allocator);
    var scratch: std.ArrayList(u32) = .empty;
    defer scratch.deinit(allocator);

    for ([_]u32{ 64, 256, 1024 }) |chunk_size| {
        var session = try Session.init(allocator, model, chunk_size);
        _ = try session.append("ab<x>", &scratch);
        var saved = try session.checkpoint();
        defer saved.deinit(allocator);
        session.deinit();

        var left = try Session.fork(allocator, &saved);
        defer left.deinit();
        var right = try Session.fork(allocator, &saved);
        defer right.deinit();
        _ = try left.append("c<x>", &scratch);
        _ = try right.append("d<x>", &scratch);
        try left.snapshot(&left_ids);
        try right.snapshot(&right_ids);
        try expectFullEncode(&control, "ab<x>c<x>", &expected);
        try std.testing.expectEqualSlices(u32, expected.items, left_ids.items);
        try expectFullEncode(&control, "ab<x>d<x>", &expected);
        try std.testing.expectEqualSlices(u32, expected.items, right_ids.items);
        try std.testing.expect(left.history.sharedByteCount(&right.history) > 0);

        try left.rollback(&saved);
        try expectFullEncode(&control, "ab<x>", &expected);
        try left.snapshot(&left_ids);
        try std.testing.expectEqualSlices(u32, expected.items, left_ids.items);
        try right.snapshot(&right_ids);
        try expectFullEncode(&control, "ab<x>d<x>", &expected);
        try std.testing.expectEqualSlices(u32, expected.items, right_ids.items);
    }
}

test "E5 added boundaries defer same-start extensions and overlapping partials" {
    const allocator = std.testing.allocator;
    const same_start = [_]model_module.AddedToken{
        .{ .id = 256, .content = "a", .special = true },
        .{ .id = 257, .content = "ab", .special = true },
    };
    const model = try createTestModel(allocator, &.{}, &same_start);
    defer model.deinit();
    var control = try worker_module.Worker.init(model, .{
        .cache_capacity = 0,
        .bpe_kernel = .ranked,
    });
    defer control.deinit();
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(allocator);
    var actual: std.ArrayList(u32) = .empty;
    defer actual.deinit(allocator);
    var committed: std.ArrayList(u32) = .empty;
    defer committed.deinit(allocator);

    var extended = try Session.init(allocator, model, 64);
    defer extended.deinit();
    var result = try extended.append("a", &committed);
    try std.testing.expectEqual(@as(usize, 0), result.newly_committed_count);
    try std.testing.expect(result.pending_added_prefix);
    result = try extended.append("b", &committed);
    try std.testing.expectEqual(@as(usize, 1), result.newly_committed_count);
    try std.testing.expectEqualSlices(u32, &.{257}, extended.history.chunks.items[0].ids[0..1]);
    try expectFullEncode(&control, "ab", &expected);
    try extended.snapshot(&actual);
    try std.testing.expectEqualSlices(u32, expected.items, actual.items);

    var mismatched = try Session.init(allocator, model, 64);
    defer mismatched.deinit();
    _ = try mismatched.append("a", &committed);
    result = try mismatched.append("x", &committed);
    try std.testing.expectEqual(@as(usize, 1), result.newly_committed_count);
    try std.testing.expectEqualSlices(u32, &.{256}, mismatched.history.chunks.items[0].ids[0..1]);
    try expectFullEncode(&control, "ax", &expected);
    try mismatched.snapshot(&actual);
    try std.testing.expectEqualSlices(u32, expected.items, actual.items);

    const overlap_tokens = [_]model_module.AddedToken{
        .{ .id = 258, .content = "abc", .special = true },
        .{ .id = 259, .content = "b", .special = true },
    };
    const overlap_model = try createTestModel(allocator, &.{}, &overlap_tokens);
    defer overlap_model.deinit();
    var overlap_control = try worker_module.Worker.init(overlap_model, .{
        .cache_capacity = 0,
        .bpe_kernel = .ranked,
    });
    defer overlap_control.deinit();
    var completed = try Session.init(allocator, overlap_model, 64);
    defer completed.deinit();
    result = try completed.append("ab", &committed);
    try std.testing.expectEqual(@as(usize, 0), result.newly_committed_count);
    try std.testing.expect(result.pending_added_prefix);
    _ = try completed.append("c", &committed);
    try std.testing.expectEqualSlices(u32, &.{258}, completed.history.chunks.items[0].ids[0..1]);

    var overlapping_mismatch = try Session.init(allocator, overlap_model, 64);
    defer overlapping_mismatch.deinit();
    _ = try overlapping_mismatch.append("ab", &committed);
    _ = try overlapping_mismatch.append("x", &committed);
    try std.testing.expectEqualSlices(
        u32,
        &.{ 'a', 259 },
        overlapping_mismatch.history.chunks.items[0].ids[0..2],
    );
    try expectFullEncode(&overlap_control, "abx", &expected);
    try overlapping_mismatch.snapshot(&actual);
    try std.testing.expectEqualSlices(u32, expected.items, actual.items);
}

test "E5 empty added literals are unsupported rather than committing" {
    const allocator = std.testing.allocator;
    const tokens = [_]model_module.AddedToken{
        .{ .id = 256, .content = "", .special = true },
    };
    const model = try createTestModel(allocator, &.{}, &tokens);
    defer model.deinit();
    try std.testing.expect(!eligible(model));
    try std.testing.expectError(error.Unsupported, Session.init(allocator, model, 64));
}

test "E5 nested forks outlive ancestors and ancestor checkpoints" {
    const allocator = std.testing.allocator;
    const added_tokens = [_]model_module.AddedToken{
        .{ .id = 256, .content = "<x>", .special = true },
    };
    const model = try createTestModel(allocator, &.{}, &added_tokens);
    defer model.deinit();
    var ancestor = try Session.init(allocator, model, 64);
    var scratch: std.ArrayList(u32) = .empty;
    defer scratch.deinit(allocator);
    _ = try ancestor.append("a<x>", &scratch);
    var ancestor_saved = try ancestor.checkpoint();
    ancestor.deinit();
    var parent = try Session.fork(allocator, &ancestor_saved);
    _ = try parent.append("b<x>", &scratch);
    var parent_saved = try parent.checkpoint();
    parent.deinit();
    var child = try Session.fork(allocator, &parent_saved);
    defer child.deinit();
    ancestor_saved.deinit(allocator);
    parent_saved.deinit(allocator);
    _ = try child.append("c<x>", &scratch);
    var control = try worker_module.Worker.init(model, .{
        .cache_capacity = 0,
        .bpe_kernel = .ranked,
    });
    defer control.deinit();
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(allocator);
    try expectFullEncode(&control, "a<x>b<x>c<x>", &expected);
    try child.snapshot(&scratch);
    try std.testing.expectEqualSlices(u32, expected.items, scratch.items);
}

test "E5 history prefixes and copy-on-write preserve outstanding views" {
    const allocator = std.testing.allocator;
    var base: History = .init(allocator, 64);
    defer base.deinit();
    const ids = try allocator.alloc(u32, 1000);
    defer allocator.free(ids);
    for (ids, 0..) |*id, index| id.* = @intCast(index);
    try base.appendSlice(ids);
    var prefix = try base.prefix(500);
    defer prefix.deinit();
    var branch = try prefix.clone();
    defer branch.deinit();
    try branch.appendSlice(&.{ 1000, 1001, 1002 });
    var output: std.ArrayList(u32) = .empty;
    defer output.deinit(allocator);
    try base.appendRange(495, 500, &output);
    try std.testing.expectEqualSlices(u32, &.{ 495, 496, 497, 498, 499 }, output.items);
    output.clearRetainingCapacity();
    try branch.appendRange(495, 503, &output);
    try std.testing.expectEqualSlices(u32, &.{ 495, 496, 497, 498, 499, 1000, 1001, 1002 }, output.items);
    try std.testing.expect(base.sharedByteCount(&branch) > 0);

    var sibling = try prefix.clone();
    defer sibling.deinit();
    try sibling.appendSlice(&.{ 2000, 2001, 2002, 2003 });
    output.clearRetainingCapacity();
    try prefix.appendRange(0, prefix.token_count, &output);
    try std.testing.expectEqual(@as(usize, 500), output.items.len);
    try std.testing.expectEqualSlices(u32, ids[0..500], output.items);
    output.clearRetainingCapacity();
    try sibling.appendRange(500, 504, &output);
    try std.testing.expectEqualSlices(u32, &.{ 2000, 2001, 2002, 2003 }, output.items);
    output.clearRetainingCapacity();
    try branch.appendRange(500, 503, &output);
    try std.testing.expectEqualSlices(u32, &.{ 1000, 1001, 1002 }, output.items);
}

test "E5 malformed UTF-8 is rejected and incomplete finish is atomic" {
    const allocator = std.testing.allocator;
    const model = try createTestModel(allocator, &.{}, &.{});
    defer model.deinit();
    var session = try Session.init(allocator, model, 64);
    defer session.deinit();
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(allocator);
    _ = try session.append("\xf0\x9f", &ids);
    try std.testing.expectError(error.IncompleteUtf8, session.finish(&ids));
    try std.testing.expect(!session.finished);
    try std.testing.expectError(error.InvalidUtf8, session.append("A", &ids));
    // The rejected byte was rolled back, so the original partial scalar can
    // still complete and produce the same result as a clean full encode.
    _ = try session.append("\x99\x82", &ids);
    try session.finish(&ids);
    var control = try worker_module.Worker.init(model, .{
        .cache_capacity = 0,
        .bpe_kernel = .ranked,
    });
    defer control.deinit();
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(allocator);
    try control.encodeAppend("\xf0\x9f\x99\x82", &expected);
    try std.testing.expectEqualSlices(u32, expected.items, ids.items);
}
