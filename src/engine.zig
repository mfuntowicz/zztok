const std = @import("std");
const compiler = @import("compiler/compile.zig");
const compiler_json = @import("compiler/json.zig");
const decode_pipeline = @import("decode/decode.zig");
const model_module = @import("model/model.zig");
const worker_module = @import("model/worker.zig");
const wordpiece = @import("wordpiece/root.zig");
const unigram = @import("unigram/root.zig");

pub const Kind = enum {
    bpe_byte_level,
    wordpiece,
    unigram_sentencepiece,
};

pub const Bpe = struct {
    model: *model_module.Model,
    worker: *worker_module.Worker,
};

pub const Engine = union(Kind) {
    bpe_byte_level: Bpe,
    wordpiece: *wordpiece.Model,
    unigram_sentencepiece: *unigram.Model,
};

pub const SliceOutcome = union(enum) {
    ok: usize,
    space_left: usize,
};

/// Compiles the detected family and creates the BPE worker eagerly so every
/// Engine value has one uniform destruction path. Other families are workerless.
pub fn compile(allocator: std.mem.Allocator, json_bytes: []const u8) !Engine {
    const detection = try compiler_json.detect(allocator, json_bytes);
    switch (detection.family) {
        .bpe_byte_level => {
            const model = try compiler.compileDetected(
                allocator,
                json_bytes,
                compiler.default_unicode_version,
                detection,
            );
            errdefer model.deinit();
            return fromBpeModel(allocator, model);
        },
        .wordpiece => {
            var model = try wordpiece.compileFromJson(allocator, json_bytes);
            errdefer model.deinit();
            const target = try allocator.create(wordpiece.Model);
            target.* = model;
            return .{ .wordpiece = target };
        },
        .unigram_sentencepiece => {
            var model = try unigram.compileFromJson(allocator, json_bytes);
            errdefer model.deinit();
            const target = try allocator.create(unigram.Model);
            target.* = model;
            return .{ .unigram_sentencepiece = target };
        },
    }
}

/// Takes ownership of `model` on success; the caller retains it on error.
pub fn fromBpeModel(
    allocator: std.mem.Allocator,
    model: *model_module.Model,
) !Engine {
    const worker = try allocator.create(worker_module.Worker);
    errdefer allocator.destroy(worker);
    worker.* = try worker_module.Worker.init(model, .{});
    return .{ .bpe_byte_level = .{
        .model = model,
        .worker = worker,
    } };
}

/// Applies CLI cache/backend options without recompiling the model. Cache
/// capacity is intentionally a no-op for workerless families; NEON is not.
pub fn configureWorker(
    engine: *Engine,
    cache_capacity: usize,
    backend: worker_module.Backend,
) !void {
    if (backend == .neon) return error.Unsupported;
    switch (engine.*) {
        .bpe_byte_level => |bpe| {
            const model_allocator = bpe.model.allocator;
            const worker = try model_allocator.create(worker_module.Worker);
            errdefer model_allocator.destroy(worker);
            worker.* = try worker_module.Worker.init(bpe.model, .{
                .cache_capacity = cache_capacity,
                .backend = backend,
            });
            bpe.worker.deinit();
            model_allocator.destroy(bpe.worker);
            engine.* = .{ .bpe_byte_level = .{
                .model = bpe.model,
                .worker = worker,
            } };
        },
        .wordpiece, .unigram_sentencepiece => {},
    }
}

pub fn destroy(engine: *Engine) void {
    switch (engine.*) {
        .bpe_byte_level => |bpe| {
            const allocator = bpe.model.allocator;
            bpe.worker.deinit();
            allocator.destroy(bpe.worker);
            bpe.model.deinit();
        },
        .wordpiece => |model| {
            const allocator = model.allocator;
            model.deinit();
            allocator.destroy(model);
        },
        .unigram_sentencepiece => |model| {
            const allocator = model.allocator;
            model.deinit();
            allocator.destroy(model);
        },
    }
    engine.* = undefined;
}

/// Worker handles borrow the model from their model handle. Only this worker
/// half is destroyed there; the model handle retains model ownership.
pub fn destroyWorker(engine: *Engine) void {
    switch (engine.*) {
        .bpe_byte_level => |bpe| {
            const allocator = bpe.model.allocator;
            bpe.worker.deinit();
            allocator.destroy(bpe.worker);
        },
        .wordpiece, .unigram_sentencepiece => {},
    }
    engine.* = undefined;
}

pub fn reset(engine: *Engine) void {
    switch (engine.*) {
        .bpe_byte_level => |bpe| bpe.worker.reset(),
        // WordPiece and Unigram keep no cross-call cache or mutable scratch.
        .wordpiece, .unigram_sentencepiece => {},
    }
}

pub fn setThreads(engine: *Engine, thread_count: usize) !void {
    switch (engine.*) {
        .bpe_byte_level => |bpe| try bpe.worker.setThreads(thread_count),
        .wordpiece, .unigram_sentencepiece => return error.Unsupported,
    }
}

pub fn encode(
    engine: *Engine,
    text: []const u8,
    out_ids: *std.ArrayList(u32),
) !void {
    switch (engine.*) {
        .bpe_byte_level => |bpe| try bpe.worker.encodeAppend(text, out_ids),
        .wordpiece => |model| try wordpiece.encode(model, text, out_ids),
        .unigram_sentencepiece => |model| try unigram.encode(model, text, out_ids),
    }
}

pub fn decode(
    engine: *Engine,
    ids: []const u32,
    out_bytes: *std.ArrayList(u8),
) !void {
    switch (engine.*) {
        .bpe_byte_level => |bpe| {
            const required = try decode_pipeline.countDecodeBytes(bpe.model, ids);
            const old_len = out_bytes.items.len;
            const new_len = std.math.add(usize, old_len, required) catch {
                return error.Overflow;
            };
            try out_bytes.resize(getAllocator(engine), new_len);
            const outcome = try bpe.worker.decodeSlice(ids, out_bytes.items[old_len..]);
            switch (outcome) {
                .ok => |written| std.debug.assert(written == required),
                .space_left => unreachable,
            }
        },
        .wordpiece => |model| try wordpiece.decode(model, ids, out_bytes),
        .unigram_sentencepiece => |model| try unigram.decode(model, ids, out_bytes),
    }
}

/// Non-BPE families materialize into temporary storage because their module
/// APIs are allocating-only. No count-only shortcut is claimed for them.
pub fn count(engine: *Engine, text: []const u8) !usize {
    return countImpl(engine, text, false);
}

pub fn countValidUtf8(engine: *Engine, text: []const u8) !usize {
    return countImpl(engine, text, true);
}

fn countImpl(
    engine: *Engine,
    text: []const u8,
    comptime trusted_utf8: bool,
) !usize {
    switch (engine.*) {
        .bpe_byte_level => |bpe| {
            if (comptime trusted_utf8) return bpe.worker.countValidUtf8(text);
            return bpe.worker.count(text);
        },
        .wordpiece, .unigram_sentencepiece => {
            var ids: std.ArrayList(u32) = .empty;
            defer ids.deinit(getAllocator(engine));
            try encode(engine, text, &ids);
            return ids.items.len;
        },
    }
}

pub fn encodeBatchSlice(
    engine: *Engine,
    texts: []const worker_module.BatchText,
    out_ids: []u32,
) !SliceOutcome {
    return encodeBatchSliceImpl(engine, texts, out_ids, false);
}

pub fn encodeBatchSliceValidUtf8(
    engine: *Engine,
    texts: []const worker_module.BatchText,
    out_ids: []u32,
) !SliceOutcome {
    return encodeBatchSliceImpl(engine, texts, out_ids, true);
}

fn encodeBatchSliceImpl(
    engine: *Engine,
    texts: []const worker_module.BatchText,
    out_ids: []u32,
    comptime trusted_utf8: bool,
) !SliceOutcome {
    switch (engine.*) {
        .bpe_byte_level => |bpe| {
            const outcome = if (comptime trusted_utf8)
                try bpe.worker.encodeBatchSliceValidUtf8(texts, out_ids)
            else
                try bpe.worker.encodeBatchSlice(texts, out_ids);
            return switch (outcome) {
                .ok => |written| .{ .ok = written },
                .space_left => |required| .{ .space_left = required },
            };
        },
        .wordpiece, .unigram_sentencepiece => return error.Unsupported,
    }
}

pub fn encodeSlice(
    engine: *Engine,
    text: []const u8,
    out_ids: []u32,
) !SliceOutcome {
    return encodeSliceImpl(engine, text, out_ids, false);
}

pub fn encodeSliceValidUtf8(
    engine: *Engine,
    text: []const u8,
    out_ids: []u32,
) !SliceOutcome {
    return encodeSliceImpl(engine, text, out_ids, true);
}

fn encodeSliceImpl(
    engine: *Engine,
    text: []const u8,
    out_ids: []u32,
    comptime trusted_utf8: bool,
) !SliceOutcome {
    switch (engine.*) {
        .bpe_byte_level => |bpe| {
            const outcome = if (comptime trusted_utf8)
                try bpe.worker.encodeSliceValidUtf8(text, out_ids)
            else
                try bpe.worker.encodeSlice(text, out_ids);
            return switch (outcome) {
                .ok => |written| .{ .ok = written },
                .space_left => |required| .{ .space_left = required },
            };
        },
        .wordpiece, .unigram_sentencepiece => {
            var ids: std.ArrayList(u32) = .empty;
            defer ids.deinit(getAllocator(engine));
            try encode(engine, text, &ids);
            if (ids.items.len > out_ids.len) {
                return .{ .space_left = ids.items.len };
            }
            @memcpy(out_ids[0..ids.items.len], ids.items);
            return .{ .ok = ids.items.len };
        },
    }
}

pub fn decodeSlice(
    engine: *Engine,
    ids: []const u32,
    out_bytes: []u8,
) !SliceOutcome {
    switch (engine.*) {
        .bpe_byte_level => |bpe| {
            const outcome = try bpe.worker.decodeSlice(ids, out_bytes);
            return switch (outcome) {
                .ok => |written| .{ .ok = written },
                .space_left => |required| .{ .space_left = required },
            };
        },
        .wordpiece, .unigram_sentencepiece => {
            var bytes: std.ArrayList(u8) = .empty;
            defer bytes.deinit(getAllocator(engine));
            try decode(engine, ids, &bytes);
            if (bytes.items.len > out_bytes.len) {
                return .{ .space_left = bytes.items.len };
            }
            @memcpy(out_bytes[0..bytes.items.len], bytes.items);
            return .{ .ok = bytes.items.len };
        },
    }
}

pub fn getAllocator(engine: *const Engine) std.mem.Allocator {
    return switch (engine.*) {
        .bpe_byte_level => |bpe| bpe.model.allocator,
        .wordpiece => |model| model.allocator,
        .unigram_sentencepiece => |model| model.allocator,
    };
}

pub fn kind(engine: *const Engine) Kind {
    return std.meta.activeTag(engine.*);
}

pub fn vocabLen(engine: *const Engine) usize {
    return switch (engine.*) {
        .bpe_byte_level => |bpe| bpe.model.vocab_len,
        .wordpiece => |model| model.vocab_len,
        .unigram_sentencepiece => |model| model.vocabLen(),
    };
}

pub fn mergeLen(engine: *const Engine) usize {
    return switch (engine.*) {
        .bpe_byte_level => |bpe| bpe.model.merge_len,
        .wordpiece, .unigram_sentencepiece => 0,
    };
}

pub fn addedLen(engine: *const Engine) usize {
    return switch (engine.*) {
        .bpe_byte_level => |bpe| bpe.model.added_len,
        .wordpiece => |model| model.added.len,
        .unigram_sentencepiece => 103,
    };
}
