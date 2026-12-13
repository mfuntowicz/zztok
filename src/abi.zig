const std = @import("std");
const engine_module = @import("engine.zig");
const model_module = @import("model/model.zig");
const worker_module = @import("model/worker.zig");
const decode_pipeline = @import("decode/decode.zig");

const Model = model_module.Model;
const Worker = worker_module.Worker;
const allocator = std.heap.page_allocator;
const abi_version: u32 = 1;

pub const ZZ_OK: c_int = 0;
pub const ZZ_ERR_NOMEM: c_int = 1;
pub const ZZ_ERR_INVALID_ARG: c_int = 2;
pub const ZZ_ERR_BAD_IMAGE: c_int = 3;
pub const ZZ_ERR_UNSUPPORTED_MODEL: c_int = 4;
pub const ZZ_ERR_SPACE_LEFT: c_int = 5;
pub const ZZ_ERR_INVALID_ID: c_int = 6;
pub const ZZ_ERR_IO: c_int = 7;

pub const ZZTOK_BACKEND_AUTO: u32 = 0;
pub const ZZTOK_BACKEND_SCALAR: u32 = 1;
pub const ZZTOK_BACKEND_NEON: u32 = 2;

const ModelHandle = struct {
    engine: engine_module.Engine,
};

const WorkerHandle = struct {
    // The engine borrows its model; only a BPE worker is owned here.
    engine: engine_module.Engine,
};

pub const WorkerOptionsC = extern struct {
    cache_capacity: u32,
    backend: u32,
};

const empty_bytes = [_]u8{};
const empty_ids = [_]u32{};
const empty_batch_texts = [_]worker_module.BatchText{};
var empty_output_ids = [_]u32{};
var empty_output_bytes = [_]u8{};

pub export fn zztok_abi_version() u32 {
    return abi_version;
}

pub export fn zztok_model_from_json(
    json: ?[*]const u8,
    json_len: usize,
    out_model: ?*?*ModelHandle,
) c_int {
    const output = out_model orelse return ZZ_ERR_INVALID_ARG;
    output.* = null;
    const source = bytesInput(json, json_len) orelse return ZZ_ERR_INVALID_ARG;

    var engine = engine_module.compile(allocator, source) catch |err| {
        return mapCompileError(err);
    };
    // Model handles own no cache; each worker_new call applies its own capacity.
    engine_module.configureWorker(&engine, 0, .auto) catch |err| {
        engine_module.destroy(&engine);
        return mapWorkerInitError(err);
    };
    const handle = allocator.create(ModelHandle) catch {
        engine_module.destroy(&engine);
        return ZZ_ERR_NOMEM;
    };
    handle.* = .{ .engine = engine };
    output.* = handle;
    return ZZ_OK;
}

pub export fn zztok_model_from_file(
    path_utf8: ?[*:0]const u8,
    out_model: ?*?*ModelHandle,
) c_int {
    const output = out_model orelse return ZZ_ERR_INVALID_ARG;
    output.* = null;
    const path_z = path_utf8 orelse return ZZ_ERR_INVALID_ARG;
    const path = std.mem.span(path_z);
    const io = std.Io.Threaded.global_single_threaded.io();
    const source = std.Io.Dir.cwd().readFileAlloc(
        io,
        path,
        allocator,
        .unlimited,
    ) catch |err| {
        return mapFileReadError(err);
    };
    defer allocator.free(source);
    return zztok_model_from_json(source.ptr, source.len, output);
}

pub export fn zztok_model_destroy(model: ?*ModelHandle) void {
    if (model) |handle| {
        engine_module.destroy(&handle.engine);
        allocator.destroy(handle);
    }
}

pub export fn zztok_vocab_len(model: ?*const ModelHandle) usize {
    const handle = model orelse return 0;
    return engine_module.vocabLen(&handle.engine);
}

pub export fn zztok_added_len(model: ?*const ModelHandle) usize {
    const handle = model orelse return 0;
    return engine_module.addedLen(&handle.engine);
}

pub export fn zztok_worker_new(
    model: ?*const ModelHandle,
    options: WorkerOptionsC,
    out_worker: ?*?*WorkerHandle,
) c_int {
    const output = out_worker orelse return ZZ_ERR_INVALID_ARG;
    output.* = null;
    const handle_model = model orelse return ZZ_ERR_INVALID_ARG;
    const backend: worker_module.Backend = switch (options.backend) {
        ZZTOK_BACKEND_AUTO => .auto,
        ZZTOK_BACKEND_SCALAR => .scalar,
        ZZTOK_BACKEND_NEON => return ZZ_ERR_INVALID_ARG,
        else => return ZZ_ERR_INVALID_ARG,
    };

    var engine = createWorkerEngine(
        &handle_model.engine,
        options.cache_capacity,
        backend,
    ) catch |err| {
        return mapWorkerInitError(err);
    };
    const handle = allocator.create(WorkerHandle) catch {
        engine_module.destroyWorker(&engine);
        return ZZ_ERR_NOMEM;
    };
    handle.* = .{ .engine = engine };
    output.* = handle;
    return ZZ_OK;
}

pub export fn zztok_worker_destroy(worker: ?*WorkerHandle) void {
    if (worker) |handle| {
        engine_module.destroyWorker(&handle.engine);
        allocator.destroy(handle);
    }
}

pub export fn zztok_worker_reset(worker: ?*WorkerHandle) void {
    if (worker) |handle| engine_module.reset(&handle.engine);
}

pub export fn zztok_worker_set_threads(
    worker: ?*WorkerHandle,
    thread_count: usize,
) c_int {
    const handle = worker orelse return ZZ_ERR_INVALID_ARG;
    if (thread_count == 0) return ZZ_ERR_INVALID_ARG;
    engine_module.setThreads(&handle.engine, thread_count) catch |err| {
        return mapWorkerInitError(err);
    };
    return ZZ_OK;
}

fn createWorkerEngine(
    model_engine: *const engine_module.Engine,
    cache_capacity: usize,
    backend: worker_module.Backend,
) !engine_module.Engine {
    switch (model_engine.*) {
        .bpe_byte_level => |bpe| {
            const worker = try allocator.create(Worker);
            errdefer allocator.destroy(worker);
            worker.* = try Worker.init(bpe.model, .{
                .cache_capacity = cache_capacity,
                .backend = backend,
            });
            return .{ .bpe_byte_level = .{
                .model = bpe.model,
                .worker = worker,
            } };
        },
        // Cache capacity is BPE-only and intentionally a no-op for these
        // workerless models. NEON was rejected before entering this helper.
        .wordpiece => |model| return .{ .wordpiece = model },
        .unigram_sentencepiece => |model| return .{ .unigram_sentencepiece = model },
    }
}

pub export fn zztok_encode(
    worker: ?*WorkerHandle,
    text: ?[*]const u8,
    text_len: usize,
    out_ids: ?[*]u32,
    out_cap: usize,
    out_len: ?*usize,
    required_ids: ?*usize,
) c_int {
    return encodeImpl(false, worker, text, text_len, out_ids, out_cap, out_len, required_ids);
}

/// The caller guarantees that `text` contains valid UTF-8 for this call.
pub export fn zztok_encode_valid_utf8(
    worker: ?*WorkerHandle,
    text: ?[*]const u8,
    text_len: usize,
    out_ids: ?[*]u32,
    out_cap: usize,
    out_len: ?*usize,
    required_ids: ?*usize,
) c_int {
    return encodeImpl(true, worker, text, text_len, out_ids, out_cap, out_len, required_ids);
}

fn encodeImpl(
    comptime trusted_utf8: bool,
    worker: ?*WorkerHandle,
    text: ?[*]const u8,
    text_len: usize,
    out_ids: ?[*]u32,
    out_cap: usize,
    out_len: ?*usize,
    required_ids: ?*usize,
) c_int {
    clearBufferMetadata(out_len, required_ids);
    const handle = worker orelse return ZZ_ERR_INVALID_ARG;
    const source = bytesInput(text, text_len) orelse return ZZ_ERR_INVALID_ARG;
    const target = idsOutput(out_ids, out_cap) orelse return ZZ_ERR_INVALID_ARG;
    if (comptime !trusted_utf8) {
        if (!std.unicode.utf8ValidateSlice(source)) return ZZ_ERR_INVALID_ARG;
    }

    const outcome = (if (comptime trusted_utf8)
        engine_module.encodeSliceValidUtf8(&handle.engine, source, target)
    else
        engine_module.encodeSlice(&handle.engine, source, target)) catch |err| {
        if (err == error.SpaceLeft) {
            const required = (if (comptime trusted_utf8)
                engine_module.countValidUtf8(&handle.engine, source)
            else
                engine_module.count(&handle.engine, source)) catch |count_err| {
                return mapEncodeError(count_err);
            };
            setOptional(required_ids, required);
            return ZZ_ERR_SPACE_LEFT;
        }
        return mapEncodeError(err);
    };
    switch (outcome) {
        .ok => |written_ids| {
            setOptional(out_len, written_ids);
            return ZZ_OK;
        },
        .space_left => |required| {
            setOptional(required_ids, required);
            return ZZ_ERR_SPACE_LEFT;
        },
    }
}

pub export fn zztok_encode_batch(
    worker: ?*WorkerHandle,
    texts: ?[*]const worker_module.BatchText,
    text_count: usize,
    out_ids: ?[*]u32,
    out_cap: usize,
    out_len: ?*usize,
    required_ids: ?*usize,
) c_int {
    return encodeBatchImpl(
        false,
        worker,
        texts,
        text_count,
        out_ids,
        out_cap,
        out_len,
        required_ids,
    );
}

/// Every descriptor must borrow valid UTF-8 for the duration of this call.
pub export fn zztok_encode_batch_valid_utf8(
    worker: ?*WorkerHandle,
    texts: ?[*]const worker_module.BatchText,
    text_count: usize,
    out_ids: ?[*]u32,
    out_cap: usize,
    out_len: ?*usize,
    required_ids: ?*usize,
) c_int {
    return encodeBatchImpl(
        true,
        worker,
        texts,
        text_count,
        out_ids,
        out_cap,
        out_len,
        required_ids,
    );
}

fn encodeBatchImpl(
    comptime trusted_utf8: bool,
    worker: ?*WorkerHandle,
    texts: ?[*]const worker_module.BatchText,
    text_count: usize,
    out_ids: ?[*]u32,
    out_cap: usize,
    out_len: ?*usize,
    required_ids: ?*usize,
) c_int {
    clearBufferMetadata(out_len, required_ids);
    const handle = worker orelse return ZZ_ERR_INVALID_ARG;
    if (!validBufferLength(text_count, @sizeOf(worker_module.BatchText))) {
        return ZZ_ERR_INVALID_ARG;
    }
    const batch = if (texts) |input|
        input[0..text_count]
    else if (text_count == 0)
        &empty_batch_texts
    else
        return ZZ_ERR_INVALID_ARG;
    const target = idsOutput(out_ids, out_cap) orelse return ZZ_ERR_INVALID_ARG;
    for (batch) |text| {
        if (comptime trusted_utf8) {
            _ = bytesInput(text.bytes, text.len) orelse return ZZ_ERR_INVALID_ARG;
        } else {
            const source = bytesInput(text.bytes, text.len) orelse return ZZ_ERR_INVALID_ARG;
            if (!std.unicode.utf8ValidateSlice(source)) return ZZ_ERR_INVALID_ARG;
        }
    }

    const outcome = (if (comptime trusted_utf8)
        engine_module.encodeBatchSliceValidUtf8(&handle.engine, batch, target)
    else
        engine_module.encodeBatchSlice(&handle.engine, batch, target)) catch |err| {
        return mapEncodeError(err);
    };
    switch (outcome) {
        .ok => |written_ids| {
            setOptional(out_len, written_ids);
            return ZZ_OK;
        },
        .space_left => |required| {
            setOptional(required_ids, required);
            return ZZ_ERR_SPACE_LEFT;
        },
    }
}

pub export fn zztok_encode_count(
    worker: ?*WorkerHandle,
    text: ?[*]const u8,
    text_len: usize,
    out_count: ?*usize,
) c_int {
    const output = out_count orelse return ZZ_ERR_INVALID_ARG;
    output.* = 0;
    const handle = worker orelse return ZZ_ERR_INVALID_ARG;
    const source = bytesInput(text, text_len) orelse return ZZ_ERR_INVALID_ARG;
    if (!std.unicode.utf8ValidateSlice(source)) return ZZ_ERR_INVALID_ARG;

    output.* = engine_module.count(&handle.engine, source) catch |err| {
        output.* = 0;
        return mapEncodeError(err);
    };
    return ZZ_OK;
}

pub export fn zztok_decode(
    worker: ?*WorkerHandle,
    ids: ?[*]const u32,
    id_count: usize,
    out_bytes: ?[*]u8,
    out_cap: usize,
    out_len: ?*usize,
    required_bytes: ?*usize,
) c_int {
    clearBufferMetadata(out_len, required_bytes);
    const handle = worker orelse return ZZ_ERR_INVALID_ARG;
    const source = idsInput(ids, id_count) orelse return ZZ_ERR_INVALID_ARG;
    const target = bytesOutput(out_bytes, out_cap) orelse return ZZ_ERR_INVALID_ARG;

    const outcome = engine_module.decodeSlice(&handle.engine, source, target) catch |err| {
        return mapDecodeError(err);
    };
    switch (outcome) {
        .ok => |written_bytes| {
            setOptional(out_len, written_bytes);
            return ZZ_OK;
        },
        .space_left => |required| {
            setOptional(required_bytes, required);
            return ZZ_ERR_SPACE_LEFT;
        },
    }
}

fn bytesInput(pointer: ?[*]const u8, length: usize) ?[]const u8 {
    if (!validBufferLength(length, @sizeOf(u8))) return null;
    if (pointer) |bytes| return bytes[0..length];
    if (length == 0) return &empty_bytes;
    return null;
}

fn idsInput(pointer: ?[*]const u32, length: usize) ?[]const u32 {
    if (!validBufferLength(length, @sizeOf(u32))) return null;
    if (pointer) |ids| return ids[0..length];
    if (length == 0) return &empty_ids;
    return null;
}

fn idsOutput(pointer: ?[*]u32, capacity: usize) ?[]u32 {
    if (!validBufferLength(capacity, @sizeOf(u32))) return null;
    if (pointer) |ids| return ids[0..capacity];
    if (capacity == 0) return &empty_output_ids;
    return null;
}

fn bytesOutput(pointer: ?[*]u8, capacity: usize) ?[]u8 {
    if (!validBufferLength(capacity, @sizeOf(u8))) return null;
    if (pointer) |bytes| return bytes[0..capacity];
    if (capacity == 0) return &empty_output_bytes;
    return null;
}

fn validBufferLength(length: usize, element_bytes: usize) bool {
    const product = @mulWithOverflow(length, element_bytes);
    return product[1] == 0;
}

fn clearBufferMetadata(out_len: ?*usize, required: ?*usize) void {
    setOptional(out_len, 0);
    setOptional(required, 0);
}

fn setOptional(pointer: ?*usize, value: usize) void {
    if (pointer) |output| output.* = value;
}

fn mapCompileError(err: anyerror) c_int {
    return switch (err) {
        error.OutOfMemory => ZZ_ERR_NOMEM,
        error.UnsupportedPipeline, error.UnsupportedGrammar => ZZ_ERR_UNSUPPORTED_MODEL,
        error.InvalidJson,
        error.DuplicateEntry,
        error.InvalidVocab,
        error.InvalidMerges,
        error.InvalidAdded,
        => ZZ_ERR_BAD_IMAGE,
        else => ZZ_ERR_BAD_IMAGE,
    };
}

fn mapFileReadError(err: anyerror) c_int {
    return switch (err) {
        error.OutOfMemory => ZZ_ERR_NOMEM,
        else => ZZ_ERR_IO,
    };
}

fn mapWorkerInitError(err: anyerror) c_int {
    return switch (err) {
        error.OutOfMemory => ZZ_ERR_NOMEM,
        error.Unsupported => ZZ_ERR_INVALID_ARG,
        else => ZZ_ERR_INVALID_ARG,
    };
}

fn mapEncodeError(err: anyerror) c_int {
    return switch (err) {
        error.OutOfMemory => ZZ_ERR_NOMEM,
        error.SpaceLeft => ZZ_ERR_SPACE_LEFT,
        error.InvalidUtf8 => ZZ_ERR_INVALID_ARG,
        error.Unsupported => ZZ_ERR_UNSUPPORTED_MODEL,
        else => ZZ_ERR_INVALID_ARG,
    };
}

fn mapDecodeError(err: anyerror) c_int {
    return switch (err) {
        error.InvalidId => ZZ_ERR_INVALID_ID,
        error.Overflow, error.OutOfMemory => ZZ_ERR_NOMEM,
        else => ZZ_ERR_BAD_IMAGE,
    };
}

test "ABI rejects null handles without touching metadata outputs" {
    // The C boundary must fail with statuses rather than dereferencing optional
    // handles; output metadata is deterministically cleared on every such path.
    var out_len: usize = 99;
    var required: usize = 99;
    try std.testing.expectEqual(
        ZZ_ERR_INVALID_ARG,
        zztok_encode(null, null, 0, null, 0, &out_len, &required),
    );
    try std.testing.expectEqual(@as(usize, 0), out_len);
    try std.testing.expectEqual(@as(usize, 0), required);

    out_len = 99;
    required = 99;
    try std.testing.expectEqual(
        ZZ_ERR_INVALID_ARG,
        zztok_encode_valid_utf8(null, null, 0, null, 0, &out_len, &required),
    );
    try std.testing.expectEqual(@as(usize, 0), out_len);
    try std.testing.expectEqual(@as(usize, 0), required);

    out_len = 99;
    required = 99;
    try std.testing.expectEqual(
        ZZ_ERR_INVALID_ARG,
        zztok_decode(null, null, 0, null, 0, &out_len, &required),
    );
    try std.testing.expectEqual(@as(usize, 0), out_len);
    try std.testing.expectEqual(@as(usize, 0), required);

    var count: usize = 99;
    try std.testing.expectEqual(
        ZZ_ERR_INVALID_ARG,
        zztok_encode_count(null, null, 0, &count),
    );
    try std.testing.expectEqual(@as(usize, 0), count);
    try std.testing.expectEqual(
        ZZ_ERR_INVALID_ARG,
        zztok_worker_set_threads(null, 2),
    );
    out_len = 99;
    required = 99;
    try std.testing.expectEqual(
        ZZ_ERR_INVALID_ARG,
        zztok_encode_batch(null, null, 0, null, 0, &out_len, &required),
    );
    try std.testing.expectEqual(@as(usize, 0), out_len);
    try std.testing.expectEqual(@as(usize, 0), required);

    out_len = 99;
    required = 99;
    try std.testing.expectEqual(
        ZZ_ERR_INVALID_ARG,
        zztok_encode_batch_valid_utf8(null, null, 0, null, 0, &out_len, &required),
    );
    try std.testing.expectEqual(@as(usize, 0), out_len);
    try std.testing.expectEqual(@as(usize, 0), required);
}

test "ABI maps decode ids capacity UTF-8 and backend failures" {
    // A minimal model view isolates status mapping from model construction. The
    // decode calls never touch worker scratch, and invalid UTF-8 is rejected
    // before encode can dereference the otherwise uninitialized worker.
    const vocab = [_]u8{'A'};
    const offsets = [_]u32{ 0, 1 };
    var model: Model = undefined;
    model.vocab_strings = &vocab;
    model.vocab_offsets = &offsets;
    model.vocab_len = 1;
    model.inline_vocab = null;
    model.added_by_id = &.{};
    model.added_len = 0;
    var worker: Worker = undefined;
    worker.model = &model;
    worker.lifecycle_mutex = .init;
    // Ceiling zero selects the original fallback paths, which is exactly
    // what this status-mapping test pins.
    worker.decode_scratch = decode_pipeline.Scratch.init(std.testing.allocator, 0);
    var worker_handle = WorkerHandle{ .engine = .{ .bpe_byte_level = .{
        .model = &model,
        .worker = &worker,
    } } };
    const model_handle = ModelHandle{ .engine = .{ .bpe_byte_level = .{
        .model = &model,
        .worker = &worker,
    } } };

    var output_byte: u8 = 0xa5;
    var out_len: usize = 99;
    var required: usize = 99;
    const invalid_id = [_]u32{1};
    try std.testing.expectEqual(
        ZZ_ERR_INVALID_ID,
        zztok_decode(
            &worker_handle,
            &invalid_id,
            1,
            @ptrCast(&output_byte),
            1,
            &out_len,
            &required,
        ),
    );
    try std.testing.expectEqual(@as(u8, 0xa5), output_byte);
    try std.testing.expectEqual(@as(usize, 0), out_len);
    try std.testing.expectEqual(@as(usize, 0), required);

    const valid_id = [_]u32{0};
    try std.testing.expectEqual(
        ZZ_ERR_SPACE_LEFT,
        zztok_decode(&worker_handle, &valid_id, 1, null, 0, &out_len, &required),
    );
    try std.testing.expectEqual(@as(usize, 0), out_len);
    try std.testing.expectEqual(@as(usize, 1), required);

    const invalid_utf8 = [_]u8{0xff};
    try std.testing.expectEqual(
        ZZ_ERR_INVALID_ARG,
        zztok_encode(
            &worker_handle,
            &invalid_utf8,
            1,
            null,
            0,
            &out_len,
            &required,
        ),
    );
    var new_worker: ?*WorkerHandle = null;
    try std.testing.expectEqual(
        ZZ_ERR_INVALID_ARG,
        zztok_worker_new(&model_handle, .{
            .cache_capacity = 0,
            .backend = ZZTOK_BACKEND_NEON,
        }, &new_worker),
    );
    try std.testing.expectEqual(@as(?*WorkerHandle, null), new_worker);
}

test "ABI BPE model owns no cache and workers encode independently" {
    // This mirrors the C smoke path through the new Engine-backed handles.
    const source = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "models/qwen35-4b/tokenizer.json",
        std.testing.allocator,
        .limited(32 * 1024 * 1024),
    );
    defer std.testing.allocator.free(source);
    var model: ?*ModelHandle = null;
    try std.testing.expectEqual(
        ZZ_OK,
        zztok_model_from_json(source.ptr, source.len, &model),
    );
    defer zztok_model_destroy(model);
    switch (model.?.engine) {
        .bpe_byte_level => |bpe| try std.testing.expect(bpe.worker.cache == null),
        else => return error.WrongFamily,
    }

    var worker: ?*WorkerHandle = null;
    try std.testing.expectEqual(ZZ_OK, zztok_worker_new(model, .{
        .cache_capacity = 0,
        .backend = ZZTOK_BACKEND_SCALAR,
    }, &worker));
    defer zztok_worker_destroy(worker);
    var ids: [1]u32 = undefined;
    var out_len: usize = 0;
    var required: usize = 0;
    try std.testing.expectEqual(ZZ_ERR_INVALID_ARG, zztok_encode_valid_utf8(
        worker,
        null,
        1,
        null,
        0,
        &out_len,
        &required,
    ));
    const null_text_batch = [_]worker_module.BatchText{
        .{ .bytes = null, .len = 1 },
    };
    try std.testing.expectEqual(ZZ_ERR_INVALID_ARG, zztok_encode_batch_valid_utf8(
        worker,
        &null_text_batch,
        null_text_batch.len,
        null,
        0,
        &out_len,
        &required,
    ));
    try std.testing.expectEqual(ZZ_OK, zztok_encode(
        worker,
        "hello",
        5,
        &ids,
        ids.len,
        &out_len,
        &required,
    ));
    try std.testing.expectEqual(@as(u32, 14556), ids[0]);
    var decoded: [5]u8 = undefined;
    try std.testing.expectEqual(ZZ_OK, zztok_decode(
        worker,
        &ids,
        ids.len,
        &decoded,
        decoded.len,
        &out_len,
        &required,
    ));
    try std.testing.expectEqualStrings("hello", &decoded);

    try std.testing.expectEqual(ZZ_ERR_INVALID_ARG, zztok_worker_set_threads(worker, 0));
    try std.testing.expectEqual(
        ZZ_ERR_INVALID_ARG,
        zztok_worker_set_threads(worker, worker_module.thread_count_max + 1),
    );
    const long_chunk = "abc abc can't you're 12345\r\n  <|im_start|>xyz!?";
    var long_text: [32 * 1024]u8 = undefined;
    for (&long_text, 0..) |*byte, index| byte.* = long_chunk[index % long_chunk.len];
    var expected_long: std.ArrayList(u32) = .empty;
    defer expected_long.deinit(std.testing.allocator);
    var actual_long: std.ArrayList(u32) = .empty;
    defer actual_long.deinit(std.testing.allocator);
    var expected_batch: std.ArrayList(u32) = .empty;
    defer expected_batch.deinit(std.testing.allocator);
    var actual_batch: std.ArrayList(u32) = .empty;
    defer actual_batch.deinit(std.testing.allocator);
    const unicode_text = "héllo 世界 👋 e\u{301}";
    const real_batch = [_]worker_module.BatchText{
        .{ .bytes = "hello".ptr, .len = 5 },
        .{ .bytes = "".ptr, .len = 0 },
        .{ .bytes = &long_text, .len = long_text.len },
        .{ .bytes = unicode_text.ptr, .len = unicode_text.len },
    };
    const invalid_utf8 = [_]u8{0xff};
    const invalid_batch = [_]worker_module.BatchText{
        .{ .bytes = "hello".ptr, .len = 5 },
        .{ .bytes = &invalid_utf8, .len = invalid_utf8.len },
        .{ .bytes = &long_text, .len = long_text.len },
    };
    for ([_]usize{ 1, 2, 4, 8 }) |thread_count| {
        try std.testing.expectEqual(
            ZZ_OK,
            zztok_worker_set_threads(worker, thread_count),
        );
        switch (worker.?.engine) {
            .bpe_byte_level => |bpe| {
                if (bpe.worker.parallel_state) |state| state.min_bytes = 0;
            },
            else => return error.WrongFamily,
        }
        try std.testing.expectEqual(ZZ_ERR_SPACE_LEFT, zztok_encode(
            worker,
            "hello",
            5,
            null,
            0,
            &out_len,
            &required,
        ));
        try std.testing.expectEqual(@as(usize, 0), out_len);
        try std.testing.expectEqual(@as(usize, 1), required);
        try std.testing.expectEqual(ZZ_ERR_SPACE_LEFT, zztok_encode_valid_utf8(
            worker,
            "hello",
            5,
            null,
            0,
            &out_len,
            &required,
        ));
        try std.testing.expectEqual(@as(usize, 0), out_len);
        try std.testing.expectEqual(@as(usize, 1), required);
        ids[0] = 0xdeadbeef;
        try std.testing.expectEqual(ZZ_OK, zztok_encode(
            worker,
            "hello",
            5,
            &ids,
            ids.len,
            &out_len,
            &required,
        ));
        try std.testing.expectEqual(@as(usize, 1), out_len);
        try std.testing.expectEqual(@as(u32, 14556), ids[0]);

        var long_count: usize = 0;
        try std.testing.expectEqual(ZZ_OK, zztok_encode_count(
            worker,
            &long_text,
            long_text.len,
            &long_count,
        ));
        try actual_long.resize(std.testing.allocator, long_count);
        try std.testing.expectEqual(ZZ_OK, zztok_encode(
            worker,
            &long_text,
            long_text.len,
            actual_long.items.ptr,
            actual_long.items.len,
            &out_len,
            &required,
        ));
        try std.testing.expectEqual(long_count, out_len);
        if (thread_count == 1) {
            try expected_long.appendSlice(std.testing.allocator, actual_long.items);
        } else {
            try std.testing.expectEqualSlices(u32, expected_long.items, actual_long.items);
        }

        // Trusted and checked entry points must produce identical complete ID
        // streams for ASCII and Unicode at every threading width.
        @memset(actual_long.items, 0xdeadbeef);
        try std.testing.expectEqual(ZZ_OK, zztok_encode_valid_utf8(
            worker,
            &long_text,
            long_text.len,
            actual_long.items.ptr,
            actual_long.items.len,
            &out_len,
            &required,
        ));
        try std.testing.expectEqual(long_count, out_len);
        try std.testing.expectEqualSlices(u32, expected_long.items, actual_long.items);

        var unicode_count: usize = 0;
        try std.testing.expectEqual(ZZ_OK, zztok_encode_count(
            worker,
            unicode_text,
            unicode_text.len,
            &unicode_count,
        ));
        try actual_long.resize(std.testing.allocator, unicode_count);
        try std.testing.expectEqual(ZZ_OK, zztok_encode(
            worker,
            unicode_text,
            unicode_text.len,
            actual_long.items.ptr,
            actual_long.items.len,
            &out_len,
            &required,
        ));
        try actual_batch.resize(std.testing.allocator, unicode_count);
        try std.testing.expectEqual(ZZ_OK, zztok_encode_valid_utf8(
            worker,
            unicode_text,
            unicode_text.len,
            actual_batch.items.ptr,
            actual_batch.items.len,
            &out_len,
            &required,
        ));
        try std.testing.expectEqual(unicode_count, out_len);
        try std.testing.expectEqualSlices(u32, actual_long.items, actual_batch.items);

        expected_batch.clearRetainingCapacity();
        try expected_batch.append(std.testing.allocator, 14556);
        try expected_batch.appendSlice(std.testing.allocator, expected_long.items);
        try expected_batch.appendSlice(std.testing.allocator, actual_long.items);
        try std.testing.expectEqual(ZZ_ERR_SPACE_LEFT, zztok_encode_batch(
            worker,
            &real_batch,
            real_batch.len,
            null,
            0,
            &out_len,
            &required,
        ));
        try std.testing.expectEqual(@as(usize, 0), out_len);
        try std.testing.expectEqual(expected_batch.items.len, required);
        try std.testing.expectEqual(ZZ_ERR_SPACE_LEFT, zztok_encode_batch_valid_utf8(
            worker,
            &real_batch,
            real_batch.len,
            null,
            0,
            &out_len,
            &required,
        ));
        try std.testing.expectEqual(@as(usize, 0), out_len);
        try std.testing.expectEqual(expected_batch.items.len, required);
        try actual_batch.resize(std.testing.allocator, required);
        @memset(actual_batch.items, 0xdeadbeef);
        try std.testing.expectEqual(ZZ_OK, zztok_encode_batch(
            worker,
            &real_batch,
            real_batch.len,
            actual_batch.items.ptr,
            actual_batch.items.len,
            &out_len,
            &required,
        ));
        try std.testing.expectEqual(expected_batch.items.len, out_len);
        try std.testing.expectEqualSlices(u32, expected_batch.items, actual_batch.items);

        try actual_long.resize(std.testing.allocator, expected_batch.items.len);
        @memset(actual_long.items, 0xdeadbeef);
        try std.testing.expectEqual(ZZ_OK, zztok_encode_batch_valid_utf8(
            worker,
            &real_batch,
            real_batch.len,
            actual_long.items.ptr,
            actual_long.items.len,
            &out_len,
            &required,
        ));
        try std.testing.expectEqual(expected_batch.items.len, out_len);
        try std.testing.expectEqualSlices(u32, expected_batch.items, actual_long.items);

        out_len = 99;
        required = 99;
        try std.testing.expectEqual(ZZ_OK, zztok_encode_batch(
            worker,
            null,
            0,
            null,
            0,
            &out_len,
            &required,
        ));
        try std.testing.expectEqual(@as(usize, 0), out_len);
        try std.testing.expectEqual(@as(usize, 0), required);
        try std.testing.expectEqual(ZZ_OK, zztok_encode_batch_valid_utf8(
            worker,
            null,
            0,
            null,
            0,
            &out_len,
            &required,
        ));
        try std.testing.expectEqual(@as(usize, 0), out_len);
        try std.testing.expectEqual(@as(usize, 0), required);
        var invalid_output: [1]u32 = .{0xdeadbeef};
        try std.testing.expectEqual(ZZ_ERR_INVALID_ARG, zztok_encode(
            worker,
            &invalid_utf8,
            invalid_utf8.len,
            &invalid_output,
            invalid_output.len,
            &out_len,
            &required,
        ));
        try std.testing.expectEqual(@as(u32, 0xdeadbeef), invalid_output[0]);
        try std.testing.expectEqual(@as(usize, 0), out_len);
        try std.testing.expectEqual(@as(usize, 0), required);
        try std.testing.expectEqual(ZZ_ERR_INVALID_ARG, zztok_encode_batch(
            worker,
            &invalid_batch,
            invalid_batch.len,
            &invalid_output,
            invalid_output.len,
            &out_len,
            &required,
        ));
        try std.testing.expectEqual(@as(u32, 0xdeadbeef), invalid_output[0]);
        try std.testing.expectEqual(@as(usize, 0), out_len);
        try std.testing.expectEqual(@as(usize, 0), required);
        zztok_worker_reset(worker);
    }
}

test "ABI workerless families honor encode count decode and capacity" {
    // One model enters through JSON bytes and the other through from_file.
    // Both prove cache options are harmless no-ops outside the BPE family.
    const cases = [_]struct {
        path: [:0]const u8,
        from_file: bool,
        vocab_len: usize,
        added_len: usize,
        expected_id: u32,
    }{
        .{
            .path = "vendor/tokbench/data/models/bert-base-uncased/tokenizer.json",
            .from_file = false,
            .vocab_len = 30522,
            .added_len = 5,
            .expected_id = 7592,
        },
        .{
            .path = "vendor/tokbench/data/models/t5-base/tokenizer.json",
            .from_file = true,
            .vocab_len = 32100,
            .added_len = 103,
            .expected_id = 21820,
        },
    };
    for (cases) |case| {
        var model: ?*ModelHandle = null;
        if (case.from_file) {
            try std.testing.expectEqual(ZZ_OK, zztok_model_from_file(case.path, &model));
        } else {
            const source = try std.Io.Dir.cwd().readFileAlloc(
                std.testing.io,
                case.path,
                std.testing.allocator,
                .limited(2 * 1024 * 1024),
            );
            defer std.testing.allocator.free(source);
            try std.testing.expectEqual(
                ZZ_OK,
                zztok_model_from_json(source.ptr, source.len, &model),
            );
        }
        defer zztok_model_destroy(model);
        try std.testing.expectEqual(case.vocab_len, zztok_vocab_len(model));
        try std.testing.expectEqual(case.added_len, zztok_added_len(model));

        var worker: ?*WorkerHandle = null;
        try std.testing.expectEqual(ZZ_OK, zztok_worker_new(model, .{
            .cache_capacity = 64,
            .backend = ZZTOK_BACKEND_SCALAR,
        }, &worker));
        defer zztok_worker_destroy(worker);

        var out_len: usize = 99;
        var required: usize = 0;
        try std.testing.expectEqual(ZZ_ERR_SPACE_LEFT, zztok_encode(
            worker,
            "hello",
            5,
            null,
            0,
            &out_len,
            &required,
        ));
        try std.testing.expectEqual(@as(usize, 1), required);
        var ids: [1]u32 = undefined;
        try std.testing.expectEqual(ZZ_OK, zztok_encode(
            worker,
            "hello",
            5,
            &ids,
            ids.len,
            &out_len,
            &required,
        ));
        try std.testing.expectEqual(@as(usize, 1), out_len);
        try std.testing.expectEqual(case.expected_id, ids[0]);
        ids[0] = 0xdeadbeef;
        try std.testing.expectEqual(ZZ_OK, zztok_encode_valid_utf8(
            worker,
            "hello",
            5,
            &ids,
            ids.len,
            &out_len,
            &required,
        ));
        try std.testing.expectEqual(@as(usize, 1), out_len);
        try std.testing.expectEqual(case.expected_id, ids[0]);
        var count: usize = 0;
        try std.testing.expectEqual(ZZ_OK, zztok_encode_count(worker, "hello", 5, &count));
        try std.testing.expectEqual(@as(usize, 1), count);

        try std.testing.expectEqual(ZZ_ERR_SPACE_LEFT, zztok_decode(
            worker,
            &ids,
            ids.len,
            null,
            0,
            &out_len,
            &required,
        ));
        try std.testing.expectEqual(@as(usize, 5), required);
        var decoded: [5]u8 = undefined;
        try std.testing.expectEqual(ZZ_OK, zztok_decode(
            worker,
            &ids,
            ids.len,
            &decoded,
            decoded.len,
            &out_len,
            &required,
        ));
        try std.testing.expectEqualStrings("hello", &decoded);

        const invalid_id = [_]u32{@intCast(case.vocab_len)};
        decoded = @splat(0xa5);
        try std.testing.expectEqual(ZZ_ERR_INVALID_ID, zztok_decode(
            worker,
            &invalid_id,
            invalid_id.len,
            &decoded,
            decoded.len,
            &out_len,
            &required,
        ));
        try std.testing.expectEqualSlices(u8, &@as([5]u8, @splat(0xa5)), &decoded);
        zztok_worker_reset(worker);
    }
}

test "ABI validates constructor arguments and accepts null destructors" {
    // Missing outputs and unavailable backend selections are caller errors. Null
    // destruction/reset are harmless to match ordinary C ownership conventions.
    var model: ?*ModelHandle = null;
    try std.testing.expectEqual(
        ZZ_ERR_INVALID_ARG,
        zztok_model_from_json(null, 0, null),
    );
    try std.testing.expectEqual(
        ZZ_ERR_INVALID_ARG,
        zztok_model_from_json(null, 1, &model),
    );
    try std.testing.expectEqual(@as(?*ModelHandle, null), model);
    var worker: ?*WorkerHandle = null;
    try std.testing.expectEqual(
        ZZ_ERR_INVALID_ARG,
        zztok_worker_new(null, .{
            .cache_capacity = 0,
            .backend = ZZTOK_BACKEND_SCALAR,
        }, &worker),
    );
    try std.testing.expectEqual(@as(?*WorkerHandle, null), worker);
    try std.testing.expectEqual(
        ZZ_ERR_INVALID_ARG,
        zztok_worker_new(null, .{
            .cache_capacity = 0,
            .backend = ZZTOK_BACKEND_SCALAR,
        }, null),
    );
    zztok_model_destroy(null);
    zztok_worker_destroy(null);
    zztok_worker_reset(null);
}
