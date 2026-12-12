const std = @import("std");
const compiler = @import("compiler/compile.zig");
const decode = @import("decode/decode.zig");
const model_module = @import("model/model.zig");
const worker_module = @import("model/worker.zig");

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
    model: *Model,
};

const WorkerHandle = struct {
    worker: *Worker,
};

pub const WorkerOptionsC = extern struct {
    cache_capacity: u32,
    backend: u32,
};

const empty_bytes = [_]u8{};
const empty_ids = [_]u32{};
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

    const model = compiler.compileFromJson(allocator, source) catch |err| {
        return mapCompileError(err);
    };
    const handle = allocator.create(ModelHandle) catch {
        model.deinit();
        return ZZ_ERR_NOMEM;
    };
    handle.* = .{ .model = model };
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
        handle.model.deinit();
        allocator.destroy(handle);
    }
}

pub export fn zztok_vocab_len(model: ?*const ModelHandle) usize {
    const handle = model orelse return 0;
    return handle.model.vocab_len;
}

pub export fn zztok_added_len(model: ?*const ModelHandle) usize {
    const handle = model orelse return 0;
    return handle.model.added_len;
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

    const worker = allocator.create(Worker) catch return ZZ_ERR_NOMEM;
    worker.* = Worker.init(handle_model.model, .{
        .cache_capacity = options.cache_capacity,
        .backend = backend,
    }) catch |err| {
        allocator.destroy(worker);
        return mapWorkerInitError(err);
    };
    const handle = allocator.create(WorkerHandle) catch {
        worker.deinit();
        allocator.destroy(worker);
        return ZZ_ERR_NOMEM;
    };
    handle.* = .{ .worker = worker };
    output.* = handle;
    return ZZ_OK;
}

pub export fn zztok_worker_destroy(worker: ?*WorkerHandle) void {
    if (worker) |handle| {
        handle.worker.deinit();
        allocator.destroy(handle.worker);
        allocator.destroy(handle);
    }
}

pub export fn zztok_worker_reset(worker: ?*WorkerHandle) void {
    if (worker) |handle| handle.worker.reset();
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
    clearBufferMetadata(out_len, required_ids);
    const handle = worker orelse return ZZ_ERR_INVALID_ARG;
    const source = bytesInput(text, text_len) orelse return ZZ_ERR_INVALID_ARG;
    const target = idsOutput(out_ids, out_cap) orelse return ZZ_ERR_INVALID_ARG;
    if (!std.unicode.utf8ValidateSlice(source)) return ZZ_ERR_INVALID_ARG;

    const outcome = handle.worker.encodeSlice(source, target) catch |err| {
        if (err == error.SpaceLeft) {
            const required = handle.worker.count(source) catch |count_err| {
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

    output.* = handle.worker.count(source) catch |err| {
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

    const outcome = decode.decodeSlice(handle.worker.model, source, target) catch |err| {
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
    model.added_by_id = &.{};
    model.added_len = 0;
    const model_handle = ModelHandle{ .model = &model };
    var worker: Worker = undefined;
    worker.model = &model;
    var worker_handle = WorkerHandle{ .worker = &worker };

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
            &output_byte,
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
