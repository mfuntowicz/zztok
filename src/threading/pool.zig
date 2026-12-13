const std = @import("std");
const builtin = @import("builtin");

const PthreadCreate = *const fn (
    *std.c.pthread_t,
    ?*const std.c.pthread_attr_t,
    *const fn (?*anyopaque) callconv(.c) ?*anyopaque,
    ?*anyopaque,
) callconv(.c) std.c.E;
const PthreadJoin = *const fn (
    std.c.pthread_t,
    ?*?*anyopaque,
) callconv(.c) std.c.E;

// A Zig module embedded through the C ABI does not run Zig's executable TLS
// startup, so its raw clone path has no initialized TLS descriptor. Weak host
// pthread symbols handle that case without adding a libc link requirement to
// freestanding Zig tests, which retain the standard library spawn fallback.
const host_pthread_create: ?PthreadCreate = if (builtin.os.tag == .linux)
    @extern(PthreadCreate, .{ .name = "pthread_create", .linkage = .weak })
else
    null;
const host_pthread_join: ?PthreadJoin = if (builtin.os.tag == .linux)
    @extern(PthreadJoin, .{ .name = "pthread_join", .linkage = .weak })
else
    null;

const ThreadHandle = union(enum) {
    zig: std.Thread,
    host: std.c.pthread_t,
};

/// A persistent, caller-participating pool. The coordinator is lane zero and
/// spawned threads own lanes one through thread_count - 1. Jobs are claimed
/// under one mutex; results stay in job- and lane-owned storage.
pub const Pool = struct {
    allocator: std.mem.Allocator,
    threads: []ThreadHandle,
    contexts: []WorkerContext,
    mutex: std.Io.Mutex,
    work_condition: std.Io.Condition,
    done_condition: std.Io.Condition,
    generation: u64,
    next_job: usize,
    job_count: usize,
    remaining: usize,
    callback_context: ?*anyopaque,
    callback: ?Callback,
    active: bool,
    shutdown: bool,

    pub const empty: Pool = .{
        .allocator = undefined,
        .threads = &.{},
        .contexts = &.{},
        .mutex = .init,
        .work_condition = .init,
        .done_condition = .init,
        .generation = 0,
        .next_job = 0,
        .job_count = 0,
        .remaining = 0,
        .callback_context = null,
        .callback = null,
        .active = false,
        .shutdown = false,
    };

    pub const Callback = *const fn (
        context: *anyopaque,
        lane_index: usize,
        job_index: usize,
    ) void;

    const WorkerContext = struct {
        pool: *Pool,
        lane_index: usize,
    };

    pub fn init(
        self: *Pool,
        allocator: std.mem.Allocator,
        thread_count: usize,
    ) !void {
        return initImpl(self, allocator, thread_count, spawnThread);
    }

    fn initImpl(
        self: *Pool,
        allocator: std.mem.Allocator,
        thread_count: usize,
        comptime spawn_thread: anytype,
    ) !void {
        std.debug.assert(thread_count >= 2);
        std.debug.assert(self.threads.len == 0);
        std.debug.assert(self.contexts.len == 0);

        // A pool may be reinitialized only after its threads have joined. Reset
        // every lifecycle field so a prior shutdown can never leak into it.
        self.* = .empty;
        errdefer self.* = .empty;
        self.allocator = allocator;
        const spawned_count = thread_count - 1;
        self.threads = try allocator.alloc(ThreadHandle, spawned_count);
        errdefer allocator.free(self.threads);
        self.contexts = try allocator.alloc(WorkerContext, spawned_count);
        errdefer allocator.free(self.contexts);

        var initialized_count: usize = 0;
        errdefer {
            lock(&self.mutex);
            self.shutdown = true;
            self.work_condition.broadcast(io());
            unlock(&self.mutex);
            for (self.threads[0..initialized_count]) |thread| joinThread(thread);
        }
        for (self.contexts, 0..) |*context, index| {
            context.* = .{
                .pool = self,
                .lane_index = index + 1,
            };
            try spawn_thread(&self.threads[index], context);
            initialized_count += 1;
        }
    }

    pub fn deinit(self: *Pool) void {
        wait(self);
        lock(&self.mutex);
        std.debug.assert(!self.active);
        std.debug.assert(self.remaining == 0);
        self.shutdown = true;
        self.work_condition.broadcast(io());
        unlock(&self.mutex);

        for (self.threads) |thread| joinThread(thread);
        self.allocator.free(self.threads);
        self.allocator.free(self.contexts);
        self.* = .empty;
    }

    pub fn threadCount(self: *const Pool) usize {
        return self.threads.len + 1;
    }

    /// Publish one immutable job batch, run on every participating lane, and
    /// do not return until all result writes happen-before the coordinator.
    pub fn run(
        self: *Pool,
        callback_context: *anyopaque,
        job_count: usize,
        callback: Callback,
    ) void {
        std.debug.assert(job_count > 0);
        lock(&self.mutex);
        std.debug.assert(!self.active);
        std.debug.assert(!self.shutdown);
        std.debug.assert(self.remaining == 0);
        self.callback_context = callback_context;
        self.callback = callback;
        self.next_job = 0;
        self.job_count = job_count;
        self.remaining = job_count;
        self.active = true;
        self.generation +%= 1;
        self.work_condition.broadcast(io());
        unlock(&self.mutex);

        executeJobs(self, 0);

        lock(&self.mutex);
        while (self.remaining != 0) {
            self.done_condition.waitUncancelable(io(), &self.mutex);
        }
        self.active = false;
        self.callback_context = null;
        self.callback = null;
        unlock(&self.mutex);
    }

    /// Explicit job join for reset and backing-storage destruction. This is not
    /// a multi-waiter lifecycle barrier: Worker holds its lifecycle mutex over
    /// the surrounding assembly and publication before reset or destruction.
    pub fn wait(self: *Pool) void {
        lock(&self.mutex);
        while (self.remaining != 0) {
            self.done_condition.waitUncancelable(io(), &self.mutex);
        }
        unlock(&self.mutex);
    }

    fn spawnThread(thread: *ThreadHandle, context: *WorkerContext) !void {
        if (@intFromPtr(host_pthread_create) != 0 and
            @intFromPtr(host_pthread_join) != 0)
        {
            var handle: std.c.pthread_t = undefined;
            const status = host_pthread_create.?(
                &handle,
                null,
                workerMainEntry,
                context,
            );
            if (status == .SUCCESS) {
                thread.* = .{ .host = handle };
                return;
            }
            return switch (status) {
                .AGAIN => error.ThreadQuotaExceeded,
                .NOMEM => error.OutOfMemory,
                else => error.SystemResources,
            };
        }
        thread.* = .{ .zig = try std.Thread.spawn(.{}, workerMain, .{context}) };
    }

    fn joinThread(thread: ThreadHandle) void {
        switch (thread) {
            .zig => |handle| handle.join(),
            .host => |handle| {
                std.debug.assert(@intFromPtr(host_pthread_join) != 0);
                const status = host_pthread_join.?(handle, null);
                std.debug.assert(status == .SUCCESS);
            },
        }
    }

    fn workerMainEntry(raw_context: ?*anyopaque) callconv(.c) ?*anyopaque {
        const context: *WorkerContext = @ptrCast(@alignCast(raw_context.?));
        workerMain(context);
        return null;
    }

    fn workerMain(context: *WorkerContext) void {
        const self = context.pool;
        var observed_generation: u64 = 0;
        lock(&self.mutex);
        while (true) {
            while (self.generation == observed_generation and !self.shutdown) {
                self.work_condition.waitUncancelable(io(), &self.mutex);
            }
            if (self.shutdown) break;
            observed_generation = self.generation;
            unlock(&self.mutex);
            executeJobs(self, context.lane_index);
            lock(&self.mutex);
        }
        unlock(&self.mutex);
    }

    fn executeJobs(self: *Pool, lane_index: usize) void {
        lock(&self.mutex);
        while (true) {
            if (self.next_job == self.job_count) {
                unlock(&self.mutex);
                return;
            }
            std.debug.assert(self.next_job < self.job_count);
            const job_index = self.next_job;
            self.next_job += 1;
            const callback_context = self.callback_context.?;
            const callback = self.callback.?;
            unlock(&self.mutex);

            callback(callback_context, lane_index, job_index);

            // Retain this acquisition to claim the next job. Completion and
            // claiming therefore cost one lock rather than two per job.
            lock(&self.mutex);
            std.debug.assert(self.remaining > 0);
            self.remaining -= 1;
            if (self.remaining == 0) self.done_condition.signal(io());
        }
    }

    fn io() std.Io {
        // This executor label does not restrict synchronization to one thread:
        // the mutex and condition operations are atomic/futex based. They use
        // no executor-local or Zig-TLS state, including on host pthreads.
        return std.Io.Threaded.global_single_threaded.io();
    }

    fn lock(mutex: *std.Io.Mutex) void {
        std.Io.Threaded.mutexLockUncancelable(mutex);
    }

    fn unlock(mutex: *std.Io.Mutex) void {
        std.Io.Threaded.mutexUnlock(mutex);
    }
};

test "partial pool initialization joins spawned threads and permits retry" {
    // Failure after two successful spawns must join both threads and restore a
    // genuinely empty value, not merely leave dangling allocation slices.
    const Spawn = struct {
        fn failThird(thread: *ThreadHandle, context: *Pool.WorkerContext) !void {
            if (context.lane_index == 3) return error.ThreadQuotaExceeded;
            return Pool.spawnThread(thread, context);
        }
    };
    var pool: Pool = .empty;
    try std.testing.expectError(
        error.ThreadQuotaExceeded,
        pool.initImpl(std.testing.allocator, 4, Spawn.failThird),
    );
    try std.testing.expectEqual(@as(usize, 0), pool.threads.len);
    try std.testing.expectEqual(@as(usize, 0), pool.contexts.len);
    try std.testing.expect(!pool.shutdown);
    try std.testing.expect(!pool.active);
    try std.testing.expectEqual(@as(u64, 0), pool.generation);
    try std.testing.expectEqual(@as(usize, 0), pool.remaining);

    const Context = struct {
        values: [8]usize,

        fn encode(raw: *anyopaque, lane_index: usize, job_index: usize) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            std.debug.assert(lane_index < 4);
            self.values[job_index] = job_index + 11;
        }
    };
    var context: Context = .{ .values = @splat(0) };
    try pool.init(std.testing.allocator, 4);
    pool.run(@ptrCast(&context), context.values.len, Context.encode);
    pool.deinit();
    for (context.values, 0..) |value, index| {
        try std.testing.expectEqual(index + 11, value);
    }

    // Reinitialization after normal destruction exercises the same fresh-state
    // invariant as the failure path above.
    try pool.init(std.testing.allocator, 2);
    pool.deinit();
}

test "persistent pool stores every job result and shuts down repeatedly" {
    // Distinct jobs write disjoint ordered slots. Reusing one pool across
    // batches also checks generation wakeups and the coordinator join path.
    const Context = struct {
        values: [64]usize,

        fn encode(raw: *anyopaque, lane_index: usize, job_index: usize) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            std.debug.assert(lane_index < 4);
            self.values[job_index] = job_index * 3 + 7;
        }
    };

    for (0..3) |_| {
        var pool: Pool = .empty;
        try pool.init(std.testing.allocator, 4);
        defer pool.deinit();
        var context: Context = .{ .values = @splat(0) };
        for (0..3) |round| {
            const job_count = 17 + round * 19;
            pool.run(@ptrCast(&context), job_count, Context.encode);
            pool.wait();
            for (context.values[0..job_count], 0..) |value, index| {
                try std.testing.expectEqual(index * 3 + 7, value);
            }
        }
    }
}
