//! Test-only Qwen model integration for the experimental N3 driver.

const std = @import("std");
const compiler = @import("../compiler/compile.zig");
const model_module = @import("../model/model.zig");
const worker_module = @import("../model/worker.zig");
const added = @import("../encode/added.zig");
const bpe = @import("../encode/bpe.zig");
const scanner = @import("../encode/scanner.zig");
const nfc = @import("nfc.zig");
const nfc_repair = @import("nfc_repair.zig");
const TestWorkspace = nfc_repair.Workspace(
    nfc_repair.FusedCandidate,
    nfc_repair.FusedAttention,
);

const TestEncoder = struct {
    model: *const model_module.Model,
    workspace: TestWorkspace,
    events: std.ArrayList(added.Event) = .empty,
    ids: std.ArrayList(u32) = .empty,
    bpe_scratch: bpe.Scratch = .{},

    fn init(
        model: *const model_module.Model,
        candidate: *const nfc_repair.FusedCandidate,
        attention: *const nfc_repair.FusedAttention,
    ) TestEncoder {
        return .{
            .model = model,
            .workspace = TestWorkspace.init(candidate, attention),
        };
    }

    fn deinit(self: *TestEncoder, allocator: std.mem.Allocator) void {
        self.bpe_scratch.deinit(allocator);
        self.ids.deinit(allocator);
        self.events.deinit(allocator);
        self.workspace.deinit(allocator);
    }

    fn encode(
        self: *TestEncoder,
        allocator: std.mem.Allocator,
        text: []const u8,
        mode: nfc_repair.Mode,
    ) ![]const u32 {
        return self.encodeOptions(allocator, text, mode, .{});
    }

    fn encodeOptions(
        self: *TestEncoder,
        allocator: std.mem.Allocator,
        text: []const u8,
        mode: nfc_repair.Mode,
        options: nfc_repair.Options,
    ) ![]const u32 {
        if (self.model.normalizer != .nfc) return error.Unsupported;
        if (self.model.grammar != .gpt2_split_byte_level) return error.Unsupported;
        self.ids.clearRetainingCapacity();
        errdefer self.ids.clearRetainingCapacity();
        try scanner.validateUtf8(text);
        self.events.clearRetainingCapacity();
        try added.scan(allocator, self.model.added, text, &self.events);
        var gap_start: usize = 0;
        for (self.events.items) |event| {
            if (event.start > gap_start) {
                try self.encodeGap(allocator, text[gap_start..event.start], mode, options);
            }
            try self.ids.append(allocator, event.id);
            gap_start = event.end;
        }
        if (gap_start < text.len) try self.encodeGap(allocator, text[gap_start..], mode, options);
        return self.ids.items;
    }

    fn encodeGap(
        self: *TestEncoder,
        allocator: std.mem.Allocator,
        gap: []const u8,
        mode: nfc_repair.Mode,
        options: nfc_repair.Options,
    ) !void {
        var gap_options = options;
        gap_options.input_validated = true;
        const result = try self.workspace.split(allocator, gap, mode, gap_options);

        // Every model test also checks normalized bytes and exact pre-token spans,
        // rather than allowing a coincidental ID match to hide an NFC error.
        var expected_bytes: std.ArrayList(u8) = .empty;
        defer expected_bytes.deinit(allocator);
        try nfc.nfc(allocator, gap, &expected_bytes);
        var expected_splits: std.ArrayList(scanner.Split) = .empty;
        defer expected_splits.deinit(allocator);
        try scanner.splitWithGrammar(allocator, expected_bytes.items, .qwen, &expected_splits);
        try std.testing.expectEqualStrings(expected_bytes.items, result.bytes);
        try std.testing.expectEqualSlices(scanner.Split, expected_splits.items, result.splits);

        for (result.splits) |range| {
            try bpe.encode(
                allocator,
                self.model,
                &self.bpe_scratch,
                result.bytes[range.start..range.end],
                &self.ids,
            );
        }
    }
};

fn compileModel(allocator: std.mem.Allocator) !*model_module.Model {
    const source = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "models/qwen35-4b/tokenizer.json",
        allocator,
        .limited(32 * 1024 * 1024),
    );
    defer allocator.free(source);
    return compiler.compileFromJson(allocator, source);
}

fn expectModelParity(
    allocator: std.mem.Allocator,
    worker: *worker_module.Worker,
    encoder: *TestEncoder,
    input: []const u8,
) !void {
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(allocator);
    try worker.encodeAppend(input, &expected);
    for ([_]nfc_repair.Mode{ .n3a, .n3b }) |mode| {
        const actual = try encoder.encode(allocator, input, mode);
        try std.testing.expectEqualSlices(u32, expected.items, actual);
    }

    // The frozen slice policy is atomic on one-short output. The custom N3 ID
    // list must have exactly the same required count as the production path.
    const exact = try allocator.alloc(u32, expected.items.len);
    defer allocator.free(exact);
    const exact_outcome = try worker.encodeSlice(input, exact);
    try std.testing.expectEqual(worker_module.Worker.SliceOutcome{ .ok = expected.items.len }, exact_outcome);
    try std.testing.expectEqualSlices(u32, expected.items, exact);
    if (expected.items.len != 0) {
        const short_ids = try allocator.alloc(u32, expected.items.len - 1);
        defer allocator.free(short_ids);
        @memset(short_ids, std.math.maxInt(u32));
        const short_outcome = try worker.encodeSlice(input, short_ids);
        try std.testing.expectEqual(
            worker_module.Worker.SliceOutcome{ .space_left = expected.items.len },
            short_outcome,
        );
        for (short_ids) |id| try std.testing.expectEqual(std.math.maxInt(u32), id);
    }
}

test "Qwen added-token joins, wrappers, IDs, and output buffer policy match" {
    const allocator = std.testing.allocator;
    const model = try compileModel(allocator);
    defer model.deinit();
    const candidate = nfc_repair.FusedCandidate.auto();
    const attention: nfc_repair.FusedAttention = .{};
    try attention.validate();
    var worker = try worker_module.Worker.init(model, .{ .cache_bytes = 4 * worker_module.cache_entry_bytes });
    defer worker.deinit();
    var encoder = TestEncoder.init(model, &candidate, &attention);
    defer encoder.deinit(allocator);

    const inputs = [_][]const u8{
        " e\u{0301} ",
        "don't e\u{0301}'re 'A\u{030A}'",
        " punctuation: x\u{0315}\u{0300}!? ",
        " digits 0123456789 e\u{0301} 9876543210",
        " \\alpha + \\beta = e\u{0301}; \\frac{A\u{030A}}{2}",
        " const s = \"e\u{0301}\"; // \u{4E2D}\u{6587}\u{1F600}",
        "<|im_start|>e\u{0301}<|im_end|>",
        "e<|im_end|>\u{0301}",
        "\u{0301}<|im_end|>e",
        "x<tool_call>y</tool_call>",
        "<|im_start|<|im_start|>",
        "prefix <|im_star and suffix",
        "<think>A\u{030A}</think><tool_response>x\u{0315}\u{0300}</tool_response>",
    };
    for (inputs) |input| try expectModelParity(allocator, &worker, &encoder, input);

    // Move complete and partial literals over every scanner block alignment.
    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(allocator);
    for (0..65) |prefix_len| {
        for ([_]bool{ false, true }) |complete| {
            input.clearRetainingCapacity();
            for (0..prefix_len) |_| try input.append(allocator, 'p');
            try input.appendSlice(allocator, if (complete) "<|im_start|>" else "<|im_star");
            try input.appendSlice(allocator, "e\u{0301}<tool_call>z");
            try expectModelParity(allocator, &worker, &encoder, input.items);
        }
        worker.reset();
    }

    // The fixture has only normalized=false added tokens. An NFC lookalike in
    // ordinary text must not alter literal matching or cross an added boundary.
    model.normalizer = .none;
    try std.testing.expectError(error.Unsupported, encoder.encode(allocator, "e\u{0301}", .n3b));
    model.normalizer = .nfc;
    worker.reset();
    try expectModelParity(allocator, &worker, &encoder, "e\u{0301}<|im_end|>");
}

test "Qwen failed joins never duplicate IDs after earlier repairs" {
    const allocator = std.testing.allocator;
    const model = try compileModel(allocator);
    defer model.deinit();
    const candidate = nfc_repair.FusedCandidate.auto();
    const attention: nfc_repair.FusedAttention = .{};
    try attention.validate();
    var worker = try worker_module.Worker.init(model, .{ .cache_bytes = 0 });
    defer worker.deinit();
    var encoder = TestEncoder.init(model, &candidate, &attention);
    defer encoder.deinit(allocator);
    const input = "e\u{0301} + 12345 + abc + x\u{0315}\u{0300} + 67890 + def + " ++
        "\u{0344} + 24680 + ghi + \u{212B} + 13579 + jkl + A\u{030A} done";
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(allocator);
    try worker.encodeAppend(input, &expected);
    for (0..4) |_| {
        const actual = try encoder.encodeOptions(allocator, input, .n3b, .{
            .join_failure_after = 1,
        });
        try std.testing.expectEqualSlices(u32, expected.items, actual);
        try std.testing.expectEqual(@as(usize, 1), encoder.workspace.stats.scanner_fallbacks);
        worker.reset();
    }
}

test "reserve exhaustion rolls back and subsequent N3 encode is deterministic" {
    const allocator = std.testing.allocator;
    const model = try compileModel(allocator);
    defer model.deinit();
    const candidate = nfc_repair.FusedCandidate.auto();
    const attention: nfc_repair.FusedAttention = .{};
    try attention.validate();
    var encoder = TestEncoder.init(model, &candidate, &attention);
    defer encoder.deinit(allocator);
    const input = "prefix e\u{0301} middle \u{0344} suffix";
    const expected = try encoder.encode(allocator, input, .n3b);
    const expected_copy = try allocator.dupe(u32, expected);
    defer allocator.free(expected_copy);

    var failing = std.testing.FailingAllocator.init(allocator, .{ .fail_index = 0 });
    try std.testing.expectError(
        error.OutOfMemory,
        encoder.encode(failing.allocator(), input, .n3b),
    );
    try std.testing.expectEqual(@as(usize, 0), encoder.ids.items.len);
    const recovered = try encoder.encode(allocator, input, .n3b);
    try std.testing.expectEqualSlices(u32, expected_copy, recovered);
}

const ThreadJob = struct {
    model: *const model_module.Model,
    candidate: *const nfc_repair.FusedCandidate,
    attention: *const nfc_repair.FusedAttention,
    input: []const u8,
    mode: nfc_repair.Mode,
    ids: []u32 = &.{},
    failure: ?anyerror = null,
};

fn runThreadJob(job: *ThreadJob) void {
    const allocator = std.heap.page_allocator;
    var encoder = TestEncoder.init(job.model, job.candidate, job.attention);
    defer encoder.deinit(allocator);
    const ids = encoder.encode(allocator, job.input, job.mode) catch |err| {
        job.failure = err;
        return;
    };
    job.ids = allocator.dupe(u32, ids) catch |err| {
        job.failure = err;
        return;
    };
}

test "concurrent N3 workers sharing one immutable model are deterministic" {
    const allocator = std.testing.allocator;
    const model = try compileModel(allocator);
    defer model.deinit();
    const candidate = nfc_repair.FusedCandidate.auto();
    const attention: nfc_repair.FusedAttention = .{};
    try attention.validate();
    var reference = TestEncoder.init(model, &candidate, &attention);
    defer reference.deinit(allocator);
    const first_input = "e\u{0301}<|im_start|>x\u{0315}\u{0300}";
    const second_input = "clean \u{2713}\u{1F600}<tool_call>A\u{030A}";
    const expected_first = try reference.encode(allocator, first_input, .n3b);
    const expected_first_copy = try allocator.dupe(u32, expected_first);
    defer allocator.free(expected_first_copy);
    const expected_second = try reference.encode(allocator, second_input, .n3a);
    const expected_second_copy = try allocator.dupe(u32, expected_second);
    defer allocator.free(expected_second_copy);

    var jobs = [_]ThreadJob{
        .{ .model = model, .candidate = &candidate, .attention = &attention, .input = first_input, .mode = .n3a },
        .{ .model = model, .candidate = &candidate, .attention = &attention, .input = first_input, .mode = .n3b },
        .{ .model = model, .candidate = &candidate, .attention = &attention, .input = second_input, .mode = .n3a },
        .{ .model = model, .candidate = &candidate, .attention = &attention, .input = second_input, .mode = .n3b },
    };
    var threads: [jobs.len]std.Thread = undefined;
    for (&threads, &jobs) |*thread, *job| {
        thread.* = try std.Thread.spawn(.{}, runThreadJob, .{job});
    }
    for (threads, &jobs) |thread, *job| {
        thread.join();
        if (job.failure) |err| return err;
        defer std.heap.page_allocator.free(job.ids);
        const expected = if (job.input.ptr == first_input.ptr)
            expected_first_copy
        else
            expected_second_copy;
        try std.testing.expectEqualSlices(u32, expected, job.ids);
    }
}
