const std = @import("std");

const pinned_revision = "76d9f254678d52fb7bd8765b7a3af9eb4b91699e";
const qwen35_sha256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42";
const read_limit: std.Io.Limit = .limited(16 * 1024 * 1024);

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len < 2 or args.len > 3) {
        std.debug.print(
            "usage: zig run bench/tokbench/apply.zig -- <tokbench_dir> [--force]\n",
            .{},
        );
        return error.InvalidArguments;
    }
    const force = args.len == 3 and std.mem.eql(u8, args[2], "--force");
    if (args.len == 3 and !force) {
        std.debug.print("apply.zig: the only optional flag is --force\n", .{});
        return error.InvalidArguments;
    }

    const tokbench_dir = args[1];
    try checkRevision(arena, io, tokbench_dir, force);

    var summary: Summary = .{};
    try copyCrate(arena, io, tokbench_dir, &summary);
    try patchWorkspace(arena, io, tokbench_dir, &summary);
    try patchDriverManifest(arena, io, tokbench_dir, &summary);
    try patchRegistry(arena, io, tokbench_dir, &summary);
    try patchDriverCacheCapacity(arena, io, tokbench_dir, &summary);
    try patchMakefile(arena, io, tokbench_dir, &summary);
    try checkArtifactGenerator(arena, io, tokbench_dir, &summary);

    std.debug.print(
        "apply.zig summary: {d} updated, {d} unchanged; tokbench={s}\n",
        .{ summary.updated, summary.unchanged, tokbench_dir },
    );
}

const Summary = struct {
    updated: u32 = 0,
    unchanged: u32 = 0,

    fn write(
        self: *Summary,
        arena: std.mem.Allocator,
        io: std.Io,
        path: []const u8,
        contents: []const u8,
        description: []const u8,
    ) !void {
        const previous: ?[]u8 = std.Io.Dir.cwd().readFileAlloc(
            io,
            path,
            arena,
            read_limit,
        ) catch |err| switch (err) {
            error.FileNotFound => null,
            else => |e| return e,
        };
        if (previous) |old| {
            if (std.mem.eql(u8, old, contents)) {
                self.unchanged += 1;
                std.debug.print("unchanged {s} — {s}\n", .{ path, description });
                return;
            }
        }

        try std.Io.Dir.cwd().writeFile(io, .{
            .sub_path = path,
            .data = contents,
        });
        self.updated += 1;
        std.debug.print("updated   {s} — {s}\n", .{ path, description });
    }

    fn checked(self: *Summary, path: []const u8, description: []const u8) void {
        self.unchanged += 1;
        std.debug.print("unchanged {s} — {s}\n", .{ path, description });
    }
};

const Patch = struct {
    contents: []const u8,
    changed: bool,
};

fn checkRevision(
    arena: std.mem.Allocator,
    io: std.Io,
    tokbench_dir: []const u8,
    force: bool,
) !void {
    const result = std.process.run(arena, io, .{
        .argv = &.{ "git", "-C", tokbench_dir, "rev-parse", "HEAD" },
        .stdout_limit = .limited(4096),
        .stderr_limit = .limited(4096),
    }) catch |err| {
        std.debug.print(
            "apply.zig: cannot read git HEAD for {s}: {s}\n",
            .{ tokbench_dir, @errorName(err) },
        );
        return err;
    };
    if (!result.term.success()) {
        std.debug.print(
            "apply.zig: git rev-parse HEAD failed: {s}\n",
            .{std.mem.trim(u8, result.stderr, " \t\r\n")},
        );
        return error.RevisionCheckFailed;
    }

    const head = std.mem.trim(u8, result.stdout, " \t\r\n");
    if (std.mem.eql(u8, head, pinned_revision)) return;
    if (!force) {
        std.debug.print(
            "apply.zig: refusing HEAD {s}; expected {s} (use --force to override)\n",
            .{ head, pinned_revision },
        );
        return error.UnexpectedRevision;
    }
    std.debug.print(
        "apply.zig: --force permits HEAD {s}, expected {s}\n",
        .{ head, pinned_revision },
    );
}

fn copyCrate(
    arena: std.mem.Allocator,
    io: std.Io,
    tokbench_dir: []const u8,
    summary: *Summary,
) !void {
    const destination = try std.Io.Dir.path.join(
        arena,
        &.{ tokbench_dir, "engines/zztok" },
    );
    const destination_src = try std.Io.Dir.path.join(arena, &.{ destination, "src" });
    try std.Io.Dir.cwd().createDirPath(io, destination_src);

    const files = [_][]const u8{ "Cargo.toml", "build.rs", "src/lib.rs" };
    for (files) |relative| {
        const source = try std.Io.Dir.path.join(
            arena,
            &.{ "bench/tokbench/engines-zztok", relative },
        );
        const target = try std.Io.Dir.path.join(arena, &.{ destination, relative });
        var contents: []const u8 = try std.Io.Dir.cwd().readFileAlloc(
            io,
            source,
            arena,
            read_limit,
        );
        if (std.mem.eql(u8, relative, "Cargo.toml")) {
            const path_dependency = "tokbench-core = { path = \"../../core\" }";
            if (std.mem.indexOf(u8, contents, path_dependency) != null) {
                const normalized = try replaceOnce(
                    arena,
                    contents,
                    path_dependency,
                    "tokbench-core.workspace = true",
                    null,
                );
                contents = normalized.contents;
            }
        }
        try summary.write(
            arena,
            io,
            target,
            contents,
            "copy and normalize the tokbench-zztok crate",
        );
    }
}

fn patchWorkspace(
    arena: std.mem.Allocator,
    io: std.Io,
    tokbench_dir: []const u8,
    summary: *Summary,
) !void {
    const path = try std.Io.Dir.path.join(arena, &.{ tokbench_dir, "Cargo.toml" });
    const original = try readText(arena, io, path);
    const patched = try insertAfter(
        arena,
        original,
        "    \"engines/pipeline\",\n",
        "    \"engines/zztok\",\n",
        "    \"engines/zztok\",\n",
        path,
    );
    try summary.write(
        arena,
        io,
        path,
        patched.contents,
        "add engines/zztok to workspace members",
    );
}

fn patchDriverManifest(
    arena: std.mem.Allocator,
    io: std.Io,
    tokbench_dir: []const u8,
    summary: *Summary,
) !void {
    const path = try std.Io.Dir.path.join(
        arena,
        &.{ tokbench_dir, "driver/Cargo.toml" },
    );
    const original = try readText(arena, io, path);
    const with_dependency = try insertAfter(
        arena,
        original,
        "tokbench-pipeline = { path = \"../engines/pipeline\", optional = true }\n",
        "tokbench-zztok = { path = \"../engines/zztok\", optional = true }\n",
        "tokbench-zztok = { path = \"../engines/zztok\", optional = true }",
        path,
    );
    const with_feature = try insertAfter(
        arena,
        with_dependency.contents,
        "pipeline = [\"dep:tokbench-pipeline\"]\n",
        "zztok = [\"dep:tokbench-zztok\"]\n",
        "zztok = [\"dep:tokbench-zztok\"]",
        path,
    );
    try summary.write(
        arena,
        io,
        path,
        with_feature.contents,
        "add the opt-in zztok dependency and feature (not rust-engines)",
    );
}

fn patchRegistry(
    arena: std.mem.Allocator,
    io: std.Io,
    tokbench_dir: []const u8,
    summary: *Summary,
) !void {
    const path = try std.Io.Dir.path.join(
        arena,
        &.{ tokbench_dir, "driver/src/registry.rs" },
    );
    const original = try readText(arena, io, path);
    const patched = try insertAfter(
        arena,
        original,
        "    engine!(v, \"pipeline\", \"pipeline\", tokbench_pipeline::Adapter);\n",
        "    engine!(v, \"zztok\", \"zztok\", tokbench_zztok::Adapter);\n",
        "engine!(v, \"zztok\", \"zztok\", tokbench_zztok::Adapter);",
        path,
    );
    try summary.write(
        arena,
        io,
        path,
        patched.contents,
        "register zztok and its automatic zztok-no-cache twin after pipeline",
    );
}

fn patchDriverCacheCapacity(
    arena: std.mem.Allocator,
    io: std.Io,
    tokbench_dir: []const u8,
    summary: *Summary,
) !void {
    const path = try std.Io.Dir.path.join(
        arena,
        &.{ tokbench_dir, "driver/src/main.rs" },
    );
    var contents = try readText(arena, io, path);

    const old_validation =
        \\    if args.cache_capacity.is_some() {
        \\        if !known_engines.contains(&"pipeline") {
        \\            bail!("--cache-capacity requires the pipeline engine feature");
        \\        }
        \\        if !want("pipeline") {
        \\            bail!("--cache-capacity requires selecting the pipeline engine");
        \\        }
        \\    }
    ;
    const new_validation =
        \\    if args.cache_capacity.is_some() {
        \\        if !known_engines.contains(&"pipeline") && !known_engines.contains(&"zztok") {
        \\            bail!("--cache-capacity requires the pipeline or zztok engine feature");
        \\        }
        \\        if !want("pipeline") && !want("zztok") {
        \\            bail!("--cache-capacity requires selecting pipeline or zztok");
        \\        }
        \\    }
    ;
    contents = (try replaceOnce(
        arena,
        contents,
        old_validation,
        new_validation,
        "--cache-capacity requires the pipeline or zztok engine feature",
    )).contents;

    const old_constructor =
        \\                let engine_cache_capacity = (*name == "pipeline")
        \\                    .then_some(args.cache_capacity)
        \\                    .flatten();
    ;
    const new_constructor =
        \\                let engine_cache_capacity = matches!(*name, "pipeline" | "zztok")
        \\                    .then_some(args.cache_capacity)
        \\                    .flatten();
    ;
    contents = (try replaceOnce(
        arena,
        contents,
        old_constructor,
        new_constructor,
        "matches!(*name, \"pipeline\" | \"zztok\")",
    )).contents;

    const old_footprint =
        \\                let cache_capacity = (r.tokenizer_name == "pipeline")
        \\                    .then_some(args.cache_capacity)
        \\                    .flatten();
    ;
    const new_footprint =
        \\                let cache_capacity = matches!(
        \\                    r.tokenizer_name.as_str(),
        \\                    "pipeline" | "zztok"
        \\                )
        \\                    .then_some(args.cache_capacity)
        \\                    .flatten();
    ;
    contents = (try replaceOnce(
        arena,
        contents,
        old_footprint,
        new_footprint,
        "r.tokenizer_name.as_str(),\n                    \"pipeline\" | \"zztok\"",
    )).contents;

    const old_memory =
        \\    let cache_capacity = (name == "pipeline")
        \\        .then_some(args.cache_capacity)
        \\        .flatten();
    ;
    const new_memory =
        \\    let cache_capacity = matches!(name, "pipeline" | "zztok")
        \\        .then_some(args.cache_capacity)
        \\        .flatten();
    ;
    contents = (try replaceOnce(
        arena,
        contents,
        old_memory,
        new_memory,
        "matches!(name, \"pipeline\" | \"zztok\")",
    )).contents;

    try summary.write(
        arena,
        io,
        path,
        contents,
        "route --cache-capacity to zztok in timing and both memory paths",
    );
}

fn patchMakefile(
    arena: std.mem.Allocator,
    io: std.Io,
    tokbench_dir: []const u8,
    summary: *Summary,
) !void {
    const path = try std.Io.Dir.path.join(arena, &.{ tokbench_dir, "Makefile" });
    var contents = try readText(arena, io, path);
    contents = (try replaceOnce(
        arena,
        contents,
        "BENCH_MODELS := gpt2 llama-3 deepseek-v4 bert-base-uncased t5-base",
        "BENCH_MODELS := gpt2 llama-3 deepseek-v4 bert-base-uncased t5-base qwen35-4b",
        "BENCH_MODELS := gpt2 llama-3 deepseek-v4 bert-base-uncased t5-base qwen35-4b",
    )).contents;

    const old_models_target = ".PHONY: models\nmodels:";
    // Zig 0.17 multiline strings reject raw TAB bytes and do NOT process
    // \t escapes, so Makefile recipe lines (which require real TABs) are
    // built from ordinary string literals — where \t and \\n ARE processed —
    // and joined at runtime.
    const recipe_lines = [_][]const u8{
        "# zztok's fixture is digest-pinned in the parent repository. Override",
        "# ZZTOK_ROOT when applying this patch to a checkout outside vendor/.",
        "ZZTOK_ROOT ?= $(abspath $(CURDIR)/../..)",
        "QWEN35_TOKENIZER_SHA256 := 5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
        "$(MODELS)/qwen35-4b/tokenizer.json: $(ZZTOK_ROOT)/models/qwen35-4b/tokenizer.json",
        "\t@mkdir -p $(@D)",
        "\t@echo \"stage model qwen35-4b from $(ZZTOK_ROOT)\"",
        "\t@printf '%s  %s\\n' '$(QWEN35_TOKENIZER_SHA256)' '$<' | sha256sum -c -",
        "\t@cp \"$<\" \"$@\"",
        "\t@printf '%s  %s\\n' '$(QWEN35_TOKENIZER_SHA256)' '$@' | sha256sum -c -",
        "",
        ".PHONY: models",
        "models: $(MODELS)/qwen35-4b/tokenizer.json",
    };
    var target_buf: std.ArrayList(u8) = .empty;
    errdefer target_buf.deinit(arena);
    for (recipe_lines, 0..) |line, line_index| {
        if (line_index > 0) try target_buf.appendSlice(arena, "\n");
        try target_buf.appendSlice(arena, line);
    }
    const new_models_target = target_buf.items;
    contents = (try replaceOnce(
        arena,
        contents,
        old_models_target,
        new_models_target,
        "QWEN35_TOKENIZER_SHA256 :=",
    )).contents;

    try summary.write(
        arena,
        io,
        path,
        contents,
        "add qwen35-4b and a source/destination SHA-256-checked staging rule",
    );
}

fn checkArtifactGenerator(
    arena: std.mem.Allocator,
    io: std.Io,
    tokbench_dir: []const u8,
    summary: *Summary,
) !void {
    const path = try std.Io.Dir.path.join(
        arena,
        &.{ tokbench_dir, "scripts/make_artifacts.py" },
    );
    const contents = try readText(arena, io, path);
    if (std.mem.indexOf(u8, contents, "KNOWN_OPENAI.get(len(vocab))") == null) {
        std.debug.print(
            "apply.zig: {s} no longer has the data-driven OpenAI mapping\n",
            .{path},
        );
        return error.UnexpectedUpstream;
    }
    summary.checked(
        path,
        "unknown models already skip optional artifacts without a name lookup crash",
    );
}

fn readText(arena: std.mem.Allocator, io: std.Io, path: []const u8) ![]const u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, arena, read_limit);
}

fn insertAfter(
    arena: std.mem.Allocator,
    input: []const u8,
    anchor: []const u8,
    addition: []const u8,
    marker: []const u8,
    path: []const u8,
) !Patch {
    if (std.mem.indexOf(u8, input, marker) != null) {
        return .{ .contents = input, .changed = false };
    }
    try requireOneAnchor(input, anchor, path);
    const replacement = try std.mem.concat(arena, u8, &.{ anchor, addition });
    return .{
        .contents = try std.mem.replaceOwned(u8, arena, input, anchor, replacement),
        .changed = true,
    };
}

fn replaceOnce(
    arena: std.mem.Allocator,
    input: []const u8,
    needle: []const u8,
    replacement: []const u8,
    marker: ?[]const u8,
) !Patch {
    if (marker) |text| {
        if (std.mem.indexOf(u8, input, text) != null) {
            return .{ .contents = input, .changed = false };
        }
    }
    try requireOneAnchor(input, needle, "patch input");
    return .{
        .contents = try std.mem.replaceOwned(u8, arena, input, needle, replacement),
        .changed = true,
    };
}

fn requireOneAnchor(input: []const u8, anchor: []const u8, path: []const u8) !void {
    const first = std.mem.indexOf(u8, input, anchor) orelse {
        std.debug.print("apply.zig: patch anchor not found in {s}\n", .{path});
        return error.PatchAnchorNotFound;
    };
    if (std.mem.indexOfPos(u8, input, first + anchor.len, anchor) != null) {
        std.debug.print("apply.zig: patch anchor is not unique in {s}\n", .{path});
        return error.PatchAnchorNotUnique;
    }
}

comptime {
    std.debug.assert(qwen35_sha256.len == 64);
    std.debug.assert(pinned_revision.len == 40);
}
