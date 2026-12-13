const std = @import("std");

pub fn build(b: *std.Build) void {
    var target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // Enforce AVX2 as the minimum x86_64 feature set (modern-AI-workload floor).
    // The default x86_64 target is baseline SSE2; add avx2 so LLVM's
    // auto-vectorizer can emit 256-bit code. The comptime guard in src/abi.zig
    // fails the build loudly if an x86_64 target ever lacks AVX2.
    if (target.result.cpu.arch == .x86_64 and
        !target.result.cpu.features.isEnabled(@backingInt(std.Target.x86.Feature.avx2))) {
        var q = target.query;
        if (!q.isNative()) {
            q.cpu_features_add.addFeature(@backingInt(std.Target.x86.Feature.avx2));
            target = b.resolveTargetQuery(q);
        }
    }

    const zztok = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    // Zig 0.17: addStaticLibrary is gone; addLibrary with .static linkage
    // (the default) replaces it.
    //
    // The library's root is src/abi.zig, NOT src/root.zig: Zig's emitter
    // prunes code unreachable from the root's own surface, and root.zig's
    // lazy pub-const imports left the archive an empty compilation unit
    // (verified with nm). Rooting the lib at the C ABI file guarantees the
    // `pub export fn` surface is emitted with correct C symbol names. The
    // Zig API module (root.zig) serves tests and in-repo consumers.
    const abi_mod = b.createModule(.{
        .root_source_file = b.path("src/abi.zig"),
        .target = target,
        .optimize = optimize,
    });
    const lib = b.addLibrary(.{
        .name = "zztok",
        .root_module = abi_mod,
        .linkage = .static,
    });
    // Zig 0.17 has no PIC option for static archives on aarch64-linux: the
    // .a carries ~58k R_AARCH64_ABS64 relocations and ld.bfd rejects it in a
    // Rust PIE ("read-only segment has dynamic relocations"). The shared
    // library is PIC by construction — the Rust adapter links the .so; the
    // static .a remains for the C smoke test (cc tolerates it).
    const lib_dyn = b.addLibrary(.{
        .name = "zztok",
        .root_module = abi_mod,
        .linkage = .dynamic,
    });
    // Install into zig-out/lib — this is where the Rust adapter's build.rs
    // links against (cargo:rustc-link-search=native=<root>/zig-out/lib).
    const install_lib = b.addInstallArtifact(lib, .{});
    const install_lib_dyn = b.addInstallArtifact(lib_dyn, .{});
    b.getInstallStep().dependOn(&install_lib.step);
    b.getInstallStep().dependOn(&install_lib_dyn.step);
    // Named step: engines-zztok/build.rs invokes `zig build ... lib`.
    const lib_step = b.step("lib", "Build and install the zztok libraries");
    lib_step.dependOn(&install_lib.step);
    lib_step.dependOn(&install_lib_dyn.step);

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
    });
    const exe = b.addExecutable(.{
        .name = "zztok",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);

    const run_exe = b.addRunArtifact(exe);
    run_exe.step.dependOn(b.getInstallStep());
    // Zig 0.17: b.args is gone; passthru args keep the configure cache pure.
    run_exe.addPassthruArgs();
    const run_step = b.step("run", "Run the zztok CLI");
    run_step.dependOn(&run_exe.step);

    const unit_tests = b.addTest(.{
        .root_module = zztok,
    });
    const run_unit_tests = b.addRunArtifact(unit_tests);
    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(&run_unit_tests.step);
}
