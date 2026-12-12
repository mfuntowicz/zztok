const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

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
    // Install into zig-out/lib — this is where the Rust adapter's build.rs
    // links against (cargo:rustc-link-search=native=<root>/zig-out/lib).
    const install_lib = b.addInstallArtifact(lib, .{});
    b.getInstallStep().dependOn(&install_lib.step);
    // Named step: engines-zztok/build.rs invokes `zig build ... lib`.
    const lib_step = b.step("lib", "Build and install the zztok static library");
    lib_step.dependOn(&install_lib.step);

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
