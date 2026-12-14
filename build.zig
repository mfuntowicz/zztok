const std = @import("std");

const KernelTier = enum {
    scalar,
    neon,
    sve,
    sve2,
    sse2,
    avx2,
    avx512,
};

/// Every compilation starts from the architecture baseline. In particular, a
/// native host's features must not leak into the dispatcher or scanner objects.
fn resolveTierTarget(
    b: *std.Build,
    base: std.Build.ResolvedTarget,
    tier: KernelTier,
) std.Build.ResolvedTarget {
    var query = base.query;
    query.cpu_model = .baseline;
    query.cpu_features_add = .empty;
    query.cpu_features_sub = .empty;
    switch (tier) {
        .scalar, .sse2 => {},
        .neon => query.cpu_features_add.addFeature(
            @backingInt(std.Target.aarch64.Feature.neon),
        ),
        .sve => query.cpu_features_add.addFeature(
            @backingInt(std.Target.aarch64.Feature.sve),
        ),
        .sve2 => {
            query.cpu_features_add.addFeature(@backingInt(std.Target.aarch64.Feature.sve));
            query.cpu_features_add.addFeature(@backingInt(std.Target.aarch64.Feature.sve2));
        },
        .avx2 => query.cpu_features_add.addFeature(
            @backingInt(std.Target.x86.Feature.avx2),
        ),
        .avx512 => {
            query.cpu_features_add.addFeature(@backingInt(std.Target.x86.Feature.avx512f));
            query.cpu_features_add.addFeature(@backingInt(std.Target.x86.Feature.avx512bw));
            query.cpu_features_add.addFeature(@backingInt(std.Target.x86.Feature.avx512vl));
            query.cpu_features_add.addFeature(@backingInt(std.Target.x86.Feature.avx512dq));
        },
    }
    return b.resolveTargetQuery(query);
}

fn addKernelObjects(
    b: *std.Build,
    modules: []const *std.Build.Module,
    base: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
) void {
    const tiers: []const KernelTier = switch (base.result.cpu.arch) {
        .aarch64 => &.{ .scalar, .neon, .sve, .sve2 },
        .x86_64 => &.{ .sse2, .avx2, .avx512 },
        else => &.{.scalar},
    };
    for (tiers) |tier| {
        const tier_module = b.createModule(.{
            .root_source_file = b.path(b.fmt("src/simd/tier_{s}.zig", .{@tagName(tier)})),
            .target = resolveTierTarget(b, base, tier),
            .optimize = optimize,
            // Tier objects are linked into both static and shared libraries.
            // AArch64 shared linking requires PIC even for leaf objects.
            .pic = true,
        });
        const object = b.addObject(.{
            .name = b.fmt("zztok_kernel_{s}", .{@tagName(tier)}),
            .root_module = tier_module,
        });
        for (modules) |module| module.addObject(object);
    }
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const baseline_target = resolveTierTarget(b, target, .scalar);

    const zztok = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = baseline_target,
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
        .target = baseline_target,
        .optimize = optimize,
        .link_libc = true,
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
        .target = baseline_target,
        .optimize = optimize,
        .link_libc = true,
    });
    const kernel_modules = [_]*std.Build.Module{ zztok, abi_mod, exe_mod };
    addKernelObjects(b, &kernel_modules, baseline_target, optimize);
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
