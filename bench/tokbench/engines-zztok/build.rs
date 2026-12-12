use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=ZZTOK_ZIG");
    println!("cargo:rerun-if-env-changed=ZZTOK_ZIG_OPT");
    println!("cargo:rerun-if-env-changed=ZZTOK_ROOT");

    let target = std::env::var("TARGET").expect("Cargo did not set TARGET");
    let zig_target = zig_target(&target).unwrap_or_else(|| {
        panic!(
            "unsupported Cargo TARGET `{target}` for tokbench-zztok; supported targets are \
             aarch64-unknown-linux-gnu, x86_64-unknown-linux-gnu, \
             aarch64-unknown-linux-musl, and x86_64-unknown-linux-musl. Refusing to link a \
             host library into a cross build"
        )
    });

    let root = zztok_root();
    for relative in ["src", "build.zig", "include"] {
        println!(
            "cargo:rerun-if-changed={}",
            root.join(relative).display()
        );
    }

    let zig = locate_zig();
    let optimize = std::env::var("ZZTOK_ZIG_OPT").unwrap_or_else(|_| "ReleaseFast".to_owned());
    let status = Command::new(&zig)
        .current_dir(&root)
        .arg("build")
        .arg(format!("-Doptimize={optimize}"))
        .arg(format!("-Dtarget={zig_target}"))
        .arg("lib")
        .status()
        .unwrap_or_else(|error| {
            panic!(
                "failed to execute Zig compiler `{}`: {error}",
                zig.display()
            )
        });
    if !status.success() {
        panic!(
            "`{} build -Doptimize={optimize} -Dtarget={zig_target} lib` failed in {}",
            zig.display(),
            root.display()
        );
    }

    println!(
        "cargo:rustc-link-search=native={}",
        root.join("zig-out/lib").display()
    );
    // Zig's static archive on aarch64-linux is not position-independent
    // (~58k R_AARCH64_ABS64 relocations): ld.bfd rejects it in a Rust PIE
    // with "read-only segment has dynamic relocations" (verified with a
    // minimal Rust binary). The shared library is PIC by construction, so
    // link dynamically and embed an rpath; tools/bench additionally exports
    // LD_LIBRARY_PATH for every driver invocation.
    println!("cargo:rustc-link-lib=dylib=zztok");
    println!(
        "cargo:rustc-link-arg=-Wl,-rpath,{}",
        root.join("zig-out/lib").display()
    );
}

fn locate_zig() -> PathBuf {
    if let Some(path) = std::env::var_os("ZZTOK_ZIG") {
        return PathBuf::from(path);
    }
    if let Some(home) = std::env::var_os("HOME") {
        let candidate = PathBuf::from(home).join(".zig/latest/zig");
        if candidate.is_file() {
            return candidate;
        }
    }
    PathBuf::from("zig")
}

fn zig_target(target: &str) -> Option<&'static str> {
    match target {
        "aarch64-unknown-linux-gnu" => Some("aarch64-linux-gnu"),
        "x86_64-unknown-linux-gnu" => Some("x86_64-linux-gnu"),
        "aarch64-unknown-linux-musl" => Some("aarch64-linux-musl"),
        "x86_64-unknown-linux-musl" => Some("x86_64-linux-musl"),
        _ => None,
    }
}

fn zztok_root() -> PathBuf {
    if let Some(root) = std::env::var_os("ZZTOK_ROOT") {
        let root = PathBuf::from(root);
        assert_zztok_root(&root);
        return root;
    }

    let manifest = PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR").expect("Cargo did not set CARGO_MANIFEST_DIR"),
    );
    // The first path is the authored crate layout. The second is the layout
    // after apply.zig copies the crate under vendor/tokbench/engines/zztok.
    for relative in ["../../..", "../../../.."] {
        let candidate = manifest.join(relative);
        if is_zztok_root(&candidate) {
            return candidate;
        }
    }
    panic!(
        "cannot locate the zztok repository from {}; set ZZTOK_ROOT to its absolute path",
        manifest.display()
    );
}

fn assert_zztok_root(root: &Path) {
    if !is_zztok_root(root) {
        panic!(
            "ZZTOK_ROOT={} does not contain build.zig and include/zztok.h",
            root.display()
        );
    }
}

fn is_zztok_root(root: &Path) -> bool {
    root.join("build.zig").is_file() && root.join("include/zztok.h").is_file()
}
