# syntax=docker/dockerfile:1
# zztok tokbench on Hugging Face Jobs (cpu-upgrade = x86_64, AMD EPYC 7R13).
# Two-stage: builder compiles Zig (via the engine's build.rs) + Rust driver;
# runtime is a slim image carrying only the binary, the .so, data, and perf.
#
# Toolchain pins:
#   Zig  0.17.1  (official tarball, ziglang.org)
#   Rust 1.100.0 (rustup, matches the local reference toolchain)

########## builder ##########
FROM debian:bookworm-slim AS builder
ENV DEBIAN_FRONTEND=noninteractive
# build-essential: Rust needs a C linker (cc) for build scripts + final link;
# debian:bookworm-slim ships none. Zig bundles its own compiler.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl xz-utils git tar build-essential \
    && rm -rf /var/lib/apt/lists/*

# --- Zig 0.17.1 x86_64 (official tarball) ---
ARG ZIG_VERSION=0.17.1
RUN curl -fsSL "https://ziglang.org/download/${ZIG_VERSION}/zig-x86_64-linux-${ZIG_VERSION}.tar.xz" \
        | tar -xJ -C /opt \
    && ln -s "/opt/zig-x86_64-linux-${ZIG_VERSION}" /opt/zig
ENV ZZTOK_ZIG=/opt/zig/zig
ENV PATH=/opt/zig:$PATH

# --- Rust 1.100.0 (rustup, official installer) ---
ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --profile minimal --default-toolchain 1.100.0 --no-modify-path
ENV PATH=/usr/local/cargo/bin:$PATH

# --- build the workspace (engine build.rs drives `zig build lib`) ---
WORKDIR /build
COPY . .
# build.rs walks up from engines/zztok to find the repo root, but pin it.
ENV ZZTOK_ROOT=/build
ENV ZZTOK_ZIG_OPT=ReleaseFast
RUN cargo build --release -p tokbench \
        --features zztok,tokie,hf-tokenizers \
        --manifest-path vendor/tokbench/Cargo.toml

########## runtime ##########
FROM debian:bookworm-slim AS runtime
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates python3 libgcc-s1 libstdc++6 linux-perf \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /build/vendor/tokbench/target/release/tokbench /app/tokbench
COPY --from=builder /build/zig-out/lib/libzztok.so /app/lib/libzztok.so
# build.rs embeds rpath=/build/zig-out/lib; satisfy it in the runtime image.
RUN mkdir -p /build/zig-out/lib \
    && ln -sf /app/lib/libzztok.so /build/zig-out/lib/libzztok.so

# model + corpus data (paths verified against tokbench's resolver)
COPY --from=builder /build/vendor/tokbench/data /app/data
COPY --from=builder /build/fixtures /app/data/fixtures

COPY entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

ENV LD_LIBRARY_PATH=/app/lib
# CMD, not ENTRYPOINT: `hf jobs run` requires an explicit COMMAND arg, which
# the deploy script passes as /app/entrypoint.sh (overriding this default).
CMD ["/app/entrypoint.sh"]
