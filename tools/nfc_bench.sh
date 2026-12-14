#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ZIG="${ZZTOK_ZIG:-$HOME/.zig/latest/zig}"
LOCK="${NFC_BENCH_LOCK:-/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh}"
BUILD_DIR="${NFC_BUILD_DIR:-/tmp/zztok-bench-runs/nfc-binaries}"
BIN="$BUILD_DIR/bench_nfc_ReleaseFast"
ANALYZER="$BUILD_DIR/nfc_analyze_ReleaseFast"
DIAG_BIN="$BUILD_DIR/bench_nfc_diagnostic_ReleaseSafe"
REVISION="$(git -C "$ROOT" rev-parse HEAD)"

usage() {
  cat <<'EOF'
usage: tools/nfc_bench.sh COMMAND [arguments]

  build                                  Build ReleaseFast timing and analyzer binaries
  capture OUT_DIR                        Preserve an R control binary + revision/digest
  hardware OUT_DIR                       MIDR, affinity, OS, clocks, cache, temperature
  manifest OUT_FILE [generator args]      Freeze natural source-document slices
  synthetic OUT_FILE [generator args]     Generate deterministic series 1-5
  run OUT_FILE VARIANT PAIR MANIFEST [-- runner args]
  pair OUT_DIR VARIANT TRIALS MANIFEST --corpus C --size-class S [runner args]
  baseline OUT_DIR START_R CANDIDATE_R TRIALS MANIFEST --corpus C --size-class S
  perf OUT_DIR VARIANT MANIFEST --corpus C --size-class S [runner args]
  tokbench OUT_DIR REPS CORPUS            Production-R tokbench control only

Timing commands acquire bench-lock.sh and pin one verified MIDR-identified core.
PAIR is the shared trial_pair id. TRIALS >=5; NFC_FINAL=1 requires >=15.
EOF
}

log() {
  printf 'nfc_bench: %s\n' "$*" >&2
}

need_lock() {
  if [[ "${NFC_LOCK_HELD:-0}" == "1" ]]; then
    return
  fi
  [[ -x "$LOCK" ]] || { log "missing benchmark lock: $LOCK"; exit 1; }
  export NFC_LOCK_HELD=1
  exec "$LOCK" bash "$0" "$@"
}

build_objects() {
  local mode="$1"
  local object_dir="$BUILD_DIR/$mode-objects"
  mkdir -p "$object_dir"
  local arch
  arch="$(uname -m)"
  case "$arch" in
    aarch64|arm64)
      "$ZIG" build-obj -O"$mode" -mcpu=baseline \
        -femit-bin="$object_dir/scalar.o" "$ROOT/src/simd/tier_scalar.zig"
      "$ZIG" build-obj -O"$mode" -mcpu=baseline+neon \
        -femit-bin="$object_dir/neon.o" "$ROOT/src/simd/tier_neon.zig"
      "$ZIG" build-obj -O"$mode" -mcpu=baseline+sve \
        -femit-bin="$object_dir/sve.o" "$ROOT/src/simd/tier_sve.zig"
      "$ZIG" build-obj -O"$mode" -mcpu=baseline+sve+sve2 \
        -femit-bin="$object_dir/sve2.o" "$ROOT/src/simd/tier_sve2.zig"
      OBJECTS=("$object_dir/scalar.o" "$object_dir/neon.o" "$object_dir/sve.o" "$object_dir/sve2.o")
      ;;
    x86_64|amd64)
      "$ZIG" build-obj -O"$mode" -mcpu=baseline \
        -femit-bin="$object_dir/sse2.o" "$ROOT/src/simd/tier_sse2.zig"
      "$ZIG" build-obj -O"$mode" -mcpu=baseline+avx2 \
        -femit-bin="$object_dir/avx2.o" "$ROOT/src/simd/tier_avx2.zig"
      "$ZIG" build-obj -O"$mode" \
        -mcpu=baseline+avx512f+avx512bw+avx512vl+avx512dq \
        -femit-bin="$object_dir/avx512.o" "$ROOT/src/simd/tier_avx512.zig"
      OBJECTS=("$object_dir/sse2.o" "$object_dir/avx2.o" "$object_dir/avx512.o")
      ;;
    *) log "unsupported native architecture: $arch"; exit 1 ;;
  esac
}

build_bench() {
  local mode="$1"
  local destination="$2"
  local cpu="${3:-baseline}"
  mkdir -p "$BUILD_DIR"
  build_objects "$mode"
  local kernel_root="$ROOT/.nfc_kernels_root.zig"
  printf 'pub const scan = @import("src/unicode/nfc_scan.zig");\npub const pages = @import("src/unicode/nfc_pages.zig");\n' \
    > "$kernel_root"
  "$ZIG" build-exe -O"$mode" -mcpu="$cpu" --dep zztok \
    --dep nfc_kernels \
    -Mroot="$ROOT/tools/bench_nfc.zig" -Mzztok="$ROOT/src/root.zig" \
    -Mnfc_kernels="$kernel_root" -lc \
    "${OBJECTS[@]}" -femit-bin="$destination"
}

build_all() {
  mkdir -p "$BUILD_DIR"
  build_bench ReleaseFast "$BIN"
  "$ZIG" build-exe -OReleaseFast -mcpu=baseline \
    -Mroot="$ROOT/tools/nfc_analyze.zig" -femit-bin="$ANALYZER"
}

ensure_built() {
  if [[ ! -x "$BIN" || ! -x "$ANALYZER" || "${NFC_REBUILD:-0}" == "1" ]]; then
    build_all
  fi
}

midr_for_cpu() {
  local cpu="$1"
  local register="/sys/devices/system/cpu/cpu$cpu/regs/identification/midr_el1"
  [[ -r "$register" ]] || return 1
  read -r MIDR < "$register"
  local part=$(( (MIDR >> 4) & 0xfff ))
  case "$part" in
    $((0xd85))) CPU_LABEL=Cortex-X925 ;;
    $((0xd87))) CPU_LABEL=Cortex-A725 ;;
    *) CPU_LABEL=other ;;
  esac
}

resolve_cpu() {
  if [[ -n "${ZZTOK_NFC_CPU:-}" ]]; then
    CPU="$ZZTOK_NFC_CPU"
    midr_for_cpu "$CPU" || { log "CPU $CPU has no readable MIDR"; exit 1; }
    return
  fi
  local directory cpu register midr part
  for wanted in $((0xd85)) $((0xd87)); do
    for directory in /sys/devices/system/cpu/cpu[0-9]*; do
      register="$directory/regs/identification/midr_el1"
      [[ -r "$register" ]] || continue
      read -r midr < "$register"
      part=$(( (midr >> 4) & 0xfff ))
      if ((part == wanted)); then
        cpu="${directory##*cpu}"
        CPU="$cpu"
        midr_for_cpu "$CPU"
        return
      fi
    done
  done
  log "no qualified Cortex-X925 or Cortex-A725 core"
  exit 1
}

hardware_cmd() {
  local out="$1"
  mkdir -p "$out"
  ensure_built
  resolve_cpu
  : > "$out/midr.txt"
  local directory register midr part name
  for directory in /sys/devices/system/cpu/cpu[0-9]*; do
    register="$directory/regs/identification/midr_el1"
    [[ -r "$register" ]] || continue
    read -r midr < "$register"
    part=$(( (midr >> 4) & 0xfff ))
    case "$part" in
      $((0xd85))) name=Cortex-X925 ;;
      $((0xd87))) name=Cortex-A725 ;;
      *) name=other ;;
    esac
    printf '%s %s %s\n' "${directory##*cpu}" "$name" "$midr" >> "$out/midr.txt"
  done
  sort -n -o "$out/midr.txt" "$out/midr.txt"
  taskset -pc "$$" > "$out/shell-affinity.txt"
  uname -a > "$out/os.txt"
  "$ZIG" version > "$out/compiler.txt"
  {
    printf 'selected_cpu=%s\nlabel=%s\nmidr=%s\n' "$CPU" "$CPU_LABEL" "$MIDR"
    printf 'logical_cpu='; taskset -pc "$$"
  } > "$out/selected-core.txt"
  : > "$out/cache.txt"
  local index file
  for index in "/sys/devices/system/cpu/cpu$CPU/cache"/index*; do
    [[ -d "$index" ]] || continue
    printf '%s ' "${index##*/}" >> "$out/cache.txt"
    for file in level type size shared_cpu_list; do
      if [[ -r "$index/$file" ]]; then
        printf '%s=' "$file" >> "$out/cache.txt"
        tr -d '\n' < "$index/$file" >> "$out/cache.txt"
        printf ' ' >> "$out/cache.txt"
      fi
    done
    printf '\n' >> "$out/cache.txt"
  done
  : > "$out/frequency.txt"
  for file in scaling_driver scaling_governor scaling_cur_freq cpuinfo_cur_freq \
    scaling_min_freq scaling_max_freq; do
    if [[ -r "/sys/devices/system/cpu/cpu$CPU/cpufreq/$file" ]]; then
      printf '%s=' "$file" >> "$out/frequency.txt"
      cat "/sys/devices/system/cpu/cpu$CPU/cpufreq/$file" >> "$out/frequency.txt"
    fi
  done
  : > "$out/temperature.txt"
  local zone
  for zone in /sys/class/thermal/thermal_zone*; do
    [[ -r "$zone/temp" ]] || continue
    printf '%s type=' "${zone##*/}" >> "$out/temperature.txt"
    tr -d '\n' < "$zone/type" >> "$out/temperature.txt"
    printf ' millidegrees=' >> "$out/temperature.txt"
    cat "$zone/temp" >> "$out/temperature.txt"
  done
  taskset -c "$CPU" "$BIN" vector-length > "$out/vector-length.json"
  sha256sum "$BIN" > "$out/binary.sha256"
  {
    printf 'revision=%s\n' "$REVISION"
    printf 'model_sha256='; sha256sum "$ROOT/models/qwen35-4b/tokenizer.json"
    printf 'ucd_manifest_sha256='; sha256sum "$ROOT/tools/unicode-data/MANIFEST.sha256"
    printf 'promotion='; if grep -q Cortex-X925 "$out/midr.txt"; then
      printf 'X925-available\n'
    else
      printf 'X925-pending-A725-only\n'
    fi
  } > "$out/revision.txt"
}

snapshot_conditions() {
  local destination="$1"
  cat /proc/loadavg > "$destination.loadavg"
  local zone
  : > "$destination.temperature"
  for zone in /sys/class/thermal/thermal_zone*; do
    [[ -r "$zone/temp" ]] || continue
    printf '%s ' "${zone##*/}" >> "$destination.temperature"
    cat "$zone/temp" >> "$destination.temperature"
  done
}

check_thermal_drift() {
  local out="$1"
  local pair="$2"
  local before="$out/pair-$pair-before.temperature"
  local after="$out/pair-$pair-after.temperature"
  [[ -s "$before" && -s "$after" ]] || return 0
  local hot_zone
  hot_zone="$(awk '
    NR == FNR { before[$1] = $2; next }
    ($1 in before) && ($2 - before[$1] > 3000) { print $1; exit 1 }
  ' "$before" "$after")" || {
    printf 'thermal_zone=%s increase_millidegrees=>3000\n' "$hot_zone" \
      > "$out/pair-$pair.exclusion"
    log "pair $pair invalid: thermal drift above 3C; raw rows retained"
    return 1
  }
}

cache_policy() {
  tr '\n' ';' < "$1/cache.txt"
}

frequency_policy() {
  tr '\n' ';' < "$1/frequency.txt"
}

binary_revision() {
  local binary="$1"
  if [[ -r "$binary.revision" ]]; then
    cat "$binary.revision"
  else
    printf '%s\n' "$REVISION"
  fi
}

execute_trial() {
  local binary="$1"
  local variant="$2"
  case "$variant" in
    N1_SVE2)
      if [[ ! -x "$BUILD_DIR/bench_nfc_sve2_ReleaseFast" || "${NFC_REBUILD:-0}" == "1" ]]; then
        build_bench ReleaseFast "$BUILD_DIR/bench_nfc_sve2_ReleaseFast" baseline+sve+sve2
      fi
      binary="$BUILD_DIR/bench_nfc_sve2_ReleaseFast"
      ;;
    N1_AVX2)
      if [[ ! -x "$BUILD_DIR/bench_nfc_avx2_ReleaseFast" || "${NFC_REBUILD:-0}" == "1" ]]; then
        build_bench ReleaseFast "$BUILD_DIR/bench_nfc_avx2_ReleaseFast" baseline+avx2
      fi
      binary="$BUILD_DIR/bench_nfc_avx2_ReleaseFast"
      ;;
    N1_AVX512)
      if [[ ! -x "$BUILD_DIR/bench_nfc_avx512_ReleaseFast" || "${NFC_REBUILD:-0}" == "1" ]]; then
        build_bench ReleaseFast "$BUILD_DIR/bench_nfc_avx512_ReleaseFast" \
          baseline+avx512f+avx512bw+avx512vl+avx512dq
      fi
      binary="$BUILD_DIR/bench_nfc_avx512_ReleaseFast"
      ;;
  esac
  local role="$3"
  local pair="$4"
  local manifest="$5"
  local output="$6"
  local hardware="$7"
  shift 7
  local digest revision
  digest="$(sha256sum "$binary" | cut -d' ' -f1)"
  revision="$(binary_revision "$binary")"
  if [[ "$revision" == "$REVISION" && "${NFC_ALLOW_DIRTY:-0}" != "1" ]]; then
    if [[ -n "$(git -C "$ROOT" status --porcelain -- src tools docs build.zig build.zig.zon)" ]]; then
      log "source is not committed; commit the harness-inclusive state before timing"
      log "set NFC_ALLOW_DIRTY=1 only for non-publishable development runs"
      exit 1
    fi
  fi
  {
    printf 'taskset -c %q env ZZTOK_NFC_VARIANT=%q ZZTOK_NFC_BUILD_ROLE=%q ' "$CPU" "$variant" "$role"
    printf 'ZZTOK_NFC_REVISION=%q ' "$revision"
    printf '%q run --manifest %q --trial-pair %q ' "$binary" "$manifest" "$pair"
    printf '%q ' "$@"
    printf '\n'
  } >> "$hardware/commands.log"
  taskset -c "$CPU" env \
    ZZTOK_NFC_VARIANT="$variant" \
    ZZTOK_NFC_BUILD_ROLE="$role" \
    ZZTOK_NFC_CPU="$CPU" \
    ZZTOK_NFC_CPU_LABEL="$CPU_LABEL" \
    ZZTOK_NFC_MIDR="$MIDR" \
    ZZTOK_NFC_REVISION="$revision" \
    ZZTOK_NFC_BINARY_DIGEST="$digest" \
    ZZTOK_NFC_CACHE_TOPOLOGY="$(cache_policy "$hardware")" \
    ZZTOK_NFC_FREQUENCY_POLICY="$(frequency_policy "$hardware")" \
    "$binary" run --manifest "$manifest" --trial-pair "$pair" "$@" >> "$output"
}

extract_frozen_cell() {
  CORPORA=()
  SIZE_CLASS=""
  local args=("$@")
  local index=0
  while ((index < ${#args[@]})); do
    case "${args[$index]}" in
      --corpus)
        ((index + 1 < ${#args[@]})) || { log "--corpus requires a value"; exit 2; }
        CORPORA+=("${args[$((index + 1))]}")
        index=$((index + 2))
        ;;
      --size-class)
        ((index + 1 < ${#args[@]})) || { log "--size-class requires a value"; exit 2; }
        SIZE_CLASS="${args[$((index + 1))]}"
        index=$((index + 2))
        ;;
      *) index=$((index + 1)) ;;
    esac
  done
  ((${#CORPORA[@]} > 0)) || { log "predeclare at least one --corpus"; exit 2; }
  [[ -n "$SIZE_CLASS" ]] || { log "predeclare --size-class"; exit 2; }
}

result_label() {
  case "$1" in
    R_QUICK_FULL|LOCALIZED_R_VARIANT) printf '%s\n' localized-R-variant ;;
    N3A) printf '%s\n' N3a ;;
    N3B) printf '%s\n' N3b ;;
    *) printf '%s\n' "$1" ;;
  esac
}

run_analyzer() {
  local out="$1"
  local candidate="$2"
  local baseline_role="$3"
  local candidate_role="$4"
  local allow_revision="$5"
  shift 5
  local corpus_args=()
  local corpus
  for corpus in "${CORPORA[@]}"; do corpus_args+=(--corpus "$corpus"); done
  local revision_arg=()
  if [[ "$allow_revision" == "1" ]]; then revision_arg+=(--allow-revision-mismatch); fi
  "$ANALYZER" --baseline R --candidate "$candidate" \
    --baseline-role "$baseline_role" --candidate-role "$candidate_role" \
    "${revision_arg[@]}" "${corpus_args[@]}" --size-class "$SIZE_CLASS" \
    --bootstrap "${NFC_BOOTSTRAP:-10000}" --output "$out/summary-$candidate.json" \
    "$@" > "$out/summary-$candidate.stdout.json"
}

pair_cmd() {
  local out="$1"
  local candidate="$2"
  local trials="$3"
  local manifest="$4"
  shift 4
  ((trials >= 5)) || { log "screening requires at least five pairs"; exit 2; }
  if [[ "${NFC_FINAL:-0}" == "1" ]]; then
    ((trials >= 15)) || { log "final decisions require at least fifteen pairs"; exit 2; }
  fi
  mkdir -p "$out"
  ensure_built
  hardware_cmd "$out/hardware"
  cp "$manifest" "$out/manifest.jsonl"
  manifest="$out/manifest.jsonl"
  sha256sum "$manifest" > "$out/manifest.sha256"
  extract_frozen_cell "$@"
  local baseline_rows="$out/raw-R.jsonl"
  local candidate_rows="$out/raw-$candidate.jsonl"
  : > "$baseline_rows"
  : > "$candidate_rows"
  local pair
  for ((pair = 1; pair <= trials; pair++)); do
    snapshot_conditions "$out/pair-$pair-before"
    if ((pair % 2 == 1)); then
      execute_trial "$BIN" R variant "$pair" "$manifest" "$baseline_rows" "$out/hardware" "$@"
      execute_trial "$BIN" "$candidate" variant "$pair" "$manifest" "$candidate_rows" "$out/hardware" "$@"
    else
      execute_trial "$BIN" "$candidate" variant "$pair" "$manifest" "$candidate_rows" "$out/hardware" "$@"
      execute_trial "$BIN" R variant "$pair" "$manifest" "$baseline_rows" "$out/hardware" "$@"
    fi
    snapshot_conditions "$out/pair-$pair-after"
    check_thermal_drift "$out" "$pair"
  done
  run_analyzer "$out" "$(result_label "$candidate")" any any 0 "$baseline_rows" "$candidate_rows"
}

baseline_cmd() {
  local out="$1"
  local start_r="$2"
  local candidate_r="$3"
  local trials="$4"
  local manifest="$5"
  shift 5
  ((trials >= 5)) || { log "R drift screening requires at least five pairs"; exit 2; }
  [[ -x "$start_r" && -x "$candidate_r" ]] || { log "both R binaries must exist"; exit 2; }
  mkdir -p "$out"
  ensure_built
  hardware_cmd "$out/hardware"
  cp "$manifest" "$out/manifest.jsonl"
  manifest="$out/manifest.jsonl"
  extract_frozen_cell "$@"
  : > "$out/raw-starting-R.jsonl"
  : > "$out/raw-candidate-R.jsonl"
  local pair
  for ((pair = 1; pair <= trials; pair++)); do
    snapshot_conditions "$out/pair-$pair-before"
    if ((pair % 2 == 1)); then
      execute_trial "$start_r" R starting-R "$pair" "$manifest" "$out/raw-starting-R.jsonl" "$out/hardware" "$@"
      execute_trial "$candidate_r" R candidate-R "$pair" "$manifest" "$out/raw-candidate-R.jsonl" "$out/hardware" "$@"
    else
      execute_trial "$candidate_r" R candidate-R "$pair" "$manifest" "$out/raw-candidate-R.jsonl" "$out/hardware" "$@"
      execute_trial "$start_r" R starting-R "$pair" "$manifest" "$out/raw-starting-R.jsonl" "$out/hardware" "$@"
    fi
    snapshot_conditions "$out/pair-$pair-after"
    check_thermal_drift "$out" "$pair"
  done
  run_analyzer "$out" R starting-R candidate-R 1 \
    "$out/raw-starting-R.jsonl" "$out/raw-candidate-R.jsonl"
}

perf_cmd() {
  local out="$1"
  local variant="$2"
  local manifest="$3"
  shift 3
  mkdir -p "$out"
  ensure_built
  if [[ ! -x "$DIAG_BIN" || "${NFC_REBUILD:-0}" == "1" ]]; then
    build_bench ReleaseSafe "$DIAG_BIN"
  fi
  hardware_cmd "$out/hardware"
  resolve_cpu
  local digest
  digest="$(sha256sum "$DIAG_BIN" | cut -d' ' -f1)"
  # These are whole-process diagnostics, including load/startup. They must not
  # be divided by an isolated kernel's byte count.
  taskset -c "$CPU" perf stat -r 5 \
    -e task-clock,cycles,instructions,branches,branch-misses \
    -e context-switches,cpu-migrations \
    -- env ZZTOK_NFC_VARIANT="$variant" ZZTOK_NFC_DIAGNOSTIC=1 \
    ZZTOK_NFC_CPU="$CPU" ZZTOK_NFC_CPU_LABEL="$CPU_LABEL" ZZTOK_NFC_MIDR="$MIDR" \
    ZZTOK_NFC_REVISION="$REVISION" ZZTOK_NFC_BINARY_DIGEST="$digest" \
    ZZTOK_NFC_BUILD_ROLE=diagnostic \
    ZZTOK_NFC_CACHE_TOPOLOGY="$(cache_policy "$out/hardware")" \
    ZZTOK_NFC_FREQUENCY_POLICY="$(frequency_policy "$out/hardware")" \
    "$DIAG_BIN" run --manifest "$manifest" --diagnostic "$@" \
    > "$out/diagnostic.jsonl" 2> "$out/perf-stat-whole-process.log"
}

tokbench_cmd() {
  local out="$1"
  local reps="$2"
  local corpus="$3"
  local tokbench_dir="${TOKBENCH_DIR:-$ROOT/vendor/tokbench}"
  local driver="${TOKBENCH_BIN:-$tokbench_dir/target/release/tokbench}"
  [[ -x "$driver" ]] || { log "tokbench driver missing: $driver"; exit 1; }
  mkdir -p "$out"
  if [[ ! -r "$ROOT/zig-out/lib/libzztok.so" ]]; then
    (cd "$ROOT" && "$ZIG" build lib -Doptimize=ReleaseFast)
  fi
  hardware_cmd "$out/hardware"
  sha256sum "$ROOT/zig-out/lib/libzztok.so" > "$out/libzztok.sha256"
  sha256sum "$driver" > "$out/tokbench-driver.sha256"
  git -C "$tokbench_dir" rev-parse HEAD > "$out/tokbench-revision.txt"
  printf 'variant=R\nresolved_backend=production-localized-scalar\n' > "$out/resolved-backend.txt"
  export LD_LIBRARY_PATH="$ROOT/zig-out/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  # The pinned adapter has no candidate NFC selector. Never label its default
  # encode as F/S/N1/N2/N3. R is the only honest production control here.
  (cd "$tokbench_dir" && taskset -c "$CPU" env ZZTOK_ROOT="$ROOT" \
    ZZTOK_NFC_VARIANT=R "$driver" measure encode \
    --engine zztok --compare-to hf-tokenizers --reps "$reps" \
    --model qwen35-4b --corpus "$corpus" --corpora "$ROOT/fixtures" \
    --out "$out/tokbench-R.json")
}

command="${1:-help}"
if (($#)); then shift; fi
case "$command" in
  build) build_all ;;
  capture)
    (($# == 1)) || { usage; exit 2; }
    mkdir -p "$1"
    ensure_built
    cp "$BIN" "$1/R-$REVISION"
    printf '%s\n' "$REVISION" > "$1/R-$REVISION.revision"
    sha256sum "$1/R-$REVISION" > "$1/R-$REVISION.sha256"
    "$ZIG" version > "$1/toolchain.txt"
    ;;
  hardware) hardware_cmd "$1" ;;
  manifest)
    out="$1"; shift
    ensure_built
    "$BIN" manifest --output "$out" "$@"
    sha256sum "$out" > "$out.sha256"
    ;;
  synthetic)
    out="$1"; shift
    ensure_built
    "$BIN" synthetic --output "$out" "$@"
    sha256sum "$out" > "$out.sha256"
    ;;
  run)
    need_lock "$command" "$@"
    out="$1"; variant="$2"; pair="$3"; manifest="$4"; shift 4
    ensure_built
    hardware_cmd "$(dirname "$out")/hardware"
    : > "$out"
    execute_trial "$BIN" "$variant" variant "$pair" "$manifest" "$out" "$(dirname "$out")/hardware" "$@"
    ;;
  pair)
    need_lock "$command" "$@"
    pair_cmd "$@"
    ;;
  baseline)
    need_lock "$command" "$@"
    baseline_cmd "$@"
    ;;
  perf)
    need_lock "$command" "$@"
    perf_cmd "$@"
    ;;
  tokbench)
    need_lock "$command" "$@"
    resolve_cpu
    tokbench_cmd "$@"
    ;;
  help|--help|-h) usage ;;
  *) usage; exit 2 ;;
esac
