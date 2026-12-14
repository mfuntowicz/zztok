#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/mfuntowicz/workspace/zztok-rd/nfcbench"
OUT="$ROOT/nfc-bench-results/n3-second-pass"
MANIFEST="$ROOT/nfc-bench-results/screening-battery/manifests/natural.jsonl"
WARMUP="$ROOT/nfc-bench-results/screening-battery/manifests/warmup.jsonl"
BENCH="/tmp/zztok-bench-runs/nfc3_matrix"
ANALYZER="/tmp/zztok-bench-runs/nfc-binaries/nfc_analyze_ReleaseFast"
LOCK="/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh"
if [[ "${NFC_LOCK_HELD:-0}" != "1" ]]; then
  exec env NFC_LOCK_HELD=1 "$LOCK" bash "$0" "$@"
fi
cd "$ROOT"
REVISION="$(git rev-parse HEAD)"
BINARY_DIGEST="$(sha256sum "$BENCH" | cut -d' ' -f1)"
TOPOLOGY="L1d=64K,L1i=64K,L2=512K private,L3=16MiB shared cpu0-19"
CORPORA=(english chinese japanese korean agentic-swe math-latex chat-chatml arabic hebrew hindi bengali tamil)
VARIANTS=(N3a N3b S_N2 N3a_no_probe N3a_replay)
CELLS=(64KiB 512B 16-128B)
CORPUS_ARGS=()
for corpus in "${CORPORA[@]}"; do CORPUS_ARGS+=(--corpus "$corpus"); done

reps_for_cell() {
  case "$1" in
    64KiB) printf '4\n' ;;
    512B) printf '32\n' ;;
    16-128B) printf '64\n' ;;
    *) return 1 ;;
  esac
}

snapshot() {
  local destination="$1"
  cat /proc/loadavg > "$destination.loadavg"
  : > "$destination.temperature"
  local zone
  for zone in /sys/class/thermal/thermal_zone*; do
    [[ -r "$zone/temp" ]] || continue
    printf '%s ' "${zone##*/}" >> "$destination.temperature"
    cat "$zone/temp" >> "$destination.temperature"
  done
}

for cell in "${CELLS[@]}"; do
  directory="$OUT/runs/$cell"
  mkdir -p "$directory/pairs"
  reps="$(reps_for_cell "$cell")"
  : > "$directory/schedule.tsv"
  for pair in 1 2 3 4 5; do
    printf 'pair=%s\trotation_start=%s\tcell=%s\treps=%s\n' \
      "$pair" "$((pair % 6))" "$cell" "$reps" >> "$directory/schedule.tsv"
    snapshot "$directory/pair-$pair-before"
    taskset -c 0 "$BENCH" \
      --manifest "$MANIFEST" --warmup-manifest "$WARMUP" \
      --size-class "$cell" --split held-out --reps "$reps" --trial "$pair" \
      --revision "$REVISION" --binary-digest "$BINARY_DIGEST" \
      --hardware-topology "$TOPOLOGY" \
      2> "$directory/pairs/pair-$pair.jsonl"
    snapshot "$directory/pair-$pair-after"
  done
  cat "$directory"/pairs/pair-{1,2,3,4,5}.jsonl > "$directory/raw.jsonl"
  for variant in "${VARIANTS[@]}"; do
    mkdir -p "$directory/$variant"
    "$ANALYZER" --baseline R --candidate "$variant" \
      --baseline-role any --candidate-role any "${CORPUS_ARGS[@]}" \
      --size-class "$cell" --bootstrap 10000 \
      --output "$directory/$variant/summary.json" \
      "$directory/raw.jsonl" \
      > "$directory/$variant/summary.stdout.json" 2> "$directory/$variant/analysis.log"
    jq '.exclusions' "$directory/$variant/summary.json" > "$directory/$variant/exclusions.json"
  done
done
