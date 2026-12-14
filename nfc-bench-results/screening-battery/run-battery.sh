#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/mfuntowicz/workspace/zztok-rd/nfcbench"
OUT="$ROOT/nfc-bench-results/screening-battery"
MANIFEST="$OUT/manifests/natural.jsonl"
WARMUP="$OUT/manifests/warmup.jsonl"
ANALYZER="/tmp/zztok-bench-runs/nfc-binaries/nfc_analyze_ReleaseFast"
LOCK="/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh"
if [[ "${NFC_LOCK_HELD:-0}" != "1" ]]; then
  exec env NFC_LOCK_HELD=1 "$LOCK" bash "$0" "$@"
fi
cd "$ROOT"

CORPORA=(english chinese japanese korean agentic-swe math-latex chat-chatml arabic hebrew hindi bengali tamil)
DEFAULT_VARIANTS="R_QUICK_FULL N1_SCALAR N1_NEON N1_SVE2 N2_DIRECT N2_64 N2_128 N2_256 N2_512 N2_1024"
read -r -a VARIANTS <<< "${BATTERY_VARIANTS:-$DEFAULT_VARIANTS}"
CELLS=(64KiB 512B 16-128B)
CORPUS_ARGS=()
for corpus in "${CORPORA[@]}"; do
  CORPUS_ARGS+=(--corpus "$corpus")
done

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

run_side() {
  local variant="$1"
  local cell="$2"
  local pair="$3"
  local side="$4"
  local reps="$5"
  local battery_variant="$6"
  local directory="$OUT/runs/$battery_variant/$cell"
  local output="$directory/pairs/pair-$pair-$side.jsonl"
  tools/nfc_bench.sh run "$output" "$variant" "$pair" "$MANIFEST" \
    --warmup-manifest "$WARMUP" --warmup-limit 12 --warmup-reps 1 \
    --size-class "$cell" --split held-out --reps "$reps" \
    2> "$output.stderr"
}

for variant in "${VARIANTS[@]}"; do
  for cell in "${CELLS[@]}"; do
    directory="$OUT/runs/$variant/$cell"
    mkdir -p "$directory/pairs"
    reps="$(reps_for_cell "$cell")"
    : > "$directory/schedule.tsv"
    for pair in 1 2 3 4 5; do
      if ((pair % 2 == 1)); then
        order="R,$variant"
      else
        order="$variant,R"
      fi
      printf 'pair=%s\torder=%s\tcell=%s\treps=%s\n' "$pair" "$order" "$cell" "$reps" \
        >> "$directory/schedule.tsv"
      snapshot "$directory/pair-$pair-before"
      if ((pair % 2 == 1)); then
        run_side R "$cell" "$pair" R "$reps" "$variant"
        run_side "$variant" "$cell" "$pair" candidate "$reps" "$variant"
      else
        run_side "$variant" "$cell" "$pair" candidate "$reps" "$variant"
        run_side R "$cell" "$pair" R "$reps" "$variant"
      fi
      snapshot "$directory/pair-$pair-after"
    done
    : > "$directory/raw-R.jsonl"
    : > "$directory/raw-candidate.jsonl"
    for pair in 1 2 3 4 5; do
      cat "$directory/pairs/pair-$pair-R.jsonl" >> "$directory/raw-R.jsonl"
      cat "$directory/pairs/pair-$pair-candidate.jsonl" >> "$directory/raw-candidate.jsonl"
    done

    candidate_label="$variant"
    if [[ "$variant" == "R_QUICK_FULL" ]]; then
      candidate_label="localized-R-variant"
    fi
    summary_args=(--baseline R --candidate "$candidate_label"
      --baseline-role any --candidate-role any "${CORPUS_ARGS[@]}"
      --size-class "$cell" --bootstrap 10000)
    if [[ "$variant" == "R_QUICK_FULL" ]]; then
      "$ANALYZER" "${summary_args[@]}" \
        --output "$directory/summary.json" \
        "$directory/raw-R.jsonl" "$directory/raw-candidate.jsonl" \
        > "$directory/summary.stdout.json" 2> "$directory/analysis.log"
      jq '.exclusions' "$directory/summary.json" > "$directory/exclusions.json"
    else
      set +e
      "$ANALYZER" "${summary_args[@]}" \
        --output "$directory/rejected-summary.json" \
        "$directory/raw-R.jsonl" "$directory/raw-candidate.jsonl" \
        > "$directory/rejected.stdout.json" 2> "$directory/analysis-rejection.log"
      status=$?
      set -e
      printf '%s\n' "$status" > "$directory/analysis-rejection.status"
      if ((status == 0)); then
        printf 'diagnostic-only candidate unexpectedly accepted\n' >&2
        exit 1
      fi
    fi
  done
done
