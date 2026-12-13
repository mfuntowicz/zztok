#!/usr/bin/env bash
# zztok tokbench entrypoint for Hugging Face Jobs.
# Runs the encode benchmark and prints results to stdout (job logs) plus a
# compact CSV summary. All knobs are env-overridable.
set -uo pipefail
cd /app

REPS="${REPS:-3}"
MODELS="${MODELS:-qwen35-4b gpt2 llama-3 deepseek-v4 bert-base-uncased t5-base}"
ENGINES="${ENGINES:-zztok tokie hf-tokenizers}"
CORPORA="${CORPORA:-english chinese japanese agentic-swe math-latex}"
OUT="${OUT:-/app/results}"
mkdir -p "$OUT"

echo "=== zztok tokbench @ HF Jobs ==="
echo "utc:       $(date -u +%FT%TZ)"
echo "arch:      $(uname -m)"
echo "nproc:     $(nproc)  (flavor quota may be lower; thread pools size by nproc)"
echo "cpu:       $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //')"
echo "reps:      $REPS"
echo "engines:   $ENGINES"
echo "corpora:   $CORPORA"
echo "models:    $MODELS"

# perf probe: PMU almost certainly unavailable in the container; degrade quietly.
if command -v perf >/dev/null 2>&1; then
    if perf stat -e cycles,instructions true >/dev/null 2>&1; then
        echo "perf:      PMU available"
    else
        echo "perf:      installed but PMU unavailable (expected in container)"
    fi
else
    echo "perf:      not installed"
fi

ENGINE_ARGS=()
for e in $ENGINES; do ENGINE_ARGS+=(--engine "$e"); done
CORPUS_ARGS=()
for c in $CORPORA; do CORPUS_ARGS+=(--corpus "$c"); done

for m in $MODELS; do
    echo
    echo "=== MODEL $m ==="
    ./tokbench measure encode --model "$m" "${ENGINE_ARGS[@]}" "${CORPUS_ARGS[@]}" \
        --reps "$REPS" --no-memory --out "$OUT/$m.json" 2>&1 | tail -4
done

echo
echo "=== CSV SUMMARY ==="
python3 - "$OUT" <<'EOF' || true
import glob, json, os, sys
out = sys.argv[1]
print("model,engine,mbps,ns_per_byte,verified,tokens")
for f in sorted(glob.glob(os.path.join(out, "*.json"))):
    try:
        d = json.load(open(f))
    except Exception:
        continue
    model = os.path.basename(f)[:-5]
    for r in d.get("results", []):
        print("{},{},{:.2f},{:.2f},{},{}".format(
            model, r.get("tokenizer_name"), r.get("mbps", 0.0),
            r.get("ns_per_byte", 0.0), r.get("verified"),
            r.get("total_tokens_produced", "")))
EOF
echo "=== DONE ==="