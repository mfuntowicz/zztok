#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUT="${PERF_OUT:-$ROOT/metrics/perf-model-report}"
PERF=${PERF:-/usr/sbin/perf}
ITERATIONS=${ITERATIONS:-9}
DIAG_ITERATIONS=${DIAG_ITERATIONS:-5}
CORPORA=${CORPORA:-"english chinese"}
mkdir -p "$OUT"
cd "$ROOT"

BUILD_DIR=$(mktemp -d "${TMPDIR:-/tmp}/zztok-perf-report.XXXXXX")
trap 'rm -rf "$BUILD_DIR"' EXIT
BIN="$BUILD_DIR/perf_model_report"

# Debug symbols and frame pointers make the sampled stacks useful without changing
# the optimization mode. Diagnostics stay disabled in every perf-measured process.
zig build-exe -OReleaseFast -fno-strip -fno-omit-frame-pointer \
    --dep zztok -Mroot=tools/perf_model_report.zig -Mzztok=src/root.zig \
    -femit-bin="$BIN" > "$OUT/build.log" 2>&1

EVENTS='cpu_cycles,instructions,l1d_cache,l1d_cache_refill,stall_backend,stall_frontend,br_mis_pred,br_pred,cycles,cache-references,cache-misses,branch-misses'
ARM_EVENTS='cpu_cycles,inst_retired,l1d_cache,l1d_cache_refill,stall_backend,stall_frontend,br_mis_pred,br_pred'
MODELS=(
    'qwen35-4b=vendor/tokbench/data/models/qwen35-4b/tokenizer.json'
    'gpt2=vendor/tokbench/data/models/gpt2/tokenizer.json'
    'llama-3=vendor/tokbench/data/models/llama-3/tokenizer.json'
    'deepseek-v4=vendor/tokbench/data/models/deepseek-v4/tokenizer.json'
    'bert-base-uncased=vendor/tokbench/data/models/bert-base-uncased/tokenizer.json'
    't5-base=vendor/tokbench/data/models/t5-base/tokenizer.json'
)

for model_spec in "${MODELS[@]}"; do
    model=${model_spec%%=*}
    model_path=${model_spec#*=}
    for corpus in $CORPORA; do
        case "$corpus" in
            english|chinese) ;;
            *) echo "unsupported corpus: $corpus" >&2; exit 2 ;;
        esac
        corpus_path="fixtures/$corpus.txt"
        prefix="$OUT/$model.$corpus"
        args=(--model "$model_path" --corpus "$corpus_path"
              --iterations "$ITERATIONS" --label "$model")

        echo "[$model/$corpus] perf stat"
        printf '%s\n' "$EVENTS" > "$prefix.events.txt"
        if ! "$PERF" stat -x ';' -o "$prefix.perf_stat.csv" -e "$EVENTS" -- \
            "$BIN" "${args[@]}" > "$prefix.stat.json" 2> "$prefix.stat.stderr"; then
            # Some ARM PMU setups reject legacy aliases. Keep the failed evidence and
            # retry with only architected armv8_pmuv3_0 event names.
            mv "$prefix.perf_stat.csv" "$prefix.perf_stat.aliases-failed.csv" 2>/dev/null || true
            printf '%s\n' "$ARM_EVENTS" > "$prefix.events.txt"
            "$PERF" stat -x ';' -o "$prefix.perf_stat.csv" -e "$ARM_EVENTS" -- \
                "$BIN" "${args[@]}" > "$prefix.stat.json" 2> "$prefix.stat.stderr"
        fi

        echo "[$model/$corpus] perf record"
        "$PERF" record -q -e cycles:u -F 999 -g -o "$prefix.perf.data" -- \
            "$BIN" "${args[@]}" > "$prefix.record.json" 2> "$prefix.record.log"
        "$PERF" report -i "$prefix.perf.data" --stdio --no-children \
            --sort=comm,dso,sym --percent-limit=0.01 \
            > "$prefix.report.self.txt" 2> "$prefix.report.self.log"
        "$PERF" report -i "$prefix.perf.data" --stdio --children \
            --sort=comm,dso,sym --percent-limit=0.01 \
            > "$prefix.report.children.txt" 2> "$prefix.report.children.log"
        printf '%s\n' 'frame-pointer (-fno-omit-frame-pointer); cycles:u user-only sampling' \
            > "$prefix.unwind.txt"

        if grep -q '\[unknown\]' "$prefix.report.self.txt" "$prefix.report.children.txt"; then
            cp "$prefix.report.self.txt" "$prefix.report.self.fp.txt"
            cp "$prefix.report.children.txt" "$prefix.report.children.fp.txt"
            echo "[$model/$corpus] unknown frames; retrying with DWARF unwinding"
            if "$PERF" record -q -e cycles:u -F 999 --call-graph=dwarf,512 \
                -o "$prefix.perf.dwarf.data" -- "$BIN" "${args[@]}" \
                > "$prefix.record.dwarf.json" 2> "$prefix.record.dwarf.log"; then
                "$PERF" report -i "$prefix.perf.dwarf.data" --stdio --no-children \
                    --sort=comm,dso,sym --percent-limit=0.01 \
                    > "$prefix.report.self.txt" 2> "$prefix.report.self.log"
                "$PERF" report -i "$prefix.perf.dwarf.data" --stdio --children \
                    --sort=comm,dso,sym --percent-limit=0.01 \
                    > "$prefix.report.children.txt" 2> "$prefix.report.children.log"
                printf '%s\n' 'DWARF dwarf,512 fallback after [unknown] frames; FP reports retained as *.fp.txt' \
                    > "$prefix.unwind.txt"
                rm -f "$prefix.perf.dwarf.data"
            else
                printf '%s\n' 'DWARF fallback failed; frame-pointer reports retained' \
                    > "$prefix.unwind.txt"
            fi
        fi
        rm -f "$prefix.perf.data"

        echo "[$model/$corpus] separate diagnostics"
        "$BIN" --model "$model_path" --corpus "$corpus_path" \
            --iterations "$DIAG_ITERATIONS" --label "$model" --diagnostics \
            > "$prefix.diagnostics.json" 2> "$prefix.diagnostics.stderr"
    done
done

python3 - "$OUT" "$CORPORA" <<'PY'
import json
import math
import pathlib
import platform
import re
import sys

out = pathlib.Path(sys.argv[1])
corpora = sys.argv[2].split()
models = [
    "qwen35-4b",
    "gpt2",
    "llama-3",
    "deepseek-v4",
    "bert-base-uncased",
    "t5-base",
]


def load_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_counters(path):
    counters = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split(";")
            if len(fields) < 3:
                continue
            raw_value = fields[0].strip()
            event = fields[2].strip()
            try:
                value = int(raw_value.replace(",", ""))
            except ValueError:
                value = None
            runtime = None
            enabled_pct = None
            if len(fields) > 3:
                try:
                    runtime = int(fields[3].strip())
                except ValueError:
                    pass
            if len(fields) > 4:
                try:
                    enabled_pct = float(fields[4].strip().rstrip("%"))
                except ValueError:
                    pass
            counters[event] = {
                "value": value,
                "raw": raw_value,
                "runtime": runtime,
                "enabled_pct": enabled_pct,
            }
    return counters


def value(counters, *names):
    for name in names:
        item = counters.get(name)
        if item is not None and item["value"] is not None:
            return item["value"]
    return None


def ratio(numerator, denominator, scale=1.0):
    if numerator is None or denominator is None or denominator == 0:
        return None
    return scale * numerator / denominator


def fmt(number, digits=2):
    if number is None or not math.isfinite(number):
        return "n/a"
    return f"{number:.{digits}f}"


def md_escape(text):
    return str(text).replace("|", "\\|").replace("\n", " ")


def clean_symbol(symbol):
    symbol = re.sub(r"^\[[.a-zA-Z]\]\s*", "", symbol.strip())
    return symbol or "[unknown]"


def short_symbol(symbol, limit=72):
    symbol = clean_symbol(symbol)
    if len(symbol) <= limit:
        return symbol
    return "…" + symbol[-(limit - 1):]


def top_functions(path, limit=15):
    functions = []
    pattern = re.compile(r"^\s*(\d+(?:\.\d+)?)%\s+(.+?)\s*$")
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = pattern.match(line)
            if not match:
                continue
            percent = float(match.group(1))
            columns = re.split(r"\s{2,}", match.group(2).strip())
            if len(columns) >= 3:
                symbol = columns[-1]
            elif columns:
                symbol = columns[-1]
            else:
                continue
            functions.append((percent, clean_symbol(symbol)))
            if len(functions) == limit:
                break
    return functions


def counter_table(counters):
    rows = ["| Event | Count | Runtime enabled |", "|---|---:|---:|"]
    for event, item in counters.items():
        enabled = item["enabled_pct"]
        enabled_text = "n/a" if enabled is None else fmt(enabled, 1) + "%"
        rows.append(f"| `{md_escape(event)}` | {md_escape(item['raw'])} | {enabled_text} |")
    return "\n".join(rows)


def cache_section(cache):
    if not cache.get("supported"):
        return "No piece cache (family); this engine family has no BPE worker cache counters."
    lookups = cache["lookups"]
    insertions = cache["insertions"]
    replacements = cache["replacements"]
    replacement_pct = ratio(replacements, insertions, 100)
    hash_reuse_pct = ratio(cache["hash_reuses"], insertions, 100)
    rows = [
        "The counters below are from one separate cold-cache diagnostic pass, not a timed iteration.",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Hit rate | {fmt(cache['hit_pct'], 2)}% |",
        f"| Lookups / bytes | {lookups:,} / {cache['lookup_bytes']:,} |",
        f"| Hits / bytes / emitted ids | {cache['hits']:,} / {cache['hit_bytes']:,} / {cache['hit_ids']:,} |",
        f"| Insertions / bytes | {insertions:,} / {cache['inserted_bytes']:,} |",
        f"| Replacements | {replacements:,} ({fmt(replacement_pct, 2)}% of insertions) |",
        f"| Hash reuses | {cache['hash_reuses']:,} ({fmt(hash_reuse_pct, 2)}% of insertions) |",
        f"| Miss-path BPE bytes (lookup - hit bytes) | {cache['lookup_bytes'] - cache['hit_bytes']:,} |",
        "",
        "Length histogram buckets are lookup counts for 1–2, 3–4, 5–8, 9–16, and 17+ bytes. "
        "Keys above 16 bytes bypass this cache.",
        "",
        "| Pretoken bytes | Lookups | Share |",
        "|---|---:|---:|",
    ]
    labels = ["1–2", "3–4", "5–8", "9–16", "17+"]
    for label, count in zip(labels, cache["length_histogram"]):
        rows.append(f"| {label} | {count:,} | {fmt(ratio(count, lookups, 100), 2)}% |")
    rows.extend([
        "",
        f"**Cache use:** {cache['hits']:,} hits confirm that cached ids are reused. "
        f"Hash lending was reused on {fmt(hash_reuse_pct, 2)}% of insertions. "
        f"Replacements affected {fmt(replacement_pct, 2)}% of insertions; a high value indicates "
        "direct-mapped slot pressure, not a disabled cache.",
    ])
    return "\n".join(rows)


def bpe_section(counters):
    if counters is None:
        return "No BPE merge counters for this family."
    pairs = counters["hash_hit_count"] + counters["hash_miss_count"]
    rows = [
        "| Counter | Value |",
        "|---|---:|",
    ]
    for name, count in counters.items():
        rows.append(f"| `{name}` | {count:,} |")
    rows.extend([
        "",
        f"Derived: {fmt(ratio(counters['merge_iteration_count'], counters['pre_token_count']), 2)} "
        "merge iterations per BPE pretoken; "
        f"{fmt(ratio(counters['pair_candidate_count'], counters['merge_iteration_count']), 2)} "
        "pair candidates per merge iteration; "
        f"{fmt(ratio(counters['hash_miss_count'], pairs, 100), 2)}% hash-pair misses.",
    ])
    return "\n".join(rows)


def profile_section(title, profile, note):
    total_ns = profile["total_ns"]
    rows = [
        f"### {title}",
        "",
        note,
        "",
        "| Stage | ms | % of instrumented total | Calls | ns/call |",
        "|---|---:|---:|---:|---:|",
    ]
    stage_sum = 0
    for stage, stats in profile["stages"].items():
        stage_sum += stats["elapsed_ns"]
        rows.append(
            f"| `{stage}` | {fmt(stats['elapsed_ns'] / 1e6, 3)} | "
            f"{fmt(stats['pct_of_total'], 2)}% | {stats['calls']:,} | "
            f"{fmt(stats['ns_per_call'], 1)} |"
        )
    residual_ns = max(0, total_ns - stage_sum)
    rows.append(
        f"| glue + clocks / residual | {fmt(residual_ns / 1e6, 3)} | "
        f"{fmt(ratio(residual_ns, total_ns, 100), 2)}% | — | — |"
    )
    rows.append(f"| **total** | **{fmt(total_ns / 1e6, 3)}** | **100.00%** | — | — |")
    return "\n".join(rows)


records = []
for model in models:
    for corpus in corpora:
        prefix = out / f"{model}.{corpus}"
        stat = load_json(pathlib.Path(str(prefix) + ".stat.json"))
        diagnostics = load_json(pathlib.Path(str(prefix) + ".diagnostics.json"))
        counters = read_counters(pathlib.Path(str(prefix) + ".perf_stat.csv"))
        cycles = value(counters, "cpu_cycles", "cycles")
        instructions = value(counters, "instructions", "inst_retired")
        cache_misses = value(counters, "cache-misses", "l1d_cache_refill")
        cache_references = value(counters, "cache-references", "l1d_cache")
        branch_misses = value(counters, "branch-misses", "br_mis_pred")
        branches = value(counters, "br_pred", "branch-instructions")
        l1d_refills = value(counters, "l1d_cache_refill", "cache-misses")
        total_input_bytes = stat["encode"]["total_bytes"]
        metrics = {
            "ipc": ratio(instructions, cycles),
            "cache_miss_pct": ratio(cache_misses, cache_references, 100),
            "branch_miss_pct": ratio(branch_misses, branches, 100),
            "stall_backend_pct": ratio(value(counters, "stall_backend"), cycles, 100),
            "stall_frontend_pct": ratio(value(counters, "stall_frontend"), cycles, 100),
            "l1d_refills_per_byte": ratio(l1d_refills, total_input_bytes),
        }
        top = top_functions(pathlib.Path(str(prefix) + ".report.self.txt"), 15)
        unwind = pathlib.Path(str(prefix) + ".unwind.txt").read_text(encoding="utf-8").strip()
        events = pathlib.Path(str(prefix) + ".events.txt").read_text(encoding="utf-8").strip()
        record = {
            "model": model,
            "corpus": corpus,
            "prefix": prefix,
            "stat": stat,
            "diagnostics": diagnostics,
            "counters": counters,
            "metrics": metrics,
            "top": top,
            "unwind": unwind,
            "events": events,
        }
        records.append(record)

        encode = stat["encode"]
        cache = diagnostics["cache"]
        attribution = diagnostics.get("stage_attribution")
        dominant = None
        if attribution:
            dominant = max(
                attribution["coarse"]["stages"].items(),
                key=lambda item: item[1]["elapsed_ns"],
            )
        hottest = top[0] if top else (0.0, "[no sampled symbol]")
        md_name = f"{model}.md" if corpus == "english" else f"{model}-{corpus}.md"
        lines = [
            f"# {model} — {corpus} performance",
            "",
            "## Scope and method",
            "",
            f"- Engine family: `{stat['family']}`; vocabulary {stat['vocab_len']:,}; "
            f"merge entries {stat['merge_len']:,}.",
            f"- Corpus: `{stat['corpus_path']}` ({stat['corpus_bytes']:,} bytes); "
            f"{stat['iterations']} measured iterations after {stat['warmup_iterations']} warmups.",
            "- Every measured encode calls `engine.reset`, so scratch capacity is retained but the "
            "piece cache starts cold. Repeats within the corpus can hit; previous iterations cannot.",
            "- Throughput and engine stages are encode-only. Perf counters/samples cover model read, "
            "compile, warmup, and all measured encodes because perf wraps the whole process.",
            "- Perf runs have all cache/BPE statistics disabled. Diagnostics are separate processes "
            "and never contribute to the throughput above.",
            f"- Sampling unwind: {md_escape(unwind)}.",
            "",
            "## Throughput and load",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Median throughput | **{fmt(encode['median_mb_s'], 3)} MB/s** |",
            f"| Range | {fmt(encode['min_mb_s'], 3)}–{fmt(encode['max_mb_s'], 3)} MB/s |",
            f"| Median encode | {fmt(encode['median_ms'], 3)} ms |",
            f"| IDs per iteration | {encode['ids_per_iteration']:,} |",
            f"| Total encoded bytes / ids | {encode['total_bytes']:,} / {encode['total_ids']:,} |",
            f"| Model load (read + compile) | {fmt(stat['load_ms'], 3)} ms |",
            f"| Model read | {fmt(stat['read_ms'], 3)} ms |",
            f"| Model compile | {fmt(stat['compile_ms'], 3)} ms |",
            "",
            "## Hardware counters and bottleneck",
            "",
            "| Metric | Value | Formula |",
            "|---|---:|---|",
            f"| IPC | {fmt(metrics['ipc'], 3)} | instructions / cpu_cycles |",
            f"| Cache-miss rate | {fmt(metrics['cache_miss_pct'], 3)}% | cache-misses / cache-references |",
            f"| Branch-miss rate | {fmt(metrics['branch_miss_pct'], 3)}% | branch-misses / br_pred |",
            f"| Backend stalls | {fmt(metrics['stall_backend_pct'], 3)}% of cycles | stall_backend / cpu_cycles |",
            f"| Frontend stalls | {fmt(metrics['stall_frontend_pct'], 3)}% of cycles | stall_frontend / cpu_cycles |",
            f"| L1D refills per input byte | {fmt(metrics['l1d_refills_per_byte'], 6)} | "
            "l1d_cache_refill / encoded corpus bytes |",
            "",
        ]
        if dominant:
            lines.append(
                f"The dominant coarse engine stage is `{dominant[0]}` at "
                f"{fmt(dominant[1]['pct_of_total'], 2)}% of its instrumented pass. "
                f"The hottest sampled self-time symbol is `{md_escape(hottest[1])}` "
                f"({fmt(hottest[0], 2)}%)."
            )
        else:
            lines.append(
                f"This family has no BPE stage profiler. The hottest sampled self-time symbol is "
                f"`{md_escape(hottest[1])}` ({fmt(hottest[0], 2)}%). Use the sampling table "
                "with the PMU rates above for stage attribution."
            )
        lines.extend([
            "",
            "<details><summary>Raw counter values and perf multiplexing</summary>",
            "",
            counter_table(counters),
            "",
            "</details>",
            "",
            "## Piece cache",
            "",
            cache_section(cache),
            "",
            "## BPE counters",
            "",
            bpe_section(diagnostics.get("bpe_counters")),
            "",
        ])
        if attribution:
            lines.extend([
                "## Engine stage attribution",
                "",
                profile_section(
                    "Coarse pass",
                    attribution["coarse"],
                    "One representative cold-cache pass with cache/BPE counters enabled. "
                    "These instrumented wall times are not the uninstrumented throughput samples.",
                ),
                "",
                profile_section(
                    "Fine pre-token pass",
                    attribution["fine"],
                    "Fine mode inserts per-piece clock calls and substantially inflates total time. "
                    "Use it for relative cache/BPE/emission clues, not absolute production time.",
                ),
                "",
            ])
        lines.extend([
            "## Top 15 sampled self-time functions",
            "",
            "User-only `cycles:u`, 999 Hz, no-children report. Percentages are samples attributed "
            "to the function itself, not its callees.",
            "",
            "| Self time | Function |",
            "|---:|---|",
        ])
        if top:
            for percent, symbol in top:
                lines.append(f"| {fmt(percent, 2)}% | `{md_escape(symbol)}` |")
        else:
            lines.append("| n/a | No symbols resolved; inspect the raw report and unwind caveat. |")
        lines.extend([
            "",
            "## Evidence files and caveats",
            "",
            f"- [Uninstrumented perf-stat JSON]({model}.{corpus}.stat.json); "
            f"[separate diagnostics JSON]({model}.{corpus}.diagnostics.json).",
            f"- [perf stat CSV]({model}.{corpus}.perf_stat.csv); "
            f"[self report]({model}.{corpus}.report.self.txt); "
            f"[children report]({model}.{corpus}.report.children.txt).",
            f"- Events: `{md_escape(events)}`.",
            "- If runtime-enabled is below 100%, perf multiplexed the ARM PMU and scaled the count. "
            "Ratios remain useful but have additional sampling variance; raw values are retained above.",
            "- ARM stall events are implementation-specific PMU signals, not a complete time breakdown; "
            "frontend and backend shares need not sum to 100%. WSL2 perf_event_paranoid=2 restricts "
            "kernel visibility, so sampling is explicitly user-only.",
        ])
        (out / md_name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def summary_table(selected):
    headers = [
        "Model", "Family", "MB/s", "Load ms", "IPC", "Cache miss %",
        "Branch miss %", "Backend stall %", "Frontend stall %", "L1D refill/byte",
        "Piece-cache hit %", "Top 3 sampled self-time functions",
    ]
    rows = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for record in selected:
        stat = record["stat"]
        metrics = record["metrics"]
        cache = record["diagnostics"]["cache"]
        cache_hit = fmt(cache["hit_pct"], 2) + "%" if cache.get("supported") else "— (family)"
        top = "<br>".join(
            f"{md_escape(short_symbol(symbol, 58))} ({fmt(percent, 1)}%)"
            for percent, symbol in record["top"][:3]
        ) or "n/a"
        cells = [
            record["model"],
            stat["family"],
            fmt(stat["encode"]["median_mb_s"], 2),
            fmt(stat["load_ms"], 2),
            fmt(metrics["ipc"], 3),
            fmt(metrics["cache_miss_pct"], 2),
            fmt(metrics["branch_miss_pct"], 2),
            fmt(metrics["stall_backend_pct"], 2),
            fmt(metrics["stall_frontend_pct"], 2),
            fmt(metrics["l1d_refills_per_byte"], 5),
            cache_hit,
            top,
        ]
        rows.append("| " + " | ".join(md_escape(cell) for cell in cells) + " |")
    return "\n".join(rows)


summary = [
    "# Six-model performance summary",
    "",
    "All runs use ReleaseFast, scalar engine defaults, fixed corpus bytes, nine measured "
    "iterations (or the count recorded in each per-model JSON), two warmups, and separate "
    "diagnostic passes. English is the primary comparison; Chinese isolates CJK behavior.",
    "",
]
for corpus in corpora:
    selected = [record for record in records if record["corpus"] == corpus]
    title = "Primary: English" if corpus == "english" else f"Secondary: {corpus.capitalize()}"
    summary.extend([f"## {title}", "", summary_table(selected), ""])

bpe_records = [record for record in records if record["stat"]["family"] == "bpe_byte_level"]
summary.extend([
    "## Cross-model findings",
    "",
    "- **Where time goes:** each per-model report ranks coarse engine stages (BPE only) and the "
    "top 15 sampled self-time functions. The summary's top-three column identifies the process-wide "
    "hotspots, which can also include model loading because perf wraps the full process.",
    "- **Piece-cache correctness:** every BPE diagnostic run records lookups, hits, insertions, "
    "replacements, length buckets, and hash reuse. Active hits and hash reuse demonstrate that the "
    "cache path is exercised; replacement rates expose direct-mapped pressure. WordPiece and Unigram "
    "correctly report `no piece cache (family)`.",
    "- **Cold-cache scope:** `engine.reset` clears the piece cache before every throughput iteration "
    "and diagnostic pass. Hit percentages therefore measure reuse inside one corpus, not artificial "
    "cross-iteration hits.",
    "- **Bottlenecks:** interpret IPC together with L1D refill, branch-miss, and backend/frontend "
    "stall rates. Low IPC with high backend stalls/refills points to data access; high branch misses "
    "point to unpredictable control flow. Fine stage timings include heavy per-piece clock overhead "
    "and are relative clues only.",
    "",
])

english_records = [record for record in records if record["corpus"] == "english"]
if english_records:
    summary.extend(["### English bottleneck readout", ""])
    for record in english_records:
        attribution = record["diagnostics"].get("stage_attribution")
        hottest = record["top"][0] if record["top"] else (0.0, "[no sampled symbol]")
        if attribution:
            ranked_stages = sorted(
                attribution["coarse"]["stages"].items(),
                key=lambda item: item[1]["elapsed_ns"],
                reverse=True,
            )
            dominant_name, dominant = ranked_stages[0]
            second_name, second = ranked_stages[1]
            stage_text = (
                f"`{dominant_name}` {fmt(dominant['pct_of_total'], 1)}%, then "
                f"`{second_name}` {fmt(second['pct_of_total'], 1)}%"
            )
        else:
            stage_text = "no BPE stage profiler"
        summary.append(
            f"- **{record['model']}:** {stage_text}; hottest self symbol "
            f"`{md_escape(short_symbol(hottest[1]))}` at {fmt(hottest[0], 1)}%. "
            f"IPC {fmt(record['metrics']['ipc'], 2)}, backend stalls "
            f"{fmt(record['metrics']['stall_backend_pct'], 1)}%."
        )
    summary.append("")

all_bpe_records = [record for record in records if record["stat"]["family"] == "bpe_byte_level"]
if all_bpe_records:
    if all(record["diagnostics"]["cache"]["hash_reuses"] ==
           record["diagnostics"]["cache"]["insertions"] for record in all_bpe_records):
        hash_result = "hash lending was reused on 100% of insertions in every BPE pass"
    else:
        hash_result = "hash lending coverage varies by pass; see the per-model counters"
    summary.extend([
        "### Piece-cache readout",
        "",
        f"Across all BPE passes, {hash_result}. This validates the get-to-put hash-reuse path; "
        "nonzero hits validate id reuse. Lookup volume and replacements are reported per pass below.",
        "",
    ])
    for corpus in corpora:
        selected = [record for record in all_bpe_records if record["corpus"] == corpus]
        if not selected:
            continue
        hit_rates = [record["diagnostics"]["cache"]["hit_pct"] for record in selected]
        lookups = [record["diagnostics"]["cache"]["lookups"] for record in selected]
        replacement_rates = [
            ratio(
                record["diagnostics"]["cache"]["replacements"],
                record["diagnostics"]["cache"]["insertions"],
                100,
            )
            for record in selected
        ]
        summary.append(
            f"- **{corpus.capitalize()}:** hit rates {fmt(min(hit_rates), 2)}–"
            f"{fmt(max(hit_rates), 2)}%; lookups {min(lookups):,}–{max(lookups):,}; "
            f"replacements/insertions {fmt(min(replacement_rates), 2)}–"
            f"{fmt(max(replacement_rates), 2)}%. High replacement rates identify slot pressure."
        )
    summary.append("")

summary.extend([
    "## Perf caveats",
    "",
    f"- Host: `{md_escape(platform.platform())}`; perf data were collected under WSL2 with "
    "`perf_event_paranoid=2`. Kernel symbols are restricted; sampling used `cycles:u`.",
    "- Frame pointers and debug symbols were enabled. Any `[unknown]` frames triggered a DWARF "
    "`dwarf,512` retry; each report records whether that fallback ran and retains FP reports.",
    "- ARM PMU events can be multiplexed. Counts are perf-scaled when runtime-enabled is below 100%; "
    "the raw CSV and per-event runtime percentages are evidence for judging counter quality.",
    "- Process-wide counters include model read/compile and warmup, whereas MB/s and engine stage "
    "timings cover encode only. This distinction matters most for small/fast-loading models.",
])
for record in records:
    report_text = pathlib.Path(str(record["prefix"]) + ".report.self.txt").read_text(
        encoding="utf-8", errors="replace"
    )
    if "[unknown]" in report_text:
        summary.append(
            f"- `{record['model']}/{record['corpus']}` still contains `[unknown]` frames after "
            "the unwind fallback; inspect its raw report before interpreting stack edges."
        )
(out / "SUMMARY.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
print(f"wrote {len(records)} model/corpus reports and SUMMARY.md in {out}")
PY
