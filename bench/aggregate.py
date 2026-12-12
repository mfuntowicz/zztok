#!/usr/bin/env python3
"""Aggregate tokbench result JSONs across trials into the final report tables.

Usage:
  bench/aggregate.py bench/final_trial*.json [--family encode|decode|latency]

Reads each run's `results` (tokenizer_name, mbps, ns_per_byte/ns_per_token,
verified, decode_verified, unsupported, p50/p99 latency fields), groups by
(engine, corpus), takes the within-run median, then the cross-trial median
and min-max spread. Prints:
  - the per-engine aggregate table (median MB/s or us, spread, verified cells)
  - the zztok-vs-fastest-verified-competitor speedup per cell
Exit code 0 always (this is a reporting tool, not a gate).
"""
import json
import sys
from statistics import median


def collect(path):
    with open(path) as fh:
        doc = json.load(fh)
    runs = doc.get("runs")
    if runs is None:
        runs = [{"dataset_metadata": doc.get("dataset_metadata", {}),
                 "results": doc.get("results", [])}]
    return runs


def cell_value(result, family):
    if result.get("unsupported") is not None:
        return None
    if family == "latency":
        p50 = result.get("latency_p50_us") or result.get("p50_us")
        return p50
    if family == "decode":
        return result.get("decode_mbps")
    return result.get("mbps")


def verified(result, family):
    if result.get("unsupported") is not None:
        return False
    if family == "decode":
        return bool(result.get("decode_verified"))
    return bool(result.get("verified"))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    family = "encode"
    for a in sys.argv[1:]:
        if a.startswith("--family"):
            family = a.split("=", 1)[1] if "=" in a else "encode"
    if not args:
        print("usage: aggregate.py <results.json>... [--family=encode|decode|latency]",
              file=sys.stderr)
        return 0

    # cells[(engine, corpus)][trial] = value
    cells = {}
    verif = {}
    for path in args:
        for run in collect(path):
            corpus = run.get("dataset_metadata", {}).get("corpus") or "?"
            for result in run.get("results", []):
                engine = result.get("tokenizer_name", "?")
                value = cell_value(result, family)
                key = (engine, corpus)
                cells.setdefault(key, []).append(value)
                verif.setdefault(key, {})[path] = verified(result, family)

    engines = sorted({e for e, _ in cells})
    corpora = sorted({c for _, c in cells})
    unit = "us (p50)" if family == "latency" else "MB/s"

    print(f"# {family} — {len(args)} trial(s), median [min-max]")
    header = "| engine | " + " | ".join(corpora) + " | aggregate |"
    print(header)
    print("|---" * (len(corpora) + 2) + "|")
    for engine in engines:
        row = [engine]
        values = []
        for corpus in corpora:
            samples = [v for v in cells.get((engine, corpus), []) if v is not None]
            if not samples:
                row.append("-")
                continue
            med = median(samples)
            values.append(med)
            if len(samples) > 1:
                row.append(f"{med:.1f} [{min(samples):.1f}-{max(samples):.1f}]")
            else:
                row.append(f"{med:.1f}")
        agg = median(values) if values else None
        row.append(f"**{agg:.1f}**" if agg is not None else "-")
        print("| " + " | ".join(row) + " |")

    # Verification coverage + speedups vs fastest verified competitor.
    print()
    print("## verification coverage (cells verified / trials)")
    for engine in engines:
        cells_ok = sum(1 for (e, c), per_trial in verif.items()
                       if e == engine and any(per_trial.values()))
        cells_total = sum(1 for (e, _) in verif if e == engine)
        print(f"- {engine}: {cells_ok}/{cells_total} cell-trials verified")

    print()
    print("## zztok vs fastest verified competitor per corpus (median basis)")
    for corpus in corpora:
        zsamples = [v for v in cells.get(("zztok", corpus), []) if v is not None]
        if not zsamples:
            continue
        zmed = median(zsamples)
        best_engine, best_val = None, None
        for engine in engines:
            if engine == "zztok":
                continue
            # only consider engines verified on this corpus in at least one trial
            if not any(verif.get((engine, corpus), {}).values()):
                continue
            esamples = [v for v in cells.get((engine, corpus), []) if v is not None]
            if not esamples:
                continue
            emed = median(esamples)
            if family == "latency":
                # lower is better for latency
                if best_val is None or emed < best_val:
                    best_engine, best_val = engine, emed
            else:
                if best_val is None or emed > best_val:
                    best_engine, best_val = engine, emed
        if best_engine is None:
            print(f"- {corpus}: no verified competitor cell")
            continue
        if family == "latency":
            ratio = best_val / zmed if zmed else float("inf")
            verdict = "zztok LEADS" if zmed < best_val else f"behind {best_engine}"
        else:
            ratio = zmed / best_val if best_val else float("inf")
            verdict = "zztok LEADS" if zmed > best_val else f"behind {best_engine}"
        print(f"- {corpus}: zztok {zmed:.1f} vs {best_engine} {best_val:.1f} "
              f"-> x{ratio:.2f} ({verdict})")


if __name__ == "__main__":
    main()