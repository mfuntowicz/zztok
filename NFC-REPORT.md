# NFC N3 experiment report

## Integrated contract and isolation

- Integrated revision for the measurements: `067fa37c36a89f6121b5151895b27ff54e77a4abd0e5196f969acac7d81f5966` plus the N3 working tree. This includes main `451b5fb2e45e8820c11f6e985c2d86fa0ff7d98d89cdb5077d251de0b8526c8a` and the reviewed N1/N2 implementations.
- `src/root.zig` retains the N3 registrations and now also registers `nfc_scan`, `nfc_pages`, `nfc_gen`, `nfc_attention_tables`, and `nfc_regression`.
- The fused paths use **production `nfc_scan` and `nfc_pages`**, not the earlier scalar stub. `nfc_test_truth.zig` remains as an independent Unicode 17 differential oracle and safe-cut certificate.
- Model: Qwen3.5-4B, tokenizer SHA-256 `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`. Normalization is Unicode 17.0.0; scanner properties remain Unicode 16.0.0/Oniguruma.
- N3 remains research-only and **disabled**. No production dispatch, public streaming API, or C ABI was added. Shared scanner/encoder changes retain the ordinary path and were separately regressed.

## Implementation and invariants

`nfc_segment.zig` is the executable scalar safe-cut specification. `nfc_repair.zig` provides N3a one-shot exact replay and N3b localized repair over the production N1/N2 kernels. The Qwen scanner shares non-ASCII scalar decodes with one transient 16-byte N1 mask. Exact NFC temporary storage uses a retained per-workspace arena.

N3a has only a unit-start joint checkpoint. Its first true attention point discards all uncommitted optimistic work and performs one exact staged replay. N3b advances clear whole blocks, tracks split scalars, normalizes disjoint dirty intervals once, and rescans only affected windows plus synchronization context.

A repair window now requires all of the following:

1. A left restart at a mapped original split boundary, with the preceding output ending at the same normalized position.
2. An unchanged synchronization split and unchanged following lookahead split, with exact raw-to-normalized boundary mappings.
3. Identical raw and normalized synchronization bytes and a rescan that reproduces the synchronization split at the certified boundary—not merely equal split contents.
4. If any certificate fails, all speculative splits from earlier windows are discarded before one full scanner fallback.

An internal chunk driver performs provisional scans on valid prefixes and discards them without publishing bytes or IDs. It exercises speculative grammar lookahead, partial UTF-8, buffer changes, repeated flushes, and reset. Only the real unit end returns a result.

## Correctness and transactional gates

All gates below used the production N1/N2 kernels, with the independent truth retained for differentials.

### Unicode, partitions, and guard pages — pass

- Exact N2 and safe-before agreement with independent truth for all **1,112,064 valid scalars**; every attention lead is covered by N1. Conservative N1 collisions are confirmed by N2.
- All **20,034** official rows / **100,170 columns**: full NFC bytes and Qwen pre-token spans match for both variants.
- **Both fused variants** pass every two-chunk split at every byte of every official input, including splits inside UTF-8. Empty chunks and repeated flushes are included. One-byte-at-a-time and random multi-cut drivers also pass. This coverage is no longer limited to the scalar segmenter.
- **100,000 seeded inputs per variant**, regression vectors, lane/tail sweeps, adjacent edits, reordered interiors, overlapping sacrificial splits, and failed joins after earlier successful repairs.
- Guard-page tests end valid inputs exactly at `PROT_NONE`, covering lengths 0–129, split scalars, composition, collisions, and non-BMP cases. Scalar nibble and every supported native backend passed; unsupported backends are skipped explicitly.
- Invalid UTF-8 after partial chunk progress returns `InvalidUtf8`, publishes no partial splits or IDs, requires reset, and recovers deterministically. Forced-backend invalid-input parity also passes.
- Long combining runs through 65,536 marks preserve the exact-interval bound without U+034F insertion.

### Join, output, and resource transactions — pass

- Join-fault injection after an earlier successful repair increments attempted and failed rescans, produces one full fallback traversal, and preserves exact normalized bytes and contiguous pre-token coverage.
- Repeating the same failure through the real Qwen BPE consumer produces identical IDs with no duplicated earlier output.
- Mid-progress allocation exhaustion returns `OutOfMemory`, clears provisional outputs, and permits deterministic reuse. Replay, dense fallback, invalid input, and join fallback were all exercised after partial progress.
- Counters now include attempted and failed rescans, attempted and failed rescan bytes, left/right certificate attempts and failures, backward scalar inspections, and fallback traversals/bytes.
- Expansion scratch is tracked independently for the exact arena and all retained N3 arrays. The recorded expansion fixture reached **1,886 arena bytes / 2,930 total N3 scratch bytes**; after warming all three clean/dirty/expansion workloads in both modes, the next identical six encodes performed **zero allocations**. See `nfc3-resource.log`.
- Default-path checks passed: Qwen scanner fast-path and grammar tests, existing NFC borrowing, and the production golden JSONL ID/count suite.

## Matched measurement protocol

- Host: WSL2 aarch64, CPU 0 verified **Cortex-A725**, MIDR `0x00000000410fd871`, Zig 0.17.1, ReleaseFast, `-mcpu=baseline`.
- Binary SHA-256: `31c458c4a77309bdac6239bead19e0120dcd0fd2d9ef41f2bc1d3fcab7bb08fb`.
- Production N1 resolved to **NEON, 16 bytes**; N2 uses the 256-scalar page layout. Standalone non-scalar scanner tier names use portable kernels.
- Five independent process trial pairs, rotated control order, CPU 0, all serialized by `bench-lock.sh`. Cache is disabled. Verification workers are separate; timed workers warm only on disjoint input. Complete IDs are materialized and compared. Inner repetitions (4 English, 16 series 3, 8 series 4) increase measured work but are never treated as independent bootstrap samples.
- Matched controls: unchanged **R**, production-kernel staged **S_N2**, probe-disabled forced replay **N3a_no_probe**, and direct replay-only **N3a_replay**. N3a and N3b use the same downstream reserve/BPE/ID path and input budgets.
- Screening cells and equal weights were predeclared in `nfc3-bench-plan.json`. The future natural-corpus/short-request/p99 held-out plan is also predeclared there and was **not run**.
- Raw observations: `nfc3-results.jsonl`, 180 records, SHA-256 `f7dfa836cfe4a8bec9c3917f643fc1e0414c04704973acb9a8e2e83442e8c508`.
- Reproducible summary: `nfc3-summary.json`, SHA-256 `99c9ca29a47911f3cf993c6f5de726bed10340f183f44be90bef83e84ccc9aa9`, generated by `tools/nfc3_summary.zig` with no Python dependency.

For each trial $t$ and cell $c$,

$$r_{t,c}=\frac{\text{elapsed}_{R,t,c}}{\text{elapsed}_{V,t,c}}.$$

The report distinguishes two different aggregates that were previously conflated:

$$\text{median-of-trial-geomeans}=\operatorname{median}_t\exp\left(\sum_c w_c\log r_{t,c}\right),$$

$$\text{geomean-of-median-ratios}=\exp\left(\sum_c w_c\log\operatorname{median}_t r_{t,c}\right).$$

Weights are $w_c=1/6$. Each bootstrap sample selects **whole trial pairs with replacement**, retaining every corpus and control in each selected pair. The interval uses 10,000 samples and seed 20261214. Per-trial ratios and absolute R observations are included in every summary cell.

## §8.2 measurements

Absolute throughputs below are medians. Candidate ratios are medians of paired trial ratios, not ratios of the displayed medians. `null` means unmeasured.

| Cell | R MB/s | S_N2 MB/s | No-probe MB/s | Replay-only MB/s | N3a MB/s | N3b MB/s | N3a ratio [95% CI] | N3b ratio [95% CI] | p99 / extra bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| English / 512 KiB | 72.349 | 82.431 | 18.870 | 20.992 | 88.348 | 94.575 | 1.105 [0.932, 3.241] | 1.106 [0.990, 2.883] | null / null |
| Series 3 begin / 64 KiB | 241.836 | 40.911 | 36.387 | 37.354 | 41.682 | 209.071 | 0.174 [0.161, 0.285] | 0.872 [0.528, 1.343] | null / null |
| Series 3 middle / 64 KiB | 50.818 | 35.916 | 35.914 | 34.517 | 35.082 | 191.133 | 0.691 [0.557, 0.762] | 3.830 [3.416, 4.397] | null / null |
| Series 3 end / 64 KiB | 28.811 | 36.606 | 33.117 | 37.126 | 32.409 | 242.490 | 1.178 [1.022, 1.365] | 8.232 [8.118, 8.817] | null / null |
| Series 4 transitions / 64 KiB | 33.968 | 33.583 | 23.162 | 34.107 | 31.100 | 24.371 | 0.930 [0.851, 0.988] | 0.740 [0.652, 0.756] | null / null |
| Series 4 adversarial / 64 KiB | 9.577 | 9.430 | 9.177 | 9.452 | 9.665 | 11.580 | 0.963 [0.932, 1.088] | 1.208 [1.139, 1.326] | null / null |

All rows have exact ID parity. Replay and repair counters are linked to the same raw records. N3a replay is zero on clear English and one full unit on each changed synthetic unit. N3b replay remains zero; its repair and attempted-rescan volumes are recorded separately.

### Per-trial candidate ratios

All five final trials were retained, including the English trial-5 outlier; no observations were excluded after inspection.

| Cell | N3a trials 1–5 | N3b trials 1–5 |
|---|---|---|
| English | 0.932 / 0.989 / 1.153 / 1.105 / 3.241 | 1.106 / 0.990 / 1.141 / 0.991 / 2.883 |
| Series 3 begin | 0.161 / 0.285 / 0.172 / 0.213 / 0.174 | 0.847 / 1.343 / 0.528 / 1.179 / 0.872 |
| Series 3 middle | 0.691 / 0.557 / 0.686 / 0.762 / 0.731 | 3.416 / 4.081 / 3.653 / 3.830 / 4.397 |
| Series 3 end | 1.108 / 1.179 / 1.178 / 1.365 / 1.022 | 8.232 / 8.221 / 8.817 / 8.340 / 8.118 |
| Series 4 transitions | 0.879 / 0.930 / 0.988 / 0.851 / 0.960 | 0.743 / 0.682 / 0.740 / 0.652 / 0.756 |
| Series 4 adversarial | 0.932 / 0.934 / 1.009 / 0.963 / 1.088 | 1.170 / 1.208 / 1.251 / 1.139 / 1.326 |

| Variant | Median of trial geomeans [95% CI] | Geomean of median ratios |
|---|---:|---:|
| R | 1.000 [1.000, 1.000] | 1.000 |
| S_N2 | 0.751 [0.706, 0.796] | 0.711 |
| N3a no-probe | 0.535 [0.502, 0.569] | 0.513 |
| N3a replay-only | 0.588 [0.567, 0.647] | 0.582 |
| **N3a** | **0.737 [0.704, 0.815]** | **0.721** |
| **N3b** | **1.740 [1.669, 1.947]** | **1.734** |

The earlier `0.698/1.635` values were medians of per-trial aggregates, whereas `0.6775/1.6166` were geometric means of published median ratios. They are different statistics, not interchangeable arithmetic. The new table reports both explicitly; values changed because production kernels, stronger repair certificates, and retained scratch are now measured.

## Anomaly reconciliation

### Beginning-edit N3a

The beginning-edit result is not a long-prefix rollback effect. N3a processed almost no optimistic prefix, but its design still replays exact NFC and the scanner over the **whole 64 KiB unit**. The matched beginning-edit controls agree: S_N2 is 0.169× R, replay-only 0.165×, probe-disabled forced replay 0.147×, and full N3a 0.174×. Thus the fixed staged/replay work, not speculative prefix length, accounts for the cliff. Clear English has zero replay and N3a is 1.105× R; it is not evidence for a “clear-document overhead” rejection theory.

### N3b reference sensitivity

N3b absolute throughput rises from 209.071 MB/s for a beginning edit to 242.490 MB/s for an end edit: a **16.0%** increase. Over the same cells, R falls from 241.836 to 28.811 MB/s, an **8.39×** sensitivity. The N3b/R ratio consequently rises from 0.872 to 8.232, about **9.44×**. Most of the apparent relative gain is therefore reference-path sensitivity, not a corresponding candidate execution speedup. R's existing identity proof can scan a long unresolved suffix before a late mismatch, while an early mismatch exits that proof earlier. The absolute R, S_N2, and candidate rows are all published so this distinction remains visible.

No causal claim beyond these matched observations is made. The aggregate remains synthetic-heavy and is not a natural-corpus deployment estimate.

## Decisions

| Variant | Decision on A725 | Evidence |
|---|---|---|
| **N3a** | **reject** | Correct and bounded, but the screening aggregate is 0.737× R. Beginning/middle edits expose full-unit replay cost; clear English alone does not justify the rejection or promotion. Keep R. |
| **N3b** | **experimental** | Production-kernel correctness, partitions, joins, transactions, and zero-post-reserve-allocation checks pass. Late-edit repair is promising, but beginning edits and dense transitions miss guards, English is inconclusive, and natural-corpus/p99/native-X925 qualification is pending. Do not enable by default. |

The simplest safe fallback for both is unchanged production R. The full 15-pair natural-corpus held-out protocol, short-request and p99 guards, production-cache cells, and native X925 evaluation remain pending as allowed for retaining this research-only result.

## Reproduction

```bash
cd /home/mfuntowicz/workspace/zztok-rd/nfc3
bash tools/unicode-data/fetch.sh

# Targeted N1/N2/N3 correctness filters; no repo-wide gate or formatter.
for filter in \
  'production N1 N2 match' 'nfc_ucd_five_columns' \
  'N3 fused variants match every official' \
  'N3 variants match every official' 'N3 fused one-byte' \
  'seeded N3' 'N3 fused guard-page' 'forced production backends' \
  'adjacent edits' 'failed joins' 'chunked invalid' \
  'exact expansion scratch' 'Qwen failed joins' \
  'Qwen added-token joins' 'concurrent N3 workers' \
  'Qwen fast path' 'golden JSONL fixtures match encode ids' \
  'NFC borrowing matches'
do
  ~/.zig/latest/zig test src/nfc3_test_runner.zig \
    -OReleaseFast --test-filter "$filter" || exit
done

~/.zig/latest/zig build-exe -OReleaseFast -mcpu=baseline \
  --dep zztok -Mroot=tools/nfc3_bench_runner.zig \
  -Mzztok=src/root.zig -lc -femit-bin=/tmp/nfc3_bench_integrated

for trial in 1 2 3 4 5; do
  /home/mfuntowicz/workspace/zztok-rd/bench-lock.sh \
    taskset -c 0 /tmp/nfc3_bench_integrated --quick --trial "$trial" \
    2>"/tmp/zztok-bench-runs/nfc3-integrated-trial${trial}.jsonl" || exit
done
cat /tmp/zztok-bench-runs/nfc3-integrated-trial{1,2,3,4,5}.jsonl \
  > nfc3-results.jsonl

~/.zig/latest/zig build-exe -OReleaseFast \
  tools/nfc3_summary.zig -femit-bin=/tmp/nfc3_summary
/tmp/nfc3_summary nfc3-results.jsonl nfc3-summary.json
```
