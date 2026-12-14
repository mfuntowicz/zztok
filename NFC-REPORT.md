# NFC N3 experiment report

## Scope and frozen contract

- Base revision: `11d521646f53acdb1b70ba53964e8041f80c48c99e745fbb1e5045886ea225ed` plus this working tree.
- Model: `models/qwen35-4b/tokenizer.json`, SHA-256 `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`. The effective pipeline is raw added-token extraction, independent NFC per ordinary gap, Qwen Split, ByteLevel, and ranked BPE.
- Normalization oracle: Unicode **17.0.0**. Scanner category tables remain Unicode **16.0.0**/Oniguruma and were not treated as normalization data.
- UCD inputs were fetched by `tools/unicode-data/fetch.sh` and every file passed `MANIFEST.sha256`. The manifest itself hashes to `bcb61c0db3d3fc2de5d72f7b011c9deb809d0f16b06a46179196603890aaebe6`.
- Agent A's production N1/N2 files were not present in this worktree. Measurements therefore use `nfc_test_truth.zig`, an independent runtime parser of the pinned UCD, and its deliberately scalar N1/N2 stub. The stub implements the frozen `anyCandidate`, `candidateMask`, `nextCandidate`, and `contains` calls. Production dispatch remains unchanged and production-kernel qualification is pending the merge.
- N3 is restricted to the exact NFC/Qwen grammar experiment. Other normalizers and grammars return to their existing paths; no public streaming API or C ABI was added.

## Implementation delivered

- `src/unicode/nfc_segment.zig`: executable scalar `pending_begin`/`pending_has_attention`/`finalize_segment` specification, arbitrary-byte chunk driver, safe-cut alignment spans, exact invalid-input and reset behavior.
- `src/unicode/nfc_repair.zig`: N3a one-shot exact replay; N3b whole-block N1 advance, bounded backward scalar inspection, disjoint localized exact intervals, dense exact fallback, alignment-aware split-window repair, and join synchronization.
- `src/encode/scanner.zig` and `scanner_simd.zig`: observed Qwen decoding and one transient 16-byte candidate mask. Scalar decodes are shared with the grammar; no document-sized mask is created.
- `src/encode/encode.zig`: the existing reserve/cache/BPE/ID path can consume certified fused ranges without a second downstream implementation.
- `src/unicode/nfc_model_test.zig`: real Qwen IDs, added-token joins, buffer policy, exhaustion, and concurrent-worker tests.
- `tools/nfc3_bench.zig`, `tools/nfc3_bench_runner.zig`, and `src/nfc3_test_runner.zig`: standalone reproduction entry points.

N3a uses only a unit-start joint checkpoint. Its first true attention point discards all uncommitted optimistic work and performs one exact staged replay. N3b retains the optimistic raw split skeleton, normalizes each dirty interval once, and rescans changed windows with a sacrificial following split to prove the join. If that certificate fails, it uses one full scanner fallback rather than publishing partial or duplicate output. Dense attention uses one pre-reserved exact normalization and scan.

## Correctness and resource gates

### G3 — pass with the independent Unicode 17 test dependency

All of the following passed in ReleaseFast, with ReleaseSafe spot checks:

- Independent safe-before certificate over **1,112,064 valid scalars**, excluding all 2,048 surrogate addresses. Every clear scalar has a certified cut and every attention lead is present in N1.
- All **20,034** official `NormalizationTest.txt` rows, all five columns (**100,170 inputs**): localized bytes equal full NFC; every two-chunk split at every byte, including inside UTF-8, and one-byte-at-a-time input agree exactly.
- The same 100,170 official inputs through both N3a and N3b: exact normalized UTF-8 and exact Qwen pre-token spans agree with staged NFC.
- **100,000 seeded inputs** through each variant, plus explicit regression vectors, empty chunks, repeated flushes, 256 random multi-cut partitions, and append-prefix checks.
- Lane/tail coverage: prefixes 0–63 and suffixes through 129, plus 255/256/257 and 4095/4096/4097, for composition, reordering, Hangul, and N1/N2-clear collisions.
- Adversarial doubling from 1 KiB through 1 MiB: N3a replayed exactly one unit length once; N3b never replayed the prefix per hit and its exact repair intervals stayed disjoint.
- Combining runs of 32, 256, 4,096, and 65,536 marks: one exact interval, no U+034F insertion, and no sequence splitting to cap scratch.
- Real Qwen tests: spaces, contractions, punctuation, digit runs, LaTeX, multilingual code, all exercised added-token stages, complete and partial literals at 0–64 byte alignments, normalized bytes, pre-token spans, IDs, exact and one-short output buffers, cache clears, normalizer changes, exhaustion recovery, and four concurrent workers sharing one immutable model.
- Stray continuations, overlong encodings, truncation, surrogate encodings, and values above U+10FFFF return `InvalidUtf8` with no replacement or partial split output. Reset and subsequent encoding are deterministic.

The Qwen public API exposes no source-offset result to compare. Tests verify raw added-token offsets, normalized pre-token offsets, and the internal raw-to-normalized segment map. Changed interiors return no fabricated point mapping; unchanged positions use their actual mapped position, never a constant delta.

### Bounds and lifetime invariants

- N3a: at most one staged switch per unit; `replayed_bytes <= unit_len` and no subsequent optimistic retry.
- N3b: finalized exact-NFC intervals are disjoint and sum to at most the unit length. Localized windows are disjoint; a full scanner fallback adds at most one additional normalized-input traversal. Dense fallback calls exact NFC once.
- Repaired buffers remain alive until the established BPE consumer finishes. A unit reset invalidates all views and clears candidate and classification state.
- Reserve exhaustion returns `OutOfMemory`, rolls back IDs, and permits deterministic reuse after reset. Zero steady-state allocation, shared table bytes, worker-byte high water, and native guard-page qualification were **not measured**; they remain open resource gates.

## Measurements

### Protocol

- Host: WSL2 aarch64, Zig 0.17.1, ReleaseFast. CPU 0 was verified as **Cortex-A725**, MIDR `0x00000000410fd871`; X925 was not available.
- Binary SHA-256: `53d548f45586d95c6cdbc10fa1a68bfba211aae11549f8fcb6e988f3319cb155`.
- Five independent, interleaved process trials on CPU 0, serialized by `bench-lock.sh`. Cache disabled; complete IDs materialized and compared before timing. Verification workers were separate. Timed workers warmed only on disjoint input.
- Backend: scalar test-truth N1/N2 plus the fused Qwen scanner. Standalone non-scalar SIMD names use portable kernels, so these are **not native NEON/SVE results**.
- Cells: Qwen English 512 KiB, series-3 single edits at beginning/middle/end of 64 KiB, series-4 transitions at 64 KiB, and the 64 KiB adversarial case. The English timing is a controlled slice, not the complete 5 MiB corpus.
- All five final trials were retained, including the trial-1 English R outlier. Ratios are paired per trial. Intervals are preliminary 10,000-sample paired bootstraps, not the required final 15-trial held-out qualification.
- Raw records: `nfc3-results.jsonl` (90 rows), SHA-256 `e58dc7c7c9910ec23bfdd0b88b059f2962690c66d4ecb33d8f3cac66bec92330`. Derived rows and ratios: `nfc3-summary.json`, SHA-256 `28d2ccbeefc9421c32adab3d6da9157b2b0ac8c1e724693370100da442e11912`.

### §8.2 result rows

`null` means unmeasured. Ratios are candidate/R, so values above 1 are faster. The table reports medians of paired ratios, not ratios of median throughputs.

| Corpus / size | Variant / ISA | Raw MB/s | M IDs/s | Ratio to R, 95% CI | p99 | Replayed bytes / raw bytes | Extra shared / worker bytes | Parity | Gate |
|---|---|---:|---:|---:|---|---:|---|---|---|
| English / 512 KiB | N3a / portable A725 | 95.090 | 22.083 | 1.078 [1.027, 2.329] | null | 0.0000 | null / null | pass | preliminary |
| English / 512 KiB | N3b / portable A725 | 76.704 | 17.813 | 1.065 [0.785, 2.015] | null | 0.0000 | null / null | pass | preliminary |
| Series 3 begin / 64 KiB | N3a / portable A725 | 37.600 | 9.115 | 0.172 [0.109, 0.238] | null | 1.0000 | null / null | pass | replay bound pass |
| Series 3 begin / 64 KiB | N3b / portable A725 | 175.136 | 42.459 | 0.753 [0.581, 1.180] | null | 0.0000 | null / null | pass | throughput guard fail |
| Series 3 middle / 64 KiB | N3a / portable A725 | 36.824 | 8.926 | 0.702 [0.651, 0.720] | null | 1.0000 | null / null | pass | replay bound pass |
| Series 3 middle / 64 KiB | N3b / portable A725 | 204.417 | 49.548 | 3.837 [3.816, 3.879] | null | 0.0000 | null / null | pass | preliminary |
| Series 3 end / 64 KiB | N3a / portable A725 | 29.010 | 7.032 | 0.952 [0.867, 1.185] | null | 1.0000 | null / null | pass | replay bound pass |
| Series 3 end / 64 KiB | N3b / portable A725 | 216.935 | 52.589 | 7.122 [4.125, 7.197] | null | 0.0000 | null / null | pass | preliminary |
| Series 4 transitions / 64 KiB | N3a / portable A725 | 34.410 | 14.337 | 0.878 [0.864, 0.946] | null | 1.0000 | null / null | pass | throughput guard fail |
| Series 4 transitions / 64 KiB | N3b / portable A725 | 26.358 | 10.983 | 0.672 [0.662, 0.732] | null | 0.0000 | null / null | pass | throughput guard fail |
| Series 4 adversarial / 64 KiB | N3a / portable A725 | 9.403 | 2.944 | 0.889 [0.848, 1.239] | null | 1.0000 | null / null | pass | replay bound pass |
| Series 4 adversarial / 64 KiB | N3b / portable A725 | 12.172 | 3.811 | 1.212 [1.156, 1.514] | null | 0.0000 | null / null | pass | preliminary |

The equal-weight geometric mean across these six screening cells is **0.698×** for N3a (95% CI 0.672–0.751) and **1.635×** for N3b (1.568–1.662). This aggregate is dominated by synthetic late-edit gains and is not a deployment or held-out claim. N3b still fails the 95%-of-R guard on series-3 begin and series-4 transitions. Short-request and p99 latency guards, production-cache cells, `math-latex`, 15 final trial pairs, and native X925 measurements are unmeasured.

### Adversarial volume under doubling

`nfc3-volumes.log` records every size. Selected rows:

| Raw bytes | N3a replayed | N3b reclassified | N3b exact repair input |
|---:|---:|---:|---:|
| 1,023 | 1,023 | 499 | 27 |
| 4,095 | 4,095 | 2,031 | 33 |
| 65,535 | 65,535 | 32,743 | 45 |
| 262,143 | 262,143 | 131,043 | 51 |
| 1,048,575 | 1,048,575 | 524,255 | 57 |

N3b reclassifies the single final long pre-token once; earlier noncomposing marks do not repeatedly walk that prefix. Exact repair input grows only with the number of chunk-boundary marks.

### Assembly inspection

The final AArch64 image retains a 192-byte frame in `matchQwenObserved`, with result and callee-saved spills across the ordered grammar cascade. `letterRunEndObserved` has a 96-byte frame and substantial register pressure. No per-lane scalarization of the 16-byte candidate mask was observed; the scalar Unicode fallback still performs its expected category searches. Duplicate vector-load elimination and spill reduction remain optimization work, not a claimed win.

## Decisions

| Variant | Decision on A725 | Evidence and fallback |
|---|---|---|
| N3a | **reject** | Correct and bounded, but the six-cell aggregate is 0.698× R and every actual edit replays the full unit. Keep the existing staged R path. Re-evaluate only with a materially better joint checkpoint and native production kernels. |
| N3b | **experimental** | Correctness and replay/repair bounds pass, and localized repair is promising on middle/late edits. However, natural English is inconclusive, series-3 begin and dense transitions miss the throughput guard, production N1/N2 integration is pending, and memory/latency/native gates are incomplete. Do not enable by default. |

N1 and N2 decisions belong to Agent A; this report does not infer them from the scalar test stub. The simplest safe fallback for both N3 variants is the unchanged production localized NFC path. No performance dispatch was enabled. Cycle attribution across normalization, scanner, and BPE was not collected; the remaining dominant stage is therefore **unmeasured**.

## Reproduction

```bash
cd /home/mfuntowicz/workspace/zztok-rd/nfc3
bash tools/unicode-data/fetch.sh

# Targeted correctness filters (no repo-wide build/test step).
for filter in \
  'flat truth' 'N1 collisions' 'scalar segmentation' \
  'every NormalizationTest row' 'random partitions' \
  'committed normalized' 'invalid UTF-8 rolls back' \
  'N3' 'Qwen added-token' 'long combining' \
  'workspace reuse' 'alignment uses'
do
  ~/.zig/latest/zig test src/nfc3_test_runner.zig \
    -OReleaseFast --test-filter "$filter" || exit
done

~/.zig/latest/zig build-exe -OReleaseFast \
  --dep zztok \
  -Mroot=tools/nfc3_bench_runner.zig \
  -Mzztok=src/root.zig \
  -femit-bin=/tmp/nfc3_bench_final

mkdir -p /tmp/zztok-bench-runs
for trial in 1 2 3 4 5; do
  /home/mfuntowicz/workspace/zztok-rd/bench-lock.sh \
    taskset -c 0 /tmp/nfc3_bench_final \
    --quick --trial "$trial" \
    2>"/tmp/zztok-bench-runs/nfc3-final-trial${trial}.jsonl" || exit
done

~/.zig/latest/zig test src/nfc3_test_runner.zig \
  -OReleaseFast --test-filter 'adversarial replay' \
  2>nfc3-volumes.log
```
