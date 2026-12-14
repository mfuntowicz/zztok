# NFC benchmark protocol

## 1. Frozen contract and assets

This protocol implements prompt §§1.3, 6 and 8.2 for the Qwen3.5 NFC experiments. It does not change the tokenizer, added-token matcher, split grammar, BPE, output policy, or public ABI.

The initial assets are:

- Model: `models/qwen35-4b/tokenizer.json`, SHA-256 `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`.
- Normalization oracle: `unicode-normalization` 0.1.25, Unicode **17.0.0**. `src/unicode/nfc_tables.zig` records the source digests.
- Scanner character properties: Unicode **16.0.0**/Oniguruma. This is a separate contract and is never reported as the normalization UCD version.
- UCD inputs: the four SHA-256 entries in `tools/unicode-data/MANIFEST.sha256`. A result row's `ucd_digest` is the SHA-256 of this manifest file; the individual input digests remain available in the file.
- Corpora: `huggingface/tokbench-corpora` revision `bafa2fb4795b3bff1ae0c883c9abcb016fdc5964`, with per-file digests in `fixtures/MANIFEST.sha256`.
- tokbench: revision `76d9f254678d52fb7bd8765b7a3af9eb4b91699e`, using its existing `engines/zztok` adapter and shared timing/verification conventions.

The frozen natural corpus set is English, Chinese, Japanese, Korean, `agentic-swe`, `math-latex`, `chat-chatml`, Arabic, Hebrew, Hindi, Bengali and Tamil. These cover the required available scripts and categories. Vietnamese is not present in `fixtures/`; it is explicitly unavailable rather than silently substituted. Synthetic inputs and other models are excluded from the natural aggregate.

## 2. Build and control binaries

Run from the checkout root with Zig 0.17.1:

```bash
tools/nfc_bench.sh build
tools/nfc_bench.sh capture /tmp/zztok-bench-runs/R-start
```

The build uses `-mcpu=baseline` and separately compiled ISA-tier objects, matching `build.zig`'s production tier boundaries. It writes only below `/tmp/zztok-bench-runs` (or `NFC_BUILD_DIR`). `capture` preserves the binary, source revision, binary SHA-256 and compiler version. Preserve the starting-R binary before changing the candidate checkout.

Compare starting R with a candidate forced to R before interpreting any experiment:

```bash
tools/nfc_bench.sh baseline OUT_DIR \
  /tmp/zztok-bench-runs/R-start/R-START_REVISION \
  /tmp/zztok-bench-runs/nfc-binaries/bench_nfc_ReleaseFast \
  15 MANIFEST --corpus english --size-class 64KiB \
  --split held-out --reps 4 --warmup-reps 2
```

Both binaries use the same toolchain and flags. `build_role=starting-R` and `build_role=candidate-R` distinguish same-label observations. The analyzer permits a source-revision difference only for this explicit R/R drift comparison; fixture, UCD, manifest, warmup manifest and workload bytes must still match. Code-layout, dispatch or instrumentation drift is therefore measured before an N1/N2/N3 ratio.

## 3. Variant selection and resolved backend

`ZZTOK_NFC_VARIANT` is read once, before model loading or worker construction. There is no variant branch in the encode loop. One process has one variant, one timed worker and one resolved backend. Every row reports both the requested label and `resolved_backend`.

| Environment value | §1.3 label | Initial resolved backend/status |
|---|---|---|
| `R` | R | `production-localized-scalar` |
| `R_QUICK_FULL` | localized-R-variant | Available R with identity/islands disabled; **not true F** |
| `F` | forced full NFC on every independent input | **Pending** a production stage hook that removes the quick-check shortcut |
| `S` | independent scalar attention + exact repair | **Pending**; production R is never substituted under this label |
| `N1_SCALAR` | N1 scalar | `nfc_scan.scalar_nibble`, unfused diagnostic prefilter |
| `N1_NEON` | N1 NEON | `nfc_scan.neon`, unfused diagnostic prefilter |
| `N1_SVE2` | N1 SVE2 | `nfc_scan.sve2`, specialized SVE2 build and unfused diagnostic prefilter |
| `N1_AVX2` | N1 AVX2 | specialized build; native x86 qualification required |
| `N1_AVX512` | N1 AVX-512 | specialized build; native x86 qualification required |
| `N2_64`, `N2_128`, `N2_256`, `N2_512`, `N2_1024` | N2 pages with scalar N1 | Real `nfc_scan.scalar_nibble+nfc_pages` dispatch, unfused diagnostic prefilter |
| `N2_DIRECT` | direct bitmap control | Real direct-table dispatch, unfused diagnostic prefilter |
| `N3A` | N3a replay, scalar | pending `nfc_scan.scalar+nfc_repair.replay` |
| `N3A_NEON`, `N3A_SVE2`, `N3A_AVX2`, `N3A_AVX512` | N3a replay, named fused ISA | pending; explicit resolved ISA |
| `N3B` | N3b localized repair, scalar | pending `nfc_scan.scalar+nfc_repair.localized` |
| `N3B_NEON`, `N3B_SVE2`, `N3B_AVX2`, `N3B_AVX512` | N3b repair, named fused ISA | pending; explicit resolved ISA |
| `P` | pre-normalized diagnostic | available, never raw-input ranked |

Pending variants emit rows with null measurements and a `pending` status, never zero-like throughput. `R_QUICK_FULL` preserves the former force-off control for comparison, but its quick-check shortcut means it cannot be reported as F. The previous R-alias S rows are historical process-noise controls only, not S measurements.

N1/N2 resolve their real kernels/layout once per process. Before timing, selected candidate offsets are compared with the independent scalar-lookup iterator; N2 attention is also compared with the independent scalar truth predicate. `dispatch_verified=true` requires exact agreement. The timed path then runs the prefilter followed by production R. This proves dispatch, but it does **not** implement the N1/N2 NFC-bypass contract. Accordingly these rows use `integration=unfused-prefilter`, `fallback_reason=unfused-prefilter-not-a-bypass`, and `ranking=diagnostic-only`; the analyzer rejects them from ranked speedups. SVE2 uses a separately digested `baseline+sve+sve2` binary.

P applies full NFC before the timed call, verifies NFC idempotence, verifies R/localized-R-variant/candidate token IDs, and records both `source_raw_bytes` and timed `raw_bytes`. Its denominator is the timed, normalized input length. It is marked `ranking=diagnostic-only`; the analyzer rejects it from raw-input rankings.

## 4. Natural slice manifest

Generate a manifest with:

```bash
tools/nfc_bench.sh manifest /tmp/zztok-bench-runs/natural.jsonl \
  --seed 20261214 --windows 4 --complete-documents 4
# --corpus english restricts generation when a focused baseline is intended.
```

The JSONL header records schema, generator, seed, corpus revision and unavailable corpora. Every slice records:

- original bytes as hexadecimal and their SHA-256;
- source path and whole-source SHA-256;
- split-stream byte range and per-document source/slice ranges;
- source document index, split, size class and deterministic workload ID;
- NFC change status, normalized length/digest and measured scalar/block densities.

Upstream defines `\n\n` as the document separator for the natural corpora. Documents are SHA-256-deduplicated globally before splitting. The split key is `(little_endian_u64(document_sha256[0..8]) XOR seed) mod 100`: 0–14 tuning, 15–29 warmup, 30–99 held-out. Thus a whole source document has one assignment and duplicate documents cannot cross splits.

Controlled windows are deterministic within each split stream. Size classes are `16-128B` (16/32/64/128), `512B`, `4KiB`, `64KiB`, `multi-MiB` (2 MiB) and complete `document`. Start/end offsets are moved to UTF-8 scalar boundaries and validated. Windows spanning documents retain every document boundary. Slices are also digest-deduplicated. Multi-document split-stream windows are not described as a single source-document range; their explicit `document_ranges` are authoritative.

The default window counts are screening data, not a powered short-request gate. A short cell remains `preliminary` until it contains at least 10,000 distinct workload IDs. Repeating a slice with `--reps` never increases that count.

## 5. Synthetic isolation series

Generate all series, or one at a time:

```bash
tools/nfc_bench.sh synthetic /tmp/zztok-bench-runs/synthetic.jsonl --bytes 65536
tools/nfc_bench.sh synthetic /tmp/zztok-bench-runs/late.jsonl --series 3 --bytes 65536
```

All cases are deterministic and include original bytes, SHA-256, full-reference-normalized bytes' length/SHA-256, intended density, measured density, scalar count, and 16-byte block counts. `CollisionClassifier` derives the collision lead set from the pinned Unicode 17 normalization tables until the A-owned N1 table is linked. True attention and N1-hit/N2-clear collisions are counted separately. The full NFC reference classifies every generated case; actual changed input/normalized span lengths use the non-common prefix/suffix, not the size of the whole exact-NFC span.

1. **Lead isolation:** ASCII, clear U+4E2D, N1-collision/N2-clear U+2713 and U+1F600.
2. **Independent densities:** collision and attention each use 0, 1/4096, 1/256, 1/16, 1/4 and dense; scattered and clustered layouts; U+00E9 attention-with-unchanged-NFC and `0065 0301` real-change cases. Collision slots are placed first and attention slots second in one bounded pass. When dense requests exceed available slots, the intended values remain visible and measured values report the achievable composition rather than pretending two disjoint dense classes both occupy 100%.
3. **Single late edit:** one `0065 0301` at beginning/middle/end, around 16/32/64/128/256-byte lane boundaries with deltas -1/0/+1. Records contain expected replay/repair volumes as workload annotations only. N3a replay and N3b repair must be measured in their separate diagnostic rows; pending rows leave both measurements null. The late edit is the critical discriminator.
4. **Stress shape:** clean/dirty transitions, one long combining run, ordered marks, reversed marks and Hangul chains, doubling from 1 KiB through 1 MiB. Whole pattern units are retained and UTF-8 is validated.
5. **Pre-normalized twins:** every changed case generated for series 1–4 automatically gets a series-5 NFC twin with `twin_of`, both lengths and both byte denominators. An explicit decomposed/pre-normalized pair is also generated when `--series 5` is used alone.

## 6. Timing, pairing and power

Every timing invocation goes through `/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh`. The wrapper pins one MIDR-verified CPU with `taskset`. The runner queries the actual CPU immediately before and after the measured region; a mismatch makes the row invalid while retaining it.

- Screening: at least five interleaved process trials.
- Final decisions: at least 15 paired process trials (`NFC_FINAL=1` enforces the minimum).
- Odd pairs run R then candidate; even pairs reverse the order.
- Each side is a fresh process/worker with identical manifest, warmup policy and inner reps.
- Separate verification workers compare R, F and candidate IDs before timing.
- Only disjoint warmup-split records warm the timed worker. Verification does not warm it. Synthetic runs name a separate natural `--warmup-manifest`; the warmup corpus filter is intentionally independent of the synthetic isolation corpus.
- Worker reset precedes every request. Cache-disabled is the fresh-input default. Production-cache runs reset the cache per request and are labeled separately; warm repeated-document cache hits are not fresh-input results.
- Output is fully materialized and compared outside the timed interval.
- Inner repetitions contribute only to that process observation's summed bytes/time/IDs. They are never bootstrap or independent-latency samples.

Example:

```bash
tools/nfc_bench.sh pair OUT_DIR F 15 MANIFEST \
  --corpus english --size-class 64KiB --split held-out \
  --limit 4 --reps 4 --warmup-limit 4 --warmup-reps 2
```

For each row:

```text
MB/s       = 1000 * sum(timed raw bytes) / sum(elapsed_ns)
M IDs/s    = 1000 * sum(materialized IDs) / sum(elapsed_ns)
ns/byte    = sum(elapsed_ns) / sum(timed raw bytes)
```

P50/P95/P99 use nearest-rank request latency by size class. Distinct workload IDs, not inner reps, determine the 10,000-request short-cell power check. Cycles/byte, instructions/byte and misses/KiB remain null until measured-region PMU data exists.

For each trial pair and corpus, candidate and R throughput are formed from summed bytes/time, then divided. Each pair's primary statistic is the equal-weight geometric mean of its frozen per-corpus ratios. The report contains the median of pair statistics, each corpus's paired ratio, and a 95% paired bootstrap interval. The analyzer uses at least 10,000 resamples of whole trial pairs with replacement (seed 20261214), preserves all corpus observations in a sampled pair, and recomputes the median. It never resamples workloads or inner reps independently.

### Predeclared invalid-trial rules

The raw files are immutable inputs to analysis. Analyzer-rejected observations/pairs are listed in the summary's `exclusions` array. Collection-time thermal exclusions write a `pair-N.exclusion` sidecar and stop clean-summary generation; malformed JSON likewise prevents a clean summary. Rules are:

1. Missing/duplicate R or candidate twin, workload ID, corpus or frozen-corpus member.
2. Different fixture, UCD, manifest, warmup manifest, corpus, size class, raw bytes, output IDs or inner reps. Revision mismatch is invalid except for the explicit R/R drift mode.
3. Failed parity, non-OK status, pending variant, zero bytes/time, or diagnostic-only candidate in a raw-input ranking.
4. CPU start/end mismatch, failure to remain on the requested pinned CPU, or any observed `cpu-migrations` in a diagnostic cross-check.
5. A readable thermal zone increasing by more than 3°C across a pair, thermal throttling, or documented external contention. Load average alone is diagnostic context, not an automatic exclusion. The wrapper stores before/after thermal and load snapshots for every pair.
6. Malformed machine-readable records. Harness/schema failures invalidate the affected run; they are not silently repaired into timing observations.

## 7. Hardware and PMU protocol

`tools/nfc_bench.sh hardware OUT_DIR` runs the prompt's MIDR enumeration, prints allowed affinity, selects X925 first and A725 second, and records:

- CPU number, MIDR, implementer/part name and core class;
- current/allowed affinity and native SVE vector length (`PR_SVE_GET_VL`);
- clock/frequency policy when exposed, and an explicit empty file when not exposed;
- thermal zones, OS, compiler, cache level/type/size/sharing;
- model/UCD/binary digests and X925 promotion status.

The initial host exposes only Cortex-A725 (`0x410fd871`) on CPUs 0–19. Results must be labeled A725. X925 promotion remains pending. Emulated throughput is never native throughput; AVX2/AVX-512 results require separate native x86 qualification.

Timing builds contain no active profiling hooks. Use a separate diagnostic process/build for counters:

```bash
tools/nfc_bench.sh perf OUT_DIR R MANIFEST \
  --corpus english --size-class 64KiB --split held-out --limit 4
```

The wrapper's `perf stat` template collects `task-clock,cycles,instructions,branches,branch-misses,context-switches,cpu-migrations`. Its output is explicitly **whole-process**, including model load/startup, and must not be divided by a small isolated region's bytes. For measured-region counters, A/C instrumentation must delimit the exact NFC/N1/N2/N3 region and emit counts linked to the same workload ID. Collect L1-data and L1-instruction events separately where supported; record unavailable events and multiplexing. Never mix whole-process counters with kernel throughput.

## 8. Diagnostic counter specification

A and C implement these counters in a diagnostic build. Each record repeats the §8.2 identity fields (`revision`, variant, backend, digests, CPU, trial pair, workload ID, corpus and size class). Unmeasured values are null, not zero.

| Field | Required meaning |
|---|---|
| `normalization_units` | Complete independent NFC units finished. Added-token gaps are separate units. |
| `input_bytes` | Unique raw bytes entering those units; excludes replay/reclassification. |
| `normalized_bytes` | Bytes produced by NFC and delivered downstream. |
| `n1_bypassed_bytes` | Unit bytes proved clear by N1 alone. |
| `n2_additional_bypassed_bytes` | Bytes that N1 flagged but N2 cleared, excluding every N1-bypassed byte. |
| `dirty_intervals` | Intervals sent to attention handling, whether or not bytes changed. |
| `changed_intervals` | Intervals whose exact-NFC output differs from input. |
| `unresolved_suffix_max` | Maximum retained suffix bytes not yet safe to commit. |
| `committed_bytes` | Unique normalized bytes irrevocably committed downstream. |
| `copied_bytes` | Bytes materialized/copied by the new path; excludes borrowed identity spans. |
| `exact_nfc_bytes` | Sum of input span lengths submitted to exact NFC, including unchanged returns. |
| `changed_input_bytes` | Actual changed raw span length after removing common prefix/suffix. |
| `changed_normalized_bytes` | Corresponding actual changed normalized span length. |
| `replayed_bytes` | N3a raw bytes scanned again after rollback; unique input bytes remain separate. |
| `reclassified_bytes` | N3 bytes whose scanner classification was rebuilt after repair. |
| `utf8_decodes` | Scalar decodes performed by the experiment; pretokenizer decodes reused must not be double-counted. |
| `fallback_reason` | Stable machine-readable reason, or null when no fallback occurred. Multiple reasons are separate counter fields/events. |
| `allocations` | Steady-state allocations after the documented reserve, with high-water bytes separately when available. |
| `output_ids` | Complete materialized output token IDs. |

Bypass categories are mutually exclusive at the same unit-byte granularity:

```text
input_bytes = n1_bypassed_bytes
            + n2_additional_bypassed_bytes
            + attention_handled_input_bytes
```

`dirty_intervals` is not a byte category and must not be added to that equation. For a one-edit span, report both the full `exact_nfc_bytes` span and actual `changed_input_bytes`/`changed_normalized_bytes`; a large repair span with a two-byte edit must not be reported as a large textual change.

N3a permits at most one staged replay per unit and `replayed_bytes <= input_bytes` for that unit. N3b finalized repair intervals are disjoint, and the sum submitted to exact NFC is at most the unit length. Count repeated lane scans, backward inspections and checkpoint restores separately. Normalized-output traversal is reported separately from unique raw-input traversal.

## 9. Amdahl expectation check

For baseline time fraction `f` accelerated by factor `s`:

$$G(f,s) = \frac{1}{(1-f)+f/s}$$

| Baseline fraction f | s=2 | s=4 | s=10 | Complete elimination |
|---:|---:|---:|---:|---:|
| 1% | 1.005× | 1.008× | 1.009× | 1.010× |
| 5% | 1.026× | 1.039× | 1.047× | **1.053×** |
| 10% | 1.053× | 1.081× | 1.099× | 1.111× |
| 25% | 1.143× | 1.231× | 1.290× | 1.333× |
| 50% | 1.333× | 1.600× | 1.818× | 2.000× |

In particular, 2× on a 5% stage buys only about 1.026× end-to-end. Investigate any claim above the applicable bound: eliminated copies, code layout, cache policy, mismatched denominators and timing differences are possible causes. N3 can also reduce scanner work, so evaluate its combined stage instead of adding overlapping stage durations.

## 10. §8.2 machine-readable rows

Timing JSONL uses `record_type=trial` and `schema=8.2`. Required fields have these meanings:

| Field | Type/null rule |
|---|---|
| `revision` | Harness-inclusive source commit or tree digest; required. `/tmp` binaries and the base checkout revision alone are insufficient. |
| `variant` | Requested §1.3 label. |
| `resolved_backend` | Actual implementation or explicit pending backend. |
| `ucd_digest` | SHA-256 of the pinned UCD manifest. |
| `fixture_digest` | SHA-256 of tokenizer JSON. |
| `manifest_digest` | SHA-256 of the complete frozen JSONL manifest. |
| `cpu` | Requested CPU number/core class/MIDR; start/end CPU are additional fields. |
| `vector_bytes` | Actual forced NFC vector width; null when not applicable/unmeasured. |
| `cache_policy` | Tokenizer cache: `off` or `production-reset-per-request`. |
| `hardware_topology` | Hardware cache level/type/size/sharing; never substituted for tokenizer-cache policy. |
| `trial_pair` | Shared whole-pair identifier. |
| `corpus`, `size_class` | Frozen workload coordinates. |
| `raw_bytes` | Sum of bytes passed to the timed API, including inner reps. |
| `output_ids` | Sum of fully materialized IDs for the same observations. |
| `elapsed_ns` | Sum of encode-only elapsed nanoseconds. |
| `parity` | `pass` only after R/localized-R-variant/candidate IDs match; P also verifies normalized bytes. True F and independent S are pending and are not implied. |
| `fallback_reason` | Null when none, otherwise a stable reason. |

Additional fields retain warmup/binary digests, build role, OS/compiler, frequency policy, workload ID, split/series, first-request latency, inner reps, original P denominator, throughput metrics, replay/exact-NFC counters, dispatch verification/counts, integration status, CPU start/end, ranking and exclusion reason. Pending and unmeasured metrics are null. Diagnostic rows use `record_type=diagnostic`, share the workload identity, and do not supply timing-row throughput.

## 11. tokbench boundary

The pinned `vendor/tokbench/engines/zztok` adapter currently exposes `ZZTOK_BACKEND` but no NFC variant selector or resolved-NFC-backend report. `tools/nfc_bench.sh tokbench OUT_DIR REPS CORPUS` therefore runs **production R only**, with the native adapter, shared driver timing, full ID materialization and HF comparison. It must not be used to claim F/S/N1/N2/N3 results.

Candidate tokbench runs remain pending until the adapter/integration owner wires the same single environment selection and emits verifiable resolved-backend metadata. At that point retain upstream warmup, disjoint slices, timing, verification, output consumption and engine-comparison rules; do not create a second benchmark convention.

## 12. Reproduction and qualification

Use `tools/nfc_bench.sh build`, freeze/copy the manifest into the run directory, run the paired command, and retain `raw-*.jsonl`, exclusions, `manifest*`, `hardware/`, build metadata, condition snapshots, commands, gate logs and `summary-*.json`. Final evidence lives under `nfc-bench-results/` in the worktree, not solely under `/tmp`. Every row set is generated after committing the complete harness/source state, so `revision` names that exact state. Final promotion requires at least 15 pairs, median held-out geometric mean ≥1.05×, lower paired 95% endpoint >1.00×, every primary corpus ≥0.95×, adequately powered p99 ≤1.10× R, and all correctness/resource gates. Missing cells or hardware are `pending`, never inferred passes.
