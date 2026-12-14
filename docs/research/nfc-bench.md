# NFC benchmark harness and A725 evidence

## Scope and corrected controls

The harness provides deterministic natural/synthetic manifests, one-variant-per-process selection, complete ID verification, paired analysis, hardware capture, and durable §8.2 evidence. Production R is unchanged.

This report corrects three semantics in the earlier draft:

- **F is pending.** F means forced full normalization on every independent input, without a quick-check identity shortcut. The available force-off production configuration is now labeled `localized-R-variant` (`R_QUICK_FULL`), not F.
- **S is pending.** The earlier S rows were R running under a second label. They are process-noise observations, not an independent scalar-attention implementation, and are not reported as S results.
- **N1/N2 are dispatch-verified but unfused.** The landed `nfc_scan`/`nfc_pages` kernels now run for their selectors. They currently execute as a prefilter followed by production R, so they are diagnostic-only and are not claimed as NFC-bypass speedups.

The old F/S throughput figures must not be used under those labels. A new committed-revision R versus `localized-R-variant` screening set is retained separately in `nfc-bench-results/`.

## Reproducible source and assets

Every publishable row is generated after committing the complete harness/source state. Its `revision` is the exact harness-inclusive commit; binary SHA-256 identifies the executable, including the separate SVE2 build where applicable. Development rows from an uncommitted tree are not publishable evidence. The retained row sets use commit `82316e7640f385ed0415ee09b424caab900ccba68b0d7caf1172b29e81fe31e9`. The baseline binary is `6617aaf80de01d3e43569ffa95ca8d9afb85de794f8ab1b9a2b5f47980b2e89d`, the analyzer is `820a5ade33e7989e58d4a1846193f665b33990bbcf6e8af1d10b863c776dbcad`, and the specialized SVE2 binary is `a35b99dd14e46de4ecf46040062163389f9a1c8f111851c905b6330c8378903e`. Exact values are also in `nfc-bench-results/build/` and every raw row.

Pinned assets:

- Qwen tokenizer SHA-256: `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`.
- Normalization UCD: Unicode 17.0.0. Scanner properties are separately Unicode 16.0.0/Oniguruma.
- UCD manifest SHA-256: `bcb61c0db3d3fc2de5d72f7b011c9deb809d0f16b06a46179196603890aaebe6`.
- Corpora revision: `bafa2fb4795b3bff1ae0c883c9abcb016fdc5964`.
- English slice manifest: seed 20261214, source-document deduplication/splitting, valid UTF-8 request boundaries, original bytes and per-slice SHA-256; whole-manifest SHA-256 `d3dd2e5fc67c151f6deb6554ebac1557ad18dc60ed7d216bc23413777ae8c9a5`.
- Late-edit synthetic manifest SHA-256: `ea82205ae60079ae08834b1869cbbf347b9d66b987db2842a129d0567b8bc9f4`.
- Synthetic manifest: series 1–5, intended and measured densities, full-reference NFC output classification, and pre-normalized twins with explicit source/timed byte denominators.

All timing uses `/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh`, one MIDR-verified core, fresh workers/processes, disjoint warmup, identical manifests within each pair, and output comparison outside the timed interval. Inner repetitions are never independent bootstrap samples.

## Decimal throughput formula

Nanosecond rows use:

```text
MB/s    = 1000 * sum(raw_bytes) / sum(elapsed_ns)
M IDs/s = 1000 * sum(output_ids) / sum(elapsed_ns)
ns/byte = sum(elapsed_ns) / sum(raw_bytes)
```

The analyzer computes these formulas directly. Aggregate throughput is not the median paired ratio.

## Cache and hardware metadata

`cache_policy` now describes only the tokenizer cache: `off` or `production-reset-per-request`. Hardware cache level/type/size/sharing is stored independently in `hardware_topology`. Frequency policy, OS/compiler, CPU/MIDR, actual vector width, binary digest and warmup/manifest digests remain separate fields.

The host exposes Cortex-A725 (`0x00000000410fd871`) on CPUs 0–19. X925 promotion is pending. Native SVE/SVE2 vector length is 16 bytes on the selected core. The timing host's cache metadata records 64 KiB L1 data, 64 KiB L1 instruction, 512 KiB private L2 and 16 MiB L3 shared by CPUs 0–19. Unavailable frequency/thermal values remain unmeasured.

## Real N1/N2 dispatch

`Prefilter.init` resolves one real N1 kernel or N2 layout before model loading and outside the encode loop. Verification compares selected candidate offsets against the independent scalar-lookup iterator. N2 additionally checks every attention result against the independent scalar truth predicate. Only then does timing run the selected prefilter followed by production R.

Committed dispatch checks retained in `nfc-bench-results/dispatch/`:

| Selector | Resolved backend | Verification |
|---|---|---|
| `N1_NEON` | `nfc_scan.neon+production-R-unfused-prefilter` | `dispatch_verified=true`, 16-byte vectors |
| `N1_SVE2` | `nfc_scan.sve2+production-R-unfused-prefilter` | `dispatch_verified=true`, separate SVE2 binary, 16-byte vectors |
| `N2_256` | `nfc_scan.scalar_nibble+nfc_pages.k8+production-R-unfused-prefilter` | Candidate offsets and N2 truth matched |

On the checked English 64 KiB workload, both N1 paths found 89 candidates. N2 page-256 confirmed zero attention points among those 89 collisions. These observations prove real dispatch on this input; they do not prove a bypass or an end-to-end performance benefit. N1/N2 rows therefore carry:

```text
integration=unfused-prefilter
fallback_reason=unfused-prefilter-not-a-bypass
ranking=diagnostic-only
```

The analyzer rejects diagnostic-only rows from ranked results.

## Fail-closed analysis

The analyzer has direct negative tests for:

1. Missing candidate twins and mismatched bytes/manifests.
2. Duplicate observations; duplicates abort summary generation.
3. Failed parity.
4. Pending status and unresolved `pending:` backends, even if a row claims `status=ok`.
5. Diagnostic-only P or unfused N1/N2 rows entering ranked analysis.

Valid pairs still retain exclusion reasons. Malformed/duplicate inputs never produce a clean summary. Raw files remain immutable evidence.

## Durable evidence

`nfc-bench-results/` is the authoritative artifact set. It contains the exact source/build metadata, raw JSONL observations, summaries and exclusions, frozen manifests used by the reported runs, hardware/condition snapshots, and targeted gate logs. `/tmp` is only a development/build location and is not the sole copy of publishable evidence.

The result set distinguishes:

- R versus `localized-R-variant` screening observations.
- True-F and independent-S pending rows with null measurements.
- Dispatch-only N1/N2 observations, including every N2 page layout and the separate SVE2 binary.
- P normalized-byte/ID parity diagnostics, excluded from raw-input ranking.
- Analyzer rejection tests and harness/workload tests.

## Committed English screening result

Five rotated fresh-process pairs compared R with `localized-R-variant` on four held-out English 64 KiB workloads. Each side has 20 observations and 5,242,880 timed bytes with `cache_policy=off`. This is screening, not a final 15-pair/full-corpus qualification.

| Side | Aggregate MB/s | Aggregate M IDs/s | Paired median ratio, 95% CI | p50 / p95 / p99 (µs) | Parity |
|---|---:|---:|---:|---:|---|
| R | 97.271 | 21.972 | reference | 661.1 / 741.3 / 781.7 | 20/20 |
| `localized-R-variant` | 27.131 | 6.128 | **0.267× [0.254, 0.352]** | 2412.6 / 2841.2 / 3924.7 | 20/20 |

The summary has zero exclusions. These are not true-F or independent-S measurements. F and S remain pending with null `elapsed_ns` and null `parity` in `nfc-bench-results/pending/`.

Machine-readable aggregate rows (the complete per-trial rows are in `nfc-bench-results/localized-R-variant/`):

```jsonl
{"record_type":"summary","schema":"8.2","revision":"82316e7640f385ed0415ee09b424caab900ccba68b0d7caf1172b29e81fe31e9","variant":"R","resolved_backend":"production-localized-scalar","ucd_digest":"bcb61c0db3d3fc2de5d72f7b011c9deb809d0f16b06a46179196603890aaebe6","fixture_digest":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42","manifest_digest":"d3dd2e5fc67c151f6deb6554ebac1557ad18dc60ed7d216bc23413777ae8c9a5","cpu":"0/Cortex-A725/0x00000000410fd871","vector_bytes":null,"cache_policy":"off","hardware_topology":"L1d=64K,L1i=64K,L2=512K private,L3=16MiB shared cpu0-19","trial_pair":"1-5","corpus":"english","size_class":"64KiB","raw_bytes":5242880,"output_ids":1184260,"elapsed_ns":53899609,"parity":"pass","fallback_reason":null,"observations":20}
{"record_type":"summary","schema":"8.2","revision":"82316e7640f385ed0415ee09b424caab900ccba68b0d7caf1172b29e81fe31e9","variant":"localized-R-variant","resolved_backend":"production-R-no-identity-no-islands","ucd_digest":"bcb61c0db3d3fc2de5d72f7b011c9deb809d0f16b06a46179196603890aaebe6","fixture_digest":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42","manifest_digest":"d3dd2e5fc67c151f6deb6554ebac1557ad18dc60ed7d216bc23413777ae8c9a5","cpu":"0/Cortex-A725/0x00000000410fd871","vector_bytes":null,"cache_policy":"off","hardware_topology":"L1d=64K,L1i=64K,L2=512K private,L3=16MiB shared cpu0-19","trial_pair":"1-5","corpus":"english","size_class":"64KiB","raw_bytes":5242880,"output_ids":1184260,"elapsed_ns":193244237,"parity":"pass","fallback_reason":null,"observations":20,"paired_median_ratio":0.26663902553256313,"paired_95_ci":[0.2537953035275342,0.3516407061531769]}
```

All N1/N2 dispatch rows in `nfc-bench-results/dispatch/` name the same exact source revision, have `dispatch_verified=true`, and remain diagnostic-only. Every N2 layout is represented. The page-256 late-edit row records one candidate and one true attention point; the English rows record 89 candidates and zero attention points. P retains `source_raw_bytes=8192`, timed normalized `raw_bytes=8190`, `output_ids=1030`, and `normalized_bytes_identical=true`.

## Gate and variant decisions

| Item | Decision | Evidence / fallback |
|---|---|---|
| G0 contract | **Pass for the retained harness scope** | Exact committed source, pinned fixture/UCD/manifests, real dispatch checks, and ID parity. Full production qualification remains separate. |
| True F | **pending** | Requires a stage hook that forces full normalization even when quick check proves identity. |
| Independent S | **pending** | No independent implementation is linked; R is never relabeled as S. |
| N1 scalar/NEON/SVE2 on A725 | **experimental dispatch only** | Real kernels verified; production NFC bypass and qualification remain pending. Retain R. |
| N2 page 64/128/256/512/1024/direct | **experimental dispatch only** | Real layouts verified; no page-size performance winner or bypass is claimed. |
| N1/N2 AVX2/AVX-512 | **pending** | Native x86 hardware is unavailable. |
| N3a/N3b | **pending** | Fused repair/replay implementations and their gates are not linked. |
| P | **diagnostic only** | Normalized bytes and IDs are verified; excluded from raw-input rankings. |
| X925 | **pending** | No X925 core is visible. |
| Production default | **R** | No experiment has satisfied integration and performance gates. |

The largest-cycle NFC stage remains unmeasured. Whole-process PMU output is not divided by isolated NFC bytes.

## Reproduction

From the committed worktree:

```bash
tools/nfc_bench.sh build
tools/nfc_bench.sh manifest nfc-bench-results/manifests/english.jsonl \
  --corpus english --windows 4 --complete-documents 4 --seed 20261214
tools/nfc_bench.sh synthetic nfc-bench-results/manifests/late-edit.jsonl \
  --series 3 --bytes 4096 --seed 20261214

# Example real-dispatch diagnostic. N1_SVE2 selects the specialized binary.
tools/nfc_bench.sh run nfc-bench-results/dispatch/N2_256.jsonl \
  N2_256 1 nfc-bench-results/manifests/english.jsonl \
  --corpus english --size-class 64KiB --split held-out \
  --limit 1 --reps 1 --warmup-limit 1 --warmup-reps 1

# Screening only. Final decisions require NFC_FINAL=1, >=15 pairs, the complete
# frozen corpus set and adequately populated short-request cells.
tools/nfc_bench.sh pair nfc-bench-results/localized-R-variant \
  R_QUICK_FULL 5 nfc-bench-results/manifests/english.jsonl \
  --corpus english --size-class 64KiB --split held-out \
  --limit 4 --reps 4 --warmup-limit 4 --warmup-reps 2
```

See `docs/nfc-bench-protocol.md` for the complete counter definitions, invalid-trial rules, Amdahl limits, §8.2 schema and tokbench integration boundary. The durable inventory also includes `localized-R-variant/exclusions.json`, hardware/condition snapshots, SVE2/binary digests, and `gates.log` with seven analyzer tests, five harness/workload tests, shell syntax and the all-dispatch audit.
