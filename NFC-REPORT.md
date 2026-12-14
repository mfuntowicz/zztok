# NFC benchmark harness and initial A725 baselines

## Scope and status

This checkout contains the benchmark harness, deterministic natural/synthetic workload generators, paired analyzer, hardware/PMU wrapper, and the protocol in `docs/nfc-bench-protocol.md`. No `src/unicode` or `src/encode` files were changed.

The initial production-path R, F, S and diagnostic P paths run end to end. N1, N2, N3a and N3b selectors are wired and emit explicit `pending` rows with null measurements until their A/C implementations are linked. No optimization is enabled by this work.

Source revision: `11d521646f53acdb1b70ba53964e8041f80c48c99e745fbb1e5045886ea225ed` plus this harness change. Final timing binary SHA-256: `25ae1e9bea571c603521234077833dea7fb9accd82da0c6c771d0697128f5e43`. Analyzer SHA-256: `e664f9fada77553d1b3d7d3348f722c15e5ec2013127576a070b9d22191cb259`.

## Frozen evidence

- Qwen fixture SHA-256: `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`.
- Normalization UCD: Unicode 17.0.0. Scanner properties are separately Unicode 16.0.0/Oniguruma.
- UCD manifest SHA-256: `bcb61c0db3d3fc2de5d72f7b011c9deb809d0f16b06a46179196603890aaebe6`.
- English slice manifest SHA-256: `d3dd2e5fc67c151f6deb6554ebac1557ad18dc60ed7d216bc23413777ae8c9a5`; two independent generations were byte-identical.
- Full synthetic manifest: 390 JSONL records, 91,236,283 bytes, SHA-256 `eac6c7de320efe1c62481f391138ecdcc11ec46bb4f81b9e29cc6433b57c51d7`. Two independent generations matched; a final generation also matched and passed JSON and normalized-twin checks.
- CPU 0: Cortex-A725, MIDR `0x00000000410fd871`. All 20 visible cores are A725. X925 is unavailable and promotion is pending.
- Native SVE vector length: 16 bytes, queried on the selected CPU. Scalar R/F/S rows use `vector_bytes=null`.
- Cache: private 64 KiB L1 data, 64 KiB L1 instruction and 512 KiB L2 per core; 16 MiB L3 shared by CPUs 0–19.
- Zig 0.17.1, ReleaseFast timing build, baseline CPU target. Frequency policy and readable thermal zones were unavailable; they are marked unmeasured.

## English R/F/S screening baseline

Workload: four distinct held-out English 64 KiB slices, four inner repetitions per process observation, five rotated fresh-process trial pairs, disjoint warmup slices, cache disabled/reset per request. Each side has 20 process observations and 5,242,880 timed bytes. Inner repetitions are not independent samples. Ratios use per-pair corpus throughput, equal-weight corpus aggregation (one corpus here), the median of five pairs, and 10,000 whole-pair bootstrap resamples.

This is **screening**, not a final 15-pair, full-corpus qualification. Latencies below use the first request per workload observation; p50/p95/p99 are nearest-rank values.

| Comparison | Side | Aggregate raw MB/s | Aggregate M IDs/s | Paired median ratio, 95% CI | p50 / p95 / p99 (µs) | Parity |
|---|---|---:|---:|---:|---:|---|
| F vs R | R | 100.172 | 22.627 | 1.000 reference | 640.9 / 810.1 / 2115.2 | pass, 20/20 |
| F vs R | F | 27.391 | 6.187 | **0.273× [0.243, 0.309]** | 2409.8 / 2848.3 / 3751.3 | pass, 20/20 |
| S vs R | R | 92.976 | 21.001 | 1.000 reference | 662.0 / 994.0 / 1357.3 | pass, 20/20 |
| S vs R | S | 95.404 | 21.550 | **0.969× [0.790, 1.358]** | 645.4 / 843.8 / 1084.7 | pass, 20/20 |

The aggregate rate is `sum(raw_bytes)/sum(elapsed_ns)/1e6`; it is not the paired median ratio. Every timed row had matching R/F/candidate IDs and `cpu_start=cpu_end=0`. Both summaries have zero exclusions. Load averages were stable around 1.55–1.60; thermal drift could not be measured.

F is intentionally much slower and remains a correctness/control path, not a candidate default. In this checkout F disables the identity proof and islands but retains the reference path's proven quick-check identity shortcut; it is not described as a forced decompose/recompose of quick-clear gaps. S currently names the existing scalar localized exact-repair implementation, which is also production R. Its ratio therefore measures process/timing variation, not a new optimization. The wide interval is a reason not to draw a performance conclusion from five pairs.

The historical 18.868 MB/s `math-latex` reading was not reused. This baseline is newly measured English data from this checkout.

### §8.2 summary table

`Replay/raw` and extra bytes are unmeasured for R/F/S, not zero. N3 gates are pending.

| Corpus / size | Variant / ISA | Raw MB/s | M IDs/s | Ratio to R, 95% CI | p99 | Replayed bytes / raw bytes | Extra shared / worker bytes | Parity | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| english / 64 KiB | R / scalar | 100.172 | 22.627 | reference | 2115.2 µs | null | null | pass | screening |
| english / 64 KiB | F / scalar | 27.391 | 6.187 | 0.273× [0.243, 0.309] | 3751.3 µs | null | null | pass | control; not promotable |
| english / 64 KiB | R / scalar | 92.976 | 21.001 | reference | 1357.3 µs | null | null | pass | screening |
| english / 64 KiB | S / scalar | 95.404 | 21.550 | 0.969× [0.790, 1.358] | 1084.7 µs | null | null | pass | alias-of-R control; pending final power |

### Machine-readable summary rows

These are aggregates over trial pairs 1–5. The raw per-trial §8.2 rows remain in the artifact paths below.

```jsonl
{"record_type":"summary","schema":"8.2","revision":"11d521646f53acdb1b70ba53964e8041f80c48c99e745fbb1e5045886ea225ed","variant":"R","resolved_backend":"production-localized-scalar","ucd_digest":"bcb61c0db3d3fc2de5d72f7b011c9deb809d0f16b06a46179196603890aaebe6","fixture_digest":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42","manifest_digest":"d3dd2e5fc67c151f6deb6554ebac1557ad18dc60ed7d216bc23413777ae8c9a5","cpu":"0/Cortex-A725/0x00000000410fd871","vector_bytes":null,"cache_policy":"L1d=64K,L1i=64K,L2=512K private,L3=16MiB shared cpu0-19","trial_pair":"1-5","corpus":"english","size_class":"64KiB","raw_bytes":5242880,"output_ids":1184260,"elapsed_ns":52338968,"parity":"pass","fallback_reason":null,"observations":20,"comparison":"F-vs-R"}
{"record_type":"summary","schema":"8.2","revision":"11d521646f53acdb1b70ba53964e8041f80c48c99e745fbb1e5045886ea225ed","variant":"F","resolved_backend":"full-nfc-no-identity-no-islands","ucd_digest":"bcb61c0db3d3fc2de5d72f7b011c9deb809d0f16b06a46179196603890aaebe6","fixture_digest":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42","manifest_digest":"d3dd2e5fc67c151f6deb6554ebac1557ad18dc60ed7d216bc23413777ae8c9a5","cpu":"0/Cortex-A725/0x00000000410fd871","vector_bytes":null,"cache_policy":"L1d=64K,L1i=64K,L2=512K private,L3=16MiB shared cpu0-19","trial_pair":"1-5","corpus":"english","size_class":"64KiB","raw_bytes":5242880,"output_ids":1184260,"elapsed_ns":191411113,"parity":"pass","fallback_reason":null,"observations":20,"comparison":"F-vs-R","paired_median_ratio":0.2729935653007231,"paired_95_ci":[0.2432219794471468,0.3086689642494949]}
{"record_type":"summary","schema":"8.2","revision":"11d521646f53acdb1b70ba53964e8041f80c48c99e745fbb1e5045886ea225ed","variant":"R","resolved_backend":"production-localized-scalar","ucd_digest":"bcb61c0db3d3fc2de5d72f7b011c9deb809d0f16b06a46179196603890aaebe6","fixture_digest":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42","manifest_digest":"d3dd2e5fc67c151f6deb6554ebac1557ad18dc60ed7d216bc23413777ae8c9a5","cpu":"0/Cortex-A725/0x00000000410fd871","vector_bytes":null,"cache_policy":"L1d=64K,L1i=64K,L2=512K private,L3=16MiB shared cpu0-19","trial_pair":"1-5","corpus":"english","size_class":"64KiB","raw_bytes":5242880,"output_ids":1184260,"elapsed_ns":56389756,"parity":"pass","fallback_reason":null,"observations":20,"comparison":"S-vs-R"}
{"record_type":"summary","schema":"8.2","revision":"11d521646f53acdb1b70ba53964e8041f80c48c99e745fbb1e5045886ea225ed","variant":"S","resolved_backend":"scalar-existing-localized-exact-repair","ucd_digest":"bcb61c0db3d3fc2de5d72f7b011c9deb809d0f16b06a46179196603890aaebe6","fixture_digest":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42","manifest_digest":"d3dd2e5fc67c151f6deb6554ebac1557ad18dc60ed7d216bc23413777ae8c9a5","cpu":"0/Cortex-A725/0x00000000410fd871","vector_bytes":null,"cache_policy":"L1d=64K,L1i=64K,L2=512K private,L3=16MiB shared cpu0-19","trial_pair":"1-5","corpus":"english","size_class":"64KiB","raw_bytes":5242880,"output_ids":1184260,"elapsed_ns":54954759,"parity":"pass","fallback_reason":null,"observations":20,"comparison":"S-vs-R","paired_median_ratio":0.9690909660696158,"paired_95_ci":[0.7899435837086071,1.3577509271225634]}
```

## Additional harness checks

- **P diagnostic:** a late-edit synthetic request passed R/F/P ID parity and full-NFC byte/idempotence verification. `source_raw_bytes=131072`, timed normalized `raw_bytes=131070`, `output_ids=16390`, `normalized_bytes_identical=true`, `ranking=diagnostic-only`. No P throughput is ranked.
- **R/R capture workflow:** the starting-R/candidate-R role path completed five pairs with zero exclusions. Its same-binary screening ratio was 1.021× [0.917, 1.110], demonstrating the resolution/noise limit; this was a tooling self-check, not a historical starting-revision drift result.
- **Pending selector:** `N3B_NEON` emitted `resolved_backend=pending:nfc_scan.neon+nfc_repair.localized`, `vector_bytes=16`, `status=pending`, null timing/parity and `fallback_reason=variant_not_linked_in_this_checkout`.
- **tokbench R control:** the existing native adapter and shared driver verified all 235,836 output IDs on English. Production R measured 63.050 MB/s at one repetition. This is a separate tokbench chunking/production-cache convention and is not mixed with the native 64 KiB aggregate. Candidate NFC variants remain unsupported by the pinned adapter.
- **Separate diagnostic build:** ReleaseSafe diagnostic R rows passed parity. Five `perf stat` processes observed zero context switches and zero CPU migrations. PMU output is labeled whole-process and no cycles/byte or instructions/byte was derived from startup-inclusive counts.
- **Targeted tests:** five harness/workload tests and three analyzer tests passed in ReleaseSafe, including deterministic density placement, collision/attention separation, JSON metadata validity, throughput units, percentiles and deterministic whole-pair bootstrap. `bash -n tools/nfc_bench.sh` passed. No repository-wide test or formatter was run.

## Gate results owned by this harness

| Gate | Result | Evidence / remaining work |
|---|---|---|
| G0 contract | **Pass for this screening scope** | Fixture/UCD/corpus identities pinned; deterministic manifests; R/F/candidate ID parity on every timed row. Full Unicode conformance belongs to A/C/orchestrator gates. |
| G1 N1 | **Pending** | N1 implementations and exhaustive lane/scalar gates are not in this checkout. |
| G2 N2 | **Pending** | Page implementations, bitmap truth gates and false-positive counters are not linked. |
| G3 N3 | **Pending** | Safe-cut, replay, join and alignment implementations/gates are not linked. |
| G4 release correctness | **Pending** | No repo-wide suite, 100,000-case differential or model regression was run by this assignment. |
| G5 resources | **Pending** | A/C steady-state allocation and table-budget counters are not available. Null resource fields are not zero. |
| G6 performance | **Screening only** | Five English pairs are insufficient for promotion; full frozen corpus, ≥15 pairs and powered short/p99 cells are missing. F is not promotable; S is R-alias control data. |
| G7 reproducibility | **Pass for harness screening artifacts; full qualification pending** | Build/run commands, raw JSONL, manifests, hardware metadata, exclusions and bootstrap summaries are retained. Clean combined-tree qualification remains with the orchestrator. |

The largest-cycle stage is **unmeasured**. Existing diagnostic wall-clock stage rows and whole-process PMU logs cannot establish a measured-region cycle ranking. A/C measured-region counters are still required.

## Variant decisions

| Variant / target | Decision | Reason and fallback |
|---|---|---|
| N1 scalar / A725 | **pending** | Not linked; retain production scalar localized R. |
| N1 NEON / A725 | **pending** | Not linked; native tests and measurements required. |
| N1 SVE2 / A725 | **pending** | Not linked; actual VL is 16 bytes, but no throughput is inferred. |
| N1 AVX2/AVX-512 / x86 | **pending** | Requires separate native x86 qualification; ARM host emits `not_qualified_on_non_x86_host`. |
| N2 pages 64/128/256/512/1024 and direct / A725 | **pending** | Not linked; retain R, no page winner selected. |
| N3a scalar/NEON/SVE2 / A725 | **pending** | Not linked; replay counters and correctness gates missing. |
| N3b scalar/NEON/SVE2 / A725 | **pending** | Not linked; repair/reclassification counters and correctness gates missing. |
| N3a/N3b AVX2/AVX-512 / x86 | **pending** | Native x86 implementation and qualification missing. |
| F / A725 | **reject as an optimization; retain as required control** | 0.273× paired median in this screening cell; correctness control remains valuable. |
| S / A725 | **control only; no independent optimization to enable** | Current S is explicitly the starting-revision R algorithm. |
| P | **diagnostic only** | Byte and ID parity verified; excluded from raw-input ranking. |
| All variants / Cortex-X925 | **pending** | No X925 core is visible on this host. |

Production remains R.

## Reproduction

From this worktree root:

```bash
# Build and preserve the exact harness binary.
tools/nfc_bench.sh build
tools/nfc_bench.sh capture /tmp/zztok-bench-runs/nfc-final-binary

# Deterministic natural and synthetic workloads.
tools/nfc_bench.sh manifest \
  /tmp/zztok-bench-runs/nfc-baseline-english/manifest.jsonl \
  --corpus english --windows 4 --complete-documents 4 --seed 20261214
tools/nfc_bench.sh synthetic \
  /tmp/zztok-bench-runs/nfc-synthetic-final.jsonl \
  --bytes 65536 --seed 20261214

# Five-pair screening commands used for the reported final-binary rows.
tools/nfc_bench.sh pair /tmp/zztok-bench-runs/nfc-baseline-english/F-final \
  F 5 /tmp/zztok-bench-runs/nfc-baseline-english/manifest.jsonl \
  --corpus english --size-class 64KiB --split held-out \
  --limit 4 --reps 4 --warmup-limit 4 --warmup-reps 2
tools/nfc_bench.sh pair /tmp/zztok-bench-runs/nfc-baseline-english/S-final \
  S 5 /tmp/zztok-bench-runs/nfc-baseline-english/manifest.jsonl \
  --corpus english --size-class 64KiB --split held-out \
  --limit 4 --reps 4 --warmup-limit 4 --warmup-reps 2

# Final-decision cadence (not claimed here): use NFC_FINAL=1 and 15 pairs,
# the complete predeclared corpus set, and adequately populated short cells.
```

Raw observations and metadata:

- `/tmp/zztok-bench-runs/nfc-baseline-english/F-final/{raw-R.jsonl,raw-F.jsonl,summary-F.json,manifest.jsonl,hardware/}`
- `/tmp/zztok-bench-runs/nfc-baseline-english/S-final/{raw-R.jsonl,raw-S.jsonl,summary-S.json,manifest.jsonl,hardware/}`
- `/tmp/zztok-bench-runs/nfc-synthetic-final.jsonl`
- `/tmp/zztok-bench-runs/nfc-p-smoke/raw-P.jsonl`
- `/tmp/zztok-bench-runs/nfc-r-self-check/`
- `/tmp/zztok-bench-runs/nfc-perf-smoke/`
- `/tmp/zztok-bench-runs/nfc-tokbench-R/`

Every timing command above acquires the shared benchmark lock and pins the verified core. See `docs/nfc-bench-protocol.md` for counter definitions, invalid-trial rules, Amdahl bounds, the complete row schema and tokbench integration limits.
