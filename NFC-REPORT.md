# NFC screening battery

## G6 predeclaration — fixed before held-out evaluation

This is a **screening battery**, not promotion qualification. The following criteria are frozen before inspecting the held-out natural-set results and will not be weakened after seeing data:

1. A promotable candidate requires a median paired equal-weight geometric-mean throughput ratio of at least **1.05× R** and a paired 95% bootstrap CI lower endpoint strictly **above 1.00×**.
2. Every primary corpus must retain at least **95% of R throughput**.
3. Every adequately sampled primary p99 latency must be **at most 110% of R**.
4. Screening uses at least five independent, interleaved process pairs with rotated order. Any candidate meeting the numerical screening criteria remains **pending** until a separate final evaluation uses at least 15 pairs, the complete frozen corpus set, adequately powered cells, and all correctness/resource gates.
5. Unfused N1/N2 prefilters are diagnostic-only and are not eligible for promotion even if their diagnostic ratios exceed a threshold. P is diagnostic-only and never enters raw-input rankings. True F and independent S remain pending with null measurements. N3a/N3b are not included until their integrated implementations arrive.

Production remains R unless every applicable gate succeeds. Missing, underpowered, or non-rankable evidence is `pending`, never a pass.

## Frozen matrix and analysis protocol

- Primary natural corpora: English, Chinese, Japanese, Korean, `agentic-swe`, `math-latex`, `chat-chatml`, Arabic, Hebrew, Hindi, Bengali and Tamil. Synthetic inputs are outside the natural geometric mean.
- Evaluation cells: held-out 64 KiB plus short-request 16–128 B and 512 B cells. The 64 KiB cell is primary. Short cells are included but remain **preliminary** unless at least 10,000 distinct short requests are present; inner repetitions do not increase independence.
- Variants: R, `localized-R-variant`, N1 scalar, N1 NEON, N1 SVE2, N2 direct bitmap, and N2 pages 64/128/256/512/1024.
- Five fresh-process pairs per variant/cell, odd pairs R→candidate and even pairs candidate→R, identical frozen manifest per pair, disjoint warmup records, complete output verification, cache disabled, and one MIDR-verified Cortex-A725 CPU.
- Decimal MB/s is `1000 * sum(raw_bytes) / sum(elapsed_ns)`. Tokenizer `cache_policy` and hardware `hardware_topology` are separate fields.
- For rankable raw-input controls, each pair forms per-corpus candidate/R throughput ratios, then an equal-weight geometric mean across the frozen corpus set. Reports contain the median of pair aggregates and a paired 95% bootstrap interval from at least 10,000 whole-pair resamples, plus per-corpus paired ratios.
- The fixed harness labels unfused N1/N2 rows `diagnostic-only`. Their raw dispatch/throughput observations are retained, but `nfc_analyze.zig` rejects them from ranked ratios rather than pretending the production bypass exists. This is a qualification limitation, not a license to rewrite rows.
- Every raw observation, exclusion, manifest, build/hardware record, analyzer summary or rejection, and gate log is retained under `nfc-bench-results/screening-battery/` with the exact harness-inclusive source revision in each row.

## First-pass results — R, localized-R and N1/N2 diagnostics

The frozen natural manifest is SHA-256 `133a282b2cb1ff2e941a3f820facf02be2b53d6cca0906358975b89d58f621d7`. R/localized-R and N1 rows use harness revision `37caadd7b3e0bb4f3ab2c5ab9bd86b6ab6a45ec4837e824f7b8557ce6af8c374`; N2 rows use `d80f30d05c97b02107ed51fe5962cbafb1ac4c47055dfd7005e818a901aa7c60` after the auxiliary N2-truth correction. The frozen input bytes and manifest were not changed by that correction. Every row retains its own exact revision.

The matrix audit passed: 12 corpora per cell, 60 candidate/R observations per 64 KiB or 512 B side, 240 per short side, complete parity, CPU 0 before/after, `cache_policy=off`, three ranked summaries, 27 expected analyzer rejections, and no ranked-summary exclusions.

### Ranked R versus localized-R

Aggregate MB/s is shown for context; the paired geometric mean and CI are the decision statistic. Short cells have only 12 or 48 distinct workloads and are preliminary.

| Cell | R MB/s | Localized-R MB/s | Median paired geo-mean, 95% CI | p99 R / candidate (µs) | Distinct workloads | Gate result |
|---|---:|---:|---:|---:|---:|---|
| 64 KiB | 27.341 | 21.002 | **0.709× [0.673, 0.746]** | 6231.4 / 8724.2 | 12 | Fail: geo-mean, corpus guards, p99 |
| 512 B | 45.466 | 41.899 | **0.902× [0.869, 1.052]** | 101.3 / 167.6 | 12 | Fail: corpus guards and p99; preliminary short cell |
| 16–128 B | 41.385 | 37.831 | **0.907× [0.831, 1.019]** | 9.4 / 9.4 | 48 | Fail: geo-mean/corpus guards; preliminary short cell |

The p99 candidate/R ratios are approximately 1.400× at 64 KiB and 1.654× at 512 B, above the predeclared 1.10× guard. The short-cell p99 ratio is 1.000× but is not adequately powered and cannot establish a pass.

### Per-corpus paired ratios

Values are median paired ratios. Whole-pair 95% intervals for every corpus are retained in each `summary.json`.

| Corpus | 64 KiB | 512 B | 16–128 B |
|---|---:|---:|---:|
| English | 0.245 | 1.010 | 1.009 |
| Chinese | 0.784 | 1.011 | 1.001 |
| Japanese | 0.881 | 0.889 | 0.786 |
| Korean | 0.777 | 0.796 | 0.765 |
| `agentic-swe` | 1.286 | 0.977 | 0.942 |
| `math-latex` | 0.286 | 0.999 | 1.002 |
| `chat-chatml` | 0.611 | 1.007 | 0.922 |
| Arabic | 0.837 | 0.846 | 0.831 |
| Hebrew | 0.923 | 1.003 | 0.978 |
| Hindi | 0.710 | 0.833 | 0.891 |
| Bengali | 0.799 | 1.144 | 0.783 |
| Tamil | 0.840 | 0.658 | 0.983 |

Every cell has primary corpora below 0.95×. Isolated values above 1.00× do not override the equal-weight, per-corpus or latency guards.

### Diagnostic-only, unfused-prefilter screening

**These rows are `ranking=diagnostic-only`, `integration=unfused-prefilter`, and `not_g6_eligible=true`. They were rejected by `nfc_analyze.zig` and are not ranked results or promotion candidates.** Ratios below are simple aggregates over all five pairs and all 12 corpora, without a paired CI, from the separate `diagnostic-only/aggregates.jsonl` output.

| Variant | 64 KiB ratio | 512 B ratio | 16–128 B ratio | Candidate 64 KiB MB/s | Decision |
|---|---:|---:|---:|---:|---|
| N1 scalar | 0.938 | 0.857 | 0.915 | 25.537 | Diagnostic only; no G6 eligibility |
| N1 NEON | 0.983 | 0.980 | 0.954 | 26.355 | Diagnostic only; no G6 eligibility |
| N1 SVE2 | 0.946 | 0.964 | 0.953 | 24.542 | Diagnostic only; no G6 eligibility |
| N2 direct | 0.927 | 0.918 | 1.143 | 25.656 | Diagnostic only; short ratio is not a qualification result |
| N2 page 64 | 0.957 | 0.866 | 0.879 | 26.231 | Diagnostic only; no G6 eligibility |
| N2 page 128 | 0.957 | 0.940 | 0.947 | 25.005 | Diagnostic only; no G6 eligibility |
| N2 page 256 | 0.935 | 0.911 | 0.851 | 24.751 | Diagnostic only; no G6 eligibility |
| N2 page 512 | 0.966 | 0.923 | 0.842 | 26.326 | Diagnostic only; no G6 eligibility |
| N2 page 1024 | 0.931 | 0.846 | 0.861 | 26.206 | Diagnostic only; no G6 eligibility |

No page layout is selected from these non-ranked aggregates. All N1/N2 rows passed complete ID parity and their intended analyzer rejection is retained in `analysis-rejection.log`/`.status`.

### Pending and diagnostic controls

True F and independent S emitted pending rows with null `elapsed_ns` and null `parity`; no measurements were invented. P remained diagnostic-only with `source_raw_bytes=8192`, normalized timed `raw_bytes=8190`, `output_ids=1030`, `normalized_bytes_identical=true`, and `ranking=diagnostic-only`.

### §8.2 aggregate rows

The complete per-trial and per-corpus rows are under `runs/`; these aggregate rows summarize localized-R across the frozen set.

```jsonl
{"record_type":"summary","schema":"8.2","revision":"37caadd7b3e0bb4f3ab2c5ab9bd86b6ab6a45ec4837e824f7b8557ce6af8c374","variant":"localized-R-variant","resolved_backend":"production-R-no-identity-no-islands","ucd_digest":"bcb61c0db3d3fc2de5d72f7b011c9deb809d0f16b06a46179196603890aaebe6","fixture_digest":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42","manifest_digest":"133a282b2cb1ff2e941a3f820facf02be2b53d6cca0906358975b89d58f621d7","cpu":"0/Cortex-A725/0x00000000410fd871","vector_bytes":null,"cache_policy":"off","hardware_topology":"L1d=64K,L1i=64K,L2=512K private,L3=16MiB shared cpu0-19","trial_pair":"1-5","corpus":"ALL(12)","size_class":"64KiB","raw_bytes":15728520,"output_ids":3372440,"elapsed_ns":748893604,"parity":"pass","fallback_reason":null,"paired_median_ratio":0.708767911635358,"paired_95_ci":[0.672959444322965,0.7456641039855181],"p99_ns":8724200,"exclusions":[]}
{"record_type":"summary","schema":"8.2","revision":"37caadd7b3e0bb4f3ab2c5ab9bd86b6ab6a45ec4837e824f7b8557ce6af8c374","variant":"localized-R-variant","resolved_backend":"production-R-no-identity-no-islands","ucd_digest":"bcb61c0db3d3fc2de5d72f7b011c9deb809d0f16b06a46179196603890aaebe6","fixture_digest":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42","manifest_digest":"133a282b2cb1ff2e941a3f820facf02be2b53d6cca0906358975b89d58f621d7","cpu":"0/Cortex-A725/0x00000000410fd871","vector_bytes":null,"cache_policy":"off","hardware_topology":"L1d=64K,L1i=64K,L2=512K private,L3=16MiB shared cpu0-19","trial_pair":"1-5","corpus":"ALL(12)","size_class":"512B","raw_bytes":982240,"output_ids":218240,"elapsed_ns":23443300,"parity":"pass","fallback_reason":null,"paired_median_ratio":0.9023255768902745,"paired_95_ci":[0.8691578548471113,1.0518331848653957],"p99_ns":167600,"short_gate":"preliminary","exclusions":[]}
{"record_type":"summary","schema":"8.2","revision":"37caadd7b3e0bb4f3ab2c5ab9bd86b6ab6a45ec4837e824f7b8557ce6af8c374","variant":"localized-R-variant","resolved_backend":"production-R-no-identity-no-islands","ucd_digest":"bcb61c0db3d3fc2de5d72f7b011c9deb809d0f16b06a46179196603890aaebe6","fixture_digest":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42","manifest_digest":"133a282b2cb1ff2e941a3f820facf02be2b53d6cca0906358975b89d58f621d7","cpu":"0/Cortex-A725/0x00000000410fd871","vector_bytes":null,"cache_policy":"off","hardware_topology":"L1d=64K,L1i=64K,L2=512K private,L3=16MiB shared cpu0-19","trial_pair":"1-5","corpus":"ALL(12)","size_class":"16-128B","raw_bytes":913600,"output_ids":209600,"elapsed_ns":24149401,"parity":"pass","fallback_reason":null,"paired_median_ratio":0.9069611524173393,"paired_95_ci":[0.8306005479898505,1.0186404779660496],"p99_ns":9400,"short_gate":"preliminary","exclusions":[]}
```

### First-pass decisions

- **Localized-R:** does not meet the predeclared G6 criteria in any cell; retain as a control only.
- **N1/N2:** real dispatch/throughput evidence is retained, but unfused prefilters are categorically ineligible for G6 in this battery. None is selected or promoted.
- **True F / independent S:** pending.
- **P:** diagnostic only, excluded from rankings.
- **Production default:** remains R. The integrated N3a/N3b promotable-candidate class is evaluated in a separate second pass.

## Second-pass results — fused N3a/N3b

N3 rows use harness revision `70ca1b63c685f90953f038500a3e3617567c05a0561c09f03d6a20737bc49124` and binary SHA-256 `1deb5310c7e1b169ee599243f08be0303db179229be4359d35772c15d23b10bf`. The same natural manifest `133a282b…` and disjoint warmup manifest `9b98f5a30311403082db04e026e946046c593623c3cc4d05765c429e7e0f6ab2` are used. Every fused row is `ranking=raw-input`, `integration=fused-production-kernels`, with complete R/staged/N3a/N3b/replay-control parity.

The second-pass audit passed: 360 rows per 64 KiB/512 B cell, 1,440 short rows, 12 corpora and six variants per cell, 15 ranked summaries, 10,000 whole-pair bootstrap resamples per summary, zero exclusions, and CPU 0 before/after.

### N3a/N3b decision statistics

Aggregate MB/s is shown separately from the paired geometric-mean decision statistic.

| Cell | Variant | Candidate MB/s | R MB/s | Median paired geo-mean, 95% CI | p99 R / candidate (µs) | G6 result |
|---|---|---:|---:|---:|---:|---|
| 64 KiB | N3a | 27.377 | 25.922 | 1.119× [0.882, 1.214] | 6447.4 / 7734.4 | **Reject**: CI, four corpus guards and p99 fail |
| 64 KiB | N3b | 30.018 | 25.922 | **1.170× [1.089, 1.362]** | 6447.4 / 6119.9 | **Experimental**: geo-mean/CI/p99 pass; Bengali and Tamil fail |
| 512 B | N3a | 48.734 | 43.985 | 1.194× [0.995, 1.223] | 37.3 / 54.7 | **Reject**: CI, four corpus guards and p99 fail |
| 512 B | N3b | 52.102 | 43.985 | 1.230× [1.064, 1.287] | 37.3 / 134.4 | **Experimental**: English/Bengali/Tamil and p99 fail; preliminary |
| 16–128 B | N3a | 42.288 | 43.319 | 1.007× [0.944, 1.018] | 13.7 / 17.8 | **Reject**: geo-mean, six corpus guards and p99 fail |
| 16–128 B | N3b | 46.632 | 43.319 | 1.115× [1.019, 1.154] | 13.7 / 14.2 | **Experimental**: four corpus guards fail; p99 passes but is preliminary |

N3b's 64 KiB result does not qualify: Bengali is 0.942× and Tamil is 0.782×, below the predeclared 0.95× corpus guard. The 512 B candidate p99 is approximately 3.60× R. No threshold was relaxed. N3a has no passing cell.

### Per-corpus N3 paired ratios

Values are median paired ratios. Whole-pair confidence intervals are retained in each variant's `summary.json`.

| Corpus | N3a 64K | N3b 64K | N3a 512B | N3b 512B | N3a short | N3b short |
|---|---:|---:|---:|---:|---:|---:|
| English | 1.352 | 1.279 | 1.025 | 0.916 | 1.199 | 1.249 |
| Chinese | 1.331 | 1.351 | 1.404 | 1.298 | 1.325 | 1.308 |
| Japanese | 1.202 | 1.246 | 1.522 | 1.507 | 1.245 | 1.330 |
| Korean | 1.434 | 1.486 | 1.566 | 1.527 | 1.353 | 1.452 |
| `agentic-swe` | 0.893 | 1.054 | 1.025 | 1.020 | 0.937 | 0.895 |
| `math-latex` | 1.030 | 1.100 | 1.795 | 1.768 | 0.922 | 0.936 |
| `chat-chatml` | 1.092 | 1.147 | 1.022 | 1.028 | 0.956 | 0.928 |
| Arabic | 0.857 | 1.275 | 0.654 | 1.179 | 0.803 | 1.261 |
| Hebrew | 1.280 | 1.494 | 1.434 | 1.457 | 1.371 | 1.383 |
| Hindi | 0.952 | 1.028 | 0.844 | 1.049 | 0.843 | 1.050 |
| Bengali | 0.885 | 0.942 | 0.868 | 0.936 | 0.791 | 1.004 |
| Tamil | 0.870 | 0.782 | 0.874 | 0.705 | 0.798 | 0.939 |

### N3 §8.2 aggregate rows

Complete per-trial rows and all fallback/replay/repair counters are under `n3-second-pass/runs/`. `fallback_reason` is null in these aggregate rows because the per-workload reasons vary and are retained individually.

```jsonl
{"record_type":"summary","schema":"8.2","revision":"70ca1b63c685f90953f038500a3e3617567c05a0561c09f03d6a20737bc49124","variant":"N3a","resolved_backend":"production-nfc_scan+nfc_pages+fused-qwen-scanner","ucd_digest":"bcb61c0db3d3fc2de5d72f7b011c9deb809d0f16b06a46179196603890aaebe6","fixture_digest":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42","manifest_digest":"133a282b2cb1ff2e941a3f820facf02be2b53d6cca0906358975b89d58f621d7","binary_digest":"1deb5310c7e1b169ee599243f08be0303db179229be4359d35772c15d23b10bf","cpu":"0/Cortex-A725/0x00000000410fd871","vector_bytes":16,"cache_policy":"off","hardware_topology":"L1d=64K,L1i=64K,L2=512K private,L3=16MiB shared cpu0-19","trial_pair":"1-5","corpus":"ALL(12)","size_class":"64KiB","raw_bytes":15728520,"output_ids":3372440,"elapsed_ns":574507323,"parity":"pass","fallback_reason":null,"paired_median_ratio":1.1186953724083937,"paired_95_ci":[0.8819011349067142,1.213964782546809],"p99_ns":7734401,"replayed_bytes":5242860,"bytes_reclassified":5242860,"repair_interval_bytes":0,"scratch_bytes_high_water":1205094,"exclusions":[]}
{"record_type":"summary","schema":"8.2","revision":"70ca1b63c685f90953f038500a3e3617567c05a0561c09f03d6a20737bc49124","variant":"N3b","resolved_backend":"production-nfc_scan+nfc_pages+fused-qwen-scanner","ucd_digest":"bcb61c0db3d3fc2de5d72f7b011c9deb809d0f16b06a46179196603890aaebe6","fixture_digest":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42","manifest_digest":"133a282b2cb1ff2e941a3f820facf02be2b53d6cca0906358975b89d58f621d7","binary_digest":"1deb5310c7e1b169ee599243f08be0303db179229be4359d35772c15d23b10bf","cpu":"0/Cortex-A725/0x00000000410fd871","vector_bytes":16,"cache_policy":"off","hardware_topology":"L1d=64K,L1i=64K,L2=512K private,L3=16MiB shared cpu0-19","trial_pair":"1-5","corpus":"ALL(12)","size_class":"64KiB","raw_bytes":15728520,"output_ids":3372440,"elapsed_ns":523965519,"parity":"pass","fallback_reason":null,"paired_median_ratio":1.1700262349530144,"paired_95_ci":[1.089121237114679,1.3615041557908656],"p99_ns":6119901,"replayed_bytes":0,"bytes_reclassified":1310720,"repair_interval_bytes":1946520,"scratch_bytes_high_water":1066868,"exclusions":[]}
{"record_type":"summary","schema":"8.2","revision":"70ca1b63c685f90953f038500a3e3617567c05a0561c09f03d6a20737bc49124","variant":"N3a","resolved_backend":"production-nfc_scan+nfc_pages+fused-qwen-scanner","ucd_digest":"bcb61c0db3d3fc2de5d72f7b011c9deb809d0f16b06a46179196603890aaebe6","fixture_digest":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42","manifest_digest":"133a282b2cb1ff2e941a3f820facf02be2b53d6cca0906358975b89d58f621d7","binary_digest":"1deb5310c7e1b169ee599243f08be0303db179229be4359d35772c15d23b10bf","cpu":"0/Cortex-A725/0x00000000410fd871","vector_bytes":16,"cache_policy":"off","hardware_topology":"L1d=64K,L1i=64K,L2=512K private,L3=16MiB shared cpu0-19","trial_pair":"1-5","corpus":"ALL(12)","size_class":"512B","raw_bytes":982240,"output_ids":218240,"elapsed_ns":20155301,"parity":"pass","fallback_reason":null,"paired_median_ratio":1.1943766018752036,"paired_95_ci":[0.9948657820229552,1.2225080356838176],"p99_ns":54700,"short_gate":"preliminary","replayed_bytes":327040,"bytes_reclassified":327040,"repair_interval_bytes":0,"scratch_bytes_high_water":1054318,"exclusions":[]}
{"record_type":"summary","schema":"8.2","revision":"70ca1b63c685f90953f038500a3e3617567c05a0561c09f03d6a20737bc49124","variant":"N3b","resolved_backend":"production-nfc_scan+nfc_pages+fused-qwen-scanner","ucd_digest":"bcb61c0db3d3fc2de5d72f7b011c9deb809d0f16b06a46179196603890aaebe6","fixture_digest":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42","manifest_digest":"133a282b2cb1ff2e941a3f820facf02be2b53d6cca0906358975b89d58f621d7","binary_digest":"1deb5310c7e1b169ee599243f08be0303db179229be4359d35772c15d23b10bf","cpu":"0/Cortex-A725/0x00000000410fd871","vector_bytes":16,"cache_policy":"off","hardware_topology":"L1d=64K,L1i=64K,L2=512K private,L3=16MiB shared cpu0-19","trial_pair":"1-5","corpus":"ALL(12)","size_class":"512B","raw_bytes":982240,"output_ids":218240,"elapsed_ns":18852201,"parity":"pass","fallback_reason":null,"paired_median_ratio":1.22965905538918,"paired_95_ci":[1.064412291304454,1.287439063452355],"p99_ns":134400,"short_gate":"preliminary","replayed_bytes":0,"bytes_reclassified":81600,"repair_interval_bytes":118720,"scratch_bytes_high_water":1006556,"exclusions":[]}
{"record_type":"summary","schema":"8.2","revision":"70ca1b63c685f90953f038500a3e3617567c05a0561c09f03d6a20737bc49124","variant":"N3a","resolved_backend":"production-nfc_scan+nfc_pages+fused-qwen-scanner","ucd_digest":"bcb61c0db3d3fc2de5d72f7b011c9deb809d0f16b06a46179196603890aaebe6","fixture_digest":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42","manifest_digest":"133a282b2cb1ff2e941a3f820facf02be2b53d6cca0906358975b89d58f621d7","binary_digest":"1deb5310c7e1b169ee599243f08be0303db179229be4359d35772c15d23b10bf","cpu":"0/Cortex-A725/0x00000000410fd871","vector_bytes":16,"cache_policy":"off","hardware_topology":"L1d=64K,L1i=64K,L2=512K private,L3=16MiB shared cpu0-19","trial_pair":"1-5","corpus":"ALL(12)","size_class":"16-128B","raw_bytes":913600,"output_ids":209600,"elapsed_ns":21604301,"parity":"pass","fallback_reason":null,"paired_median_ratio":1.0073032698308777,"paired_95_ci":[0.9442019272308831,1.0175373075799607],"p99_ns":17800,"short_gate":"preliminary","replayed_bytes":248320,"bytes_reclassified":248320,"repair_interval_bytes":0,"scratch_bytes_high_water":1054318,"exclusions":[]}
{"record_type":"summary","schema":"8.2","revision":"70ca1b63c685f90953f038500a3e3617567c05a0561c09f03d6a20737bc49124","variant":"N3b","resolved_backend":"production-nfc_scan+nfc_pages+fused-qwen-scanner","ucd_digest":"bcb61c0db3d3fc2de5d72f7b011c9deb809d0f16b06a46179196603890aaebe6","fixture_digest":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42","manifest_digest":"133a282b2cb1ff2e941a3f820facf02be2b53d6cca0906358975b89d58f621d7","binary_digest":"1deb5310c7e1b169ee599243f08be0303db179229be4359d35772c15d23b10bf","cpu":"0/Cortex-A725/0x00000000410fd871","vector_bytes":16,"cache_policy":"off","hardware_topology":"L1d=64K,L1i=64K,L2=512K private,L3=16MiB shared cpu0-19","trial_pair":"1-5","corpus":"ALL(12)","size_class":"16-128B","raw_bytes":913600,"output_ids":209600,"elapsed_ns":19591600,"parity":"pass","fallback_reason":null,"paired_median_ratio":1.114620017455812,"paired_95_ci":[1.0194887213555883,1.1535957586071788],"p99_ns":14200,"short_gate":"preliminary","replayed_bytes":0,"bytes_reclassified":0,"repair_interval_bytes":50240,"scratch_bytes_high_water":1006556,"exclusions":[]}
```

### Second-pass decisions

- **N3a: reject.** No cell satisfies the predeclared G6 criteria; keep R.
- **N3b: experimental.** The 64 KiB aggregate is promising, but corpus guards fail there and at 512 B/short cells. The 512 B p99 regression is approximately 3.60× R. Do not enable by default.
- Any future N3b promotion requires a new final evaluation with at least 15 pairs, adequately powered short cells, every corpus and p99 guard, and the complete correctness/resource gates. Screening above 1.05× does not substitute for that evaluation.

---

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
