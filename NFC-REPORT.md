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
