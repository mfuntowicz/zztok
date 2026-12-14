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

## Results

The battery has not been evaluated at the time of this predeclaration. Result tables and per-variant decisions will be appended without changing the gates above.
