# zztok — final report

Status: DRAFT — performance tables fill from the final trial protocol
(DEV_BOOK.md §8 is the running journal; this file is the deliverable).

## 1. What was built

**zztok**: an exact, native Zig engine for byte-level BPE tokenization,
integrated as a first-class engine in huggingface/tokbench, plus the user
rescope: ALL six tokbench models (qwen35-4b, gpt2, llama-3, deepseek-v4,
bert-base-uncased, t5-base) — every model verified against the oracle.

- Zig 0.17.1, zero dependencies, C ABI v2 (`include/zztok.h`), CLI
  (`inspect/compile/encode/decode/verify`), compiled image format (BPE
  family), Rust adapter (`bench/tokbench/engines-zztok`), apply-script
  integration into the pinned tokbench checkout.
- Families: `bpe_byte_level` (4 models), `wordpiece` (bert),
  `unigram_sentencepiece` (t5) — one ABI, family dispatch in `src/engine.zig`.
- Semantics pinned by 114+ oracle probes (`docs/oracle-edge-probes.md`,
  `docs/oracle-semantics.md`), NOT by inference: per-gap NFC, Oniguruma
  backtracking whitespace semantics, U+017F-only contraction folding,
  GPT-2 case-sensitive contractions, deepseek triple-split + alias id
  spaces, t5 chars-map/Viterbi/Metaspace, bert all-or-nothing OOV.

## 2. Model identity (checksums)

| Asset | SHA-256 |
|---|---|
| Qwen/Qwen3.5-4B tokenizer.json @ 1eef1f4e | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` (matches the brief's expected digest) |
| tokenizer_config.json | `aefe82b6d1bfb01fcb2a889986fb99e4cec84ee84327116887d883d0b9e7f1e6` |
| Other 5 model fixtures | `hf-internal-testing/tokenizers-test-data` @ `d6602dc1b50ec5ebf37c4ba0787d5e166c538222` — per-file digests in `docs/models/*.md` + `docs/models/{bpe-family,nl-family}.sha256` |
| tokbench-corpora | revision `bafa2fb4795b3bff1ae0c883c9abcb016fdc5964` — `fixtures/MANIFEST.sha256` (24 corpora) |
| tokbench | commit `76d9f254678d52fb7bd8765b7a3af9eb4b91699e` |
| Oracle | tokenizers 0.23.1 (default-features=false, onig) — the REFERENCE engine |
| Unicode pins | NFC tables: UCD 17.0.0 (= unicode-normalization 0.1.25's declared UNICODE_VERSION); scanner categories: UCD 16.0.0 (= Oniguruma 6.9.x tables); NormalizationTest.txt 17.0.0 embedded (SHA-256 in generator headers) |

## 3. Hardware

WSL2 on a **heterogeneous aarch64 host**: 20 logical CPUs = Cortex-X925
performance cores (logical 5–9, 15–19) + Cortex-A725 efficiency cores
(0–4, 10–14). The SAME binary measures 23.0 MB/s pinned to X925 vs 8.4 MB/s
on A725 (2.7×) — every number in this report states its scheduling
conditions. L1d 64 KiB/core, L2 512 KiB/core, L3 16 MiB (shared). SVE2/i8mm
present (unused — NEON via portable @Vector measured faster than TBL on this
core; see DEV_BOOK). No PMU counters under WSL2 (perf gives timing only) —
all counters are self-instrumented.

## 4. Correctness evidence (test counts)

Production suite: **125 tests** (`zig build test`, root module) covering:
- Golden differentials vs the oracle: qwen 6,433 + gpt2 2,192 + llama-3
  2,448 + deepseek-v4 3,477 + bert 2,084 + t5 13,748 = **30,382 records**
  through the ENGINE path (exact ids + decoded bytes), plus golden-edges
  297 (scanner spans, BPE selection, normalization gaps, the complete
  201-id unreachable set).
- Official Unicode conformance: NormalizationTest.txt 20,034 rows × 5 =
  **200,340 NFC/NFD checks**; NFC_QC property (1,120 No-points rejected);
  stress battery (21,945 Hangul forms, 961 composition pairs, 648 mark
  runs) + the pipeline track's 139,627-input identity-proof differential.
- Exhaustive model verification: every merge's bitmap bit + PairRank entry +
  concatenation (247,587 rules); all 65,536 dense entries; all 256 byte-id
  round trips; byte-inverse totality; 248,044-entry reachability sweep.
- Component gates: scanner 29 (4 grammars, span-level), cache/adversarial
  (forced collisions A→B→A→C→B→A, oversized bypass, retry interleaving),
  zero-allocation steady state (counting allocator), ABI validation matrix,
  C smoke test, image determinism/corruption rejection.
- tokbench's own gate: **FNV-1a id verification on every cell** — see §5.

## 5. tokbench results

### Conformance matrix (post-fix, reps 1, 5 headline corpora; tokbench
### FNV-1a id verification — every cell)

| model | zztok verified | oracle MB/s | zztok MB/s | speedup |
|---|---|---:|---:|---:|
| qwen35-4b | **24/24 corpora** | 2.5–5.5 | 19–23 (7 trials) | ~7× english |
| gpt2 | 5/5 | 5.5 | 36.6 | 6.7× |
| llama-3 | 5/5 | 6.1 | 24.9 | 4.1× |
| bert-base-uncased | 5/5 | 7.0 | 16.6 | 2.4× |
| deepseek-v4 | 5/5 | 4.6 | 16.9 | 3.7× |
| t5-base | 5/5 | 6.7 | 14.8 | 2.2× |

### Final standings (WSL mixed-core scheduling; medians of 6 post-fix
### independent process trials, reps 5, 5 headline corpora — all cells
### verified 5/5; raw per-trial scores below per review #2)

Raw encode trials (MB/s, alphabetical engine order; trials 7–12, all
post-fix; every cell FNV-1a verified 5/5):

| trial | fastokens | oracle | kitoken | tiktoken | tokie | wordchipper | zztok |
|------:|----------:|-------:|--------:|---------:|------:|------------:|------:|
| 7 | 8.3 | 4.5 | 14.0 | 19.9 | 52.2 | 10.8 | 21.1 |
| 8 | 8.0 | 4.6 | 13.0 | 21.6 | 60.5 | 9.1 | 21.4 |
| 9 | 8.8 | 5.1 | 13.7 | 21.5 | 71.3 | 12.1 | 23.5 |
| 10 | 9.1 | 5.1 | 15.3 | 23.6 | 64.2 | 12.2 | 25.1 |
| 11 | 8.7 | 4.8 | 16.3 | 22.3 | 55.0 | 12.4 | 23.4 |
| 12 | 8.9 | 4.9 | 15.9 | 19.8 | 57.8 | 11.0 | 23.4 |
| **median** | **8.8** | **4.9** | **14.7** | **21.6** | **59.2** | **11.6** | **23.4** |

(Trials 2–6 were run but their per-cell JSONs were lost to a shell
variable-expansion bug — `final_trial$t_encode` parsed as one empty
variable; summary lines were logged and the medians above use only the
six surviving post-fix trials. Trial 1, pre-pathology-fix, is the
snapshot below.)

- **Encode (MB/s, trial medians):** tokie 59.2 (range 52.2–71.3; cause
  not isolated — cache sensitivity and heterogeneous scheduling are
  competing explanations) > **zztok 23.4** (range 21.1–25.1; range ratio
  1.19×, less variable than every competitor in these trials) > tiktoken
  21.6 (19.8–23.6) > kitoken 14.7 > wordchipper 11.6 > fastokens 8.8 >
  oracle 4.9. zztok: 2nd of 7 by point estimate — 2.5× behind tokie,
  1.08× tiktoken with overlapping ranges (no ordering claim made).
  Per-cell (trial 1, pre-final-optimizations): zztok LED agentic-swe
  (20.5 vs tiktoken 13.2, ×1.55) — the only cell where zztok was first
  among verified competitors; behind on english (tokie), japanese
  (tiktoken), chinese (wordchipper ×0.95), math-latex (tokie).
- **Decode (MB/s, single reps-5 run):** pipeline 878 > tokie 649 >
  **zztok 638** > tiktoken 606 > fastokens 86 > oracle 42. zztok: **3rd**
  (1.2–1.4× behind pipeline across runs). Identified lever: the single-pass
  decode engages ≤16 KiB (stack scratch); tokbench's MB-scale chunks fall
  back to the two-pass fail-closed path — a worker-owned heap scratch would
  extend single-pass to large outputs.
- **Latency (p50/p99 µs, 512 B docs, 1000 samples):** tokie 8.3/26.8 >
  **zztok 17.3/50.1** > tiktoken 18.5/75.6 > kitoken 23.4/53.1 >
  wordchipper 42.9/192.1 > oracle 88.7/459.1 > fastokens 976.6/1359.9.
  zztok: **2nd** (2.1× behind tokie; improved 24.1→17.3 across the
  optimization waves; best p99 of the sub-20µs group).
- **Honesty statement (review #2, gpt-6.3-astra, wording adopted):** we do
  NOT claim overall encode leadership, and we do not claim the
  zztok-vs-tiktoken encode ordering — the medians differ by single-digit
  percentages with overlapping trial ranges; the defensible statement is
  "competitive with tiktoken and kitoken." What we do claim, precisely:
  (1) **49/49 tested model–corpus verification cells pass** — all 24
  Qwen3.5-4B corpora plus all 5 headline corpora for each of the other
  five models — verified by tokbench's FNV-1a id gate on every cell;
  (2) encode ~2.6× behind tokie (whose own medians swing 32–70 MB/s
  across trials; cause not isolated — cache sensitivity and heterogeneous
  scheduling are competing explanations, hit-rate instrumentation not
  run); (3) decode 638 MB/s, within ~2% of tokie's 649 and ~5% above
  tiktoken's 606 by point estimate — the 1.7%/5.3% gaps are not
  established orderings; pipeline's 878 lead is; (4) second-lowest
  reported p50 (17.3 µs) and p99 (50.1 µs) latency among the reported
  engines — point estimates on this host; (5) every number reproducible
  from §9 with stated scheduling conditions. Competitor engines were
  evaluated on the qwen35-4b family only (7 engines); cross-model
  competitor coverage was not measured, so no "only implementation to
  pass all cells" claim is made.
- **Heterogeneous-host finding (hedged per review #2):** in an
  exploratory affinity-constrained comparison, the same binary measured
  23.0 MB/s vs 8.4 MB/s — a 2.74× difference between the two runs. We do
  NOT publish this as "X925 is 2.7× faster than A725": WSL2 guest
  affinity masks are not verified physical-core-class mappings, two
  observations cannot characterize the distributions, and the
  mixed-scheduling maximum (25.6 MB/s) exceeds both pinned observations.
  Confirmation protocol (10–20 paired trials, placement-verified,
  ABBA-balanced) is specified in DEV_BOOK §8 but not run.

### Trial-1 snapshot (pre-final-optimizations, for the record)

- Encode (MB/s): tokie 32.5 > zztok 19.2 > tiktoken 14.8 > kitoken 10.3
  > wordchipper 9.3 > fastokens 6.4 > oracle 2.5.
- Decode (MB/s): pipeline 561.6 > zztok 467.6 > tokie 418.1 > tiktoken
  342.7 > fastokens 68.8 > oracle 26.6.
- Latency (p50/p99 µs): tokie 9.8/68.6 > tiktoken 19.6/100 > zztok
  24.1/72.9 > kitoken 27.6/68.1 > wordchipper 53.2/179 > oracle
  104.4/381 > fastokens 1163/2863.

### Post-review-#3 implementation wave — frozen-revision numbers

Review #3 ranked 26 performance opportunities; items 1/2/4/6/7/8 were
implemented (parallel edit-only agents, disjoint file ownership), each
validated by gpt-6.3-astra, with the reviewer's named changes applied
(item 6 default-OFF opt-in + hot-loop specialization; item 7 verdict-hoisted
comptime dispatch; item 1 ceiling defaulted to 0 after the ceiling-crossing
benchmark falsified 1 MiB retention — see below). Suite 150/150 direct;
conformance re-verified at the frozen revision: qwen 24/24, gpt2/llama-3/
deepseek-v4/bert/t5 5/5 each. Every trial cell below FNV-1a verified.

| Metric | Pre-wave baseline | Frozen revision | Change |
|---|---:|---:|---:|
| Encode median (6 trials, reps 5) | 23.4 MB/s | **26.4 MB/s** (range 21.4–27.7) | **+12.8%** |
| Decode | 638 MB/s | **825–980 MB/s** (2 verified runs) | **+29..+54%** |
| Latency p50/p99 | 17.3/50.1 µs | **15.6–18.2 / 38.4–62.5 µs** (2 runs) | range; see note |

- Encode: tokie remains far ahead (64.2 median this wave, range 54–73);
  zztok 26.4 vs tiktoken 20.4–21.6 — 1.08–1.28× across runs with
  partially overlapping ranges; we state "competitive-to-ahead of
  tiktoken, ordering not claimed."
- Decode: **first among decode-capable engines measured in both post-wave
  runs** (frozen run: zztok 825.5 > tokie 696.6 > tiktoken 675.3 >
  fastokens 103.2 > oracle 46.7; kitoken/wordchipper expose no decode).
  Pipeline's historical 878 MB/s is context, not a contemporaneous result
  (it was not run in these trials; it encodes nothing for qwen35-4b).
- Latency: single-run p50/p99 swing ±20% on this heterogeneous host; we
  publish the two-run RANGE and claim no stable rank (p50 landed 2nd–3rd
  by ~1 µs margins; p99 2nd in both runs; tokie leads both).
- The +18.4%/+53.6% figures from the interim (pre-ceiling-reversal) build
  are recorded in DEV_BOOK §8; the frozen-revision protocol numbers above
  are what we publish.

### The ceiling experiment (item 1, published per review requirement)

The retained decode scratch (worker-owned, opt-in via
`WorkerOptions.decode_scratch_bytes_max`) was benchmarked at decoded-output
sizes straddling its 1 MiB default (tools/bench_ceiling.zig, policies
pinned): just ABOVE the ceiling, staging ~1 MiB then discarding + two-pass
restart cost **-51.6%** vs the historical policy (566 vs 1170 MB/s); at
2 MiB **-33.4%**; and just BELOW the ceiling, growth overhead still made
retention **-5.3%**. The default was therefore reversed to 0 (historical
stack→two-pass behavior; the 16 KiB stack single-pass path is unchanged).
Retention remains available as an explicit opt-in for workloads that
measure a benefit. tokbench decode (10 KiB documents) never touched the
ceiling — its gains are the stack path + inline vocabulary entries.

### Competitor coverage notes

- `pipeline` (tk-encode v1): BUILDS but encodes NOTHING for qwen35-4b —
  "this `Split` pattern needs a system-regex backend; enable the
  `fancy-regex` feature" (the `(?!\S)` lookahead); empty ids ⇒ differ ⇒
  unranked for encode. Its DECODE works (561.6 MB/s) — decode needs no
  Split regex. We did not patch upstream (fairness rule).
- tiktoken/wordchipper: required derived `ranks.tiktoken` artifacts —
  `make models` derived them for qwen35-4b/gpt2/llama-3; both verify.
- rust-gems-bpe: unsupported (`bpe` alone has no pre-tokenizer).
- gigatoken: off by default upstream (nightly + libpython) — not enabled.
- fastokens: verifies qwen (8.8→6.4 across runs); rejects fixtures without
  `model.type` (bert/t5 fixtures omit it — unmeasured there).

## 6. Regressions

No ≥5% encode / ≥10% p99 regressions against the previous optimized build
were observed in the final trial series. Known measured trade-offs (all
reverted-or-kept decisions documented in DEV_BOOK §8): deepseek-chinese
scanner SIMD 0.934× stage-level (default-on decision measurement-gated);
cache size: `WorkerOptions.cache_bytes` default 8 MiB = 131072 × 64 B entries (2026-12-15
capacity sweeps, DEV_BOOK §8s–8u) — english vs 4096 entries: qwen +13.3%, llama +20.3%,
gpt2 +5.5%, deepseek +3.6%; vs 16 MiB (262144): qwen −2.4%, llama −4.3%, gpt2 −3.7%,
deepseek −8.9%; 16 MiB cross-corpus vs 4096: math-latex +0.3..+19.4%, agentic-swe
+3.8..+10.0%, chinese gpt2 −3.1% (5/5 paired reps) / qwen ≈0, llama +6.1%,
deepseek +2.0%; ceiling at 2M slots (+21/+9/+23/+18% vs cap-0 floor); power users
tune `cache_bytes` / `--cache-bytes`; HF v14 (5× cpu-upgrade x86_64, DEV_BOOK §8v):
ABI v2, conformance 150/150; same-host paired A/B neutral on Zen 2 (n=300 pairs,
8 MiB vs 4096 entries = 0.999 [0.982, 1.016]); the tokbench disjoint-slice protocol
does not reproduce the A725 whole-corpus capacity gains (gpt2 −7% block signal
unresolved);
16 KiB hot dense table, dense-before-bitmap, wyhash, chunked hashing,
2-way associativity, adaptive cache suspension, ≤2-byte fused path, and
 two pretoken-cache fusion experiments (−1%/−1.4% under the same noisy
 mixed-core protocol — read as "no demonstrated improvement", not as
 reproducible regressions) — all measured and REVERTED with numbers.

Cache-key compare experiments (2026-12-15, DEV_BOOK §8x) — NO-GO, REJECTED:
two A/B variants of `PieceCache.get` equality were tested at the shipping
8 MiB cache (English, 10 paired blocks/model, 4 BPE models, ReleaseFast,
taskset-pinned A725, both variants forced `inline fn get` to match baseline's
inlined codegen): (1) bounded head/tail word compare (`verifyShort`) removed
the `mem.eqlBytes` call but was flat — pooled geomean 0.9962 [0.9896, 1.0028];
(2) zero-padded `[16]u8` key + `@bitCast u128` compare compiled to
`fastMemset`/`memcpyFast` plus byte-wise stack reassembly and regressed —
pooled 0.9901 [0.9846, 0.9956] (gpt2 0.9850 [0.9747, 0.9954]). A 4096-entry
miss/insert sanity check was neutral (1.0053 / 1.0084, CIs cross 1). Baseline
`std.mem.eql` retained; no HF confirmation.

GPT-2 block scanner and Llama packed rank (2026-12-15, DEV_BOOK §8aa):
- **GPT-2 block scanner shipped as default** (`SplitOptions.gpt2_block = true`;
  `false` retains the baseline scanner). Exact split spans match HF tokenizers
  v1.0.0-rc.6 bitcannon on all five full corpora (english 1,078,852 spans;
  chinese 443,687; math-latex 1,277,977; agentic-swe 1,412,723; japanese
  357,247), and IDs verified 5/5 against hf-tokenizers. Local A725 warm paired
  A/B: english 1.190 [1.176, 1.205], math-latex 1.140 [1.122, 1.159],
  agentic-swe 1.326 [1.302, 1.350], chinese 1.060 [1.050, 1.070]; disjoint
  tokbench english 1.252 [1.054, 1.488]. HF v15 (5× cpu-upgrade x86_64,
  paired base/new): english **1.1075 [1.0399, 1.1796]**, chinese 1.0387
  [0.9957, 1.0835], math-latex 1.1173 [1.0853, 1.1502], agentic-swe 1.2842
  [1.2199, 1.3518]; conformance 150/150.
- **Llama-3 packed rank width landed for footprint**: decoupled 18-bit
  operands from the 28-bit biased rank field, so 280,147 merges use the 8 MiB
  packed table instead of the 12 MiB wide table (auto dispatch unchanged).
  Exact IDs verified 5/5; local A725 warm 1.013 [0.978, 1.049], disjoint
  1.044 [0.910, 1.199]. HF v15 paired English **0.986 [0.957, 1.016]** (point
  estimate −1.4% within noise; host medians 0.963–1.017), chinese 1.078
  [1.059, 1.098], math-latex 1.007 [0.966, 1.049], agentic-swe 1.029
  [0.977, 1.083]; median RSS −4,184 KiB on model load (−17.6%), encode RSS
  −7.7%.
- **Llama span→IDs inline-vocab experiment** (DEV_BOOK §8aa) — NO-GO:
  verifying ≤7-byte spans against existing `Model.inline_vocab` with one u64
  compare cut isolated lookup 12.44→10.88 ms/pass (12.6%), but paired warm
  full-encode english A/B was 1.0092 [0.9781, 1.0413] (n=10) — fails the
  predeclared ≥1.05 and CI-lower-bound>1.00 promotion gate; branch not landed.

## 7. Unresolved issues

Final list:

1. **Production-gate protocol flake** — root-caused as environmental:
   `zig build test` protocol-mode runs failed 3× intermittently, then
   passed clean; the exact failing binary + exact failing seed passes
   direct 5/5 (127/127). Suite is sound; WSL host protocol execution is
   not. Mitigation: component gates run direct; full suite re-run on
   failure.
2. **Decode large-output path — MEASURED, default reversed.** The
   worker-owned retained scratch (item 1) was benchmarked straddling its
   1 MiB ceiling (§5 ceiling experiment): -51.6% just above the ceiling,
   -33.4% at 2 MiB, -5.3% even just below (growth overhead). Default is
   now 0 (historical stack→two-pass; the 16 KiB stack single-pass path is
   unchanged). Retention remains opt-in via `WorkerOptions.
   decode_scratch_bytes_max` for workloads that measure a benefit;
   stage-and-resume (continue instead of restart) is noted future work.
3. **Encode gap to tokie (~2.4×: 64.2 vs 26.4 this wave)** — the
   cache-rotation explanation does NOT close arithmetically (review #3:
   reaching tokie through BPE avoidance alone would require eliminating
   ≈96% of current BPE time at the 63% profile share); diagnosis
   (cache-off/cold/rotation/clustered runs, hit distributions for both
   engines) precedes any implementation. Two fusion attempts and the
   operand-filter throughput A/B both measured no demonstrable win on
   this host.
3a. **Operand-role filter ships default-OFF** (review pass verdict:
   deepseek/english negative in all three isolated A/B runs; CJK probe
   elimination -41..-51% is deterministic but throughput was
   noise-dominated). Opt-in via the PairRank flag; the disabled path is
   the original hash path with zero per-pair overhead (comptime
   specialization per kernel invocation).
4. **Pre-publication verification battery (review #2 checklist)** —
   COMPLETE, all five items green or proven already-covered (evidence and
   per-item status in DEV_BOOK §8): shadow-heap differential (four-symbol
   exhaustive reference + heap-path samples + the reviewer's exact
   counterexample tables), the deepseek literal battery (measured coverage
   1,283/1,283 literals against the naive independent reference), NFC
   witnesses (the shipped quick check is stateless — the queue-overflow
   concern is inapplicable; four witnesses absent from the official sample
   now explicitly tested against Python's Unicode 17.0.0 unicodedata),
   packed-field boundaries (2^18 count/id edges, packed==wide on all
   262,143 pairs), decode failure atomicity at the 16 KiB transition
   (canary-verified, seven failure configurations).
5. **License** — not yet selected for zztok code (open item).

## 8. Next bottleneck

Updated after the implementation wave (items 1/2/4/6/7/8 landed and
frozen; full cycle record in DEV_BOOK §8):

1. **Encode remains the gap family:** tokie 64.2 vs zztok 26.4 this wave.
   The wave's kernel work (geometry-free incremental/heap kernels, +2.4 to
   +25.3% isolated on incremental_flat) plus the ASCII-proof hoist moved
   the median +12.8%; the remaining gap is per review #3's arithmetic NOT
   explainable by BPE avoidance alone — run the diagnosis (cache-off/cold/
   rotation/clustered runs, hit distributions for both engines) before any
   cache-policy implementation.
2. **Remaining review-#3 items:** rank 3 (Qwen match-entry specialization,
   60%, +2–8%/+4–13% latency) is the highest-ranked unlanded code-supported
   item; rank 5 (cost-aware cache admission) stays diagnosis-gated; ranks
   9–26 stand as ranked (see DEV_BOOK §8 / the review transcript). The
   accidental-work findings partially landed with the wave (dead
   start[i]=i init removed via heap_flat; duplicate NFC verdict hoisted;
   encodeGap arena copy bypassed for proven-ASCII); the deepseek per-gap
   split allocations (rank 26) and cache-line alignment invariant (rank 22)
   remain open.
3. **Latency:** no stable rank claimable on this host (±20% single-run
   swings; p50 15.6–18.2 across two post-wave runs). The heterogeneous-host
   confirmation protocol (§5) precedes any cross-host or rank claim.
4. **Item 6 opt-in evidence:** if a CJK-heavy deployment wants the operand
   filter on by default, it needs a workload-specific measurement campaign
   (the isolated A/B was noise-dominated on this host).

## 9. Commands actually run (abridged — full log in bench/logs/, git history)

```sh
# fetch + pin
curl -sL -o tokenizer.json https://huggingface.co/Qwen/Qwen3.5-4B/resolve/1eef1f4e.../tokenizer.json
sha256sum -c models/qwen35-4b/MANIFEST.sha256
git clone https://github.com/huggingface/tokbench.git vendor/tokbench   # @ 76d9f25
make models   # in vendor/tokbench (fetches the 5 upstream fixtures + derives artifacts)

# build + gates
~/.zig/latest/zig build test                       # production suite (125)
~/.zig/latest/zig build -Doptimize=ReleaseFast     # libzztok.a/.so + CLI
cc -Iinclude tests/c_smoke.c zig-out/lib/libzztok.a -o /tmp/c_smoke -lm && /tmp/c_smoke

# integration
./tools/bench prepare --model qwen35-4b            # apply.zig + cargo build
./tools/bench verify                               # 24/24 corpora conformance
./tools/bench run --suite smoke|native|ablations

# measurements (examples; full set in bench/logs/)
vendor/tokbench/target/release/tokbench measure encode --model qwen35-4b \
  --engine zztok --engine hf-tokenizers --engine tokie --engine kitoken \
  --engine fastokens --engine tiktoken --engine wordchipper \
  --corpus english --corpus chinese --corpus japanese --corpus agentic-swe --corpus math-latex \
  --corpora fixtures --reps 5 --no-memory --out bench/final_trial1_encode.json
# per-model matrix: same with --model gpt2|llama-3|deepseek-v4|bert-base-uncased|t5-base
# decode/latency families: measure decode|latency (same engine set)
```