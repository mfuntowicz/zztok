# zztok — final report

Status: DRAFT — performance tables fill from the final trial protocol
(DEV_BOOK.md §8 is the running journal; this file is the deliverable).

## 1. What was built

**zztok**: an exact, native Zig engine for byte-level BPE tokenization,
integrated as a first-class engine in huggingface/tokbench, plus the user
rescope: ALL six tokbench models (qwen35-4b, gpt2, llama-3, deepseek-v4,
bert-base-uncased, t5-base) — every model verified against the oracle.

- Zig 0.17.1, zero dependencies, C ABI v1 (`include/zztok.h`), CLI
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

### Final standings (WSL mixed-core scheduling; medians of 7 independent
### process trials, reps 5, 5 headline corpora — all cells verified 5/5)

- **Encode (MB/s, trial medians):** tokie 58.5 (variance 32–70, cache-
  driven) > **zztok 22.8** (stable 19.3–26.8, ±15%) > tiktoken 21.0 >
  kitoken 14.1 > wordchipper 10.8 > fastokens 8.3 > oracle 4.8.
  zztok: **2nd of 7**, 1.09× tiktoken, 2.6× behind tokie. Per-cell (trial
  1, pre-final-optimizations): zztok LED agentic-swe (20.5 vs tiktoken
  13.2, ×1.55) — the only cell where zztok was first among verified
  competitors; behind on english (tokie), japanese (tiktoken), chinese
  (wordchipper ×0.95), math-latex (tokie).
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
- **Honesty statement:** we do NOT claim overall encode leadership. The
  claims we do make: (1) full conformance — every model, every cell,
  verified by tokbench's id gate; (2) 2nd place encode/latency, 3rd decode
  among verified engines under identical conditions; (3) every number
  reproducible from the commands in §9 with stated scheduling conditions;
  (4) the heterogeneous-host finding (X925 vs A725 = 2.7× on the same
  binary) with pinned-cluster evidence.

### Trial-1 snapshot (pre-final-optimizations, for the record)

- Encode (MB/s): tokie 32.5 > zztok 19.2 > tiktoken 14.8 > kitoken 10.3
  > wordchipper 9.3 > fastokens 6.4 > oracle 2.5.
- Decode (MB/s): pipeline 561.6 > zztok 467.6 > tokie 418.1 > tiktoken
  342.7 > fastokens 68.8 > oracle 26.6.
- Latency (p50/p99 µs): tokie 9.8/68.6 > tiktoken 19.6/100 > zztok
  24.1/72.9 > kitoken 27.6/68.1 > wordchipper 53.2/179 > oracle
  104.4/381 > fastokens 1163/2863.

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

(PENDING — vs the previous optimized build per the ≥5%/≥10% p99 rule.)

Known measured trade-offs (all reverted-or-kept decisions documented in
DEV_BOOK §8): deepseek-chinese scanner SIMD 0.934× stage-level (default-on
decision measurement-gated); cache capacity >4096 LOSES on chinese
(−3.4..−4.4%) — default stays 4096; 16 KiB hot dense table, dense-before-
bitmap, wyhash, chunked hashing, 2-way associativity, adaptive cache
suspension, ≤2-byte fused path — all measured and REVERTED with numbers.

## 7. Unresolved issues

(PENDING — final list; known open items at draft time: production-gate
flake root-caused as build-protocol contention (same binary+seed passes
direct 2/2 — re-gate in the final pass); deepseek/t5 performance fixes in
flight; decode single-pass optimization in flight.)

## 8. Next bottleneck

(PENDING — final analysis; at draft time: encode is BPE-dominated on
qwen (63% of X925-pinned time) with tokie 1.7× ahead; latency is
per-pretoken-cost-dominated with tokie 2.45× ahead; the honest levers are
the miss-path kernel and per-pretoken setup, both measured-reverted rounds
away from a proven win.)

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