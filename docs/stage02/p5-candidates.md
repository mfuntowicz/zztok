# Stage 02 P5 measured candidate shortlist

## Scope and host

- Model: `models/qwen35-4b/tokenizer.json`, pinned SHA-256
  `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`.
- Host: Cortex-A725, aarch64, 20 cores, SVE2 selected by the production dispatcher,
  WSL2. These are **A725 secondary-host measurements**, not GB10 Cortex-X925 results.
- Toolchain: Zig 0.17.1 at `~/.zig/latest/zig`; `ReleaseFast`; scalar Worker backend,
  piece cache disabled (`cache=0`). The SIMD scanner still selects the host SVE2 tier.
- Primary corpus: `fixtures/english.txt`, 5,247,644 bytes, 1,182,251 ids.
  Secondary corpus: `fixtures/chinese.txt`, 5,245,713 bytes, 1,215,702 ids.
- Every reported run is the median of five runs. `tools/stage02_profile.zig` verifies
  that its reserved-output pre-token reconstruction and scanner reproduce the full
  production output/ranges before timing. The pair/heap counters are deterministic
  diagnostic passes outside the timed regions.

The two largest **coarse stages** on primary English are the pre-token loop (64.73%)
and scanner/split (28.06%). Within the pre-token loop, the two largest **eligible P5
kernel costs** are the ranked-BPE sparse-pair path and the scanner's per-chunk runtime
classifier dispatch. The direct vocabulary/emission pass is also measured below; it is
not silently omitted or mislabeled as BPE.

## Reproduction commands

The current `src/simd/dispatch.zig` references separately compiled tier objects, so the
old bare `zig run` line no longer links by itself. No build file or existing benchmark
was changed. Build the four objects once from the repository root:

```sh
ZIG=$HOME/.zig/latest/zig
$ZIG build-obj src/simd/tier_scalar.zig -OReleaseFast -mcpu=baseline \
  -femit-bin=/tmp/stage02-tier-scalar.o
$ZIG build-obj src/simd/tier_neon.zig -OReleaseFast -mcpu=baseline+neon \
  -femit-bin=/tmp/stage02-tier-neon.o
$ZIG build-obj src/simd/tier_sve.zig -OReleaseFast -mcpu=baseline+sve \
  -femit-bin=/tmp/stage02-tier-sve.o
$ZIG build-obj src/simd/tier_sve2.zig -OReleaseFast -mcpu=baseline+sve+sve2 \
  -femit-bin=/tmp/stage02-tier-sve2.o
OBJS='/tmp/stage02-tier-scalar.o /tmp/stage02-tier-neon.o /tmp/stage02-tier-sve.o /tmp/stage02-tier-sve2.o'
```

Coarse production stages (the `zig run` equivalent was used for the recorded runs):

```sh
$ZIG build-exe -OReleaseFast --dep zztok -Mroot=tools/bench_pipeline.zig \
  -Mzztok=src/root.zig $OBJS -femit-bin=/tmp/stage02-bench
/tmp/stage02-bench --runs 5 --fine --corpus english
/tmp/stage02-bench --runs 5 --fine --corpus chinese
```

Low-overhead, whole-pass pre-token attribution (one clock pair per pass, not per piece):

```sh
$ZIG build-exe -OReleaseFast --dep zztok -Mroot=tools/stage02_profile.zig \
  -Mzztok=src/root.zig $OBJS -femit-bin=/tmp/stage02-profile
/tmp/stage02-profile --runs 5 --corpus fixtures/english.txt
/tmp/stage02-profile --runs 5 --corpus fixtures/chinese.txt
```

Alternate-model spot checks:

```sh
for model in llama-3 gpt2 deepseek-v4; do
  /tmp/stage02-bench --model vendor/tokbench/data/models/$model/tokenizer.json \
    --runs 5 --corpus english
  /tmp/stage02-profile --model vendor/tokbench/data/models/$model/tokenizer.json \
    --runs 5 --corpus fixtures/english.txt
done
```

Software-clock sampling used only to identify hot symbols (hardware PMU sampling was
not available at `perf_event_paranoid=2`):

```sh
perf record -o /tmp/stage02-qwen35-english.perf.data -e cpu-clock -F 999 -- \
  /tmp/stage02-bench --runs 15 --corpus english
perf report -i /tmp/stage02-qwen35-english.perf.data --stdio --no-children \
  --sort=sym --percent-limit=0.20
```

## Measured stage distribution

### Coarse production path (`bench_pipeline`)

Percentages are each stage's median divided by the median instrumented total. NFC
`verdict` is the identity/attention scan; neither corpus needed the full NFC rewrite,
so `normalize` is zero rather than an unmeasured stage.

| Stage | English ms | English % | Chinese ms | Chinese % |
|---|---:|---:|---:|---:|
| UTF-8 validation / ASCII proof | 3.442 | 5.25 | 3.899 | 1.34 |
| Added-token scan | 0.241 | 0.37 | 0.183 | 0.06 |
| NFC verdict / identity | 1.020 | 1.56 | 42.765 | 14.67 |
| NFC full normalize | 0.000 | 0.00 | 0.000 | 0.00 |
| Scanner / split | 18.386 | **28.06** | 26.938 | **9.24** |
| Pre-token loop (vocabulary + BPE + id emission) | 42.410 | **64.73** | 217.591 | **74.64** |
| Final output copy | 0.190 | 0.29 | 0.197 | 0.07 |
| Instrumented total | 65.516 | 100.00 | 291.518 | 100.00 |

English end-to-end median was 79.512 MB/s; Chinese was 18.435 MB/s. English produced
1,087,271 splits and Chinese 330,597. Added-token count was zero for both.

### Low-overhead pre-token attribution (`stage02_profile`)

The `vocabulary` pass performs exactly the production one-byte bypass, exact
`BytesToId.get` probe, certified-ID test, and direct output append. It still probes
pieces that subsequently miss certification. The `bpe` pass replays only those misses
through the production reserved-output `adaptive_tiny` kernel, including its own final
ID writes. `pre_tokens` is the combined reconstruction. Separate passes are attribution
measurements, **not additive wall-time accounting**: cache/icache layout and the extra
traversal leave a measured residual, so the coarse table remains the stage total.

The current helper was run twice. Ranges below are the two observed median percentages,
not estimates. Milliseconds are from the latest run; the earlier English/Chinese BPE
medians were 12.856/189.325 ms (20.66%/66.14%), respectively.

| Isolated pass | English ms | English % of full (two runs) | Chinese ms | Chinese % of full (two runs) |
|---|---:|---:|---:|---:|
| Full production encode | 63.551 | 100.00 | 312.275 | 100.00 |
| Scanner only | 18.218 | 28.67–28.75 | 24.667 | 7.90–8.42 |
| Combined pre-token reconstruction | 37.661 | 55.69–59.26 | 250.984 | 71.65–80.37 |
| Vocabulary probes + direct emission | 15.883 | 24.18–24.99 | 9.469 | 3.03–3.10 |
| Production-miss BPE, pair lookup/merge/heap/emit | 13.974 | **20.66–21.99** | 212.051 | **66.14–67.91** |
| Final output copy only | 0.210 | 0.33–0.34 | 0.359 | 0.11–0.14 |

The benchmark's `--fine` mode is not used for these percentages: its measured clock
cost was 128.4–134.4 ns, while English `id_emit` averaged 143.4 ns/call. Its 144.864 ms
English `id_emit` line is therefore clock-dominated. The outer-clock helper avoids that
artifact.

### Pair and heap counters

These counters cover only production vocabulary/certification misses, matching the
isolated BPE pass.

| Counter | English | Chinese |
|---|---:|---:|
| BPE pre-tokens | 77,113 | 206,332 |
| Merge iterations | 361,592 | 3,899,280 |
| Pair candidates / minimum-rank scans | 1,964,879 | 7,055,029 |
| Dense hits / misses | 428,972 / 7,653 | 1,718,614 / 3,004,496 |
| Sparse hash hits / misses | 341,937 / 174,081 | 2,398,085 / 4,614,104 |
| **Total sparse rank calls** | **516,018** | **7,012,189** |
| Sparse hit probes / miss probes | 368,134 / 400,267 | 3,024,293 / 10,511,181 |
| Mean sparse probes per rank call | 1.489 | 1.930 |
| Heap pushes / pops | 19,771 / 19,771 | 3,537,871 / 3,537,871 |
| Stale heap pops | 10,148 | 180,003 |

In the 15-run whole-pipeline software sample, `PairRank.rankUnfiltered` was the largest
single symbol at **19.45% of all process samples**. That figure includes model loading,
verification, and diagnostics and is deliberately not presented as an encode-stage
percentage. Other relevant self-sample shares were `incrementalFlatCore` 9.70%,
`splitWithGrammarOptions` 8.15%, the SVE2 classifier 5.26%, `asciiRunEnd` 3.98%, and
`classifyAsciiRun` 2.65%. The stage percentages above, rather than these process-wide
sample shares, size the candidates.

## P5 shortlist (two candidates, one axis each)

| Candidate | Exact substitution point | Compile-time choice exposed | Branch/load expected to disappear | New call or code-size cost | Measured basis |
|---|---|---|---|---|---|
| **P5-1: ranked-BPE sparse pair probe, packed-18 pinned layout** | `src/model/index.zig:270`, `PairRank.rankUnfiltered`, entering `rankImpl` at line 289; called by `src/encode/bpe.zig:1811`, `lookupHashRank`. | A single `PairLookupLayout.packed_18_qwen_524288` instantiation: `id_bits=18`, `rank_shift=36`, `capacity=524,288`, `mask=524,287`. Worker/model prep must prove `packed_layout=true`, 247,587 merges, and all model IDs/ranks fit 18 bits. Keep the existing generic probe as fallback. | The per-call `self.packed_layout` test and wide-layout path; the two runtime ID-width rejection branches after the worker precondition; hot `self.mask` loads in initial-slot calculation, probe limit, and probe advance. The hash, exact packed-key comparison, and necessary probe-memory loads remain. | One additional specialized probe/core instantiation plus generic fallback. An outer switch is allowed once per BPE pre-token (77,113 English / 206,332 Chinese), never an indirect call per sparse pair. Pinning capacity emits a qwen-specific constant and must not be replicated gratuitously for every model. | BPE is 20.66–21.99% English and 66.14–67.91% Chinese. There are 516,018 / 7,012,189 sparse calls at 1.489 / 1.930 mean probes. Sparse-pair work, not the small English heap (19,771 pushes), is the primary BPE target. |
| **P5-2: Qwen scanner bulk ASCII classification, direct selected-tier kernel** | `src/simd/ascii.zig:34`, `classifyAsciiRun`, which currently calls `src/simd/dispatch.zig:177`, `classifyNext`; reached from `src/encode/scanner_simd.zig`, `runEnd`. Keep scalar Unicode fallback unchanged. | `ScannerBulkTier.sve2_direct` for this A725 worker, with the tier selected and validated once at worker init. The native SVE width remains a validated runtime value from model/worker preparation; the compile-time constant is the **tier**, not a guessed VL. Existing `.qwen` grammar and `use_simd=true` instantiations remain unchanged, so this adds no grammar axis. | Per-classified-chunk `active_selection` acquire load, ladder `cost_model.choose`, step/table loads, and the indirect `classify_chunk` call on the full-width SVE2 bulk path. Tail handling remains exact and may retain the existing direct portable/scalar epilog. | One direct SVE2 classifier wrapper/instantiation and one outer scanner-plan switch per text/gap; the existing ladder remains as fallback. The direct extern SVE2 call replaces, rather than adds to, the bulk indirect call. Do not instantiate a grammar × ISA Cartesian matrix. | Scanner is 28.06% English coarse (28.67–28.75% isolated), 9.24% Chinese coarse. Process samples attribute 2.65% to `classifyAsciiRun` itself and 5.26% to the SVE2 kernel, identifying the dispatch boundary without claiming all scanner time will disappear. |

### Why these are the top two eligible costs

1. **Pre-token/BPE is the largest coarse stage**, and sparse pair lookup is its largest
   identified individual symbol. It dominates Chinese and remains material on English.
2. **Scanner/split is the second-largest English coarse stage** and remains significant
   across every spot-checked grammar. Its classifier dispatch is a clean single-axis
   specialization point with an existing SVE2 kernel to reuse.

The English direct vocabulary/emission pass is numerically 24.18–24.99%, between the
scanner and BPE passes. **A short-piece dictionary-probe kernel is NOT a P5 candidate:**
P4 is blocked and no dictionary exists. This shortlist does not smuggle that excluded
P4 design in under another name. The existing exact `BytesToId` probe is measured only
to account for where pre-token time goes. Likewise, final output copying (at most 0.34%)
is too small to shortlist, and NFC identity is secondary on English (1.56%) and below
BPE on Chinese (14.67% versus 66.14–67.91%).

## Selection and dispatch policy

Use an **outer switch to a comptime-instantiated direct kernel**, not a model-held
function pointer in either hot loop.

- At model/worker preparation, resolve and validate one pair-layout policy and one
  scanner-bulk policy. Store only the validated plan tags in `Worker`/BPE scratch.
- `bpe.encodeReserved` may switch on the pair tag once per pre-token and enter a
  specialized implementation whose pair loops call the direct, inlinable packed probe.
  The naive indirect alternative would dispatch 516,018 times on English and 7,012,189
  times on Chinese; the proposed outer policy dispatches only 77,113 / 206,332 times and
  has zero per-pair indirect calls.
- Switch on the scanner tag at encode/gap entry, before the scanner's byte/run loops.
  These two fixtures have no added tokens and therefore one gap per encode: one scanner
  policy dispatch per encode and zero bulk-classifier indirect calls in forced direct
  mode. The existing runtime ladder remains the generic control.
- Diagnostic dispatch counts should distinguish **plan selections** from hot calls:
  report `pair_plan_selections`, `scanner_plan_selections`, `sparse_rank_calls`, and
  `bulk_classifier_calls`. In forced specialized modes, indirect hot-call counts must
  be zero. Counters belong in diagnostic passes, not ordinary encode loops.

### Exact forcing flags for the implementation agent

Add these to `tools/bench_pipeline.zig` and map them to worker-init options:

```text
--p5-pair-lookup=generic|packed18-qwen
--p5-scanner-dispatch=ladder|sve2-direct
--p5-dispatch-stats
```

`generic` + `ladder` is the forced baseline. `packed18-qwen` must fail closed unless
all pinned layout preconditions hold; `sve2-direct` must fail closed when the compiled
kernel or host SVE2 support is absent. Do not silently fall back after an explicit force.
With `--p5-dispatch-stats`, print the selected policies and the four counters above.
Default production selection may be `auto`, but A/B qualification must always name the
forced policy on both sides.

## Alternate-model spot checks

| Model / corpus | Coarse scanner | Coarse pre-tokens | Isolated BPE | Status / interpretation |
|---|---:|---:|---:|---|
| llama-3 / English | 25.20% | 64.88% | N/A | Same two coarse stages dominate. `ignore_merges=true`, so ranked-BPE pair specialization is not applicable; the attribution helper correctly rejects its BPE reconstruction. |
| gpt2 / English | 36.30% | 53.67% | 20.41% | Scanner dominates; BPE remains material. Pair table is packed-18 with 50,000 merges and mask 131,071; use generic or a separately qualified layout, not the qwen-capacity force. |
| deepseek-v4 / English | 38.29% | 51.62% | 19.60% | Scanner dominates; BPE remains material. Pair table is packed-18 with 127,741 merges and mask 262,143; the grammar and triple-split remain untouched by P5-2's tier-only axis. |

Thus the scanner result generalizes cheaply to all three models. The sparse-pair result
generalizes to GPT-2 and DeepSeek at the layout level, but the exact 524,288-entry qwen
constant does not; Llama's `ignore_merges` path is not a BPE-pair candidate.
