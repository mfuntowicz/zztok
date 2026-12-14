# NFC experiments N1, N2, N3a, and N3b

## Final status

Production NFC dispatch is unchanged: the default remains **R**, the verified
localized NFC path in the production tokenizer.

- **N1 and N2:** validated correct prefilters on the tested AArch64 targets;
  diagnostic-only and not promoted. Native x86 qualification is pending.
- **N3a:** **reject**. Its initial five-pair screening aggregate is 0.737× R,
  and no cell in the completed natural second pass satisfies the gates.
- **N3b:** **experimental**. Its initial screening aggregate is 1.740× R and
  the natural 64 KiB second-pass aggregate is 1.170× [1.089, 1.362], but
  beginning-edit, dense-transition, Bengali, Tamil, short-request, and p99
  guards prevent promotion. Final 15-pair, adequately powered qualification is
  incomplete.
- **True F and independent S:** pending. The old F label was a localized-R
  variant, and the old S label aliased R; neither is evidence for the required
  control.

The primary sources are `docs/research/nfc-n1n2.md`,
`docs/research/nfc-bench.md`, `NFC-REPORT.md`, `DEV_BOOK.md` §8o, the raw rows
in `nfc3-results.jsonl`, and the durable harness artifacts in
`nfc-bench-results/`. The implementation is merged into main by `2ef7dde`,
with root-registration corrections `c51d13a` and `b917f4b`.

All NFC work is merged to `main`. The merged-tree repo-wide `zig build test`
exited 0, including the registered NFC N3 suite
(`/tmp/gate-main-final2.log`, `FINAL2_EXIT=0`). All three NFC deliverables
received judge approval, and the implementation advisor FIX items were landed
and re-gated (`/tmp/advisor-final-NFC.md`; `/tmp/advisor-final-RD.md`). These
approvals validate research delivery, not promotion of the experimental
implementations.

## 1. Frozen contract

### 1.1 Oracle and version separation

The normalization oracle is Rust `unicode-normalization` 0.1.25, **Unicode
17.0.0**. NFC generated data and `NormalizationTest.txt` therefore use UCD
17.0.0. Scanner category tables are separately Oniguruma/Unicode **16.0.0**;
they are not silently mixed into the NFC contract. Dispatch is gated by the
normalizer kind and data version, not by the model name. N1/N2 do not validate
UTF-8; existing validation and error behavior remain outside them.

The pinned model is Qwen3.5-4B with tokenizer SHA-256
`5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`.
The complete five-column NFC assertions compare exact UTF-8 bytes before any
Qwen token-ID comparison, because equal IDs can hide a normalization or span
error.

### 1.2 UCD pins and generated-data identities

`tools/unicode-data/MANIFEST.sha256` pins the decompressed input bytes:

| File | SHA-256 |
|---|---|
| `DerivedCombiningClass.txt` | `191463abfbd202703c6fd6776a92a23ac44ec65e0476a7f95aa91ca492cef29b` |
| `DerivedNormalizationProps.txt` | `71fd6a206a2c0cdd41feb6b7f656aa31091db45e9cedc926985d718397f9e488` |
| `NormalizationTest.txt` | `5019ffd530751a741900c849c0e010332f142a3612234639bd200b82138a87db` |
| `UnicodeData.txt` | `2e1efc1dcb59c575eedf5ccae60f95229f706ee6d031835247d843c11d96470c` |

The following digests are intentionally distinct:

| Identity | Value |
|---|---|
| Combined N1/N2 UCD content digest | `44b2af0abe3974868f5af2d9c41deecdf4677b5b4d186461dd292832767192b0` |
| Generated `nfc_attention_tables.zig` SHA-256 | `d4a2d14f84f12f53255f45af33abc8dff1c30be47b016789b20e15c41c4c65b3` |
| Unicode manifest SHA-256; also the harness row field named `ucd_digest` | `bcb61c0db3d3fc2de5d72f7b011c9deb809d0f16b06a46179196603890aaebe6` |
| N1/N2 fixture manifest SHA-256 | `cf41e14a09c380ea1b483f1be349e37b16635fea6e248ade4a62491556e6f9e6` |
| N1/N2 tested implementation source-set digest | `f0b41f3b6dc3500afeb423c8e06a23e440e9d1ec3bd6dbe084fc4def7865ef84` |

The generator independently parses the flat truth, cross-checks every CCC
against `DerivedCombiningClass.txt`, excludes surrogates, and derives all pages
and lead tables from that truth. It does not use appendix counts as expected
17.0.0 results. Clean `--check` regeneration is byte-identical; corrupt or
unknown inputs fail closed.

### 1.3 Revisions and binaries

| Scope | Exact identity |
|---|---|
| N1/N2 base | `11d521646f53acdb1b70ba53964e8041f80c48c99e745fbb1e5045886ea225ed` (`rd/nfc-n1n2`) |
| NFC benchmark retained row set | `82316e7640f385ed0415ee09b424caab900ccba68b0d7caf1172b29e81fe31e9` |
| Benchmark baseline executable | SHA-256 `6617aaf80de01d3e43569ffa95ca8d9afb85de794f8ab1b9a2b5f47980b2e89d` |
| Benchmark analyzer | SHA-256 `820a5ade33e7989e58d4a1846193f665b33990bbcf6e8af1d10b863c776dbcad` |
| Specialized SVE2 benchmark executable | SHA-256 `a35b99dd14e46de4ecf46040062163389f9a1c8f111851c905b6330c8378903e` |
| N3 integrated measurement base | `067fa37c36a89f6121b5151895b27ff54e77a4abd0e5196f969acac7d81f5966` plus the N3 working tree; raw rows mark this `067fa37…-dirty` |
| N3 benchmark executable | SHA-256 `31c458c4a77309bdac6239bead19e0120dcd0fd2d9ef41f2bc1d3fcab7bb08fb` |
| N3 raw observations | `nfc3-results.jsonl`, 180 records, SHA-256 `f7dfa836cfe4a8bec9c3917f643fc1e0414c04704973acb9a8e2e83442e8c508` |
| N3 reproducible summary | `nfc3-summary.json`, SHA-256 `99c9ca29a47911f3cf993c6f5de726bed10340f183f44be90bef83e84ccc9aa9` |

All Zig gates used 0.17.1 at `~/.zig/latest/zig`. N3 native timing used
`ReleaseFast`, `-mcpu=baseline`, CPU 0, Cortex-A725, MIDR
`0x00000000410fd871`, the experimental benchmark's real N1 resolved to 16-byte
NEON, and N2 page-256.
The host exposes no X925 core to these workers. Native AVX2/AVX-512 execution
was not available or emulated.

### 1.4 Input manifests

The benchmark harness uses source-document deduplication, valid UTF-8 request
boundaries, identical manifests inside each pair, disjoint warmup, fresh
workers/processes, and output comparison outside the timed interval. Corpora
revision is `bafa2fb4795b3bff1ae0c883c9abcb016fdc5964`.

| Input set | Manifest SHA-256 |
|---|---|
| Held-out English, seed 20261214 | `d3dd2e5fc67c151f6deb6554ebac1557ad18dc60ed7d216bc23413777ae8c9a5` |
| Late-edit synthetic series | `ea82205ae60079ae08834b1869cbbf347b9d66b987db2842a129d0567b8bc9f4` |
| N3 Qwen English 512 KiB | `43b21a168e8ae072c4cacfc3aef0a8dd005f122d01d399d6c43cd2c93cf9b2db` |
| N3 series-3 beginning edit | `ff58fe49ec6d6d73149f5ecd636a1b6330b5a5bd6b92f5d0edaac2d74c5b8bac` |
| N3 series-3 end edit | `44b403e78fa29d48d6bbedeec2bc742bbefe9181562284c24a905a2ff24a5ef7` |
| N3 series-3 middle edit | `1958089099e7d9c8c0dbc25e993e2db7b2b4b5d137f03fe154e30daf11d74274` |
| N3 series-4 adversarial | `3998ecd2ee4f241f64c7f60157ca963a5b9059bcd967a33ef71afdd2755f5974` |
| N3 series-4 dense transitions | `f9bfed3de7755b0b5b6fa7529eb287a460016598b1680915ab65aa0af181f6c8` |

The six N3 cells, equal weights, five pairs, controls, and held-out guards were
predeclared in `nfc3-bench-plan.json`. Inner repetitions are work multipliers,
not independent bootstrap samples. Raw per-cell `manifest_digest` values are
also present in `nfc3-results.jsonl`.

### 1.5 Appendix 15.1 checker validation

Before the Zig implementation, the appendix's Python 15.1.0 checker was run
with assertions enabled and reproduced every published count exactly:
**19 lead bytes**, five page layouts, 1,112,064 valid scalars across all five
layouts; 95,370 official input columns;
39,404 N1 bypasses; 19,692 additional N2 bypasses; 59,096 combined bypasses;
36,274 attention inputs; 7,567 attention-but-unchanged inputs; 28,707 changed
inputs; zero changed inputs incorrectly bypassed; and 20,000 extra seeded full-
NFC matches. This validates the executable algorithm contract on 15.1.0 only.
Those counts were not hard-coded as 17.0.0 expectations. Source: `DEV_BOOK.md`
§8o and the NFC implementation prompt appendix.

## 2. Control semantics and baseline evidence

| Label | Actual meaning in this report |
|---|---|
| R | Unchanged production localized NFC and downstream encode |
| F | Required forced full normalization on every independent input, with no quick-check identity shortcut; **pending implementation** |
| S | Required independent scalar-attention check over every decoded scalar followed by exact repair; **pending implementation** |
| `localized-R-variant` | Former “F”: production R with identity/island shortcuts disabled (`R_QUICK_FULL`); not true F |
| `S_N2` | N3 matched staged control using the real N1/N2 kernels in the experimental benchmark plus exact NFC; not independent S |
| N1/N2 | Real resolved prefilter followed by production R; currently unfused and diagnostic-only |
| N3a | Fused optimistic scanner with at most one exact staged replay per normalization unit |
| N3b | Fused localized repair over disjoint safe-cut intervals with certified scanner joins |
| P | Pre-normalized diagnostic only; excluded from raw-input rankings |

The committed English screening comparison has five rotated fresh-process
pairs, four 64 KiB held-out workloads, 20 observations and 5,242,880 timed bytes
per side, cache off, and exact parity on every row:

| Side | Aggregate MB/s | Aggregate M IDs/s | Paired median ratio [95% CI] | p50/p95/p99 µs | Parity |
|---|---:|---:|---:|---:|---|
| R | 97.271 | 21.972 | reference | 661.1 / 741.3 / 781.7 | 20/20 |
| `localized-R-variant` | 27.131 | 6.128 | **0.267 [0.254, 0.352]** | 2412.6 / 2841.2 / 3924.7 | 20/20 |

These rows are in `nfc-bench-results/localized-R-variant/`; the summary has zero
exclusions. The earlier draft's approximately 0.273× result and the final
0.267× result both describe this localized-R variant, **not true F**. Former S
rows were R under another label and measured process noise; their roughly 0.97×
values are not independent-S evidence. True F and independent S have pending
rows with null elapsed time and parity in `nfc-bench-results/pending/`.

The localized variant reframes the optimization target. Under the journal's
stated interpretation, the former-F localized-R result of 0.267–0.273× implies
that R avoids approximately **73% of that variant's elapsed cost** for
equivalent work. This is a proxy comparison, not a true-full-normalization
measurement or a measurement of normalization's residual production share.
Quantitatively, if normalization were 5% of production runtime, eliminating all
of it would still yield only `1/(1-0.05) = 1.053×` end-to-end speedup
(`DEV_BOOK.md` §8o). Neither this Amdahl illustration nor the localized-R
comparison establishes a remaining cycles/byte bottleneck.

## 3. N1 — SIMD candidate detection

### Implementation and correctness

Unicode 17 generation derives **2,177 distinct attention scalars as a union** of
1,120 NFC_QC No, 132 Maybe, and 968 nonzero-CCC scalars. The categories are not
a partition: their counts sum to 2,220, so **43 scalars occur both in the
non-Yes quick-check set and in the nonzero-CCC set**. This follows the generated
predicate `quick_check != yes or CCC != 0` and its distinct-attention count in
`src/unicode/nfc_gen.zig` (attention assignment and counter). There are 19 lead
bytes:

```text
CC CD CE D2 D6 D7 D8 D9 DB DC DD DF E0 E1 E2 E3 EA EF F0
```

The generated nibble tables are
`hi={0,0,0,0,0,0,0,0,0,0,0,0,1,2,4,8}` and
`lo={12,4,6,4,0,0,2,2,2,2,4,2,3,3,1,6}`.
All 256 byte classifications agree across the lead set, nibble and lookup
controls. All 1,112,064 valid scalars and 2,048 excluded surrogates were
checked. Native AArch64 gates cover every lane, alignments 0–63, lengths
0–129/255–257/4095–4097, retained-block CTZ iteration, scalar tails, and
`PROT_NONE` page ends.

The official 17.0.0 suite passes exact `c1/c2/c3 → c2` and `c4/c5 → c4` bytes
for the conformance harness's full/scalar reference paths and N1/N2 over 20,034
rows / 100,170 input columns, plus idempotence and 280,248 assigned unlisted
singletons. Those correctness-oracle paths do not supply the distinct benchmark
true-F and independent-S controls that §2 marks pending. No changed input was
bypassed. Official bypass accounting is 39,546 N1-bypassed inputs and 21,191
additional N2 bypasses; this is conformance evidence, not a natural-prompt
performance estimate. Source: `docs/research/nfc-n1n2.md`.

The final targeted union passed 42/42 safety-enabled tests at AArch64 baseline
and native SVE2. Baseline resolves to NEON; native SVE2 uses actual VL=16.
AVX2 and AVX-512 objects cross-compile, but native correctness is pending.

### Assembly findings

Inspection found two native table shuffles per ISA object and no per-lane call.
NEON uses one load per 16-byte chunk, AND-15/shift-4 and two `tbl` operations;
SVE2 uses predicated loads/tails, two table lookups and `cmpne`/`cntp`; AVX2
uses duplicated 128-bit tables and two `vpshufb`; AVX-512BW uses `vpshufb`,
`vptestmb`, and `kmovq` without requiring VBMI. SVE2 table constants are
reloaded per kernel call; hoisting them is unmeasured.

The main-integration lesson is that root-imported SVE inline assembly must be
baseline-safe: `whilelo` requires `+sve`, so an unguarded SVE2 module broke the
baseline test target. Compile-time `featureSetHas` guards now select NEON for
baseline, SVE2 only when supported, and `UnsupportedIsa` for an invalid forced
backend. Existing separately compiled SIMD tier objects do not remove this
requirement for root-imported research modules (`DEV_BOOK.md` §8o).

### Decision and reproduction

N1 is a correct prefilter, but real benchmark selectors currently execute it as
an unfused prefilter followed by R. That is not a bypass and not a promotion.
Retain R; native X925 and x86 remain pending.

```sh
cd /home/mfuntowicz/workspace/zztok-rd/nfc1
tools/unicode-data/fetch.sh
(cd tools/unicode-data && sha256sum -c MANIFEST.sha256)
cat > .nfc1_root.zig <<'EOF'
const std = @import("std");
const generator = @import("tools/nfc_gen.zig");
pub fn main(init: std.process.Init) !void { return generator.main(init); }
test { std.testing.refAllDecls(generator); }
EOF
# Check deterministic regeneration; omit `-- --check` to regenerate.
~/.zig/latest/zig run .nfc1_root.zig -- --check
~/.zig/latest/zig test .nfc1_root.zig -target aarch64-native -mcpu baseline
~/.zig/latest/zig test .nfc1_root.zig
~/.zig/latest/zig test src/unicode/nfc_scan.zig
~/.zig/latest/zig test src/unicode/nfc_pages.zig
~/.zig/latest/zig test src/unicode/nfc_regression.zig
```

The source-set digest is reproduced by hashing the ordered `sha256sum` output
for `tools/nfc_gen.zig`, `src/unicode/nfc_gen.zig`,
`src/unicode/nfc_attention_tables.zig`, `src/unicode/nfc_scan.zig`,
`src/unicode/nfc_pages.zig`, and `src/unicode/nfc_regression.zig` through
`sha256sum`, as shown in `docs/research/nfc-n1n2.md`.

## 4. N2 — Exact compressed-page confirmation

### Layouts and correctness

Every row index is `u8`; row zero is shared and all zero. Duplicate rows are
byte-compared and interned in deterministic first-occurrence order.

| Scalars/page | Pages | Unique rows | Row bytes | Total bytes |
|---:|---:|---:|---:|---:|
| 64 | 17,408 | 136 | 8 | 18,496 |
| 128 | 8,704 | 112 | 16 | 10,496 |
| 256 | 4,352 | 78 | 32 | 6,848 |
| 512 | 2,176 | 53 | 64 | 5,568 |
| 1,024 | 1,088 | 33 | 128 | 5,312 |
| Direct bitmap control | — | — | — | 139,264 |

Every layout agrees with flat truth for every valid scalar, including page
edges and the surrogate gap. U+2713 and U+1F600 are N1 candidates but N2-clear.
Sparse candidate decoding and dense scalar controls at thresholds 1/2/4/8 yield
identical offsets. Combined N1 iterator/N2 tests cross 16/32/64/128-byte
boundaries and guarded pages.

The selected page-256 layout plus N1 hi/lo and the 256-byte lookup control is
7,136 B; the two boundary nibble tables bring selected-layout accounting to
**7,168 B**. This does not include alternative layouts, the direct bitmap,
ISA-duplicated images, section padding, binary text, or worker scratch. Shipping
only one selected layout could meet the 8 KiB table budget, but full production
G5 integration and allocation instrumentation remain pending.

The safe-before certificate also passes all 1,112,064 valid scalars with zero
violations on 17.0.0. Construction checks the first scalar of the complete
canonical decomposition, its CCC, reverse canonical-composition eligibility,
and algorithmic Hangul L+V/LV+T. Thus `clear(u) => safe_before(u)` on the
effective data; a safe cut before a scalar is not confused with a safe cut after
it.

### Decision and reproduction

N2 is correct, including every page layout, but no page-size timing winner or
fused production bypass is established. It remains diagnostic-only; R is the
fallback. The 139,264-byte direct bitmap is a control, not a competitive default.

```sh
cd /home/mfuntowicz/workspace/zztok-rd/nfcbench
tools/nfc_bench.sh build
tools/nfc_bench.sh manifest nfc-bench-results/manifests/english.jsonl \
  --corpus english --windows 4 --complete-documents 4 --seed 20261214
tools/nfc_bench.sh synthetic nfc-bench-results/manifests/late-edit.jsonl \
  --series 3 --bytes 4096 --seed 20261214

# Real-dispatch page-256 diagnostic; this is not a bypass measurement.
tools/nfc_bench.sh run nfc-bench-results/dispatch/N2_256.jsonl \
  N2_256 1 nfc-bench-results/manifests/english.jsonl \
  --corpus english --size-class 64KiB --split held-out \
  --limit 1 --reps 1 --warmup-limit 1 --warmup-reps 1

# Existing R versus localized-R-variant screening command.
tools/nfc_bench.sh pair nfc-bench-results/localized-R-variant \
  R_QUICK_FULL 5 nfc-bench-results/manifests/english.jsonl \
  --corpus english --size-class 64KiB --split held-out \
  --limit 4 --reps 4 --warmup-limit 4 --warmup-reps 2
```

On the checked English 64 KiB input, N1 NEON and SVE2 each found 89 candidates;
N2 page-256 cleared all 89. On the late-edit input it found one candidate and
one true attention point. These observations verify real dispatch only.

## 5. N3a — Fused detection with exact replay

### Invariants and correctness

`src/unicode/nfc_segment.zig` is the executable scalar safe-cut specification.
`src/unicode/nfc_repair.zig` implements N3a over the integrated experimental
N1/N2 kernels. N3a has only
a unit-start joint checkpoint. Its first true attention point discards all
uncommitted optimistic work and performs one exact staged replay; there is no
retry per hit. Dirty segments always use existing exact NFC. Output, scanner,
added-token, and alignment state roll back together.

Both fused variants pass all official five-column rows, every two-chunk split
at every byte of every official input, one-byte and random multi-cut drivers,
100,000 seeded inputs per variant, regression/stress vectors, invalid UTF-8
transactions, guard pages, worker reuse, and Qwen model/ID differentials.
Mid-progress OOM publishes no partial output and permits deterministic reset.
Long combining runs through 65,536 marks preserve the interval bound without
inserting U+034F. `NFC-REPORT.md` contains the complete gate inventory.

### Screening result and anomaly reconciliation

N3a's median of five per-trial geometric means is **0.737× [0.704, 0.815]**;
the geometric mean of per-cell median ratios is 0.721×. It is therefore
**rejected** despite exact correctness.

Clear English is 1.105× [0.932, 3.241] with zero replay and is inconclusive.
The beginning-edit cliff is 0.174× [0.161, 0.285]. It is not caused by rolling
back a long optimistic prefix: almost no such prefix exists. N3a still replays
exact NFC and the scanner over the whole 64 KiB unit. Matched beginning-edit
controls agree: `S_N2` 0.169×, replay-only 0.165×, no-probe forced replay
0.147×, and full N3a 0.174×. Fixed staged/replay work explains the cliff.
Middle edits are 0.691× [0.557, 0.762], and dense transitions are
0.930× [0.851, 0.988].

The simplest safe fallback is unchanged R. Native X925/x86 and the full held-
out protocol were not run; they cannot rescue the measured A725 rejection into
a production claim on those targets.

## 6. N3b — Fused localized repair

### Invariants and correctness

N3b advances clear whole blocks, normalizes disjoint dirty intervals once, and
rescans only affected scanner windows plus synchronization context. A repair
window requires an exact raw-to-normalized left restart, unchanged sync and
lookahead splits, identical sync bytes, and a rescan that reproduces the sync
split at the certified boundary. Failure discards earlier speculative splits
before one full scanner fallback. Join-fault injection after an earlier success
verifies exact bytes, contiguous spans, and no duplicate IDs through the real
Qwen BPE consumer.

After warming clean, dirty, and expansion workloads in both N3 modes, the next
six identical encodes performed zero allocations. The expansion fixture's high-
water marks are 1,886 exact-arena bytes and 2,930 total N3 scratch bytes;
evidence is `nfc3-resource.log`. These are retained-capacity measurements, not
whole-worker RSS.

### Screening result and remaining guards

N3b's median of per-trial geometric means is **1.740× [1.669, 1.947]**; the
geometric mean of per-cell median ratios is 1.734×. It remains **experimental**,
not enabled:

- Beginning edit: 0.872× [0.528, 1.343], below the 0.95 per-corpus point guard
  and inconclusive.
- Dense transitions: 0.740× [0.652, 0.756], a clear guard failure.
- English: 1.106× [0.990, 2.883], inconclusive.
- Middle/end edits: 3.830× [3.416, 4.397] and 8.232× [8.118, 8.817], promising
  but synthetic-heavy.

The late-edit ratios must not be read as equivalent candidate speedups. N3b
absolute median throughput rises 16.0% from beginning to end edit (209.071 to
242.490 MB/s), while R falls 8.39× (241.836 to 28.811 MB/s). The ratio formed
from those absolute medians is
`(242.490/28.811) / (209.071/241.836) = 9.736×`, **not 9.44×**. The reported
9.44× sensitivity instead comes from the paired median ratios:
`8.232 / 0.872 = 9.438×`. These are different estimators; the 16.0% and 8.39×
absolute changes must not be arithmetically attributed to the 9.44× paired-ratio
change. R's identity proof can scan a long unresolved suffix before a late
mismatch. Absolute R, staged control, and candidate rows are therefore retained
together (`NFC-REPORT.md` §Anomaly reconciliation and `nfc3-summary.json`).

The full 15-pair natural-corpus held-out evaluation, adequately sampled short-
request p99, production-cache cells, X925, and native x86 qualification remain
pending. The simplest safe fallback is unchanged R.

## 7. §8.2 results

### 7.1 N3 paired measurements

All values below are medians over five rotated fresh-process trial pairs on
A725. Ratios are medians of paired `R_elapsed/variant_elapsed`, with 10,000
whole-pair bootstrap resamples and seed 20261214. Absolute MB/s and M IDs/s in
each cell are paired medians; they are not derived from the displayed ratio.
All rows have exact complete-ID parity. `p99` is unmeasured, not zero.

The ID-throughput unit is explicitly
**M IDs/s = `1000 * output_ids / elapsed_ns`**. Raw `output_ids` and `raw_bytes`
in `nfc3-results.jsonl` include identical inner-repetition accounting, so no
additional repetition multiplier is needed. For example, English R trial 1 has
487,020 IDs in 22,115,201 ns, or 22.028 M IDs/s; the five-trial median is
16.801614 M IDs/s. The legacy `median_m_ids_s` values in `nfc3-summary.json`
are `output_ids/elapsed_ns` (IDs/ns), not M IDs/s, and are not copied here.
The corrected values below were recomputed directly from the raw rows and
cross-checked against the correct formula in
`tools/nfc_analyze.zig:millionIdsPerSecond`. English R's
`72.349 / 16.802 = 4.306` bytes/ID is on the same scale as §2's
`97.271 / 21.972 = 4.427` bytes/ID on its different manifest.
Sources: `NFC-REPORT.md`, `nfc3-results.jsonl`, and `nfc3-summary.json`.

| Corpus / size | R MB/s (M IDs/s) | N3a MB/s (M IDs/s) | N3b MB/s (M IDs/s) | N3a ratio to R [95% CI] | N3b ratio to R [95% CI] | p99 | Replayed/raw N3a / N3b | Extra shared / N3 scratch | Parity / gate |
|---|---:|---:|---:|---:|---:|---|---:|---|---|
| English / 512 KiB | 72.349 (**16.802**) | 88.348 (**20.517**) | 94.575 (**21.963**) | 1.105 [0.932, 3.241] | 1.106 [0.990, 2.883] | null | 0 / 0 | 7,168 B selected tables / 2,930 B high-water | Exact; inconclusive |
| Series 3 begin / 64 KiB | 241.836 (**58.629**) | 41.682 (**10.105**) | 209.071 (**50.685**) | 0.174 [0.161, 0.285] | 0.872 [0.528, 1.343] | null | 1 / 0 | Same accounting | Exact; N3a reject, N3b guard fail |
| Series 3 middle / 64 KiB | 50.818 (**12.318**) | 35.082 (**8.503**) | 191.133 (**46.328**) | 0.691 [0.557, 0.762] | 3.830 [3.416, 4.397] | null | 1 / 0 | Same accounting | Exact; N3a fail |
| Series 3 end / 64 KiB | 28.811 (**6.984**) | 32.409 (**7.856**) | 242.490 (**58.784**) | 1.178 [1.022, 1.365] | 8.232 [8.118, 8.817] | null | 1 / 0 | Same accounting | Exact; synthetic-only |
| Series 4 transitions / 64 KiB | 33.968 (**14.153**) | 31.100 (**12.958**) | 24.371 (**10.154**) | 0.930 [0.851, 0.988] | 0.740 [0.652, 0.756] | null | 1 / 0 | Same accounting | Exact; both guard fail |
| Series 4 adversarial / 64 KiB | 9.577 (**2.999**) | 9.665 (**3.027**) | 11.580 (**3.626**) | 0.963 [0.932, 1.088] | 1.208 [1.139, 1.326] | null | 1 / 0 | Same accounting | Exact; N3a inconclusive |

N3b repair/raw is zero on English, 0.000045776 on each series-3 cell, 1.0 on
series-4 transitions, and 0.000686656 on series-4 adversarial. Replayed bytes
and repaired bytes are distinct counters. The table-memory figure is selected
N1/N2 layout accounting, not a claim that every experimental artifact or N3's
whole worker fits in 7,168 B.

Matched aggregate controls prevent the two headline ratios from being detached
from their ablations:

| Variant | Median of trial geomeans [95% CI] | Geomean of median cell ratios |
|---|---:|---:|
| R | 1.000 [1.000, 1.000] | 1.000 |
| `S_N2` | 0.751 [0.706, 0.796] | 0.711 |
| N3a no-probe | 0.535 [0.502, 0.569] | 0.513 |
| N3a replay-only | 0.588 [0.567, 0.647] | 0.582 |
| **N3a** | **0.737 [0.704, 0.815]** | **0.721** |
| **N3b** | **1.740 [1.669, 1.947]** | **1.734** |

The older 0.698/1.635 and 0.6775/1.6166 numbers mixed different statistics and
implementations. They are not substituted for this integrated experimental-
kernel result.
`tools/nfc3_summary.zig` regenerates both aggregates without Python.

### 7.2 Completed screening battery

The G6 thresholds and frozen matrix were predeclared before the held-out natural
results were inspected. A promotable screening candidate requires median paired
geometric mean **at least 1.05× R**, paired CI lower endpoint **strictly above
1.00×**, every primary corpus **at least 0.95× R**, and every adequately sampled
primary p99 **at most 1.10× R**. Five pairs are screening only; final
qualification requires at least 15 pairs, the complete frozen corpus set, and at
least 10,000 distinct short requests per gating cell. Gate annotations below
list decisive failures and are not exhaustive.

Five fresh-process pairs used rotated order, 12 natural
corpora, disjoint warmup, cache off, complete output verification, and one
MIDR-verified A725 CPU. The natural manifest is SHA-256
`133a282b2cb1ff2e941a3f820facf02be2b53d6cca0906358975b89d58f621d7`;
the disjoint warmup manifest is
`9b98f5a30311403082db04e026e946046c593623c3cc4d05765c429e7e0f6ab2`.
This is a completed screening battery, not final promotion qualification.

#### R versus forced-per-input localized-R variant (`R_QUICK_FULL`)

Aggregate MB/s is contextual; the median paired equal-weight geometric mean and
whole-pair 95% bootstrap CI are decisive. Every cell has corpus-guard failures.

| Cell | R MB/s | Localized-R MB/s | Median paired geo-mean [95% CI] | p99 R / candidate (µs) | Distinct workloads | G6 verdict |
|---|---:|---:|---:|---:|---:|---|
| 64 KiB | 27.341 | 21.002 | **0.709× [0.673, 0.746]** | 6231.4 / 8724.2 | 12 | **Fail**: geo-mean, CI floor, corpus guards, p99 |
| 512 B | 45.466 | 41.899 | **0.902× [0.869, 1.052]** | 101.3 / 167.6 | 12 | **Fail**: geo-mean, CI floor, corpus guards, p99; preliminary |
| 16–128 B | 41.385 | 37.831 | **0.907× [0.831, 1.019]** | 9.4 / 9.4 | 48 | **Fail**: geo-mean, CI floor, corpus guards; preliminary |

The candidate/R p99 ratios are approximately 1.400× at 64 KiB and 1.654× at
512 B, above the 1.10× guard. The short-cell p99 ratio is 1.000× but lacks the
required independent sample count. Localized-R therefore fails every cell and
remains a control only. Source:
`nfc-bench-results/screening-battery/runs/R_QUICK_FULL/*/summary.json`.

#### N1/N2 diagnostic-only observations

All N1/N2 rows pass complete ID parity. They remain
`integration=unfused-prefilter`, `ranking=diagnostic-only`, and
`not_g6_eligible=true`; `nfc_analyze.zig` rejects them from ranked ratios. The
following are simple aggregates over all five pairs and 12 corpora, **not paired
CIs or promotion results**, from
`nfc-bench-results/screening-battery/diagnostic-only/aggregates.jsonl`.

| Variant | 64 KiB ratio | 512 B ratio | 16–128 B ratio | Candidate 64 KiB MB/s | Verdict |
|---|---:|---:|---:|---:|---|
| N1 scalar | 0.938 | 0.857 | 0.915 | 25.537 | Diagnostic only; no G6 eligibility |
| N1 NEON | 0.983 | 0.980 | 0.954 | 26.355 | Diagnostic only; no G6 eligibility |
| N1 SVE2 | 0.946 | 0.964 | 0.953 | 24.542 | Diagnostic only; no G6 eligibility |
| N2 direct | 0.927 | 0.918 | 1.143 | 25.656 | Diagnostic only; short ratio is not qualification |
| N2 page 64 | 0.957 | 0.866 | 0.879 | 26.231 | Diagnostic only; no G6 eligibility |
| N2 page 128 | 0.957 | 0.940 | 0.947 | 25.005 | Diagnostic only; no G6 eligibility |
| N2 page 256 | 0.935 | 0.911 | 0.851 | 24.751 | Diagnostic only; no G6 eligibility |
| N2 page 512 | 0.966 | 0.923 | 0.842 | 26.326 | Diagnostic only; no G6 eligibility |
| N2 page 1024 | 0.931 | 0.846 | 0.861 | 26.206 | Diagnostic only; no G6 eligibility |

No page layout is selected from these non-ranked aggregates. The first-pass
audit retained 27 intended analyzer rejections and no ranked-summary exclusions.

The initial Japanese N2-direct truth mismatch was a **harness-side artifact**:
the auxiliary predicate treated precomposed U+00C0 as attention. Commit
`d80f30d05c97b02107ed51fe5962cbafb1ac4c47055dfd7005e818a901aa7c60`
aligned dispatch verification with the pinned direct-bitmap control without
changing the frozen input bytes or the N2 kernels. The rerun passed complete ID
parity. The original `DispatchMismatch` record is retained at
`nfc-bench-results/screening-battery/mismatch-N2_DIRECT-pair1.stderr`.

#### Fused N3 second pass

N3 rows use revision
`70ca1b63c685f90953f038500a3e3617567c05a0561c09f03d6a20737bc49124`
and binary SHA-256
`1deb5310c7e1b169ee599243f08be0303db179229be4359d35772c15d23b10bf`.
The second-pass audit passed: 360 rows per 64 KiB/512 B cell, 1,440 short rows,
12 corpora and six variants per cell, 15 ranked summaries, 10,000 whole-pair
bootstrap resamples per summary, zero exclusions, and exact parity. Raw rows and
per-corpus intervals are under `nfc-bench-results/n3-second-pass/runs/`.

| Cell | Variant | Candidate MB/s | R MB/s | Median paired geo-mean [95% CI] | p99 R / candidate (µs) | G6 verdict |
|---|---|---:|---:|---:|---:|---|
| 64 KiB | N3a | 27.377 | 25.922 | 1.119× [0.882, 1.214] | 6447.4 / 7734.4 | **Reject**: CI, four corpus guards and p99 fail |
| 64 KiB | N3b | 30.018 | 25.922 | **1.170× [1.089, 1.362]** | 6447.4 / 6119.9 | **Experimental**: geo-mean/CI/p99 pass; Bengali 0.942× and Tamil 0.782× fail |
| 512 B | N3a | 48.734 | 43.985 | 1.194× [0.995, 1.223] | 37.3 / 54.7 | **Reject**: CI, four corpus guards and p99 fail |
| 512 B | N3b | 52.102 | 43.985 | 1.230× [1.064, 1.287] | 37.3 / 134.4 | **Experimental**: English/Bengali/Tamil and p99 fail; preliminary |
| 16–128 B | N3a | 42.288 | 43.319 | 1.007× [0.944, 1.018] | 13.7 / 17.8 | **Reject**: geo-mean, six corpus guards and p99 fail |
| 16–128 B | N3b | 46.632 | 43.319 | 1.115× [1.019, 1.154] | 13.7 / 14.2 | **Experimental**: four corpus guards fail; p99 passes but is preliminary |

N3a has no passing cell and remains rejected. N3b's 512 B candidate p99 is
approximately 3.60× R; its aggregate and p99 successes do not override corpus
failures. N3b remains experimental and is not promotion-qualified. Any future
promotion requires a separate final evaluation with at least 15 pairs,
adequately powered short cells, every corpus and p99 guard, and all correctness
and resource gates.

All planned battery variant/cell observations are complete. True F and
independent S remain separately pending with null measurements; native x86 and
X925 qualification also remain outside this A725 battery. Production remains R.
Source: `NFC-REPORT.md` §§First-pass results and Second-pass results.

## 8. Gate decisions G0–G7

| Gate | Status | Decisive evidence and limitation |
|---|---|---|
| G0 contract | **Pass for retained harness scope; full control matrix pending** | Exact revisions, model/UCD/manifest digests, real dispatch, and oracle parity are pinned. True F and independent S remain unimplemented. |
| G1 N1 | **Pass on tested scalar/NEON/SVE2; x86/X925 pending** | All bytes/scalars, changed-bypass, lane/tail, guard-page, and combined iterator tests pass on A725. |
| G2 N2 | **Pass for correctness on every layout; performance selection pending** | All valid scalars, official rows, collision clearing, offsets, and safe-before certificate pass. No timing-based page winner. |
| G3 N3 | **Pass for tested correctness and transactions** | Safe cuts, every official split, chunking, joins, 100,000 seeded inputs per variant, guard pages, and model parity pass. N3a performance rejection and N3b performance guard failures are separate. |
| G4 release correctness | **Pass for the documented native release scope; other targets pending** | ReleaseFast forced-backend, OOM/reset, invalid-input, worker, Qwen scanner, and golden-ID checks pass. Native x86 and full production qualification are not claimed. |
| G5 resources | **Research checks pass; production integration pending** | Selected N1/N2 tables total 7,168 B before excluded artifacts; N3 records zero post-warmup allocations and 2,930 B scratch high-water. Full shipped-image, per-worker peak, reserve-exhaustion, and selected-artifact integration remain open. |
| G6 performance | **Screening battery complete; no candidate promotion-qualified** | Localized-R fails all three cells; N1/N2 are diagnostic-only; N3a has no passing cell; N3b is experimental with corpus and p99 failures. Final 15-pair, adequately powered, X925, and x86 qualification remain unsatisfied. |
| G7 reproducibility | **Pass for retained-artifact reanalysis; original dirty-tree executable reproduction limited** | Fetch/check/regeneration, build commands, raw rows, summaries, exclusions, analyzer rejections, fallback selectors, and digests are durable. The initial N3 `067fa37…-dirty` measurement has no clean source snapshot; final-qualification and other-target cells remain pending. |

## 9. Raw artifacts and reproduction entry points

### 9.1 Evidence locations

- `docs/research/nfc-n1n2.md`: N1/N2 generator, correctness, assembly, layout,
  official bypass accounting, and targeted §8.2 records.
- `docs/research/nfc-bench.md`: corrected controls and harness semantics.
- `nfc-bench-results/localized-R-variant/`: every R and localized-R trial,
  summary, exclusions, frozen manifest, hardware snapshots, and commands.
- `nfc-bench-results/dispatch/`: real N1/N2 selectors, every N2 layout, and the
  separate SVE2 binary evidence.
- `nfc-bench-results/pending/`: explicit true-F/independent-S pending rows.
- `nfc-bench-results/pre-normalized/`: P diagnostic, excluded from raw ranking.
- `nfc-bench-results/gates.log`: analyzer negative tests, harness/workload tests,
  shell syntax, and dispatch audit.
- `nfc-bench-results/screening-battery/`: frozen natural/warmup manifests,
  first-pass raw rows, ranked localized-R summaries, N1/N2 diagnostic
  aggregates and intended analyzer rejections, mismatch record, and audit.
- `nfc-bench-results/n3-second-pass/`: fused N3 raw rows, 15 ranked summaries,
  per-corpus intervals, replay/repair counters, build identity, and audit.
- `nfc3-results.jsonl`: all 180 final N3 observations, including the English
  trial-5 outlier; no post-inspection exclusions.
- `nfc3-summary.json`, `nfc3-bench-plan.json`, `tools/nfc3_summary.zig`: frozen
  plan and reproducible whole-pair bootstrap analysis.
- `nfc3-resource.log`, `nfc3-volumes.log`: allocation and replay/repair volume
  evidence.
- `NFC-REPORT.md`: complete N3 correctness transactions, per-trial ratios, and
  anomaly reconciliation.

### 9.2 N3 build, benchmark, and summary

Retained artifacts support exact reanalysis. The initial N3 measurement identity
is `067fa37…-dirty`, without a clean source snapshot, so this report does not
claim clean reproduction of that original executable or environment. The merged
source is verified separately. The following are historical measurement entry
points; adapt author-specific worktree, lock, and binary paths to the local
checkout. Fresh observations go to new `/tmp` files rather than overwriting the
archived evidence.

```sh
cd /home/mfuntowicz/workspace/zztok-rd/nfc3
bash tools/unicode-data/fetch.sh

# Run the targeted filters enumerated in NFC-REPORT.md §Reproduction.
# Each invocation is safety/parity coverage, not a throughput sample.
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
  > /tmp/zztok-bench-runs/nfc3-reproduction-results.jsonl

~/.zig/latest/zig build-exe -OReleaseFast \
  tools/nfc3_summary.zig -femit-bin=/tmp/nfc3_summary
/tmp/nfc3_summary \
  /tmp/zztok-bench-runs/nfc3-reproduction-results.jsonl \
  /tmp/zztok-bench-runs/nfc3-reproduction-summary.json
```

The completed natural battery has separate retained entry points:
`nfc-bench-results/screening-battery/run-battery.sh` for R/localized-R and
N1/N2, and `nfc-bench-results/n3-second-pass/run-n3-battery.sh` for fused N3.
Both scripts preserve their historical `ROOT`, manifest, warmup, binary,
analyzer, and bench-lock settings; adjust those paths for a fresh checkout.
Their existing `runs/*/summary.json` files and `nfc_analyze.zig` commands are
the archival reanalysis path. Fresh runs must use new output directories.

x86 assembly-only qualification used `build-obj -OReleaseFast` with
`-target x86_64-linux -mcpu=x86_64_v3` for AVX2 and `x86_64_v4` for AVX-512,
followed by `objdump -d`. The exact export probes and commands are preserved in
`docs/research/nfc-n1n2.md`; successful cross-compilation is not native hardware
qualification.

## 10. Final per-target decisions

“Experimental” for N1/N2 means diagnostic-only dispatch to the real prefilter
followed by R, not production NFC bypass. R is the simplest safe fallback for
every row.

| Variant / target | Decision | Decisive evidence | Outstanding failures or missing qualification |
|---|---|---|---|
| N1 portable scalar / A725 | **experimental (diagnostic-only)** | Exhaustive parity; battery aggregate ratios 0.938/0.857/0.915 by size are non-ranked | Fused integration, cycles/byte |
| N1 NEON / A725 | **experimental (diagnostic-only)** | Native gates pass; battery aggregate ratios 0.983/0.980/0.954 are non-ranked | End-to-end promotion gates |
| N1 SVE2 VL=16 / A725 | **experimental (diagnostic-only)** | Native gates pass; battery aggregate ratios 0.946/0.964/0.953 are non-ranked | Constant-hoisting evaluation; no promotion |
| N1 AVX2 / AVX-512 / x86 | **pending** | Cross-compiled expected instructions only | Native correctness and performance |
| N1 / Cortex-X925 | **pending** | No X925 worker exposed | All native measurements |
| N2 page-256 / A725 | **experimental (diagnostic-only)** | Exact behavior; selected tables 7,168 B; battery ratios 0.935/0.911/0.851 are non-ranked | Production G5, fused bypass |
| N2 other pages and direct bitmap / A725 | **experimental controls** | Exact on all scalars; complete battery parity; no page-size winner from non-ranked aggregates | Direct bitmap is not resource-competitive; no promotion |
| N2 / x86 or X925 | **pending** | No native qualification on those targets | Native correctness and performance |
| N3a / A725 | **reject** | Initial aggregate 0.737× [0.704, 0.815]; second-pass 64 KiB/512 B/short ratios 1.119×/1.194×/1.007× have no passing cell | No production promotion; R retained |
| N3a / x86 or X925 | **pending** | Not measured natively | No claim beyond A725 rejection |
| N3b / A725 | **experimental** | Initial aggregate 1.740× [1.669, 1.947]; second-pass 64 KiB 1.170× [1.089, 1.362], exact parity | Bengali 0.942×, Tamil 0.782×, other short-cell corpus failures, 512 B p99 about 3.60× R; final qualification |
| N3b / x86 or X925 | **pending** | Not measured natively | Native correctness and complete G6 qualification |
| Production dispatch / all targets | **enable unchanged R** | Completed battery promotes no candidate; R remains the verified fallback | True F, independent S, final-qualification, and target-specific pending cells |

## 11. Outstanding work and dominant stage

Outstanding items are exact, not implicit: implement true F and independent S;
preserve the completed battery's raw evidence; run any future final N3b
evaluation with at least 15 pairs and adequately sampled short requests/p99;
measure production-cache cells; finish shipped-artifact G5 accounting; and
qualify x86 and X925 natively. None of these pending items is treated as a
passing gate, and no planned battery cell remains unmeasured.

**The stage accounting for the most cycles cannot currently be identified in
measured cycles per raw input byte.** The result rows leave cycles/byte null,
and whole-process PMU output must not be divided by isolated NFC bytes. The
matched N3a beginning-edit controls establish that exact staged NFC plus full-
unit scanner replay dominates that cliff; they do not establish a global stage
ranking for production R. The localized-R comparison shows substantial work
already avoided by R but is not true-F evidence. A valid next attribution run
must isolate R's localized NFC, pre-token scanning, and downstream BPE in the
final binary with phase-scoped counters and the same raw-byte denominator.
