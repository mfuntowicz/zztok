# E6 — Aho–Corasick-driven Viterbi for T5 Unigram

## Result

E6 is implemented behind the research switch; the default remains `current`.
E6a (`ac_outputs`, full arrays) is a **workload-specific opt-in**. E6b
(`ac_outputs` plus the tagged score ring) remains **experimental**. Neither is
promoted to the default: the geometric mean of the three corpus median-throughput
ratios is 1.0901 for E6a and 1.0318 for E6b, but Chinese regresses and the
added memory/dispatch tradeoff remains workload-dependent.

All final AC differential rows passed with zero ID mismatches. Lattice edge
multisets were compared before any AC throughput measurement.

## Production environment interface

The production Unigram model loader now resolves these process environment
variables at load time (including engine and C-ABI construction):

- `ZZTOK_UNIGRAM_KERNEL=current|ac_outputs` (default `current`).
- `ZZTOK_UNIGRAM_LAYOUT=full|ring` (default `full`; `ring` requires AC).
- `ZZTOK_DOMINANCE=off|audit|certified` (default `off`; `certified` requires
  `ac_outputs`). Invalid combinations fail model loading instead of silently
  falling back.

Unset variables retain current/off and allocate no AC matcher or dominance
audit. Non-default loads log the resolved backend. `Model.backendReport()`
records raw input bytes and AC/certified fractions; the same counters are
available to the HF/tokbench C path through `zztok_unigram_backend_report` in
`include/zztok.h`.

Production smoke passed for all supported paths: unset current/off, AC full,
AC ring, and AC certified. IDs were identical to current on a fixture with
both real suppressible pieces. AC and certified counters were 24/24 input
bytes (fraction 1.0), and terminals 6385/8853 were actively suppressed.
`current+ring` and `current+certified` were rejected cleanly. The tests also
found and fixed an environment-error ownership rollback double free; the
permanent test now runs under `ReleaseSafe` with the testing allocator. Logs
are `e6-results/env-*.log` and the summary is `e6-results/env-smoke.json`.
Direct `zig run`/`zig test` reproduction commands below include `-lc`; the
build modules link libc explicitly for process-environment lookup.

```sh
# Unset control; repeat with AC/certified values as needed.
env -u ZZTOK_UNIGRAM_KERNEL -u ZZTOK_UNIGRAM_LAYOUT -u ZZTOK_DOMINANCE \
  ~/.zig/latest/zig run -lc -OReleaseSafe \
  --dep zztok -Mroot=tools/smoke_unigram_env.zig -Mzztok=src/root.zig

ZZTOK_UNIGRAM_KERNEL=ac_outputs ZZTOK_UNIGRAM_LAYOUT=ring \
ZZTOK_DOMINANCE=certified \
  ~/.zig/latest/zig run -lc -OReleaseSafe \
  --dep zztok -Mroot=tools/smoke_unigram_env.zig -Mzztok=src/root.zig
```

## Frozen problem and controls

- Base: `2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c`.
- Zig: 0.17.1; measurement optimization: `ReleaseFast`; baseline
  aarch64-linux target with the scalar Viterbi kernels (no SIMD variant).
- Model: `vendor/tokbench/data/models/t5-base/tokenizer.json`, 1,389,353 bytes,
  SHA-256 `d2acde0d8d71dd30a711834b07781b9c89feaac33fd332f60507699282740066`.
- tokbench: `76d9f254678d52fb7bd8765b7a3af9eb4b91699e`.
- Corpora revision: `bafa2fb4795b3bff1ae0c883c9abcb016fdc5964`; each benchmark
  uses one whole file, not a sampled slice.
- Oracle: `hf-tokenizers/tokenizers 0.23.1`; golden dataset revision
  `d6602dc1b50ec5ebf37c4ba0787d5e166c538222`.
- Production 256-entry pretoken cache in all throughput rows;
  `add_special_tokens=false`, raw added tokens active, no automatic EOS.
  Inputs and tests are deterministic; no random seed was used.
- CPU: one Cortex-A725, CPU index 0, MIDR `0x00000000410fd871`, WSL2
  aarch64. No PMU counters were collected.
- Source-only dirty diff SHA-256:
  `f1b55a80258e2752ff04ee095a962ce1e11d1159b6479f9bc4031d1f370cc33c`.

The pinned recurrence is the Tokenizers 0.23.1 start-oriented, deterministic
one-best DP: UTF-8 scalar starts, f64 weights and accumulation, strict
improvement, and a one-scalar unknown candidate exactly when the original
vocabulary has no one-scalar piece at that start. Unknowns fuse at emission.
The legacy T5 fixture has no byte fallback. Character mapping, normalization,
metaspace, pretokenization, added-token matching, caching, and public invocation
boundaries are unchanged.

Before layout changes, the unmodified production control was measured through
`bench-lock.sh`: **35.101 MB/s** median on English (five trials,
33.419–35.317 MB/s). This is preserved in `e6-results/control.log` and
`/tmp/zztok-bench-runs/E6-current-control-20261213T235811Z.json`. The final
English paired control median was 30.610 MB/s under different measurement
conditions. This 35.101→30.610 control drift means the paired comparisons are
valid for their shared conditions but do **not** establish production-relative
gains against the frozen build or across the two setups.

## Implementation

`src/unigram/ac.zig` adds immutable AC metadata over the existing validated
forward byte trie, so the current enumerator and AC use identical normalized
spellings, token IDs, scores, and terminal ownership.

- Failure links are constructed breadth-first. Each output link targets the
  nearest proper terminal ancestor. Terminal payloads contain ID, byte length,
  score bits, a presence bit, and a search-eligibility flag.
- The existing importer rejects duplicate surfaces and empty pieces. Output
  chains have strictly decreasing depth, so no terminal can be emitted twice.
  Table validation rejects bad references, non-nearest output links, cycles,
  bad counts, and empty-token terminals.
- A legal-position map stores each endpoint's preceding scalar boundary for
  O(1) lookup. `UnitFact` independently records the original vocabulary's
  one-scalar token ID and presence bit.
- E6a uses full SoA score, predecessor, and reachability arrays. A real
  reachability bit makes zero and negative-infinity scores valid states.
- E6b keeps `max_edge_span + 1` score slots, including the four-byte unknown
  span in the bound. Slots carry absolute-index tags; all predecessor records
  remain available for integer-offset reconstruction.
- AC outputs visit decreasing suffix lengths at a fixed end, hence ascending
  start offsets, matching oracle insertion order. The unknown start is the
  greatest legal boundary before the endpoint, so its post-output relaxation
  also matches reference order. `BackEdge.predecessor` is the explicit
  equal-score secondary key: the smaller start wins, while equal starts retain
  insertion order. Token-ID order and epsilons are never used. Score-sensitive
  helpers use `@setFloatMode(.strict)`.
- The existing certified whole-piece bypass is retained and counted. It is not
  a fallback to `current`; `ac_current_fallbacks` stayed zero.

### E7 handoff only

E7 can inspect `Terminal.eligible` when considering suppression of a search
entry. It must independently consult `PositionMap.units[start]`: clearing an
eligible search terminal must not erase the original one-unit fact that
controls unknown insertion. No dominance proof or E7 suppression is
implemented here.

## Correctness evidence

The debug trace emits `(begin, end, id, score_bits, kind, insertion_order)` and
a reachable/winner record for every endpoint. Comparison first sorts and
compares complete edge multisets without using traversal order, then compares
winning predecessors and f64 score bit patterns.

Passed checks:

1. All five §7.5 rows: `a,b` beats `ab=-3`; direct `ab=-2` wins its tie;
   `a,aa` wins the `aaa` tie; `ab` without `a` has both the long edge and the
   one-unit unknown edge; an unknown run followed by a known token fuses and
   emits the expected IDs.
2. One-ulp near-ties in both directions, reachable negative infinity, adjacent
   combining marks, metaspace, long repeated prefixes, missing unknown IDs,
   duplicate/empty/invalid-UTF-8/non-finite vocabulary entries, and injected
   malformed AC links.
3. 363 exhaustive inputs over `a`, `b`, and an unknown emoji against a
   suffix-rich synthetic dictionary, for both full and ring variants.
4. Real T5 normalized pretokens from adversarial probes and **all pretokens of
   the complete English, Chinese, and Math-LaTeX corpora**: identical
   current/E6a edge multisets, winners, score bits, and IDs. The full-corpus
   run is logged in `e7-results/audit.log`; ring parity covers the toy and
   adversarial/context differentials.
5. Full public ID arrays, compared element by element, on English, Chinese,
   Math-LaTeX, and adversarial added-token/Unicode probes.
6. 1,406 HF 0.23.1 golden records (`core_grammar`, `pathological`, and
   `corpus_sample`) against each AC variant: zero ID or decoded-byte
   mismatches.
7. Six successive pretokens crossing the ring capacity passed absolute-tag
   validation after every reuse; no stale tag survived a shorter or longer
   successor.
8. Direct T5 DP differentials on 16 KiB of normalized English pretokens ran
   without a cache or certified bypass. Both AC variants performed real
   relaxations (`ac_candidate_edges > 0`, zero bypasses) with identical IDs.
9. Selecting `current` left masked, compact, and dominance-audit allocations
   null. The isolated direct-current/dispatch comparison used two 15-trial
   blocks: direct/dispatch was 1.0206 [0.9769, 1.0663], so dispatch cost is not
   statistically resolved and zero overhead is not claimed.

Trace winner comparisons cover normalized byte predecessor spans. The public
API exposes IDs rather than original-text offsets; this legacy T5 fixture has
no byte-fallback path. The exact test transcript is
`e6-results/differential-tests.log`. No AC image serializer was added;
malformed imported JSON vocabulary and injected compiled table corruption are
the applicable failure cases.

## Matcher and candidate statistics

| Quantity | Measured value |
|---|---:|
| AC states | 82,672 |
| Failure links | 82,671 |
| Output links | 81,273 |
| Entries required by per-state flat output lists | 198,832 |
| Incremental immutable AC bytes | 3,306,880 |
| T5 maximum output-list length | 8 |

The flat-entry count is the compile-time storage comparison for E6c; a flat
runtime variant was not measured. Output links avoid materializing those
198,832 per-state entries.

English diagnostics cover all 876,605 normalized pretokens:

| Quantity | Value |
|---|---:|
| Certified bypasses | 644,122 |
| Actual AC DP calls | 232,483 |
| Bytes through AC DP | 2,232,449 |
| Known edges | 3,292,360 |
| Unknown edges | 1,512 |
| Total candidates z | 3,293,872 |
| z / DP byte | 1.475452 |
| Maximum output list | 8 |
| Fallbacks to current | 0 |

The candidate-bound synthetic dictionary contains every `a` prefix through
length 64. For a 256-byte input, both variants enumerate 14,368 known edges,
**z/n = 56.125**, with maximum output-list length 64. Ring tags were checked
well beyond their 65-slot capacity.

## Scratch memory

These are measured retained capacities, not whole-worker peak RSS. The real
row uses the longest English pretoken (183 bytes).

| Input | Current | E6a full | E6b ring | Ring saving vs full |
|---|---:|---:|---:|---:|
| Longest English pretoken | 6,744 B | 9,740 B | 7,624 B | 2,116 B (21.72%) |
| Candidate-bound 256 B | not measured | 13,337 B | 11,296 B | 2,041 B (15.30%) |

E6b's 7,624-byte English scratch is **880 bytes (13.05%) larger than current**,
before accounting for the shared 3,306,880-byte matcher. The memory saving is
therefore strictly E6b-versus-E6a, not E6b-versus-current. The incremental
shared matcher is separate from per-worker scratch. Whole-worker peak memory
and ten-worker resident totals remain unmeasured.

## Throughput

All timing commands went through `bench-lock.sh`. Variants rotated launch order
inside each process and used the same whole input, production cache policy,
materialized IDs, and output verification. The tables combine both same-code
blocks: 30 trials per variant and corpus. No outlier was removed. Spread is
minimum–maximum per-trial throughput.

| Corpus | Current median (spread), MB/s | E6a median (spread), MB/s | E6b median (spread), MB/s |
|---|---:|---:|---:|
| English | 30.610 (27.577–34.218) | 34.362 (30.272–38.968) | 34.113 (30.105–37.822) |
| Chinese | 52.897 (45.390–57.927) | 51.929 (41.344–56.177) | 47.337 (44.219–54.556) |
| Math-LaTeX | 31.799 (27.699–38.085) | 37.375 (32.316–39.795) | 35.021 (31.729–39.825) |

The paired statistic is $\exp(-\operatorname{mean}\log(t_X/t_R))$ with a
paired Student-t 95% interval on log elapsed time. Across the three corpora,
the geometric mean of these per-trial paired speedups is **1.0789 for E6a**
and **1.0293 for E6b**. This estimator is distinct from the geometric mean of
corpus median-throughput ratios (1.0901 and 1.0318); neither is presented as
the other.

| Corpus | E6a paired speedup [95% CI] | E6b paired speedup [95% CI] |
|---|---:|---:|
| English | 1.1159 [1.0827, 1.1500] | 1.1092 [1.0784, 1.1408] |
| Chinese | 0.9671 [0.9406, 0.9944] | 0.8983 [0.8747, 0.9225] |
| Math-LaTeX | 1.1637 [1.1240, 1.2049] | 1.0943 [1.0645, 1.1248] |

Every raw per-trial `elapsed_ns`, input-byte count, ID count, and throughput is
in `e6-results/*-b1.log` and `*-b2.log`. `e6-results/summary.json` contains the
§11 machine-readable rows, hashes, decisions, and explicitly null unmeasured
cells. Earlier screening logs are retained separately and are not mixed into
the final table.

## Decisions

- **E6a — workload-specific opt-in.** English and Math-LaTeX have favorable
  paired intervals and the three-corpus geometric-mean median gain is 9.01%.
  Chinese is nevertheless the strongest failing workload: its median regresses
  1.83%, with paired speedup 0.9671 [0.9406, 0.9944]. That regression and the
  3.3 MB incremental table require investigation before default promotion;
  whole-worker and ten-worker memory are also still unmeasured.
- **E6b — experimental.** It reduces retained scratch **relative to E6a**, and
  English/Math-LaTeX are faster in this sample, but Chinese's median regression
  is 10.51% and its geometric mean of corpus median ratios is only 1.03176.
  It must not become a default. Because its measured scratch is 13.05% larger
  than current before the shared matcher, there is no supported
  memory-constrained deployment recommendation against current; any memory
  niche claim is restricted to E6b replacing E6a.
- **E6c/E6d — unmeasured optional variants.** No throughput or promotion claim
  is made.
- **Default — current.** `unigram_kernel=ac_outputs` is required to engage AC;
  `unigram_layout=ring` selects E6b. Invalid combinations are rejected.

## Remaining bottleneck

Cycles per raw input byte were not measured, so no PMU bottleneck claim is
made. The frozen control's stage profile attributed 54.64% of elapsed time to
Viterbi; the synthetic prefix case separately demonstrates that output-chain
relaxation becomes candidate-bound at z/n = 56.125.

## Reproduction

Run from `/home/mfuntowicz/workspace/zztok-rd/unigram`. The throwaway roots are
intentionally gitignored and may be removed after the targeted checks.

```sh
printf 'test { _ = @import("src/unigram/viterbi.zig"); }\n' > .e6_root.zig
~/.zig/latest/zig test -lc -ODebug -Mroot=.e6_root.zig

printf 'test { _ = @import("src/unigram/root.zig"); }\n' > .e6_model_root.zig
~/.zig/latest/zig test -lc -OReleaseFast -Mroot=.e6_model_root.zig --test-filter E6
```

Interleaved throughput (repeat for `chinese.txt` and `math-latex.txt`):

```sh
/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh bash -lc '
  cd /home/mfuntowicz/workspace/zztok-rd/unigram
  taskset -c 0 ~/.zig/latest/zig run -lc -OReleaseFast \
    --dep zztok -Mroot=tools/bench_e6.zig -Mzztok=src/root.zig -- \
    --all --runs 15 --corpus fixtures/english.txt'
```

Environment dispatch, diagnostics, and candidate-bound counters:

```sh
unigram_kernel=ac_outputs unigram_layout=ring \
  /home/mfuntowicz/workspace/zztok-rd/bench-lock.sh bash -lc '
    cd /home/mfuntowicz/workspace/zztok-rd/unigram
    taskset -c 0 ~/.zig/latest/zig run -lc -OReleaseFast \
      --dep zztok -Mroot=tools/bench_e6.zig -Mzztok=src/root.zig -- \
      --runs 5 --corpus fixtures/english.txt'

/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh bash -lc '
  cd /home/mfuntowicz/workspace/zztok-rd/unigram
  taskset -c 0 ~/.zig/latest/zig run -lc -OReleaseFast \
    --dep zztok -Mroot=tools/bench_e6.zig -Mzztok=src/root.zig -- \
    --diagnostics --corpus fixtures/english.txt'
```

Current-dispatch isolation (16 KiB normalized English, 1024 repetitions per
trial):

```sh
/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh bash -lc '
  cd /home/mfuntowicz/workspace/zztok-rd/unigram
  taskset -c 0 ~/.zig/latest/zig run -lc -OReleaseFast \
    --dep zztok -Mroot=tools/bench_e6_isolation.zig -Mzztok=src/root.zig'
```

Per-run lock manifests are under `/tmp/zztok-bench-runs/E6-*.json`.
Repo-wide tests, formatting, and LSP were deliberately left to the integration
owner. Targeted Debug and ReleaseFast checks above passed.

---

# E7 — Prove and suppress dominated Unigram pieces

## Result and decision

E7 is implemented with `dominance=off|audit|certified` (default `off`),
`dominance_layout=masked|compact`, and the independent
`dominance_guard=off|runtime` diagnostic switch. It composes with both
`unigram_kernel=current` and `unigram_kernel=ac_outputs`, including the E6
full/ring layouts.

Only **two of 31,855 ordinary multi-unit T5 pieces** had a strictly better
ordinary witness. Both received static certificates. Their full-lattice
frequency is 439 pruning opportunities in 20,855,201 enumerator-output edges
(0.002105%), not necessarily eliminated matcher-output visits. Production
bypasses leave 218 actually skipped relaxations. The certified variants
therefore remain **removed from production consideration**: masked suppression
has no reproducible throughput win, while compact rebuilding is significantly
slower on every measured corpus and uses more memory. The runtime guard stays
an **experimental diagnostic**, not a global-removal justification.

## Audit and witnesses

The audit excludes all 103 added/control IDs, the unknown ID, single-scalar
pieces, and special aliases. The pinned T5 model has no byte-fallback,
required/user-defined, or additional special-scoring entries. Every remaining
multi-unit piece is sorted by scalar length, byte length, and ID. Its exact
imported surface is replayed with only that terminal disabled; no
normalization, dummy prefix, or artificial boundary is introduced.

Witnesses must contain at least two known ordinary pieces, cover the identical
byte interval, contain no unknown edge, and use strictly shorter pieces. The
simple variant retains every referenced witness (including revoking an earlier
suppression if a longer witness later requires it). The separate recursive
variant expands shorter raw witnesses and re-proves the resulting ordered f64
sum. Recursive expansion found the same two flat witnesses in this model, so
recursive throughput is explicitly unmeasured.

| Direct piece | Ordered witness | Exact mathematical margin | Pruning opportunities |
|---|---|---:|---:|
| 6385 `▁Its` | 94 `▁It`, 7 `s` | 713823 × 2^-22 | 90 |
| 8853 `▁mes` | 140 `▁me`, 7 `s` | 572999 × 2^-22 | 349 |

| Audit counter | Simple | Recursive |
|---|---:|---:|
| Ordinary multi-unit pieces | 31,855 | 31,855 |
| Raw positive-margin candidates | 2 | 2 |
| Eligible candidates | 2 | 2 |
| Statically proven | 2 | 2 |
| Unsupported arithmetic | 0 | 0 |
| Proven but never visited | 0 | 0 |

`e7-results/certificates.json` and `recursive-certificates.json` contain every
witness span and score bit, exact dyadic margins, direct and per-step intervals,
error bounds, dependency IDs, and corpus frequencies. An independent rational
arithmetic check recomputed both margins and error-adjusted margins exactly;
both remain strictly positive.

## Static proof note

The certificate uses at most 4,096 input bytes. Every edge is nonempty and
consumes **at least one scalar**, so a path has **at most 4,096 additions**. The
maximum absolute weight includes
`min_score - 10`, so the symmetric score enclosure covers every real path sum.
The enclosure then replays up to 4,096 outward-rounded magnitude additions,
including an adjacent-spacing error after every addition. Inputs longer than
4,096 bytes bypass pruning entirely and use the original masked matcher.

For each direct or witness addition, the proof records an outward interval of
possible incoming scores and of the exact sum. Its absolute rounding-error
bound is the largest adjacent binary64 spacing over that enclosure. Prior
interval width and error are propagated into the next addition. Exact signed
integers times powers of two represent every binary64 input and error. If

$$\Delta - (e_{direct} + \sum_i e_i) \le 0,$$

the candidate is retained. A strict positive result proves that the known
witness is better for every incoming score in the domain. Since rounded
addition is monotone and deterministic, an optimal intermediate predecessor
can only improve that witness; there is no additional stochastic or sampling
state. Unsupported overflow, subnormal behavior, or inconclusive exact
arithmetic keeps the terminal active.

The required regression uses incoming $-2^{54}$, direct weight $-2$, and two
$-0.5$ witness weights. Exact arithmetic gives $\Delta=1$, but binary64 rounds
all three results to $-2^{54}$. The runtime guard therefore keeps the direct
long piece; the static certificate is inconclusive at that domain. This test
passes alongside the two real T5 certificates.

## Preservation and compact rebuilding

The vocabulary strings, external IDs, stored scores, `min_score`, unknown
penalty, decode table, and public membership are unchanged. Only terminal
search eligibility changes. Original one-unit facts remain present, so
suppression cannot introduce an unknown edge or alter unknown fusion. A
mismatched vocabulary/score digest, sampling, n-best, dropout, or modified-score
mode disables pruning and is rejected.

The masked matcher retains the original 82,672 states and visits masked output
payloads before skipping them. The compact build removes suppressed terminal
payloads, reconstructs the active trie, and recomputes BFS failure/output links;
longer-piece paths remain intact. Its resources are measured separately:

| Configuration | Matcher states | Standalone matcher bytes | Original masked fallback retained | Total simultaneous bytes, including audit |
|---|---:|---:|---:|---:|
| Masked | 82,672 | 3,306,880 | Not applicable | 3,439,744 |
| Compact | 82,671 | 4,713,266 | **Yes: 3,306,880 bytes** | **8,153,010** |

The audit tables themselves use 132,864 bytes. The original trie is retained
for current Viterbi and decoding, and the **original masked AC matcher remains
resident specifically for oversized-input fallback**. The standalone matcher
size difference is 1,406,386 bytes, but enabling compact actually allocates an
additional 4,713,266 bytes while retaining that fallback matcher.

All 32,100 original IDs decode identically before and after certification. A
5,000-byte synthetic input exercised the domain fallback. Current and E6
lattices matched in left/right contexts, repeated witnesses, adjacent Unicode,
masked and compact modes. Full public IDs matched on all three corpora, and
1,406 HF golden records matched IDs and decoded bytes for current and AC
certified variants. Exact 4,096/4,097-byte tests placed each real suppressible
piece at the final boundary: the direct terminal is absent at 4,096 and its
complete off-mode edge multiset is restored at 4,097 for current, AC full, and
AC ring in both masked and compact modes. The rounding-inconclusive `ab`
counterexample also remains present after compact construction, proving that
an inconclusive occurrence cannot disappear merely because a compact matcher
was built.

## Visited and guarded edges

| Corpus | Masked skipped relaxations | Guard checks | Guard skipped relaxations | Domain fallbacks |
|---|---:|---:|---:|---:|
| English | 129 | 129 | 129 | 0 |
| Chinese | 0 | 0 | 0 | 2 |
| Math-LaTeX | 89 | 89 | 89 | 0 |
| **Total** | **218** | **218** | **218** | **2** |

The 439-edge audit count measures pruning opportunities in full-lattice
enumerator output before certified whole-piece bypasses; 218 measures actual
skipped relaxations after those bypasses. Masked suppression does **not**
eliminate the corresponding matcher-output visits: masked outputs are still
visited before their relaxations are skipped. Compact construction can remove
those output visits, with the separate costs measured here. The guard replays
each witness at the actual incoming score and skipped every one of those 218
relaxations. It is benchmarked independently below.

## Throughput

Fifteen interleaved trials per variant and corpus used the production cache,
complete IDs, and per-trial output verification. Medians below are decimal
MB/s; raw spreads and elapsed nanoseconds are in `e7-results/summary.json` and
the corpus logs.

| Variant | English | Chinese | Math-LaTeX |
|---|---:|---:|---:|
| Current off | 31.394 | 51.782 | 32.037 |
| Current certified/masked | 29.941 | 52.084 | 31.830 |
| AC off | 32.148 | 49.084 | 34.387 |
| AC certified/masked | 33.342 | 48.011 | 34.333 |
| AC certified/compact | 30.152 | 46.351 | 32.254 |
| Current runtime guard | 30.795 | 51.228 | 31.144 |
| AC runtime guard | 32.555 | 49.884 | 34.022 |

Paired speedups use $\exp(-\operatorname{mean}\log(t_X/t_R))$ and a Student-t
95% interval, against the corresponding off kernel.

| Comparison | English | Chinese | Math-LaTeX |
|---|---:|---:|---:|
| Current certified / off | 0.9687 [0.9424, 0.9959] | 1.0003 [0.9694, 1.0322] | 0.9911 [0.9605, 1.0227] |
| AC masked / off | 1.0220 [0.9933, 1.0514] | 0.9925 [0.9379, 1.0501] | 1.0121 [0.9702, 1.0557] |
| AC compact / off | 0.9189 [0.8779, 0.9619] | 0.9162 [0.8422, 0.9968] | 0.9508 [0.9127, 0.9905] |
| Current guard / off | 0.9632 [0.9215, 1.0068] | 0.9782 [0.9453, 1.0122] | 0.9756 [0.9501, 1.0018] |
| AC guard / off | 0.9934 [0.9510, 1.0377] | 1.0171 [0.9576, 1.0803] | 0.9938 [0.9513, 1.0382] |

These comparisons measure the cost of **enabling** pruning, not the cost of
carrying E7 hooks while disabled. A separate compile-time control removes only
the E7 hooks while preserving the E6 implementation and direct-current entry.
Across two independent 15-trial blocks (1,024 repetitions of a 16 KiB normalized
English input per trial), E7-off/pre-E7 throughput is **0.9733 [0.9490, 0.9982]**.
Thus the measured carrying cost is about 2.67%, and it is reported separately
from the enabling costs above. Both configurations leave AC matcher and audit
allocations null. Raw data and block intervals are in
`e7-results/off-control.json` and `off-control-b*.log`.

### Decisions by variant

- **Current certified — remove.** English is significantly slower; Chinese and
  Math-LaTeX are parity within their intervals, and only 218 relaxations are
  skipped.
- **AC masked — remove.** Its point estimates are near parity and every
  interval includes 1.0. There is no verified throughput improvement to pay
  for the audit tables and mask checks.
- **AC compact — remove.** It is significantly slower on all three corpora and
  allocates 4,713,266 additional resident bytes while retaining the original
  masked matcher for fallback. Compactness of terminal payloads does not imply
  lower total memory or better locality.
- **Runtime guard — experimental diagnostic only.** It validates actual-score
  behavior but has no robust speed advantage and is not a global-pruning proof.
- **Recursive witnesses — experimental, throughput unmeasured.** Both real
  certificates are already flat, so there is no measured runtime claim.
- **Default — off.** No audit or matcher construction occurs for ordinary
  production selection.

## E7 reproduction

Run from `/home/mfuntowicz/workspace/zztok-rd/unigram`.

```sh
printf 'test { _ = @import("src/unigram/dominance.zig"); _ = @import("src/unigram/audit.zig"); }\n' > .e7_root.zig
~/.zig/latest/zig test -lc -ODebug -Mroot=.e7_root.zig

printf 'test { _ = @import("src/unigram/root.zig"); }\n' > .e7_model_root.zig
~/.zig/latest/zig test -lc -OReleaseFast -Mroot=.e7_model_root.zig --test-filter E7

~/.zig/latest/zig run -lc -OReleaseFast \
  --dep zztok -Mroot=tools/audit_e7.zig -Mzztok=src/root.zig
```

Benchmark and diagnostics (repeat with `chinese.txt` and `math-latex.txt`):

```sh
/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh bash -lc '
  cd /home/mfuntowicz/workspace/zztok-rd/unigram
  taskset -c 0 ~/.zig/latest/zig run -lc -OReleaseFast \
    --dep zztok -Mroot=tools/bench_e7.zig -Mzztok=src/root.zig -- \
    --all --runs 15 --corpus fixtures/english.txt'

/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh bash -lc '
  cd /home/mfuntowicz/workspace/zztok-rd/unigram
  taskset -c 0 ~/.zig/latest/zig run -lc -OReleaseFast \
    --dep zztok -Mroot=tools/bench_e7.zig -Mzztok=src/root.zig -- \
    --diagnostics --corpus fixtures/english.txt'
```

Example explicit environment selection:

```sh
unigram_kernel=ac_outputs unigram_layout=full \
dominance=certified dominance_layout=compact dominance_guard=off \
  /home/mfuntowicz/workspace/zztok-rd/bench-lock.sh bash -lc '
    cd /home/mfuntowicz/workspace/zztok-rd/unigram
    taskset -c 0 ~/.zig/latest/zig run -lc -OReleaseFast \
      --dep zztok -Mroot=tools/bench_e7.zig -Mzztok=src/root.zig -- \
      --runs 5 --corpus fixtures/english.txt'
```

Isolated pre-E7 versus E7-off control:

```sh
/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh bash -lc '
  cd /home/mfuntowicz/workspace/zztok-rd/unigram
  taskset -c 0 ~/.zig/latest/zig run -lc -OReleaseFast \
    --dep zztok -Mroot=tools/bench_e7_off.zig -Mzztok=src/root.zig'
```

E7 lock manifests are `/tmp/zztok-bench-runs/E7-*.json`. Test transcripts,
full-corpus lattice evidence, certificates, and all raw trials are retained in
`e7-results/`. Repo-wide gates remain assigned to the integration owner.
