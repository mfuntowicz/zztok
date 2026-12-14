# Tokenizer algorithm experiments E1–E8

## Final status

This is the final report for the eight-experiment algorithm guide. The starting
production implementation is `R` at commit
`2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c`.
The integrated research tree was reviewed and pushed as `11d5216`; the merge and
integration history is recorded in `DEV_BOOK.md` §8n. All work was subsequently
merged to `main`. The merged-tree repo-wide `zig build test` exited 0, including
the registered NFC N3 suite (`/tmp/gate-main-final2.log`, `FINAL2_EXIT=0`).
Judges approved 8/8 E-wave experiments and 3/3 NFC deliverables, and the
implementation advisor FIX items were landed and re-gated (`DEV_BOOK.md` §8n;
`/tmp/advisor-final-RD.md`; `/tmp/advisor-final-NFC.md`). These are research-
delivery approvals, not production promotion of an experiment.

**No E1–E8 candidate is promoted into an ordinary production kernel.** The production defaults remain
WordPiece `current`, BPE `ranked`, Unigram `current` with dominance `off`, and
sequential block processing. E5 and the research-only E8 APIs are additive.

The final decisions are:

- **E1:** remove/experimental.
- **E2:** remove.
- **E3:** remove.
- **E4:** experimental; ranked BPE stays production.
- **E5:** E5a/E5b workload-specific opt-in; E5c experimental.
- **E6:** E6a workload-specific opt-in; E6b experimental.
- **E7:** remove.
- **E8:** exact scan with convergence is a workload-specific opt-in only;
  naive exact scan and speculation are not production candidates.

The detailed evidence is in `docs/research/e1-e3-wordpiece.md`,
`docs/research/e4-e5-bpe.md`, `docs/research/e6-e7-unigram.md`, and
`docs/research/e8-blocks.md`. `DEV_BOOK.md` §§8m–8n is the integration and x64
journal. Decisions in this report are final; a missing PMU or held-out cell is
reported as unmeasured rather than estimated.

## 1. Frozen contract, fixtures, and evidence

### 1.1 Common measurement contract

The family worktrees were `zztok-rd/{wordpiece,bpe,unigram,blocks}`. Native
screening used Zig 0.17.1, `ReleaseFast`, one Cortex-A725 unless E8 explicitly
used eight, CPU 0, MIDR `0x00000000410fd871`, and
`/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh` to serialize timing.
Candidate/control order was rotated or interleaved. Unless a section says
otherwise, five trials are screening evidence and do not support a 95% CI.
Whole-worker RSS, true PMU cycles per raw byte, X925 throughput, and several
startup costs were not measured; corresponding machine-row fields are null.

The controls are distinct and are not relabeled after measurement:

| Control | Meaning |
|---|---|
| `R` / `current` | Starting production pipeline at `2cef2a0`, including the Wave-4 kernels |
| `L` | Scalar LinMaxMatch over finalized normalized WordPiece words |
| `ranked` | Deterministic ranked BPE over one finalized byte-level piece |
| Unigram `current` | Pinned start-oriented binary64 Viterbi, including the production cache/bypass policy stated for each run |
| `sequential` | Sequential delimiter-transducer execution for E8 |
| `independent` | Equal-core E8 control that cuts only at proven independent boundaries |

Correctness used full ID or event comparisons, model-stage oracles, and the
pinned Hugging Face oracle where applicable. Direct DAT hits, resolved actions,
fallbacks, repairs, and rejected bytes are separate categories; an opt-in that
never resolves to its candidate is a failed experiment, not a hidden fallback.

### 1.2 Model and corpus identities

| Asset | Identity |
|---|---|
| BERT base uncased `tokenizer.json` | SHA-256 `ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98` |
| Qwen3.5-4B `tokenizer.json` | SHA-256 `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |
| T5 base `tokenizer.json` | 1,389,353 bytes; SHA-256 `d2acde0d8d71dd30a711834b07781b9c89feaac33fd332f60507699282740066` |
| English fixture | 5,247,644 raw bytes; SHA-256 `dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196` |
| E3 training/evaluation boundary | Raw byte 2,623,948; training digest `e66eda557008aaf0428a4bf7a29441244f843e4bd1476a300c6a8acebc03c800`; evaluation digest `2b3901661b9dc419b881d5ce5f5ecfebf882cb4933f48f98211396aa4ef13bfd` |
| E3 slice manifest | SHA-256 `2abf16fbfc1e47cbcb6b3cd7cf65470a026b343f5f83c81a3ce3f4ec1b61ba8c` |
| E4 residual-trace slice manifest | SHA-256 `48720fce70a9e7015cbabea898ad4139f227e402b53525a100b71228ab342818` |
| E8 English 1 MiB slice manifest | SHA-256 `9a42f5e197c263eb13afe9c4053b26b0f020f70a7076adf192d145c9c27bca61` |
| Tokbench corpora / oracle | Corpora `bafa2fb4795b3bff1ae0c883c9abcb016fdc5964`; Tokenizers 0.23.1; golden data `d6602dc1b50ec5ebf37c4ba0787d5e166c538222` |

Sources: the protocol tables in the four family reports and `docs/REPORT.md` §2.
E8's `delimiter-cr-word-v1` transducer is a synthetic scanner fixture, not a
model identity and not a claim about a production grammar.

### 1.3 Manifests and raw rows

The §11 machine-readable rows carry the experiment, variant, control, model and
corpus hashes, slice manifest, source commit, CPU/core/worker count, trial,
cache policy, verification and mismatch counts, input bytes, IDs, elapsed time,
cycles, accepted/fallback bytes, table bytes, worker memory, and status. Null
means unmeasured or not applicable. Aggregate rows are marked separately from
real trials; inner repetitions are not independent trials.

| Experiment | Durable result rows | Run manifests / raw-trial locations |
|---|---|---|
| E1 | `e1-results.jsonl` (20 aggregate rows) | `/tmp/e1-final-all.jsonl`; `/tmp/zztok-bench-runs/e1-20261214T001530Z.json`, `e1-20261214T001616Z.json`; counter reconciliation `/tmp/e1-counter-reconciliation.jsonl` |
| E2/E3 | `wave2-results.jsonl` (49 aggregate rows), `e2-trials.jsonl`, `e3-trials.jsonl` | `/tmp/e2-final.jsonl`; `/tmp/e3-*-v2.jsonl`; `/tmp/zztok-bench-runs/e2-20261214T080956Z.json`, `e3-*-20261214T080956Z.json` |
| E4 | §11 rows embedded in `docs/research/e4-e5-bpe.md` | `/tmp/zztok-e4-{control,verify-final,bench-integrated,pipeline-integrated}.log`; `/tmp/zztok-bench-runs/E4-*-20261214T001826Z.json` |
| E5 | §11 rows embedded in `docs/research/e4-e5-bpe.md` | `/tmp/zztok-e5-verify-v2.log`, `/tmp/zztok-e5-{control,prefix-bench,session-bench-v2}.log`; `/tmp/zztok-bench-runs/E5-*.json` |
| E6 | `e6-results/summary.json` | `e6-results/*-b1.log`, `*-b2.log`; `/tmp/zztok-bench-runs/E6-*.json` |
| E7 | `e7-results/summary.json`, `off-control.json`, certificate JSON | `e7-results/*.log`; `/tmp/zztok-bench-runs/E7-*.json` |
| E8 | `rd-data/e8/*.jsonl`, including scaling, convergence, reconciliation, and full-fixture differentials | `rd-data/e8/` manifests and `/tmp/zztok-bench-runs/` coordinating manifests |

## 2. E1 — Resolve LinMaxMatch failures

**Controls and eligibility.** BERT only. The control is whole-word production
`current` and isolated scalar `L`; direct DAT hits remain outside the resolved
failure tables. Dense, interned-row, default+exceptions, and hybrid layouts
were swept at 32–1024 KiB. Every one of the 20 tables emitted the same
1,146,153 English IDs. A pending-surface rank proves failure-link termination;
all materialized STEP/END/REJECT actions, multi-ID order, rollback, and literal
`##` cases were compared with `L`. Source: `docs/research/e1-e3-wordpiece.md`
§§E1 and E1 advisor reconciliation.

**Result.** The best paired relative cell was dense 128 KiB: 155.439057 versus
177.171091 corpus-equivalent MB/s, **−12.27%**. No CI is claimed. The hybrid
selector had zero resolved English actions at every budget and lost 66.06% at
1024 KiB. Interned rows had no full-row deduplication. At the selected dense
128 KiB point, action/table storage is 129,324 B plus 200 B row metadata and
624 B emission storage; dynamic worker peak is unmeasured. Keep dense and
exceptions only as negative-result experimental code; remove interned rows and
the tested hybrid selector when pruning. Production remains `current`.

```sh
cd /home/mfuntowicz/workspace/zztok-rd/wordpiece
env -u ZZTOK_WP_KERNEL -u ZZTOK_WP_LAYOUT -u ZZTOK_WP_BUDGET_KIB \
  /home/mfuntowicz/workspace/zztok-rd/bench-lock.sh taskset -c 0 \
  ~/.zig/latest/zig run -OReleaseFast \
  -Mroot=src/wordpiece/bench_resolved.zig -- --runs 5
# Append: --layout dense   (or interned, exceptions, hybrid)
```

## 3. E2 — Reverse Aho–Corasick WordPiece

**Controls and proof.** BERT only. E2a rollback and E2b reverse validity were
checked against the independent greedy oracle; E2c covers dense-root, byte,
and scalar scratch representations. Reversed suffix matches induce the same
longest initial/continuation pick at each forward position. Validity is computed
only after selecting that longest pick, so a shorter token cannot rescue an
invalid suffix. Appendix A ran 4,186,112 comparisons with 2,788,608 unknowns
and zero mismatches; all real normalized English words also matched.
Added-token candidate reuse (E2d) was rejected because boundary filtering can
require a shorter candidate than the longest raw literal.

**Result.** The best candidate was E2c dense-root/validity/byte scratch:
61.536892 word MB/s versus 150.476949 for `L` (**−59.11%**), and 50.962243
versus 97.333773 public MB/s (−47.64%). These percentages are computed directly
from the displayed throughputs. Compact scalar scratch with validity
was the worst isolated representation at −70.07%. Dense-root AC storage is
3,000,356 B (compact AC 2,999,332 B plus 1,024 B); the English run wrote
4,336,738 picks. Validity avoided only nine provisional IDs relative to
rollback. Final decision: **remove all E2 variants; retain the original
added-token matcher and production `current`.**

```sh
cd /home/mfuntowicz/workspace/zztok-rd/wordpiece
/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh taskset -c 0 \
  ~/.zig/latest/zig run -OReleaseFast \
  -Mroot=src/wordpiece/bench_reverse.zig -- --runs 5
```

## 4. E3 — Compiled multi-byte transitions

**Controls and proof.** BERT only, over `L` and over E1 at equal joint budgets.
Keys include state, width, and exact padded bytes; a hit replays the same
ordered emissions and rejection position as one-byte `resolve`, while a miss has
no side effects. END is handled once by the width-one path. Stored-key mutation,
truncated tails, collisions, unresolved destinations, rollback, and actual
width-hit tests passed; Appendix A also passed for E1/E3.

**Result.** The best detailed isolated cell was direct width-2, 64 KiB,
one-probe: 99.453560 versus 240.855973 MB/s (**−58.71%**) with 83,208 actual
hits, so the result is non-vacuous. Direct 32 KiB public encode was 73.934152
versus 121.296722 MB/s (−39.05%). The strongest failing policy was sorted
128 KiB longest-first at −83.97%, with 2,151,193 failed probes. The direct
64 KiB table uses 32,436 B; scratch and worker peak are separately unmeasured.
This matches the corrected `DEV_BOOK.md` §8n entry: −58.7% post-fixups with
83,208 real width-2 hits. No superseded pre-fixups figure is used here.
Final decision: **remove stride 2/4/8, longest-first, open/sorted representations,
and E3-over-E1 from production consideration; retain stride 1/current.**

```sh
cd /home/mfuntowicz/workspace/zztok-rd/wordpiece
/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh taskset -c 0 \
  ~/.zig/latest/zig run -OReleaseFast \
  -Mroot=src/wordpiece/bench_multibyte.zig -- \
  --runs 5 --layout direct --budget-kib 64
# The complete policy/backend matrix and exact CLI-shaped fields are in
# e3-trials.jsonl and wave2-results.jsonl.
```

## 5. E4 — Speculative greedy BPE with exact pair validation

**Eligibility and proof note.** Qwen3.5-4B is the only verified eligible model:
247,843 canonical ordinary tokens, 590,571 trie nodes, all byte atoms and merge
concatenation/rank identities checked. GPT-2, Llama 3, and DeepSeek v4 were not
qualified. For canonical token `t`, `R(surface(t)) == [t]`; an adjacent pair is
compatible only if exact ranked re-encoding returns `[a,b]`. If the first global
merge crossing an accepted boundary existed, restricting its history to that
pair would contradict the pair check. This proves the accepted proposal, without
relying on vocabulary membership, a final-pair merge, or a hash. V0 performs
the exact check; V1 only accepts proven absent adjacency; V2 caches exact
ordered-pair outcomes. V3/V4 remain blocked for lack of a trajectory-ordering
proof. Real-model differentials covered 8,105,480 piece/mode encodings with zero
mismatches; separately stated as an acceptance metric, the campaign had **zero
incorrect acceptances in 8.1 million comparisons** (`DEV_BOOK.md` §8n). The
former is the full differential count and the latter is the accepted-proposal
safety result; neither is substituted for the other.

**Result.** Against `ranked`, cached-cold residual BPE lost 62.29% and
cached-warm residual lost 66.55%. In the actual English pipeline, the best
candidate was cached-warm at 39.8761 versus 62.1874 raw MB/s (**−35.88%**);
cached-cold was the worst pipeline candidate at −44.90%. These are five-trial
screening comparisons, not CIs. The immutable proposal table is 11,812,436 B
per worker; cached mode adds 262,144 B, totaling 12,074,580 B before dynamic
scratch. Final decision: **experimental only; ranked remains production.**

```sh
cd /home/mfuntowicz/workspace/zztok-rd/bpe
Z="$HOME/.zig/latest/zig"
LOCK=/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh
# Build the four tier objects exactly as listed in docs/research/e4-e5-bpe.md
# §E4 reproduction, then set OBJS to those objects.
$LOCK taskset -c 0 $Z run -lc -OReleaseFast --dep zztok \
  -Mroot=tools/bench_bpe_proposal.zig -Mzztok=src/root.zig $OBJS -- \
  bench --trace fixtures/english.bpe-trace --runs 5
$LOCK taskset -c 0 $Z run -lc -OReleaseFast --dep zztok \
  -Mroot=tools/bench_bpe_proposal.zig -Mzztok=src/root.zig $OBJS -- \
  pipeline --corpus fixtures/english.txt --runs 5
```

## 6. E5 — Prefixes, stable output, and sessions

**Eligibility and proof notes.** Qwen3.5-4B is verified. E5a's forward AC
overlay enumerates every canonical suffix; induction over the exact predecessor
path and pair compatibility proves the selected last token unique. E5b commits
only the common prefix of every possible cut in the maximum-token-length window;
including impossible cuts is conservative. The `abcd`/`abcde` regression shows
why a fixed token-length delay is invalid. E5c commits only across proven hard
added-token boundaries and retains ordinary gaps until such a boundary or END.
Checkpoint, fork, rollback, incomplete UTF-8, branch COW, and snapshot behavior
were checked. There were zero ID/stable/uniqueness mismatches over 145,243 real
prefixes, including 9,651 endpoints beyond maximum token length.

**Result.** On a 2,048-byte piece, E5a/E5b append p50 was 2,100 ns versus
977,001 ns for full re-encode; p99 was 8,200 versus 4,715,502 ns, but only 2,048
append samples were collected, so tail values and the absence of a CI remain
preliminary. Commit delay was p50 129 bytes and maximum 141 bytes. The immutable
automaton is 18,899,288 B, plus 16 B per prefix endpoint, caches, input, and
scratch. E5c's flat-history-plus-turn control nearly matched persistent snapshot
time (103.4–110.0 µs versus 107.8–117.3 µs): the large re-encode win is prefix
reuse, not a new persistence win. Cumulative append+snapshot was 26.8% slower
at chunk 256/90% sharing, and ordinary turns committed no IDs before finish.
Final decision: **E5a and optimized E5b are workload-specific opt-ins; E5b slow
path remains the reference; E5c and chunk-capacity selection are experimental.**

```sh
cd /home/mfuntowicz/workspace/zztok-rd/bpe
Z="$HOME/.zig/latest/zig"; LOCK=/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh
# OBJS is the tier-object list from the E4 reproduction section.
$LOCK taskset -c 0 $Z run -OReleaseFast --dep zztok \
  -Mroot=tools/bench_bpe_session.zig -Mzztok=src/root.zig $OBJS -- \
  prefix-bench --corpus fixtures/english.txt
$LOCK taskset -c 0 $Z run -OReleaseFast --dep zztok \
  -Mroot=tools/bench_bpe_session.zig -Mzztok=src/root.zig $OBJS -- \
  session-bench --corpus fixtures/english.txt
# Set ZZTOK_E5_SESSION=1 only for the additive environment-gated Session API.
```

## 7. E6 — Aho–Corasick-driven exact Viterbi

**Controls and eligibility.** T5 base only. E6a uses `ac_outputs` with full
arrays; E6b adds the tagged score ring. AC outputs visit decreasing suffix
lengths, hence ascending starts, and the unknown is relaxed in reference order.
Strict binary64 arithmetic, equal-score predecessor keys, and original one-unit
facts preserve the pinned recurrence. Complete edge multisets, winners, score
bits, and public IDs matched on all pretokens of English, Chinese, and
Math-LaTeX; 1,406 HF golden records also matched. No fallback to `current`
occurred in the measured AC DP.

**Result.** Two estimators are reported separately. First, divide candidate by
current median throughput within each corpus, then take the equal-weight
geometric mean across English, Chinese, and Math-LaTeX. The corpus-median ratios
in that order are 1.122574 / 0.981700 / 1.175351 for E6a and
1.114440 / 0.894890 / 1.101324 for E6b, yielding **1.0901 and 1.0318**.
Second, the per-trial paired estimator is
`exp(-mean(log(t_X/t_R)))` with a Student-t interval on log elapsed time; the
geometric mean of its three corpus point estimates is **1.0789 for E6a and
1.0293 for E6b**. These are not ratios of the displayed medians and are not
interchanged with the first estimator. Source: `docs/research/e6-e7-unigram.md`
§E6 Throughput and `e6-results/summary.json`.

Per-corpus paired speedups are:

| Corpus | E6a [95% CI] | E6b [95% CI] |
|---|---:|---:|
| English | 1.1159 [1.0827, 1.1500] | 1.1092 [1.0784, 1.1408] |
| Chinese | 0.9671 [0.9406, 0.9944] | 0.8983 [0.8747, 0.9225] |
| Math-LaTeX | 1.1637 [1.1240, 1.2049] | 1.0943 [1.0645, 1.1248] |

The AC matcher adds 3,306,880 shared bytes. At the longest English pretoken,
retained scratch is 6,744 B current, 9,740 B E6a, and 7,624 B E6b: the ring saves
21.72% versus E6a but is 13.05% larger than current before the matcher. E6b's
Chinese **median-throughput** regression is 10.51% (`1 - 47.337/52.897`);
its distinct per-trial paired point estimate is 0.8983, a 10.17% regression
under that estimator. Final decision: **E6a workload-specific
opt-in; E6b experimental; default current.** E6c/E6d are unmeasured.

```sh
cd /home/mfuntowicz/workspace/zztok-rd/unigram
/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh bash -lc '
  cd /home/mfuntowicz/workspace/zztok-rd/unigram
  taskset -c 0 ~/.zig/latest/zig run -lc -OReleaseFast \
    --dep zztok -Mroot=tools/bench_e6.zig -Mzztok=src/root.zig -- \
    --all --runs 15 --corpus fixtures/english.txt'
# Repeat with chinese.txt and math-latex.txt. Selectors:
# ZZTOK_UNIGRAM_KERNEL=ac_outputs ZZTOK_UNIGRAM_LAYOUT=full|ring
```

## 8. E7 — Prove and suppress dominated Unigram pieces

**Proof note and eligibility.** T5 base only. Only two of 31,855 ordinary
multi-unit pieces have strictly better ordinary witnesses: ID 6385 `▁Its` by
`▁It,s` with margin `713823 × 2^-22`, and ID 8853 `▁mes` by `▁me,s` with margin
`572999 × 2^-22`. Exact signed dyadic arithmetic encloses every incoming score
and binary64 rounding error through at most 4,096 additions; longer inputs use
the unmasked matcher. The `-2^54` rounding counterexample stays active because
its mathematical margin does not survive floating-point addition. Public IDs,
vocabulary, scores, unknown behavior, and decode tables are unchanged.

**Result.** The audit finds **439 pruning opportunities among 20,855,201
full-lattice enumerator-output edges (0.002105%)** before certified whole-piece
bypasses. After those bypasses, only 218 relaxations are actually skipped; this
is a different denominator and population, not a replacement for the 439-edge
audit result. Masked outputs are still visited. AC masked/off intervals all
include parity; AC compact loses on every corpus, with the complete paired-point
range **0.916–0.951×**: English 0.9189 [0.8779, 0.9619], Chinese
0.9162 [0.8422, 0.9968], and Math-LaTeX 0.9508 [0.9127, 0.9905].
Masked mode totals 3,439,744 B
including audit. Compact allocates another 4,713,266 B while retaining the
3,306,880 B masked matcher for oversized fallback; total simultaneous storage
including audit is 8,153,010 B. A separate control measured 2.67% carrying cost
for E7 hooks even when disabled. Final decision: **remove current-certified,
AC-masked, and AC-compact; runtime guard is diagnostic-only; default off.**

```sh
cd /home/mfuntowicz/workspace/zztok-rd/unigram
/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh bash -lc '
  cd /home/mfuntowicz/workspace/zztok-rd/unigram
  taskset -c 0 ~/.zig/latest/zig run -lc -OReleaseFast \
    --dep zztok -Mroot=tools/bench_e7.zig -Mzztok=src/root.zig -- \
    --all --runs 15 --corpus fixtures/english.txt'
# Repeat for Chinese and Math-LaTeX. Audit reproduction:
~/.zig/latest/zig run -lc -OReleaseFast \
  --dep zztok -Mroot=tools/audit_e7.zig -Mzztok=src/root.zig
```

## 9. E8 — Compose block transformations

**Scope and proof note.** The measured model is the four-entry-state
`delimiter-cr-word-v1` fixture, not Qwen/BERT/T5. A summary records exit state,
symbolic incoming word/CR positions, finalized count, first error, and length.
Substitution composition is associative including offsets and errors; 729
enriched triples, reduction trees, every valid scalar split, and 1,280 candidate
scans were checked. Exact convergence requires equal complete future keys, not
just equal state. Speculation publishes only after ordered reconciliation.
Fifteen full-fixture rows had zero event/status/offset mismatches. WordPiece
whole-word unknown rollback and BPE output history are explicit counterexamples
to plain event concatenation; Unigram was not attempted.

**Result.** Two ordinary-English analyses use different run sets and estimators
and must not be conflated. In the fixed-configuration scaling runs,
exact+convergence took 5.110 ms wall / 32.079 ms total CPU, independent took
5.023 / 23.973 ms, and sequential took 17.085 / 17.090 ms. The displayed wall
times are therefore near parity (5.110/5.023 = 1.017), while exact uses 1.338×
the independent CPU time and 1.879× the sequential CPU time. This is the
`DEV_BOOK.md` §8m finding of **ordinary-English wall-time parity at higher CPU
cost**, not a general speed win over the best equal-core control.

Separately, 15 paired trials on the same 1 MiB English slice
(`9a42f5e197c263eb13afe9c4053b26b0f020f70a7076adf192d145c9c27bca61`)
compared exact 16 KiB blocks with independent 64 KiB blocks. The arithmetic
mean of the 15 per-trial exact/independent wall-time ratios is
**1.197 [1.095, 1.299]**, and the corresponding exact/sequential and
independent/sequential mean ratios are 0.350 [0.310, 0.390] and
0.296 [0.263, 0.328]. Thus exact is 19.7% slower **on the paired mean-ratio
estimator**. That figure is not `5.110/5.023` and does not contradict the
near-parity fixed-configuration medians. The exact comparator, trial count,
and raw observations are in `rd-data/e8/paired.jsonl`;
`rd-data/e8/manifest.json` records the paired-file SHA-256
`7f511846aa1626efeaeedd95d0b6ee855ff71e50f5bb353d5055a5b05f2874ff`.

The specialized no-safe-boundary `long-word` case is the opt-in: 6.956 ms exact
versus 13.397 sequential and 15.036 independent. This is a five-run screening
result with **no claimed CI**; the ordinary-English intervals above do not apply
to it. The strongest small-input failure was 4 KiB: 241.6 µs versus 63.4 µs
sequential (3.81× time). Eight-core accounted English scratch is 2,264,376 B
exact versus 5,946,764 B independent; this is not worker RSS. Final decision:
**exact+convergence opt-in only for qualified degenerate workloads; naive exact
and speculative remove; sequential remains default. No automatic size threshold
or model-stage extension is enabled.**

```sh
cd /home/mfuntowicz/workspace/zztok-rd/blocks
printf 'pub const main = @import("tools/bench_blocks.zig").main;\n' > .e8_bench_root.zig
~/.zig/latest/zig build-exe -O ReleaseFast -target aarch64-linux -mcpu baseline \
  -Mroot=.e8_bench_root.zig -femit-bin=.zig-cache/e8/bench_blocks
/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh taskset -c 0-7 \
  .zig-cache/e8/bench_blocks --mode exact_scan --convergence 1 \
  --threads 8 --block-bytes 16384 --input-bytes 1048576 \
  --runs 5 --corpus long-word --cpu-index 0
# Matched control: --mode independent --block-bytes 65536
```

## 10. Final E1–E8 table

“Fastest” below means the best candidate relative to its own matched control or
predeclared aggregate, not an absolute comparison across different manifests.
“Not established” means the screening protocol did not produce a valid CI.

| Exp. | Fastest verified candidate | Matched control | Confidence interval | Worst regression | Extra memory | Eligible models | Final decision |
|---|---|---|---|---|---|---|---|
| E1 | Resolved dense 128 KiB, 155.439 vs 177.171 MB/s | Isolated `L`; public `current` | Not established (5 screening pairs) | Hybrid 1024 KiB −66.06%; zero resolved coverage | 129,324 B table +824 B map/emission at best cell | BERT verified | **Remove/experimental; current unchanged** |
| E2 | Dense-root validity byte scratch, 61.537 vs 150.477 word MB/s | `L`; original added matcher | Not established | Compact scalar validity −70.07% isolated | 3,000,356 B AC | BERT verified | **Remove** |
| E3 | Direct width-2 64 KiB one-probe, 99.454 vs 240.856 MB/s | Scalar `L`, E1 at joint budget | Not established | Sorted 128 KiB longest-first −83.97% | 32,436 B table at best cell | BERT verified | **Remove; stride 1 unchanged** |
| E4 | Cached V1/V2+V0, warm pipeline 39.876 vs 62.187 MB/s | Ranked BPE, with and without whole-piece shortcuts | Not established (5 screening pairs) | Cached-warm residual −66.55%; cached-cold pipeline −44.90% | 12,074,580 B/worker cached | Qwen verified; other BPE models unqualified | **Experimental; ranked unchanged** |
| E5 | Prefix+LCA append p50 2.1 µs vs 977.001 µs | Full re-encode; flat history+turn; slow path oracle | No CI; 2,048 prefix and 48 session append samples are preliminary | Session 256/90 cumulative +26.8% time | 18,899,288 B automaton +16 B/prefix + caches/scratch; session storage separately reported | Qwen verified | **E5a/E5b opt-in; E5c experimental** |
| E6 | E6a full arrays; 1.0901 corpus-median geomean | Current Viterbi, same cache/bypass | English 1.1159 [1.0827,1.1500]; Chinese 0.9671 [0.9406,0.9944]; math 1.1637 [1.1240,1.2049] | E6b Chinese 0.8983 [0.8747,0.9225], median −10.51% | 3,306,880 B shared; scratch 9,740 B full /7,624 B ring vs 6,744 B current | T5 verified | **E6a opt-in; E6b experimental** |
| E7 | AC masked (best point estimates; no verified win) | Corresponding current/AC off kernel | Masked intervals include 1.0; compact complete range 0.916–0.951× | 439/20,855,201 full-lattice visited reduction; compact loses all corpora; E7-off carrying cost 2.67% | Masked 3,439,744 B; compact total 8,153,010 B | T5: two certified pieces only | **Remove; dominance off** |
| E8 | Exact+convergence, long-word 6.956 ms | Sequential and best equal-core independent | Separate 15-pair ordinary-English mean ratios: exact/sequential 0.350 [0.310,0.390], exact/independent 1.197 [1.095,1.299]; **no long-word CI** | 4 KiB 3.81× sequential time; fixed-config ordinary English near wall parity but 32.079 vs 23.973 CPU ms | 2,264,376 B accounted scratch at 8 cores; true RSS unmeasured | Delimiter fixture only; model extensions blocked | **Opt-in only; sequential unchanged** |

## 11. Combined production configuration and external comparison

Because no E1–E8 candidate was promoted, the combined configuration is exactly
`R` at `2cef2a0`: no new default table, matcher, session, or parallel scanner is
enabled. Consequently no candidate-owned default allocation is introduced; this
is a configuration fact, not an independently remeasured whole-process memory
claim. The following is the final
x64 v10 production/experiment rollup. “Versus R” is identity, not a fabricated
second timing. Absolute v10 external medians are not reproduced in
`DEV_BOOK.md` §8n and are therefore not invented here.

| Model | Combined production selection | Versus baseline R | x64 production MB/s where recorded | Tokie comparison in final v10 rollup |
|---|---|---:|---:|---|
| BERT | `current` Wave-4 WordPiece; E1/E2/E3 off | Same configuration | 41.7 | Loss |
| Qwen3.5-4B | `ranked`; E4/E5 not in one-shot default | Same configuration | Not listed in §8n | Throughput win; tokie ID verification failed |
| GPT-2 | `ranked`; E4 propose off | Same configuration | 40.3 | Win |
| Llama 3 | `ranked` | Same configuration | Not listed in §8n | Throughput win; tokie ID verification failed |
| DeepSeek v4 | `ranked` | Same configuration | Not listed in §8n | Throughput win; tokie ID verification failed |
| T5 | `current`; E6 opt-in not default, E7 off | Same configuration | 14.7 | Loss |

Thus the final v10 median rollup is **4/6 zztok wins, with BERT and T5 the
remaining losses**. Throughput on Qwen/Llama/DeepSeek is not a win over a
*verified* external engine: §8n records tokie 0/5 verification on those encode
cells. Where verification fails, no verified external ranking is claimed.
`DEV_BOOK.md` §8k supplies the preceding detailed v6 same-machine matrix and
the Wave-4 external validation; §8n is the final v10 run and supersedes earlier
standings for this report.

### x64 confirmation of measured experiment variants

The v10 HF matrix on five Zen 2 `cpu-upgrade` machines reproduced the local
negative decisions. Every measured research variant lost to production:

| Family | Research variant MB/s | Production MB/s |
|---|---:|---:|
| BERT E1 | 29.6 | 41.7 |
| BERT E2 | 29.7 | 41.7 |
| BERT E3 | 22.3 | 41.7 |
| GPT-2 E4 propose | 18.2 | 40.3 |
| T5 E6 | 12.2 | 14.7 |
| T5 E7 | 11.2 | 14.7 |

The GPT-2 E4 row is a timing comparison only; it does not qualify GPT-2 for E4,
whose eligibility proof remains Qwen-specific. E5 and E8 have no general
one-shot production promotion to enter this matrix; their specialized decisions
remain as measured above. Source: `DEV_BOOK.md` §8n, with v10 source commit
`11d5216`; raw machine logs are retained as `/tmp/hf-v10-results/zztok-v10-{1..5}.log`.

Production results in the same v10 journal are also retained: verified decode
throughput is BPE **233–352 MB/s**, T5 **46.7–47.3 MB/s**, and BERT **10.2 MB/s**.
The threads=8 curve scales **19.1 → 44.8 MB/s** at the reported **59% parallel
efficiency**, above tokie's 36.8 MB/s single point. Tokie is unverified 0/5 on
DeepSeek/Llama/Qwen encode **and all BERT decode**, so those external throughput
cells are not verified-engine comparisons (`DEV_BOOK.md` §8n).

## 12. Remaining bottleneck and measurement limit

A single “largest remaining bottleneck in measured cycles per raw input byte”
**cannot be identified from the E1–E8 result rows**: their `cycles` fields are
null, and elapsed-ns/byte is explicitly not a hardware-cycle measurement. This
is a missing measurement, not a zero cost.

The last stage profiles do identify where a new phase-scoped cycles/raw-byte
campaign should start:

- **BERT:** `wordpiece.encodeGap`; the post-Wave-3 profile attributed 53.5%
  self-time to it (`DEV_BOOK.md` §8i). This predates the final Wave-4 kernel and
  must be reprofiled rather than presented as its final share.
- **T5:** the Viterbi DP and candidate traversal. The post-Wave-3 profile records
  `encodeWithScratch` 46.1% and `encodeGap` 35.5%; these are separate profile
  symbols, not additive inclusive shares (`DEV_BOOK.md` §8i). E6's remaining
  candidate-bound case reaches `z/n = 56.125`.
- **Byte-level BPE:** the pre-token path and pair-rank lookup, not a speculative
  proposal table. The optimized profile in §8f records `encodePreTokenImpl`
  16–20% and `lookupHashRank` 9–18%; residual traces already certify at least
  91% of BPE pretokens, leaving little memoization headroom (§8i).

The next valid bottleneck claim requires final-binary, phase-scoped PMU counts
divided by the same raw input bytes, with model load and verification excluded.
Until then the profile-derived list above is not promoted to a cycles/byte
ranking.

## 13. Related NFC battery status

The NFC experiments have a separate contract and final report at
`docs/nfc-experiments.md`. The completed screening battery leaves production NFC
dispatch on R. Localized-R fails every predeclared G6 cell: 64 KiB
0.709× [0.673, 0.746], 512 B 0.902× [0.869, 1.052], and 16–128 B
0.907× [0.831, 1.019]. N1/N2 rows all pass ID parity but remain unfused,
diagnostic-only, and analyzer-rejected from ranked results. N3a has no passing
second-pass cell. N3b remains experimental: its 64 KiB aggregate is
1.170× [1.089, 1.362] and passes p99, but Bengali 0.942× and Tamil 0.782× miss
the corpus guard; 512 B has further corpus failures and candidate p99 about
3.60× R, while short-cell sampling is preliminary. Sources: `NFC-REPORT.md`
§§First-pass results and Second-pass results,
`nfc-bench-results/screening-battery/`, and
`nfc-bench-results/n3-second-pass/`.

Qualification remains distinct from correctness: N1/N2 are validated-correct
prefilters but diagnostic-only and not promoted; NEON and SVE2 native gates
passed, while native x86 is pending. N3a is rejected (initial 0.737× screening
and no G6-passing cell), and N3b is experimental, not promotion-qualified.
True F and independent S remain pending: former F was the localized-R variant
at 0.267–0.273×, and former S was R-alias noise. The former-F proxy implies
approximately 73% of that variant's cost already avoided; independently, a 5%
runtime share would have only a 1.053× Amdahl ceiling. Neither is true-F
qualification. The Japanese N2-direct mismatch was harness-side (precomposed
U+00C0 misclassified by the auxiliary predicate); the kernels were correct, the
rerun passed, and `mismatch-N2_DIRECT-pair1.stderr` is retained. Production NFC
dispatch remains R (`docs/nfc-experiments.md`; `DEV_BOOK.md` §8o).
