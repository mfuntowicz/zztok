# E1 — Compile-time LinMaxMatch failure resolution

## Result

E1 is implemented and verified, but **no measured variant is suitable for
promotion**. The default remains the current Wave-4 DAT + scalar LinMaxMatch
kernel (`L`, also production `R`). Every resolved layout lost isolated-kernel
throughput in its paired English measurement. The hybrid selector additionally
materialized no useful English action at any budget: its resolved-backend
fraction is exactly zero, which is reported as a failed experiment rather than
hidden by a retry.

Decisions:

| Layout | Decision | Evidence and strongest failing workload |
|---|---|---|
| Dense full rows | **experimental** | Best paired relative result was 128 KiB: 155.439 vs 177.171 MB/s (-12.27%). At 1024 KiB it was 125.588 vs 179.411 MB/s (-30.00%). It is correct, but binary row discovery and table traffic cost more than the avoided failures. |
| Interned full rows | **remove** | No full-row deduplication occurred at any budget (`unique_rows == selected_states`). The row-id load therefore bought only overhead. The 1024 KiB cell lost 33.65% (113.770 vs 171.471 MB/s). |
| Default + exceptions | **experimental** | The representation is compact and exact, but still lost 13.42% in its best 32 KiB cell and 37.50% at 1024 KiB. Two binary searches and exception dispatch dominate the saved work. |
| Tested hybrid cost selector | **remove this selector** | All five budgets had 0 resolved actions, 0 resolved word bytes, and 0 avoided failure steps on English. The 1024 KiB cell also lost 66.06% (68.572 vs 202.045 MB/s). This tested selector failed; the result does not reject every possible hybrid policy or a frequency-trained replacement. |

No 95% confidence interval is claimed: these are five rotated, paired,
in-process screening trials, not fifteen independent process-level promotion
trials. Timing drift was visible in the absolute controls, so decisions use the
paired cell controls rather than cross-run headline comparisons.

## Implementation

- `src/wordpiece/linmaxmatch.zig`
  - Adds `resolve(state, symbol)` as a scalar step oracle. Symbols are `0...255`
    and the distinct `END=256` event.
  - Returns `step`, `finish`, or `reject`, the next state, exact failure depth,
    and appends the complete ordered failure-pop sequence to caller storage.
  - Keeps the existing whole-word `L.encode` control unchanged.
- `src/wordpiece/resolved.zig`
  - Builds immutable eight-byte actions plus a separate `u16` failure cost.
    Reserved next-state values distinguish reject, base-root FINISH, and
    continuation-root FINISH.
  - Interns output sequences by ID content; descriptor zero is empty. Exact
    multi-ID order and reject-side provisional emissions are preserved.
  - Implements dense, interned-row, default+exceptions, and hybrid layouts.
    A direct DAT hit remains the hot fast path. On a direct miss, a table hit
    executes its action; a table miss invokes `L.resolve` on the same state and
    symbol. A materialized REJECT never retries `L`.
  - Rejection rewinds all provisional IDs to the word checkpoint and emits one
    unknown. END handles empty residual states and the literal `##` special
    case without aliasing NUL.
  - Uses vocabulary spellings plus deterministic one-byte mutation probes as
    training data. English is evaluation-only. This histogram records visits,
    direct misses, failure depths, and emission lengths. Selection score is
    `misses + failure_steps`; a separate frequency-only selector was not
    measured.
- `src/wordpiece/model.zig` and `wordpiece.zig`
  - Model-load dispatch selects `current` by default. Opt-in configuration is:

    ```sh
    ZZTOK_WP_KERNEL=resolved \
    ZZTOK_WP_LAYOUT=dense \
    ZZTOK_WP_BUDGET_KIB=128 \
      <command>
    ```

  - Layout values are `dense`, `interned`, `exceptions`, and `hybrid`; accepted
    budgets are 32, 64, 128, 256, and 1024 KiB. Invalid values are rejected.
    No per-encode environment lookup or lock occurs.
  - Linux environment reading uses `/proc/self/environ`, because Zig 0.17
    passes environments through `process.Init`, this existing public model API
    has no `Init` parameter, and the library does not require libc. Failure to
    read the environment preserves the current default.
- `src/wordpiece/bench_resolved.zig`
  - Performs exact action validation and full-corpus ID comparison before each
    paired timing cell. Diagnostic counters do not run in the timed loop.
- `e1-results.jsonl`
  - Twenty final aggregate rows in the guide §11 schema, one per layout/budget.
    `trial: 0` denotes the median aggregate of `trials: 5`; `spread_ns` is the
    five-trial max-min range. Complete per-trial raw rows are in
    `/tmp/e1-final-all.jsonl`.

### E3-ready step contract (not E3 implementation)

A multi-byte composer can call `resolve` for each byte in its proposed stride.
It must supply the current state and one byte or `END`, retain the returned IDs
as provisional, and advance the source only for `step`. `finish` is legal only
for END. `reject` rolls back to the word checkpoint and never retries the same
symbol through another backend. The next state is meaningful for `step`; END
has distinct base/continuation finish actions so bare `##` needs no whole-word
retry. Composition of multi-byte actions, offset-boundary tags, and E3 table
construction are deliberately not implemented here.

## Progress and termination proof

For each reachable DAT state the builder computes a **pending-surface rank**.
The base root and continuation root have rank zero. A normal trie edge increments
rank by one. Entering the continuation root resets rank to zero because its two
`#` bytes are syntax, not pending surface. BFS over the DAT establishes this rank
for every occupied state and rejects unreachable or inconsistent states.

For every non-root failure link `q -> failure(q)`, construction checks:

1. the link has at least one failure-pop ID;
2. both states are reachable; and
3. `rank(failure(q)) < rank(q)`.

Thus each failure strictly decreases a natural-number rank, so no failure chain
can cycle or continue indefinitely. A terminal such as literal `#` can emit
itself and enter the continuation root with rank transition `1 -> 0`; counting
the two marker bytes would incorrectly reject this valid case. Root and
continuation-root absent-failure cases are explicit REJECT/END cases, not rank
exceptions hidden in a retry. The test suite injects a self-link and confirms
build-time rejection. The runtime oracle independently bounds its loop by
`state_count` as a corruption guard.

## Verification performed

All checks were targeted to this module; no repository-wide gate or formatter
was run.

```sh
# Safety-enabled toy action, rejection, cycle, rollback, marker, and determinism tests.
~/.zig/latest/zig test -O Debug -Mroot=.e1_root.zig --test-filter 'resolved '
# Result before the final synthetic-training-only edit: 7/7 passed.

# Every materialized BERT action at 32 and 1024 KiB, all four layouts.
~/.zig/latest/zig test -O ReleaseFast -Mroot=.e1_root.zig \
  --test-filter 'BERT resolved'
# Final synthetic-trained result: 3/3 passed (the root's two import tests plus
# the real-model action differential).

# Actual model-load environment selection.
ZZTOK_WP_KERNEL=resolved ZZTOK_WP_LAYOUT=exceptions \
ZZTOK_WP_BUDGET_KIB=32 \
  ~/.zig/latest/zig test -O ReleaseFast -Mroot=.e1_env_root.zig \
  --test-filter 'resolved environment'
# Final result: 2/2 passed.
```

The real-model differential calls `L.resolve` independently for every
materialized state/symbol and compares status, next state, exact emitted IDs,
and failure depth. Every row's END action is checked separately. Each of the 20
benchmark tables was also validated and then produced exactly the same
1,146,153 IDs as `L` over normalized English words. Toy enumeration covered all
19,530 nonempty words of lengths 1–6 over a five-symbol alphabet per layout,
including multi-ID pops, unknown rollback with a pre-existing output prefix,
NUL/END separation, `##`, and literal-prefix cases. No mismatches occurred.

## Measurement protocol and controls

| Field | Value |
|---|---|
| Base commit | `2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c` |
| Final tracked dirty-diff SHA-256 | `1eaca18f400cdd105ff422cbec40667b5e658aa2ec813c361cc7177d616f647f` |
| Final `resolved.zig` SHA-256 | `7fef670a731b9afea2046b7def686b90e61cef7e316c7c962ed29323384f89d1` |
| Final benchmark SHA-256 | `63d98e8209ad972c38abdea2e2e2ea65243d808d1dc3d40dd9a142da61c56f52` |
| Zig | 0.17.1, `-OReleaseFast`, baseline target; Debug safety build for toy tests |
| CPU / worker | Cortex-A725 (`MIDR 0x00000000410fd871`), CPU 0, one worker |
| Model | `vendor/tokbench/data/models/bert-base-uncased/tokenizer.json` |
| Model SHA-256 | `ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98` |
| Corpus | whole `fixtures/english.txt`, 5,247,644 raw bytes; 5,247,312 normalized bytes |
| Corpus SHA-256 | `dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196` |
| Slicing / cache | No slice manifest; whole fixture, warm code, repeated corpus; no production software cache |
| Training | Vocabulary and deterministic one-byte probes only; zero English training bytes; no random seed |
| Throughput | Decimal MB/s from elapsed awake-clock nanoseconds; full public encode or isolated normalized-word encode |
| Cycle proxy | Awake-clock ns/input byte. This is **not** a hardware cycle count. |
| Unmeasured | True cycles, branch/cache misses, worker peak bytes, model-load time, and frequency-only selection. PMU events were enumerated, but no phase-scoped counter harness was built, so these cells remain explicitly unmeasured. |

Before any layout edit, the locked pre-change control measured:

- Production `R`: 112.163163 MB/s, 46,785,806 ns median, 6,330,100 ns spread,
  8.915583 ns/raw-byte.
- Isolated `L`: 190.314431 MB/s, 27,571,803 ns median, 10,715,102 ns spread,
  5.254462 ns/normalized-byte.

The pre-change manifest is `/tmp/zztok-bench-runs/e1-20261214T000015Z.json`.
Final manifests are `e1-20261214T001530Z.json` (dense/interned/exceptions) and
`e1-20261214T001616Z.json` (hybrid). Earlier vocabulary-only runs are marked as
superseded and are not used below. All timing commands went through
`/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh`.

Reproduction:

```sh
cd /home/mfuntowicz/workspace/zztok-rd/wordpiece
env -u ZZTOK_WP_KERNEL -u ZZTOK_WP_LAYOUT -u ZZTOK_WP_BUDGET_KIB \
  /home/mfuntowicz/workspace/zztok-rd/bench-lock.sh taskset -c 0 \
  ~/.zig/latest/zig run -OReleaseFast \
  -Mroot=src/wordpiece/bench_resolved.zig -- --runs 5

# Isolated rerun of the failed hybrid selector.
env -u ZZTOK_WP_KERNEL -u ZZTOK_WP_LAYOUT -u ZZTOK_WP_BUDGET_KIB \
  /home/mfuntowicz/workspace/zztok-rd/bench-lock.sh taskset -c 0 \
  ~/.zig/latest/zig run -OReleaseFast \
  -Mroot=src/wordpiece/bench_resolved.zig -- --runs 5 --layout hybrid
```

## Budget sweep — storage and backend coverage

`Map B` is state/row/key metadata, `Exc B` is exception-symbol metadata, and
`Emit B` includes both interned output descriptors and flat ID bytes. All are
charged against the budget along with action and failure-cost arrays. `Actions`
is represented semantic actions, not only physically stored actions. END is
included in the 257-symbol row domain. `Seq` is unique nonempty interned output
sequences; `IDs` is their flat ID count.

| Layout | KiB | Table B | Map B | Exc B | Emit B | Actions | END | States / unique rows | Seq / IDs | Resolved word bytes / total | Avoided failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 32 | 31,072 | 48 | 0 | 184 | 3,084 | 12 | 12 / 12 | 12 / 20 | 0.6279% | 27,752 |
| dense | 64 | 64,686 | 100 | 0 | 336 | 6,425 | 25 | 25 / 25 | 24 / 34 | 0.9033% | 40,374 |
| dense | 128 | 129,324 | 200 | 0 | 624 | 12,850 | 50 | 50 / 50 | 48 / 58 | 1.7228% | 61,878 |
| dense | 256 | 261,226 | 404 | 0 | 1,252 | 25,957 | 101 | 101 / 101 | 99 / 113 | 2.4112% | 87,005 |
| dense | 1024 | 1,047,882 | 1,620 | 0 | 5,412 | 104,085 | 405 | 405 / 405 | 403 / 545 | 9.6065% | 219,301 |
| interned | 32 | 31,120 | 96 | 0 | 184 | 3,084 | 12 | 12 / 12 | 12 / 20 | 0.6279% | 27,752 |
| interned | 64 | 64,786 | 200 | 0 | 336 | 6,425 | 25 | 25 / 25 | 24 / 34 | 0.9033% | 40,374 |
| interned | 128 | 129,524 | 400 | 0 | 624 | 12,850 | 50 | 50 / 50 | 48 / 58 | 1.7228% | 61,878 |
| interned | 256 | 261,630 | 808 | 0 | 1,252 | 25,957 | 101 | 101 / 101 | 99 / 113 | 2.4112% | 87,005 |
| interned | 1024 | 1,046,912 | 3,232 | 0 | 5,400 | 103,828 | 404 | 404 / 404 | 402 / 544 | 9.6062% | 219,274 |
| exceptions | 32 | 32,736 | 744 | 5,274 | 348 | 7,967 | 31 | 31 / 31 | 25 / 35 | 0.9374% | 41,130 |
| exceptions | 64 | 65,508 | 1,416 | 10,574 | 648 | 15,163 | 59 | 59 / 59 | 50 / 60 | 1.7237% | 62,560 |
| exceptions | 128 | 131,068 | 2,712 | 21,176 | 1,300 | 29,041 | 113 | 113 / 113 | 103 / 117 | 2.4177% | 87,802 |
| exceptions | 256 | 262,124 | 5,208 | 42,358 | 2,768 | 55,769 | 217 | 217 / 217 | 209 / 272 | 5.2874% | 147,810 |
| exceptions | 1024 | 1,048,572 | 20,544 | 169,388 | 11,700 | 219,992 | 856 | 856 / 856 | 848 / 1,227 | 12.0398% | 270,010 |
| hybrid | 32 | 32,756 | 10,320 | 0 | 9,536 | 1,290 | 0 | — | 693 / 996 | 0.0000% | 0 |
| hybrid | 64 | 65,528 | 20,048 | 0 | 20,420 | 2,506 | 0 | — | 1,367 / 2,369 | 0.0000% | 0 |
| hybrid | 128 | 131,056 | 40,704 | 0 | 39,472 | 5,088 | 0 | — | 2,613 / 4,640 | 0.0000% | 0 |
| hybrid | 256 | 262,144 | 81,904 | 0 | 77,860 | 10,238 | 0 | — | 5,081 / 9,301 | 0.0000% | 0 |
| hybrid | 1024 | 1,048,570 | 325,736 | 0 | 315,664 | 40,717 | 0 | — | 20,010 / 38,894 | 0.0000% | 0 |

The word-byte denominator is 4,368,843 bytes (the normalized pretokenized words,
excluding separators). It is intentionally distinct from the 5,247,312-byte
whole normalized corpus used for throughput. The English scalar control performs
1,143,724 failure steps. Even the best storage cell, exceptions at 1024 KiB,
avoids only 270,010 (23.61%) of them; its throughput still declines. Every
variant observes 1,128,350 single-emission actions and 8,412 multi-emission
actions in the combined resolved/fallback diagnostic. Real tables do contain
interned multi-ID sequences (`IDs > Seq`), and toy tests prove their ordering.

## Budget sweep — isolated normalized-word timing

Each row is the median of five rotated candidate/`L` pairs. `Spread` is the
candidate's max-min range. The proxy columns are elapsed ns per normalized
corpus byte, not PMU cycles. `Corpus-equiv MB/s` uses all 5,247,312 normalized
bytes, while `Word MB/s` uses the 4,368,843 bytes that actually reach the kernel.
The former is 20.1% higher (`5,247,312 / 4,368,843 = 1.201`); relative candidate
versus control comparisons are unchanged.

| Layout | KiB | Corpus-equiv MB/s | Word MB/s | L MB/s | Delta | Resolved ns/B | L ns/B | Spread ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 32 | 155.867529 | 129.773256 | 206.343358 | -24.46% | 6.415704 | 4.846291 | 12.515 |
| dense | 64 | 147.824085 | 123.076390 | 196.998517 | -24.96% | 6.764797 | 5.076180 | 8.899 |
| dense | 128 | 155.439057 | 129.416516 | 177.171091 | -12.27% | 6.433390 | 5.644262 | 15.316 |
| dense | 256 | 143.402472 | 119.395013 | 199.954715 | -28.28% | 6.973380 | 5.001132 | 12.043 |
| dense | 1024 | 125.588152 | 104.563045 | 179.411211 | -30.00% | 7.962535 | 5.573788 | 9.427 |
| interned | 32 | 158.876566 | 132.278541 | 211.183215 | -24.77% | 6.294194 | 4.735225 | 17.086 |
| interned | 64 | 153.877852 | 128.116677 | 179.043915 | -14.06% | 6.498661 | 5.585222 | 7.928 |
| interned | 128 | 141.155803 | 117.524466 | 162.501755 | -13.14% | 7.084370 | 6.153780 | 10.063 |
| interned | 256 | 147.994610 | 123.218367 | 169.889035 | -12.89% | 6.757003 | 5.886195 | 17.226 |
| interned | 1024 | 113.769756 | 94.723203 | 171.470675 | -33.65% | 8.789682 | 5.831901 | 25.242 |
| exceptions | 32 | 155.220182 | 129.234283 | 179.289216 | -13.42% | 6.442461 | 5.577580 | 6.180 |
| exceptions | 64 | 139.370078 | 116.037695 | 209.027915 | -33.32% | 7.175141 | 4.784050 | 4.286 |
| exceptions | 128 | 133.947466 | 111.522900 | 199.864845 | -32.98% | 7.465613 | 5.003381 | 13.060 |
| exceptions | 256 | 122.782331 | 102.226955 | 179.015213 | -31.41% | 8.144494 | 5.586117 | 10.661 |
| exceptions | 1024 | 105.806438 | 88.093050 | 169.277401 | -37.50% | 9.451221 | 5.907463 | 12.348 |
| hybrid | 32 | 107.653067 | 89.630529 | 197.461110 | -45.48% | 9.289099 | 5.064288 | 16.793 |
| hybrid | 64 | 103.208210 | 85.929799 | 177.891259 | -41.98% | 9.689152 | 5.621412 | 18.507 |
| hybrid | 128 | 99.805646 | 83.096869 | 187.954431 | -46.90% | 10.019473 | 5.320439 | 15.100 |
| hybrid | 256 | 94.279120 | 78.495556 | 199.983681 | -52.86% | 10.606802 | 5.000408 | 23.597 |
| hybrid | 1024 | 68.571607 | 57.091819 | 202.045042 | -66.06% | 14.583295 | 4.949391 | 38.575 |

Public full-encode comparisons were also measured against current production.
They do not override the isolated result: directions were mixed under visible
timing drift and no confidence interval was established. For example, dense
128 KiB was 81.337252 vs 83.021169 MB/s (-2.03%), exceptions 32 KiB was
82.874450 vs 86.967327 MB/s (-4.71%), and hybrid 1024 KiB was 54.716249 vs
54.367053 MB/s (+0.64%, noise with 23.816 ms spread). The largest public
regression was interned 32 KiB: 80.98 vs 88.91 MB/s (-8.93%). All public runs
also produced identical IDs.

## Machine-readable §11 rows

The complete final set is checked into this worktree as
[`e1-results.jsonl`](e1-results.jsonl), with 20 rows and zero mismatches. It
contains every required field, including `cycles: null` and
`worker_peak_bytes: null` for the explicitly unmeasured cells. `accepted_bytes`
and `fallback_bytes` partition the 4,368,843 normalized word bytes;
`input_bytes` is the full normalized throughput denominator.

All 20 rows are reproduced here in JSONL form:

```jsonl
{"experiment":"E1","variant":"resolved-dense-32KiB","control":"lin-dense-32KiB","model_sha256":"ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98","corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":null,"source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":1,"trial":0,"trials":5,"cache_policy":"warm-code-repeated-corpus","verified":true,"mismatches":0,"input_bytes":5247312,"ids_emitted":1146153,"elapsed_ns":33665203,"spread_ns":12514502,"control_elapsed_ns":25430002,"cycles":null,"cycle_proxy_ns_per_byte":6.415704,"control_cycle_proxy_ns_per_byte":4.846291,"mb_per_s":155.867529,"control_mb_per_s":206.343358,"accepted_bytes":27433,"fallback_bytes":4341410,"shared_table_bytes":31072,"worker_peak_bytes":null,"status":"measured"}
{"experiment":"E1","variant":"resolved-dense-64KiB","control":"lin-dense-64KiB","model_sha256":"ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98","corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":null,"source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":1,"trial":0,"trials":5,"cache_policy":"warm-code-repeated-corpus","verified":true,"mismatches":0,"input_bytes":5247312,"ids_emitted":1146153,"elapsed_ns":35497003,"spread_ns":8899000,"control_elapsed_ns":26636302,"cycles":null,"cycle_proxy_ns_per_byte":6.764797,"control_cycle_proxy_ns_per_byte":5.076180,"mb_per_s":147.824085,"control_mb_per_s":196.998517,"accepted_bytes":39462,"fallback_bytes":4329381,"shared_table_bytes":64686,"worker_peak_bytes":null,"status":"measured"}
{"experiment":"E1","variant":"resolved-dense-128KiB","control":"lin-dense-128KiB","model_sha256":"ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98","corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":null,"source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":1,"trial":0,"trials":5,"cache_policy":"warm-code-repeated-corpus","verified":true,"mismatches":0,"input_bytes":5247312,"ids_emitted":1146153,"elapsed_ns":33758002,"spread_ns":15315800,"control_elapsed_ns":29617202,"cycles":null,"cycle_proxy_ns_per_byte":6.433390,"control_cycle_proxy_ns_per_byte":5.644262,"mb_per_s":155.439057,"control_mb_per_s":177.171091,"accepted_bytes":75265,"fallback_bytes":4293578,"shared_table_bytes":129324,"worker_peak_bytes":null,"status":"measured"}
{"experiment":"E1","variant":"resolved-dense-256KiB","control":"lin-dense-256KiB","model_sha256":"ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98","corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":null,"source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":1,"trial":0,"trials":5,"cache_policy":"warm-code-repeated-corpus","verified":true,"mismatches":0,"input_bytes":5247312,"ids_emitted":1146153,"elapsed_ns":36591503,"spread_ns":12042502,"control_elapsed_ns":26242502,"cycles":null,"cycle_proxy_ns_per_byte":6.973380,"control_cycle_proxy_ns_per_byte":5.001132,"mb_per_s":143.402472,"control_mb_per_s":199.954715,"accepted_bytes":105341,"fallback_bytes":4263502,"shared_table_bytes":261226,"worker_peak_bytes":null,"status":"measured"}
{"experiment":"E1","variant":"resolved-dense-1024KiB","control":"lin-dense-1024KiB","model_sha256":"ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98","corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":null,"source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":1,"trial":0,"trials":5,"cache_policy":"warm-code-repeated-corpus","verified":true,"mismatches":0,"input_bytes":5247312,"ids_emitted":1146153,"elapsed_ns":41781903,"spread_ns":9427200,"control_elapsed_ns":29247403,"cycles":null,"cycle_proxy_ns_per_byte":7.962535,"control_cycle_proxy_ns_per_byte":5.573788,"mb_per_s":125.588152,"control_mb_per_s":179.411211,"accepted_bytes":419691,"fallback_bytes":3949152,"shared_table_bytes":1047882,"worker_peak_bytes":null,"status":"measured"}
{"experiment":"E1","variant":"resolved-interned-32KiB","control":"lin-interned-32KiB","model_sha256":"ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98","corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":null,"source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":1,"trial":0,"trials":5,"cache_policy":"warm-code-repeated-corpus","verified":true,"mismatches":0,"input_bytes":5247312,"ids_emitted":1146153,"elapsed_ns":33027602,"spread_ns":17086201,"control_elapsed_ns":24847202,"cycles":null,"cycle_proxy_ns_per_byte":6.294194,"control_cycle_proxy_ns_per_byte":4.735225,"mb_per_s":158.876566,"control_mb_per_s":211.183215,"accepted_bytes":27433,"fallback_bytes":4341410,"shared_table_bytes":31120,"worker_peak_bytes":null,"status":"measured"}
{"experiment":"E1","variant":"resolved-interned-64KiB","control":"lin-interned-64KiB","model_sha256":"ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98","corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":null,"source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":1,"trial":0,"trials":5,"cache_policy":"warm-code-repeated-corpus","verified":true,"mismatches":0,"input_bytes":5247312,"ids_emitted":1146153,"elapsed_ns":34100502,"spread_ns":7928300,"control_elapsed_ns":29307402,"cycles":null,"cycle_proxy_ns_per_byte":6.498661,"control_cycle_proxy_ns_per_byte":5.585222,"mb_per_s":153.877852,"control_mb_per_s":179.043915,"accepted_bytes":39462,"fallback_bytes":4329381,"shared_table_bytes":64786,"worker_peak_bytes":null,"status":"measured"}
{"experiment":"E1","variant":"resolved-interned-128KiB","control":"lin-interned-128KiB","model_sha256":"ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98","corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":null,"source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":1,"trial":0,"trials":5,"cache_policy":"warm-code-repeated-corpus","verified":true,"mismatches":0,"input_bytes":5247312,"ids_emitted":1146153,"elapsed_ns":37173902,"spread_ns":10062501,"control_elapsed_ns":32290802,"cycles":null,"cycle_proxy_ns_per_byte":7.084370,"control_cycle_proxy_ns_per_byte":6.153780,"mb_per_s":141.155803,"control_mb_per_s":162.501755,"accepted_bytes":75265,"fallback_bytes":4293578,"shared_table_bytes":129524,"worker_peak_bytes":null,"status":"measured"}
{"experiment":"E1","variant":"resolved-interned-256KiB","control":"lin-interned-256KiB","model_sha256":"ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98","corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":null,"source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":1,"trial":0,"trials":5,"cache_policy":"warm-code-repeated-corpus","verified":true,"mismatches":0,"input_bytes":5247312,"ids_emitted":1146153,"elapsed_ns":35456102,"spread_ns":17225700,"control_elapsed_ns":30886702,"cycles":null,"cycle_proxy_ns_per_byte":6.757003,"control_cycle_proxy_ns_per_byte":5.886195,"mb_per_s":147.994610,"control_mb_per_s":169.889035,"accepted_bytes":105341,"fallback_bytes":4263502,"shared_table_bytes":261630,"worker_peak_bytes":null,"status":"measured"}
{"experiment":"E1","variant":"resolved-interned-1024KiB","control":"lin-interned-1024KiB","model_sha256":"ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98","corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":null,"source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":1,"trial":0,"trials":5,"cache_policy":"warm-code-repeated-corpus","verified":true,"mismatches":0,"input_bytes":5247312,"ids_emitted":1146153,"elapsed_ns":46122205,"spread_ns":25242405,"control_elapsed_ns":30601804,"cycles":null,"cycle_proxy_ns_per_byte":8.789682,"control_cycle_proxy_ns_per_byte":5.831901,"mb_per_s":113.769756,"control_mb_per_s":171.470675,"accepted_bytes":419680,"fallback_bytes":3949163,"shared_table_bytes":1046912,"worker_peak_bytes":null,"status":"measured"}
{"experiment":"E1","variant":"resolved-exceptions-32KiB","control":"lin-exceptions-32KiB","model_sha256":"ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98","corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":null,"source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":1,"trial":0,"trials":5,"cache_policy":"warm-code-repeated-corpus","verified":true,"mismatches":0,"input_bytes":5247312,"ids_emitted":1146153,"elapsed_ns":33805604,"spread_ns":6179500,"control_elapsed_ns":29267304,"cycles":null,"cycle_proxy_ns_per_byte":6.442461,"control_cycle_proxy_ns_per_byte":5.577580,"mb_per_s":155.220182,"control_mb_per_s":179.289216,"accepted_bytes":40954,"fallback_bytes":4327889,"shared_table_bytes":32736,"worker_peak_bytes":null,"status":"measured"}
{"experiment":"E1","variant":"resolved-exceptions-64KiB","control":"lin-exceptions-64KiB","model_sha256":"ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98","corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":null,"source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":1,"trial":0,"trials":5,"cache_policy":"warm-code-repeated-corpus","verified":true,"mismatches":0,"input_bytes":5247312,"ids_emitted":1146153,"elapsed_ns":37650205,"spread_ns":4285800,"control_elapsed_ns":25103403,"cycles":null,"cycle_proxy_ns_per_byte":7.175141,"control_cycle_proxy_ns_per_byte":4.784050,"mb_per_s":139.370078,"control_mb_per_s":209.027915,"accepted_bytes":75305,"fallback_bytes":4293538,"shared_table_bytes":65508,"worker_peak_bytes":null,"status":"measured"}
{"experiment":"E1","variant":"resolved-exceptions-128KiB","control":"lin-exceptions-128KiB","model_sha256":"ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98","corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":null,"source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":1,"trial":0,"trials":5,"cache_policy":"warm-code-repeated-corpus","verified":true,"mismatches":0,"input_bytes":5247312,"ids_emitted":1146153,"elapsed_ns":39174403,"spread_ns":13060201,"control_elapsed_ns":26254302,"cycles":null,"cycle_proxy_ns_per_byte":7.465613,"control_cycle_proxy_ns_per_byte":5.003381,"mb_per_s":133.947466,"control_mb_per_s":199.864845,"accepted_bytes":105625,"fallback_bytes":4263218,"shared_table_bytes":131068,"worker_peak_bytes":null,"status":"measured"}
{"experiment":"E1","variant":"resolved-exceptions-256KiB","control":"lin-exceptions-256KiB","model_sha256":"ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98","corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":null,"source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":1,"trial":0,"trials":5,"cache_policy":"warm-code-repeated-corpus","verified":true,"mismatches":0,"input_bytes":5247312,"ids_emitted":1146153,"elapsed_ns":42736703,"spread_ns":10660500,"control_elapsed_ns":29312101,"cycles":null,"cycle_proxy_ns_per_byte":8.144494,"control_cycle_proxy_ns_per_byte":5.586117,"mb_per_s":122.782331,"control_mb_per_s":179.015213,"accepted_bytes":230999,"fallback_bytes":4137844,"shared_table_bytes":262124,"worker_peak_bytes":null,"status":"measured"}
{"experiment":"E1","variant":"resolved-exceptions-1024KiB","control":"lin-exceptions-1024KiB","model_sha256":"ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98","corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":null,"source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":1,"trial":0,"trials":5,"cache_policy":"warm-code-repeated-corpus","verified":true,"mismatches":0,"input_bytes":5247312,"ids_emitted":1146153,"elapsed_ns":49593504,"spread_ns":12348400,"control_elapsed_ns":30998302,"cycles":null,"cycle_proxy_ns_per_byte":9.451221,"control_cycle_proxy_ns_per_byte":5.907463,"mb_per_s":105.806438,"control_mb_per_s":169.277401,"accepted_bytes":526002,"fallback_bytes":3842841,"shared_table_bytes":1048572,"worker_peak_bytes":null,"status":"measured"}
{"experiment":"E1","variant":"resolved-hybrid-32KiB","control":"lin-hybrid-32KiB","model_sha256":"ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98","corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":null,"source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":1,"trial":0,"trials":5,"cache_policy":"warm-code-repeated-corpus","verified":true,"mismatches":0,"input_bytes":5247312,"ids_emitted":1146153,"elapsed_ns":48742801,"spread_ns":16792501,"control_elapsed_ns":26573901,"cycles":null,"cycle_proxy_ns_per_byte":9.289099,"control_cycle_proxy_ns_per_byte":5.064288,"mb_per_s":107.653067,"control_mb_per_s":197.461110,"accepted_bytes":0,"fallback_bytes":4368843,"shared_table_bytes":32756,"worker_peak_bytes":null,"status":"measured"}
{"experiment":"E1","variant":"resolved-hybrid-64KiB","control":"lin-hybrid-64KiB","model_sha256":"ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98","corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":null,"source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":1,"trial":0,"trials":5,"cache_policy":"warm-code-repeated-corpus","verified":true,"mismatches":0,"input_bytes":5247312,"ids_emitted":1146153,"elapsed_ns":50842002,"spread_ns":18507199,"control_elapsed_ns":29497301,"cycles":null,"cycle_proxy_ns_per_byte":9.689152,"control_cycle_proxy_ns_per_byte":5.621412,"mb_per_s":103.208210,"control_mb_per_s":177.891259,"accepted_bytes":0,"fallback_bytes":4368843,"shared_table_bytes":65528,"worker_peak_bytes":null,"status":"measured"}
{"experiment":"E1","variant":"resolved-hybrid-128KiB","control":"lin-hybrid-128KiB","model_sha256":"ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98","corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":null,"source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":1,"trial":0,"trials":5,"cache_policy":"warm-code-repeated-corpus","verified":true,"mismatches":0,"input_bytes":5247312,"ids_emitted":1146153,"elapsed_ns":52575302,"spread_ns":15100200,"control_elapsed_ns":27918001,"cycles":null,"cycle_proxy_ns_per_byte":10.019473,"control_cycle_proxy_ns_per_byte":5.320439,"mb_per_s":99.805646,"control_mb_per_s":187.954431,"accepted_bytes":0,"fallback_bytes":4368843,"shared_table_bytes":131056,"worker_peak_bytes":null,"status":"measured"}
{"experiment":"E1","variant":"resolved-hybrid-256KiB","control":"lin-hybrid-256KiB","model_sha256":"ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98","corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":null,"source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":1,"trial":0,"trials":5,"cache_policy":"warm-code-repeated-corpus","verified":true,"mismatches":0,"input_bytes":5247312,"ids_emitted":1146153,"elapsed_ns":55657202,"spread_ns":23596900,"control_elapsed_ns":26238701,"cycles":null,"cycle_proxy_ns_per_byte":10.606802,"control_cycle_proxy_ns_per_byte":5.000408,"mb_per_s":94.279120,"control_mb_per_s":199.983681,"accepted_bytes":0,"fallback_bytes":4368843,"shared_table_bytes":262144,"worker_peak_bytes":null,"status":"measured"}
{"experiment":"E1","variant":"resolved-hybrid-1024KiB","control":"lin-hybrid-1024KiB","model_sha256":"ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98","corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":null,"source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":1,"trial":0,"trials":5,"cache_policy":"warm-code-repeated-corpus","verified":true,"mismatches":0,"input_bytes":5247312,"ids_emitted":1146153,"elapsed_ns":76523101,"spread_ns":38574500,"control_elapsed_ns":25971001,"cycles":null,"cycle_proxy_ns_per_byte":14.583295,"control_cycle_proxy_ns_per_byte":4.949391,"mb_per_s":68.571607,"control_mb_per_s":202.045042,"accepted_bytes":0,"fallback_bytes":4368843,"shared_table_bytes":1048570,"worker_peak_bytes":null,"status":"measured"}
```

## Final decision

Keep `wp_kernel=current` as the production default. Retain dense and exceptions
behind the explicit resolved switch as negative-result research implementations;
do not enable them for ordinary encode. Remove interned rows and the tested
hybrid cost selector if pruning research code: the former has no observed
full-row sharing, and the latter has zero evaluation coverage. The hybrid claim
is deliberately limited to that selector because frequency-only selection was
not measured. Any reconsideration should begin with a real, disjoint training
workload and a cheaper direct row-index scheme, then repeat phase-scoped PMU
measurements and independent-process promotion trials before changing the
default. Repository-wide gates and clean-checkout verification are deferred to
the integration owner, who runs them once across the union of research
worktrees.

---

# E1 advisor reconciliation addendum

The final E1 instrumentation separates direct DAT hits, resolved STEP/END/REJECT
actions, scalar STEP/END/REJECT fallbacks, and avoided failure steps. Direct hits
and successful STEP actions each consume one byte. END and REJECT consume zero
bytes; a rejected current byte and every later byte are `unscanned_bytes`.
Whole-word attribution independently classifies a word as fallback when any of
its non-direct actions required scalar `L`. `noteWord` asserts all of the
following in safety builds:

- `consumed_bytes + unscanned_bytes == total_word_bytes`;
- `resolved_word_bytes + fallback_word_bytes == total_word_bytes`;
- `consumed_bytes == direct_DAT_hits + resolved_STEP + fallback_STEP`;
- resolved and fallback action totals each equal STEP + END + REJECT.

The locked exceptions-1024 KiB reconciliation run
(`/tmp/e1-counter-reconciliation.jsonl`; manifest
`/tmp/zztok-bench-runs/e1-counter-20261214T080956Z.json`) measured:

| Counter | Value |
|---|---:|
| Direct DAT hits | 4,293,632 |
| Resolved STEP / END / REJECT | 10,174 / 259,403 / 33 |
| Scalar STEP / END / REJECT | 64,802 / 802,381 / 66 |
| Avoided / fallback failure steps | 270,010 / 873,714 |
| Consumed + unscanned | 4,368,608 + 235 = 4,368,843 |
| Resolved + fallback whole-word bytes | 526,002 + 3,842,841 = 4,368,843 |

This resolves the earlier attribution ambiguity: resolved whole-word bytes are
not a failure-step count. Direct DAT hits bypass the table, and resolved END
actions can finish words without any failure pop, so there is no expected
`avoided_failures >= resolved_word_bytes` inequality. The tested hybrid selector
still has exactly zero hits and remains a selector failure. The final counter
rerun also remained slower than `L` (135.609063 versus 240.093308 corpus-equivalent
MB/s), so no E1 decision changed.

New safety tests cover hand-computed actions (including two failure links and
multi-ID order), mixed resolved/scalar rollback and conservation, reserved state
values, `u16` failure-depth overflow, and 99/100/101-scalar Unicode boundaries at
396/400/404 bytes. The final Debug run was **12/12 passed**. Repository-wide and
clean-checkout gates remain assigned to integration.

---

# E2 — Reverse Aho–Corasick for WordPiece

## Status and decisions

E2a, E2b and the requested E2c representations are implemented and exhaustively
verified. **No E2 variant is promoted; production stays `current`.** E2d does not
reuse the added-token candidate generator: filtering a longest added-token
candidate by a boundary can require considering a shorter candidate, and the
existing matcher already implements the required precedence. Keeping that
matcher as the control avoids silently changing added-token behavior. Public
`[CLS]hello[SEP]` and mixed added-token differentials pass unchanged.

| Variant | Decision | Isolated reverse vs `L` (corpus MB/s; word MB/s) | Public production_reverse vs production |
|---|---|---:|---:|
| E2a picks + rollback, compact byte scratch | remove | 66.070899; 55.009762 vs 210.529086; 175.283750 (-68.61%) | 46.018677 vs 96.948235 MB/s (-52.53%) |
| E2b reverse validity, compact byte scratch | remove | 62.817151; 52.300734 vs 189.040531; 157.392661 (-66.77%) | 47.324584 vs 96.650938 MB/s (-51.04%) |
| E2c dense root, byte scratch + validity | experimental | 73.910478; 61.536892 vs 180.734235; 150.476949 (-59.10%) | 50.962243 vs 97.333773 MB/s (-47.65%) |
| E2c compact scalar scratch + validity | remove | 59.966532; 49.927346 vs 200.366236; 166.822294 (-70.07%) | 46.154309 vs 99.387750 MB/s (-53.56%) |
| E2c compact scalar scratch + rollback | remove | 60.664593; 50.508542 vs 195.079667; 162.420767 (-68.90%) | 47.438597 vs 96.351034 MB/s (-50.77%) |
| E2d added-token candidate reuse | keep original matcher | Not enabled: boundary filtering can require shorter candidates. | Original precedence verified by public differential. |

The dense root improves the reverse kernel relative to compact sparse edges, but
remains far behind scalar LinMaxMatch. Its 73.910478 MB/s figure is
corpus-equivalent; on the actual 4,368,843 word-byte denominator it is
**61.536892 word MB/s**, against **150.476949 word MB/s** for `L` (70,995,509 ns
versus 29,033,304 ns). Validity avoids provisional IDs on invalid
words but adds a dependent write/load at every eligible position; it is not a
throughput win. Scalar scratch reduces worst-case scratch slots for multibyte
words, but exact scalar counting and slot translation made it slower on English.

## Correctness argument and coverage

Initial dictionary entries are the exact full spellings, including literal `##`
forms. Continuation entries remove exactly one leading `##` marker and omit only
the empty surface, which can never be consumed by the greedy loop. Reversing
bytes does not require decoding reversed UTF-8. Only original non-continuation
byte positions become eligible starts. `Match` stores ID, byte length and scalar
length in checked `u16` fields.

A reversed suffix matches exactly the corresponding forward prefix. BFS failure
links inherit the longest terminal independently for initial and continuation
classes; a local terminal wins an equal-length tie, while duplicate same-class
spellings are rejected. A root miss consumes one byte and returns to the root.
Consequently, at every forward greedy position, the stored pick is the same
longest eligible token as the oracle. Induction over forward jumps proves exact
emission order. E2a rolls back provisional IDs on the first missing pick. E2b
computes `valid[i]` **after** selecting the longest pick, so it never selects a
shorter token to rescue an invalid suffix. The required `a,ab + ##bc` example
returns one unknown on `abc`.

Verification performed:

- Appendix A: **4,186,112 comparisons and 2,788,608 unknowns**, zero mismatches
  across rollback/validity and byte/scalar scratch.
- Independent hand case for suffix-rescue rejection, non-ASCII text, literal
  marker collisions, empty dictionaries, long terminals and root misses.
- Every BERT layout/mode/scratch combination over all normalized English words:
  zero ID mismatches. Environment-selected reverse loading also passed.
- Final safety-enabled E2 tests all passed (including real BERT). Added
  boundary cases cover 99/100/101 four-byte scalars in both scratch schemes,
  terminal-validity indices, rollback after an existing output prefix, and IDs
  70,000/70,001 to prove that `Match.id: u32` is not truncated. `u16` lengths are
  limited to the pinned 400-byte/100-scalar spans. Empty continuation surfaces
  are explicitly rejected by the independent dictionary builder; literal `##`
  remains a valid initial spelling, not an empty-loop marker.
- E2d evidence: with input `[CLS]x`, the longer single-word `[CLS]` candidate is
  rejected because the following `x` is a word byte, while the shorter
  unrestricted prefix `[C` succeeds and leaves `LS]x`. This test proves that
  longest-candidate-only reuse would lose the required fallback precedence.

## Storage, scratch and measurements

Compact AC uses 2,999,332 bytes; dense root adds 1,024 bytes (3,000,356 total).
Both have 83,315 states and 83,314 explicit reversed-trie edges. The evaluation
scans 4,368,843 word bytes and writes 4,336,738 picks. It sees 99 unknown words.
Rollback writes 1,146,063 provisional IDs versus 1,146,054 for validity, so only
nine provisional IDs are avoided on this corpus, far too few to amortize the
validity array. Corrected scratch writes are 34,693,904 bytes for rollback and
39,030,642 bytes for validity (`pick_writes * 8 + valid_writes`).

Raw trials and summaries are in `/tmp/e2-final.jsonl`, with manifest
`/tmp/zztok-bench-runs/e2-20261214T080956Z.json`. Reproduce with:

```sh
/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh taskset -c 0 \
  ~/.zig/latest/zig run -OReleaseFast \
  -Mroot=src/wordpiece/bench_reverse.zig -- --runs 5
```

---

# E3 — Compiled multi-byte transitions

## Status and decisions

All widths (2, 4 and 8), all three requested representations, both probe
policies, and E3-over-L/E3-over-E1 are implemented and measured at 32/64/128 KiB.
There is no staged or placeholder path. **The default remains `wp_stride=1` and
`wp_kernel=current`; no E3 cell is promoted.**

| Variant | Decision | Best measured one-probe isolated result |
|---|---|---|
| Direct width-2 rows | experimental | 64 KiB: 99.453560 vs 240.855973 MB/s (-58.71%). The corrected selector has 83,208 width-2 hits at this point (70,248 at 32 KiB), but probe cost still dominates them. |
| Per-state sorted arrays | remove | 32 KiB: 71.138940 vs 242.604472 MB/s (-70.68%). Larger 128 KiB rows did not recover throughput. |
| Bounded open addressing | remove | 32 KiB: 75.515683 vs 212.093987 MB/s (-64.40%). Open-32 beats open-64/open-128 (71.629352 / 67.461975), and secondary probes remain expensive. |
| Longest-first policy | remove | Sorted 128 KiB: 38.784470 vs 242.045121 MB/s (-83.97%), with 2,151,193 failed probes. |
| One-probe policy | experimental | Faster than longest-first but still loses every paired cell. |
| E3 over E1 | remove composed configuration | E3+L direct 32 KiB is 96.837002 MB/s; E3+E1 is 62.061500 MB/s, while the actual-joint-budget E1-only control is 210.221178 MB/s. E1 fallback compounds rather than hides lookup cost. |
| Stride 2 / 4 / 8 | remove all | 128 KiB one-probe: 53.129050 / 59.236127 / 53.746809 MB/s respectively, all below paired scalar controls. |

Public full-encode results agree with the negative direction. For direct 32 KiB,
production E3+L is 73.934152 versus 121.296722 MB/s (-39.05%). For sorted 32 KiB,
it is 53.899011 versus 118.857500 MB/s (-54.65%). For open 64 KiB, it is
52.325195 versus 111.806936 MB/s (-53.20%). The whole-word front-end therefore
does not conceal the multi-byte lookup cost.

## Composition, key and rejection proof

Each key contains the full state, width and exact eight-byte padded key. At a
reachable boundary, construction replays `L.resolve` for each byte and records
all emissions in order, failure depth, destination, and rejection position. A
wide action may end on an unresolved live prefix. Rejection stores its
zero-based position inside the key width, preserves earlier failure pops for the
differential, and rewinds the whole word at runtime. END is never included in a
wide key and is applied exactly once by the one-byte fallback.

Runtime probes first check `width <= end - cursor`, then copy only those bytes
into the key. State and width are membership fields; hash/open-slot placement is
only a candidate selector, and acceptance always compares the full key. A wide
miss performs no mutation of state, cursor or outputs. Fallback width one uses
`L.resolve` or E1's identical `resolveStep`; a semantic REJECT never becomes a
retry. No key crosses an added-token or normalization boundary.

Selection charges both hit and estimated miss probes in quarter-step units with
`visits * 4 * (width - 1 + failure_steps) - state_width_total`. A full scalar
step is assigned four units and a table probe one, so failure-free width-2
candidates are no longer forced to zero score. The selected portfolio is replayed
on the training trace, zero-hit entries are discarded, and the remaining budget
is rebuilt once using marginal dispatch coverage. Longest-first probes 8/4/2 in
order. One-probe merges every selected width for each `(state, first_byte)` and
uses the longest profitable width, falling back immediately to width one on
absence or miss.

Verification includes every stored-key replay, every byte mutation including
NUL, state/width perturbation, forced open-address collisions, every truncated
tail, multi-ID pops, unresolved destinations, and halfway rejection. Dedicated
non-vacuous tests assert actual width hits for every applicable layout, policy,
and L/E1 backend, exact IDs `[1,3,4,6]`, rejection after provisional emissions,
unresolved-prefix completion through END, and mixed wide/scalar rollback with a
pre-existing output prefix. Probe-disabled execution of the identical loop has
zero attempted probes. No offset field exists in this module: it operates only
on finalized normalized words, so original-text offset mapping is outside E3 and
remains in the unchanged front end. Stride 2/4/8 bounds, E3-over-E1, and actual
model-load environment selection pass. Appendix A's full 4,186,112-word campaign
additionally passed for forward E1 and E3 with the exact 2,788,608 unknown count,
zero mismatches.

## Budget, coverage and timing

Joint E3+E1 rows split the stated budget in half; `joint_bytes` never exceeds
the corresponding total budget. `Hits` are actual evaluation dispatches, not
overlapping profile windows. `Failed` and `Secondary` are probe counts from the
one-probe diagnostic; longest-first failures are separately reported above.

| Layout / stride | E3 B | E1 half B | Joint B | Entries | Hits 2 / 4 / 8 | Failed | Secondary |
|---|---:|---:|---:|---:|---:|---:|---:|
| sorted 32 KiB / 8 | 16,380 | 16,360 | 32,740 | 313 | 70,411 / 20,108 / 6,683 | 43,397 | 0 |
| sorted 64 KiB / 8 | 32,760 | 32,736 | 65,496 | 644 | 75,490 / 29,122 / 8,164 | 50,514 | 0 |
| sorted 128 KiB / 8 | 65,520 | 65,508 | 131,028 | 1,311 | 73,782 / 35,961 / 10,260 | 59,402 | 0 |
| sorted 128 KiB / 4 | 65,536 | 65,508 | 131,044 | 1,267 | 83,075 / 62,701 / 0 | 66,485 | 0 |
| sorted 128 KiB / 2 | 65,520 | 65,508 | 131,028 | 1,170 | 214,456 / 0 / 0 | 38,008 | 0 |
| direct 32 KiB / 2 | 16,236 | 16,360 | 32,596 | 16 | 70,248 / — / — | 18,712 | 0 |
| direct 64 KiB / 2 | 32,436 | 32,736 | 65,172 | 31 | 83,208 / — / — | 19,906 | 0 |
| direct 128 KiB / 2 | 64,864 | 65,508 | 130,372 | 62 | 95,049 / — / — | 20,531 | 0 |
| open 32 KiB / 8 | 12,664 | 16,360 | 29,024 | 128 | 64,604 / 12,830 / 4,604 | 32,983 | 69,366 |
| open 64 KiB / 8 | 25,164 | 32,736 | 57,900 | 256 | 68,738 / 18,281 / 6,047 | 41,723 | 92,060 |
| open 128 KiB / 8 | 50,300 | 65,508 | 115,808 | 512 | 74,876 / 26,452 / 7,702 | 48,152 | 126,859 |

All throughput rows below use the one-probe policy and five rotated trials.
`E3+L` and scalar use the normalized evaluation corpus; public rows use the
matching raw disjoint half. True PMU cycles and branch/cache counters remain
unmeasured; `ns/B` is the same clock proxy used for E1/E2.

| Layout / stride | E3+L MB/s | Scalar MB/s | Delta | Public E3+L | Public control | Public delta |
|---|---:|---:|---:|---:|---:|---:|
| sorted 32 / 8 | 71.138940 | 242.604472 | -70.68% | 53.899011 | 118.857500 | -54.65% |
| sorted 64 / 8 | 67.444675 | 247.208758 | -72.72% | 52.899809 | 128.973663 | -58.98% |
| sorted 128 / 8 | 53.746809 | 239.126286 | -77.52% | 42.636460 | 127.859930 | -66.65% |
| sorted 128 / 4 | 59.236127 | 228.106291 | -74.03% | 46.160251 | 125.657010 | -63.26% |
| sorted 128 / 2 | 53.129050 | 245.583965 | -78.37% | 45.072389 | 128.313748 | -64.87% |
| direct 32 / 2 | 96.837002 | 240.729004 | -59.77% | 73.934152 | 121.296722 | -39.05% |
| direct 64 / 2 | 99.453560 | 240.855973 | -58.71% | 70.243942 | 126.208384 | -44.34% |
| direct 128 / 2 | 89.306462 | 244.089646 | -63.41% | 66.614926 | 124.006650 | -46.28% |
| open 32 / 8 | 75.515683 | 212.093987 | -64.40% | 57.432765 | 116.632006 | -50.76% |
| open 64 / 8 | 71.629352 | 229.513331 | -68.79% | 52.325195 | 111.806936 | -53.20% |
| open 128 / 8 | 67.461975 | 247.085034 | -72.70% | 49.664194 | 108.775380 | -54.34% |

### Counter reconciliation and attribution controls

For direct 32 KiB one-probe, 88,960 attempted probes equal 70,248 hits plus
18,712 selector misses; there are also 1,723 insufficient-tail skips,
2,026,141 no-preferred-width policy skips, and zero secondary probes.
`consumed_wide_bytes = 140,496`,
`consumed_fallback_bytes = 2,046,511`, and `rejected_unscanned_bytes = 173`, so
`140,496 + 2,046,511 + 173 = 2,187,180` word bytes. `rollback_emissions = 6`.
`accepted_bytes` counts only successful wide bytes. `fallback_bytes = 2,046,684`
therefore includes both scalar-fallback bytes and rejected/unscanned suffixes;
it is not presented as a probe count. Open-32 similarly conserves bytes:
`217,360 + 1,969,647 + 173 = 2,187,180`, with 115,021 attempted probes and
69,366 secondary probes.

The probe-disabled control runs the identical E3 loop with no table lookups.
Direct-32 E3+L is 96.837002 MB/s, its probe-disabled control is 169.377812
MB/s, and scalar `L` is 240.729004 MB/s. This separates lookup overhead from the
fallback-loop implementation but does not claim the fallback loop is identical
to the optimized whole-word `L.encode` loop. The standalone E1-only control uses
16,228 bytes versus 16,236 E3 bytes and reaches 217.645427 MB/s. The actual
joint-budget E1-only control reaches 210.221178 MB/s versus 62.061500 for E3+E1.
Thus standalone E3, probe dispatch, and E1 composition are reported as separate
costs rather than attributing every loss to E1.

The exact training/evaluation boundary is byte offset **2,623,948**, the first
newline at or after half of the 5,247,644-byte corpus. Training is `[0, 2,623,948)`
with SHA-256 `e66eda557008aaf0428a4bf7a29441244f843e4bd1476a300c6a8acebc03c800`;
evaluation is `[2,623,948, 5,247,644)` with SHA-256
`2b3901661b9dc419b881d5ce5f5ecfebf882cb4933f48f98211396aa4ef13bfd`.
`e3-slice-manifest.json` records the rule and both hashes; its own
`slice_manifest_sha256` is
`2abf16fbfc1e47cbcb6b3cd7cf65470a026b343f5f83c81a3ce3f4ec1b61ba8c`.
The evaluation slice has 2,623,696 raw bytes, 2,623,476 normalized bytes,
2,187,180 word bytes, and 566,890 IDs.

Auditable results are persisted in the worktree as `e2-trials.jsonl` and
`e3-trials.jsonl`, including every trial for both policies, all ten scalar,
standalone, joint, probe-disabled and production backends, and the exact slice
digest. The `/tmp` files below are convenience copies, not the only record.

Raw E3 trials are persisted as `/tmp/e3-sorted32-v2.jsonl`,
`/tmp/e3-sorted64-v2.jsonl`, `/tmp/e3-sorted128-v2.jsonl`,
`/tmp/e3-direct-v2.jsonl`, and `/tmp/e3-open-v2.jsonl`, with matching
manifests `/tmp/zztok-bench-runs/e3-sorted32-v2-20261214T080956Z.json`,
`e3-sorted64-v2-20261214T080956Z.json`, `e3-sorted128-v2-20261214T080956Z.json`,
`e3-direct-v2-20261214T080956Z.json`, and `e3-open-v2-20261214T080956Z.json`.
Reproduce each with the same benchmark root and `--layout <name> [--budget-kib N]`.

## Wave-2 machine-readable §11 rows

`wave2-results.jsonl` contains 49 aggregate rows: five E2 rows and 44 E3 rows
(E3-over-L and E3-over-E1 for all 22 layout/budget/policy cells). Each includes
the fixture hashes, source commit, CPU, worker count, five-trial median/spread,
word-byte throughput, table bytes, coverage/fallback attribution, zero mismatch
status, and explicit `cycles: null` / `worker_peak_bytes: null` fields. Raw
per-trial rows remain in the `/tmp` files cited above. Representative rows:

```jsonl
{"experiment":"E2","variant":"E2c-validity-dense-root-byte","control":"lin","model_sha256":"ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98","corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":null,"source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":1,"trial":0,"trials":5,"cache_policy":"warm-code-repeated-corpus","verified":true,"mismatches":0,"input_bytes":5247312,"word_input_bytes":4368843,"ids_emitted":1146153,"elapsed_ns":70995509,"spread_ns":6809801,"cycles":null,"cycle_proxy_ns_per_byte":13.529881,"mb_per_s":73.910478,"corpus_equivalent_mb_per_s":73.910478,"word_mb_per_s":61.536892,"control_elapsed_ns":29033304,"control_corpus_equivalent_mb_per_s":180.734235,"control_word_mb_per_s":150.476949,"accepted_bytes":4368843,"fallback_bytes":0,"shared_table_bytes":3000356,"worker_peak_bytes":null,"status":"measured"}
{"experiment":"E3","variant":"E3-direct-32KiB-w8-one_probe-e3_l","control":"scalar","model_sha256":"ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98","corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":"2abf16fbfc1e47cbcb6b3cd7cf65470a026b343f5f83c81a3ce3f4ec1b61ba8c","source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":1,"trial":0,"trials":5,"cache_policy":"warm-code-repeated-corpus","verified":true,"mismatches":0,"input_bytes":2623476,"word_input_bytes":2187180,"ids_emitted":566890,"elapsed_ns":27091669,"spread_ns":3493680,"control_elapsed_ns":10898047,"control_l_elapsed_ns":15488900,"control_e1_elapsed_ns":34012598,"e1_standalone_elapsed_ns":12053899,"cycles":null,"cycle_proxy_ns_per_byte":10.326631,"mb_per_s":96.837002,"word_mb_per_s":80.732568,"accepted_bytes":140496,"fallback_bytes":2046684,"fallback_includes_unscanned":true,"consumed_fallback_bytes":2046511,"rejected_wide_bytes":0,"rejected_unscanned_bytes":173,"rollback_emissions":6,"attempted_probes":88960,"failed_probes":18712,"insufficient_tail":1723,"policy_skips":2026141,"secondary_probes":0,"shared_table_bytes":16236,"e1_table_bytes":0,"e1_standalone_bytes":16228,"worker_peak_bytes":null,"status":"measured"}
```

Final integration note: E1's targeted Debug suite is 12/12, and both final
Wave-2 safety-enabled root suites are **34/34 passed**, including all new
boundary, non-vacuous-dispatch, and Appendix tests. Reverse/stride environment
smoke tests pass. The orchestrator still owns the repository-wide gate and
clean-checkout verification.
