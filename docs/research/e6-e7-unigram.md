<<<<<<< HEAD
# E8 — Compose block transformations

## Decision

**Keep the production default sequential. Promote no E8 candidate to the general default.**

| Variant | Decision | Evidence |
|---|---|---|
| `sequential` | **enable (default)** | It is the only sensible path below the measured crossover and has no worker-pool cost. |
| `exact_scan` without convergence | **remove** | Convergence dominated it at every measured block size. At 1 MiB/8 cores/16 KiB blocks, convergence reduced simulated state-steps from 4,194,304 to 1,048,969 and median wall time from 8.662 ms to 5.110 ms. |
| `exact_scan+convergence` | **workload-specific opt-in only** | It won when independent partitioning degenerated: the 1 MiB no-safe-boundary `long-word` input took 6.956 ms versus 15.036 ms independent and 13.397 ms sequential. It lost to independent scanning on ordinary English, Chinese, and math-latex, so there is no general opt-in. |
| `speculative` | **remove as a production candidate** | No measured workload gave a material win over the best equal-core control. English accepted only 2/64 predicted blocks and sequentially fell back for 950,272/1,048,576 bytes. Punctuation was merely at parity with independent scanning. |
| Complete-summary interning | **experimental** | Repeated punctuation and long-word blocks interned 64 summaries to 1 (8,448 to 388 conceptual bytes), but ordinary English interned 64 to 62 and saved only 8 conceptual bytes. It is not on the production scan path. |
| WordPiece/BPE model-stage extension | **blocked** | Whole-word unknown rollback and ranked-merge history invalidate plain event concatenation; see the counterexamples below. |
| Unigram extension | **blocked / explicitly out of scope** | No exact finite residual construction was attempted. |

`exact_scan+convergence` retains a **manual workload-specific research opt-in**, but any specialized dispatch heuristic remains **experimental**. The single 1 MiB `long-word` point does not establish a size threshold or justify automatic dispatch. Measure the workload-specific crossover against both sequential and independent scanning on additional no-safe-boundary inputs before enabling such a heuristic. This is a scanner-fixture result, not an end-to-end tokenizer promotion.

## Scope and frozen problem

`src/experimental/blocks.zig` implements the guide's first, deliberately small fixture: a delimiter transducer with four incoming states (`empty`, `in_word`, `pending_cr`, and both bits). It emits byte-span `word` and `newline` events. NUL is an irreversible `invalid_byte`; malformed UTF-8 is rejected before partitioning. This is **not** a claim that Qwen/GPT-2/Llama/DeepSeek pretokenization has this four-state residual.

The public production encode path is unchanged. `ZZTOK_BLOCKS=sequential|exact_scan|speculative` is implemented by `blocks.Runner.scanEnv`; `sequential` is the default and unknown values are rejected. The independent-boundary scanner is a benchmark control, not an environment mode. No model IDs are emitted, so `ids_emitted` is deliberately `null` in measurement rows.

The full production split stage was not forced into this design. Its ordered leftmost matching, contractions, Unicode runs, and arbitrary run lookahead do not presently expose a proven small entry-state representation. Treating it as the four-state fixture would change tokenization.

## Exact construction and proof note

For entry state `q`, a block summary records:

- exit `FutureKey`: state plus pending word/CR positions;
- finalized event count;
- first irreversible error and its relative offset;
- actual input length.

A position is `relative(offset)`, `incoming_word`, `incoming_cr`, or `none`. Thus an event that starts before a block is explicit rather than forged at the block boundary.

For `C = compose(A, B)`:

```text
C.exits[q] = substituteIncoming(B.exits[A.exits[q].state], A.exits[q])
C.count[q] = A.count[q] + B.count[A.exits[q].state]
relative_B(offset) becomes relative_A+B(A.input_len + offset)
```

If `A` already contains the first error, its exit, count, and error are frozen and `B` cannot replace them. Otherwise the earliest error is `A`'s error or `B`'s error shifted by `A.input_len`. Identity maps every state to itself with symbolic incoming positions, zero events, and no error. This makes the enriched composition associative, including offsets and errors, not merely associative for exit-state bits.

The exact path performs these phases:

1. Validate UTF-8 and move each requested cut back to a scalar boundary. No synthetic end-of-input is inserted.
2. Simulate every block for all four entry states. Naive work is exactly `S*n = 4*n` state-steps.
3. Build a parallel Hillis–Steele inclusive scan using `compose(A,B) = B[A]`, then convert it to an exclusive scan. A sequential exclusive scan is the test reference.
4. Evaluate each actual entry context from its exclusive prefix. Scan actual event counts to obtain disjoint output ranges.
5. Replay each block once from its actual entry into its private output range. Replay independently checks the exit key against the prediction and adjacent exits against the next entry.
6. Resolve pending positions and concatenate in input order. Finalize a pending word or CR exactly once at true end-of-input.

Convergence merges only equal **complete future keys** for exact summaries. Past counts remain per original entry. State-only convergence is measured separately because equal future states do not prove equal pending output positions. The 256-byte long-word test is the distinction: state-only exits converge, while enriched incoming-word positions never converge.

Speculation predicts `empty`, encodes into private scratch, and publishes nothing until ordered reconciliation. Acceptance requires exact entry agreement. A wrong chain over budget resumes sequentially from the last verified boundary. IDs or events are never exposed early. The independent control cuts only after a non-CR delimiter, where finalization is provably a no-op and the next entry is `empty`.

## Verification performed

Both commands completed with **11/11 tests passing** (eight E8 tests, two imported pool tests, and the launcher test):

```sh
~/.zig/latest/zig test -O Debug -Mroot=.e8_test_root.zig
~/.zig/latest/zig test -O ReleaseFast -Mroot=.e8_test_root.zig
```

Coverage includes:

- left/right identity, 729 enriched triples for associativity, and all five binary reduction trees for four inputs;
- every valid scalar split point of five mixed inputs, with five-block partitions containing leading, middle, and trailing empty blocks;
- sequential versus parallel prefix transforms and actual event output;
- empty input, CRLF across cuts, combining-mark sequences, long punctuation, literal split special-token spellings, unknown words, NUL late errors, and incomplete UTF-8;
- 256 deterministic mixed-input cases against five candidate configurations (1,280 candidate scans), with zero status, offset, or event mismatches;
- the adversarial no-exact-convergence case and complete-summary interning;
- explicit open-word and pending-CR boundaries followed by an intermediate NUL, later event-producing blocks, a second error, and pending EOF output, through exact replay, speculative repair, and sequential fallback;
- environment default, both experimental values, and invalid-value rejection.

The complete fixture differential has **15/15 verified rows, zero mismatches**: every byte of English (5,247,644), Chinese (5,245,713), and math-latex (5,243,336), at 256 B, 1 KiB, 4 KiB, 16 KiB, and 64 KiB. See `rd-data/e8/full-fixture-differential.jsonl`.

Per the assignment, no repo-wide test, formatter, or LSP gate was run. The benchmark itself compiled in `ReleaseFast` and verifies every warmed and timed result against sequential output outside the timed region.

## Machine and method

- Baseline: `2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c`.
- Source diff SHA-256: `22297c47229ffabcb9b402b0a699230085ce33d1535e80b5b5a00ed7cf98aacd`.
- Zig 0.17.1; Rust 1.100.0; `ReleaseFast`, `aarch64-linux`, baseline CPU target.
- Twenty homogeneous Cortex-A725 cores (MIDR `0x410fd871`); measurements used CPUs 0–7 with `taskset`.
- Linux 6.18.58.1 WSL2 aarch64; 64 KiB L1 and 512 KiB L2 per core, 16 MiB shared L3.
- Pools and code were warmed before timing. Validation, partition, scans, counts, copies, repair, and finalization were inside wall time. Verification was outside it.
- Five screening trials per cell; 15 paired trials with rotating launch order for close cells. Wall time and process `getrusage` user+system CPU time are both reported.
- Timed runs reuse a fixed warmed prefix; they are comparative repeated-document measurements, **not fresh-disjoint-document promotion evidence**.
- `worker_peak_bytes` is accounted result/descriptor scratch, not a true per-worker RSS high-water mark. `dispatch_ns` is a separately measured all-lane claim/wakeup/barrier/join probe, not time subtracted from encode.
- PMU cycles/instructions/cache events and short-request p99 are unmeasured.

All timing went through `bench-lock.sh`. Raw trial rows and the run manifest are in `rd-data/e8/`; coordinating manifests are also in `/tmp/zztok-bench-runs/`.

## Frozen production control

This control was measured **before** changing layouts. It is the existing production split scanner, not the new delimiter oracle. Values are median MB/s over five runs on 1 MiB prefixes; full min/max are in `production-control.log`.

| Corpus | Grammar | Scalar MB/s | SIMD MB/s |
|---|---|---:|---:|
| English | Qwen | 402.416 | 276.969 |
| English | GPT-2 | 408.993 | 314.519 |
| English | Llama3 | 406.157 | 305.645 |
| English | DeepSeek v4 | 282.650 | 230.842 |
| Chinese | Qwen | 180.942 | 204.011 |
| Chinese | GPT-2 | 170.312 | 182.339 |
| Chinese | Llama3 | 234.728 | 215.061 |
| Chinese | DeepSeek v4 | 130.127 | 121.580 |
| math-latex | Qwen | 338.655 | 276.057 |
| math-latex | GPT-2 | 361.665 | 281.376 |
| math-latex | Llama3 | 255.420 | 252.292 |
| math-latex | DeepSeek v4 | 214.367 | 207.840 |

## Scaling: 1 MiB English, fixed comparison configurations

Exact and speculative rows use 16 KiB blocks; independent uses 64 KiB. These are fixed comparison configurations, **not each variant's screened optimum**. In particular, speculative scanning took 18.554 ms at its screened 64 KiB size versus 25.326 ms at 16 KiB in the block sweep; even the 64 KiB result still lost to sequential and independent scanning decisively. Cells are median wall milliseconds, with median total CPU milliseconds in parentheses. Spread and every trial are in `scaling.jsonl`.

| Variant | 1 core | 2 cores | 4 cores | 8 cores | 8-core accounted scratch |
|---|---:|---:|---:|---:|---:|
| Sequential | 16.708 (16.712) | 16.802 (16.806) | 18.427 (18.431) | 17.085 (17.090) | 3.026 MB |
| Exact, naive | 55.533 (55.536) | 26.910 (52.281) | 14.571 (55.205) | 8.662 (57.461) | 2.264 MB |
| Exact + convergence | 28.396 (28.399) | 14.152 (27.617) | 8.166 (30.153) | **5.110** (32.079) | 2.264 MB |
| Independent boundaries | 16.942 (16.946) | 10.649 (19.209) | 6.678 (19.510) | **5.023** (23.973) | 5.947 MB |
| Speculative, budget 2 | 35.111 (35.114) | 27.020 (36.649) | 25.135 (43.114) | 25.003 (53.732) | 5.049 MB |

At eight cores, exact+convergence was 3.34× faster than sequential in wall time but used 1.88× total CPU. Independent was 3.40× faster with 1.40× total CPU and was also slightly faster in wall time. The naive summary's 4.000 state-steps/byte is explicit; convergence reduced it to 1.00038 state-steps/byte here.

Median phase times at eight cores expose the remaining costs:

| Variant | UTF-8 | Summary/speculation | Associative scan | Replay/count/copy |
|---|---:|---:|---:|---:|
| Exact, naive | 0.294 ms | 5.342 ms | 0.210 ms | 2.360 ms |
| Exact + convergence | 0.292 ms | 1.915 ms | 0.239 ms | 2.423 ms |
| Independent | 0.284 ms | — | — | 4.429 ms |

The separate all-lane synchronization probe was noisy under WSL scheduling (0.235–3.636 ms medians across these processes); raw per-process values are retained and are not hidden inside a claimed speedup.

## Block-size sweep: 1 MiB English, 8 cores

Median wall milliseconds; sequential was approximately 16.5–17.3 ms across these cells.

| Block size | Exact naive | Exact + convergence | Independent | Speculative |
|---|---:|---:|---:|---:|
| 256 B | 29.459 | 29.073 | 106.783 | 188.442 |
| 1 KiB | 16.747 | 13.352 | 25.600 | 32.545 |
| 4 KiB | 9.609 | 7.466 | 10.486 | 27.907 |
| 16 KiB | 8.057 | 6.106 | 8.929 | 25.326 |
| 64 KiB | 10.419 | **6.094** | **5.057** | 18.554 |

Small blocks magnify scan/synchronization and per-block allocation costs. Exact+convergence scratch fell from 5.204 MB at 256 B to 2.229 MB at 64 KiB. Its measured state-step multiplier fell from 1.0230 to 1.00009 as longer blocks amortized entry divergence.

## Crossover and paired intervals

The first measured **median** win over sequential was at 64 KiB, but its paired interval included parity. Thus 64 KiB is the observed crossover, not a statistically sharp minimum. The 1 MiB cell is the first paired cell here with a clearly favorable exact/sequential interval. No tighter threshold is claimed.

| Input | Exact median | Sequential median | Exact/sequential mean ratio [paired 95% CI] | Independent/sequential mean ratio [95% CI] |
|---|---:|---:|---:|---:|
| 24 KiB | 0.647 ms | 0.406 ms | 1.607 [1.444, 1.769] | 1.246 [1.137, 1.354] |
| 32 KiB | 0.662 ms | 0.504 ms | 1.437 [1.161, 1.712] | 1.297 [1.036, 1.559] |
| 48 KiB | 1.107 ms | 0.747 ms | 1.234 [1.050, 1.418] | 1.110 [0.958, 1.262] |
| 64 KiB | 0.813 ms | 1.040 ms | 0.942 [0.754, 1.130] | 1.278 [1.055, 1.500] |
| 1 MiB | 6.049 ms | 17.826 ms | **0.350 [0.310, 0.390]** | **0.296 [0.263, 0.328]** |

At 1 MiB, exact/independent had mean wall ratio **1.197 [1.095, 1.299]**: exact was 19.7% slower on mean paired ratio. At 64 KiB that ratio was 0.782 [0.598, 0.967], showing that the relative winner changes with size.

Other 1 MiB fixtures reinforce the negative general-default decision:

| Corpus | Exact + convergence best | Independent best | Sequential | Exact versus independent |
|---|---:|---:|---:|---:|
| Chinese | 5.469 ms (16 KiB) | 3.889 ms (16 KiB) | 14.674 ms | 40.6% slower |
| math-latex | 6.084 ms (16 KiB) | 5.739 ms (64 KiB) | 15.428 ms | 6.0% slower |

The strongest small-input failure was 4 KiB in screening: 241.6 µs exact versus 63.4 µs sequential (3.81× the time).

## Convergence, speculation, and adversarial inputs

All rows are 1 MiB, 8 cores, median wall time. Exact uses 16 KiB and independent 64 KiB blocks.

| Corpus | Sequential | Exact + convergence | Independent | Speculative budget 0 / 2 / unlimited |
|---|---:|---:|---:|---:|
| `long-word` | 13.397 ms | **6.956 ms** | 15.036 ms | 17.223 / 17.075 / 16.814 ms |
| `punctuation` | 14.666 ms | 4.886 ms | 2.790 ms | 2.959 / 2.992 / **2.780 ms** |
| `crlf` | 18.584 ms | **7.154 ms** | 7.780 ms | 10.848 / 11.197 / 10.115 ms |

`long-word` had 64/64 enriched non-converging blocks and 2,097,280 simulated steps, hence **2.000122 state-steps/byte** (`2 + 128/1,048,576`). Each of the 64 blocks needs four simulations on its first byte and at least two thereafter; the extra `2 × 64 = 128` first-byte steps explain the amount above two. This is the measured specialized case where E8 wins: no independent safe cut exists, but block transformations still parallelize exactly.

Bytes-to-convergence are totals over blocks, recorded by `convergence.jsonl`; zero exact bytes with 64 non-converging blocks means convergence never occurred. State-only convergence normally took one byte per block, while exact pending-position convergence took 265/64 = 4.14 bytes per English block on average.

| Corpus | Blocks | State-convergence bytes | Exact-convergence bytes | Exact non-converging blocks |
|---|---:|---:|---:|---:|
| English | 64 | 64 | 265 | 0 |
| Chinese | 65 | 65 | 9,857 | 0 |
| math-latex | 65 | 65 | 263 | 1 |
| `long-word` | 64 | 64 | 0 | 64 |
| `punctuation` | 64 | 64 | 64 | 0 |
| `crlf` | 64 | 64 | 64 | 0 |

Speculative behavior is recorded, not hidden:

- English, budget 2: 2/64 accepted predictions (32,768 prediction-accepted bytes), 5 wrong predictions, and 4 repaired blocks (65,536 repaired bytes), then 950,272 fallback bytes (90.6% of input). The aggregate `accepted_bytes = 98,304` is the non-fallback total: **32,768 prediction-accepted + 65,536 repaired**. These categories sum with fallback to all 1,048,576 input bytes; prediction acceptance alone is not 98,304 bytes. `speculative-reconciliation.jsonl` records the categories independently for every new trial.
- `long-word`, budget 0: 1/64 accepted, 1,032,192 fallback bytes.
- `long-word`, unlimited budget: 63/64 repaired blocks, 1,032,192 repaired bytes, no fallback, still slower than sequential.
- `punctuation` and `crlf`: 64/64 accepted predictions. Unlimited speculation was only 0.4% faster than independent on punctuation and remained slower on CRLF.

## Compact summaries

A complete `Transform` is 132 bytes. The packing analysis compares direct enriched vectors with unique-transform interning plus a `u32` ID per block; it does not count that as a free hash-map implementation.

| Corpus, 64 blocks | Unique | Direct enriched | Interned conceptual | Direct state-only | Default+exceptions state-only |
|---|---:|---:|---:|---:|---:|
| English | 62 | 8,448 B | 8,440 B | 256 B | 128 B |
| punctuation | 1 | 8,448 B | 388 B | 256 B | 128 B |
| long-word | 1 | 8,448 B | 388 B | 256 B | 128 B |

Interning is keyed by the complete semantic transform, including errors and symbolic positions. No content-only cross-input cache was enabled.

## WordPiece/BPE/Unigram counterexamples

- **WordPiece:** if a block emits a provisional prefix of a word and a later suffix has no eligible continuation, greedy WordPiece replaces the **whole word** with one unknown. Already concatenated prefix events must therefore be revoked. A correct extension needs a pending whole-word descriptor and rollback; this implementation deliberately does not pretend event concatenation is sufficient. Guaranteed finalized-word scheduling remains the control.
- **BPE:** with ranks `b+c < a+b`, ranked `abc` is `a,bc`. Consequently the proposed pieces `ab,c` are not a valid trajectory even though `ab+c` itself has no merge. Local terminal-pair compatibility misses output-history constraints. No finite residual was proven for the pinned model, so no model-stage summary was forced in.
- **Unigram:** explicitly excluded; no Viterbi score-vector construction was attempted.

## §11 machine-readable rows

The canonical per-trial rows are the `rd-data/e8/*.jsonl` files. The following JSONL gives representative **aggregate** rows (`trial:null`); `elapsed_min_ns`/`elapsed_max_ns` preserve spread. For speculative rows, `accepted_bytes` is non-fallback work, while `prediction_accepted_bytes` and `repair_bytes` disaggregate it. `worker_peak_bytes` means accounted scratch as described above. Nulls are intentionally unmeasured or not applicable.

```jsonl
{"experiment":"E8","variant":"sequential","control":"sequential","model":"delimiter-cr-word-v1","model_sha256":null,"corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":"9a42f5e197c263eb13afe9c4053b26b0f020f70a7076adf192d145c9c27bca61","source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":8,"trial":null,"cache_policy":"off","verified":true,"mismatches":0,"input_bytes":1048576,"ids_emitted":null,"events_emitted":184810,"elapsed_ns":17084971,"elapsed_min_ns":15668772,"elapsed_max_ns":19917466,"cpu_ns":17090000,"cycles":null,"accepted_bytes":1048576,"fallback_bytes":0,"shared_table_bytes":0,"worker_peak_bytes":3026040,"status":"ok"}
{"experiment":"E8","variant":"exact_scan","control":"sequential","model":"delimiter-cr-word-v1","model_sha256":null,"corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":"9a42f5e197c263eb13afe9c4053b26b0f020f70a7076adf192d145c9c27bca61","source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":8,"trial":null,"cache_policy":"off","verified":true,"mismatches":0,"input_bytes":1048576,"ids_emitted":null,"events_emitted":184810,"elapsed_ns":8661785,"elapsed_min_ns":7566187,"elapsed_max_ns":9081385,"cpu_ns":57461000,"cycles":null,"accepted_bytes":1048576,"fallback_bytes":0,"shared_table_bytes":0,"worker_peak_bytes":2264376,"status":"ok"}
{"experiment":"E8","variant":"exact_scan+convergence","control":"sequential and independent-64KiB","model":"delimiter-cr-word-v1","model_sha256":null,"corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":"9a42f5e197c263eb13afe9c4053b26b0f020f70a7076adf192d145c9c27bca61","source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":8,"trial":null,"cache_policy":"off","verified":true,"mismatches":0,"input_bytes":1048576,"ids_emitted":null,"events_emitted":184810,"elapsed_ns":5109692,"elapsed_min_ns":4692592,"elapsed_max_ns":5376390,"cpu_ns":32079000,"cycles":null,"accepted_bytes":1048576,"fallback_bytes":0,"shared_table_bytes":0,"worker_peak_bytes":2264376,"status":"ok"}
{"experiment":"E8","variant":"independent","control":"sequential","model":"delimiter-cr-word-v1","model_sha256":null,"corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":"9a42f5e197c263eb13afe9c4053b26b0f020f70a7076adf192d145c9c27bca61","source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":8,"trial":null,"cache_policy":"off","verified":true,"mismatches":0,"input_bytes":1048576,"ids_emitted":null,"events_emitted":184810,"elapsed_ns":5023391,"elapsed_min_ns":4564792,"elapsed_max_ns":5371191,"cpu_ns":23973000,"cycles":null,"accepted_bytes":1048576,"fallback_bytes":0,"shared_table_bytes":0,"worker_peak_bytes":5946764,"status":"ok"}
{"experiment":"E8","variant":"speculative","control":"sequential and independent-64KiB","model":"delimiter-cr-word-v1","model_sha256":null,"corpus_sha256":"dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196","slice_manifest_sha256":"9a42f5e197c263eb13afe9c4053b26b0f020f70a7076adf192d145c9c27bca61","source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":8,"trial":null,"cache_policy":"off","verified":true,"mismatches":0,"input_bytes":1048576,"ids_emitted":null,"events_emitted":184810,"elapsed_ns":25002957,"elapsed_min_ns":22648861,"elapsed_max_ns":27512452,"cpu_ns":53732000,"cycles":null,"accepted_bytes":98304,"prediction_accepted_bytes":32768,"repair_bytes":65536,"fallback_bytes":950272,"shared_table_bytes":0,"worker_peak_bytes":5049128,"status":"ok"}
{"experiment":"E8","variant":"exact_scan+convergence","control":"independent-degenerate","model":"delimiter-cr-word-v1","model_sha256":null,"corpus_sha256":"9bc1b2a288b26af7257a36277ae3816a7d4f16e89c1e7e77d0a5c48bad62b360","slice_manifest_sha256":"9bc1b2a288b26af7257a36277ae3816a7d4f16e89c1e7e77d0a5c48bad62b360","source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":0,"worker_count":8,"trial":null,"cache_policy":"off","verified":true,"mismatches":0,"input_bytes":1048576,"ids_emitted":null,"events_emitted":1,"elapsed_ns":6956402,"elapsed_min_ns":6704502,"elapsed_max_ns":7949803,"cpu_ns":36657000,"cycles":null,"accepted_bytes":1048576,"fallback_bytes":0,"shared_table_bytes":0,"worker_peak_bytes":46668,"non_converging_blocks":64,"status":"ok"}
{"experiment":"E8","variant":"wordpiece-extension","control":"word-parallel","model_sha256":null,"corpus_sha256":null,"slice_manifest_sha256":null,"source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":null,"worker_count":null,"trial":null,"cache_policy":"off","verified":false,"mismatches":null,"input_bytes":null,"ids_emitted":null,"elapsed_ns":null,"cycles":null,"accepted_bytes":null,"fallback_bytes":null,"shared_table_bytes":null,"worker_peak_bytes":null,"status":"blocked: whole-word unknown rollback is not composable concatenation"}
{"experiment":"E8","variant":"bpe-extension","control":"independent-finalized-pieces","model_sha256":null,"corpus_sha256":null,"slice_manifest_sha256":null,"source_commit":"2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c","cpu_part":"Cortex-A725","cpu_index":null,"worker_count":null,"trial":null,"cache_policy":"off","verified":false,"mismatches":null,"input_bytes":null,"ids_emitted":null,"elapsed_ns":null,"cycles":null,"accepted_bytes":null,"fallback_bytes":null,"shared_table_bytes":null,"worker_peak_bytes":null,"status":"blocked: no proven finite residual; output-history counterexample retained"}
```

## Reproduction

From `/home/mfuntowicz/workspace/zztok-rd/blocks`:

```sh
# Targeted tests (the root files are intentionally gitignored).
printf 'test { _ = @import("src/experimental/blocks.zig"); }\n' > .e8_test_root.zig
~/.zig/latest/zig test -O Debug -Mroot=.e8_test_root.zig
~/.zig/latest/zig test -O ReleaseFast -Mroot=.e8_test_root.zig

# Build the benchmark without a repo-wide gate.
printf 'pub const main = @import("tools/bench_blocks.zig").main;\n' > .e8_bench_root.zig
~/.zig/latest/zig build-exe -O ReleaseFast -target aarch64-linux -mcpu baseline \
  -Mroot=.e8_bench_root.zig -femit-bin=.zig-cache/e8/bench_blocks

# Example: exact convergence, 1 MiB, 8 homogeneous cores.
/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh \
  taskset -c 0-7 .zig-cache/e8/bench_blocks \
  --mode exact_scan --convergence 1 --threads 8 --block-bytes 16384 \
  --input-bytes 1048576 --runs 5 --corpus english --cpu-index 0 \
  >> /tmp/zztok-bench-runs/e8-repro.jsonl 2>&1

# Exercise the environment switch instead of the explicit mode.
ZZTOK_BLOCKS=exact_scan /home/mfuntowicz/workspace/zztok-rd/bench-lock.sh \
  taskset -c 0-7 .zig-cache/e8/bench_blocks --env --convergence 1 \
  --threads 8 --block-bytes 16384 --input-bytes 1048576 --runs 5 \
  --corpus english --cpu-index 0 >> /tmp/zztok-bench-runs/e8-env.jsonl 2>&1

# Specialized failing/succeeding control and repair measurements.
/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh \
  taskset -c 0-7 .zig-cache/e8/bench_blocks \
  --mode independent --threads 8 --block-bytes 65536 \
  --input-bytes 1048576 --runs 5 --corpus long-word --cpu-index 0
/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh \
  taskset -c 0-7 .zig-cache/e8/bench_blocks \
  --mode speculative --repair-budget 2 --threads 8 --block-bytes 16384 \
  --input-bytes 1048576 --runs 5 --corpus english --cpu-index 0

# Complete-fixture exact differential (repeat for chinese and math-latex and
# block sizes 256, 1024, 4096, 16384, 65536).
/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh \
  taskset -c 0-7 .zig-cache/e8/bench_blocks \
  --mode exact_scan --convergence 1 --threads 8 --block-bytes 16384 \
  --input-bytes 8388608 --runs 1 --corpus english --cpu-index 0
```

The paired suite used three trials per process, five rotated batches (`--trial-offset 0,3,6,9,12`), and the same fixed corpus slices for each control/candidate. Raw commands and values can be reconstructed from the CLI-shaped fields in the JSONL and the manifest.
=======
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
>>>>>>> rd/unigram-e6
