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
