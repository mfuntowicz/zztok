# E4 — Speculative greedy BPE with exact adjacent-pair validation

## Outcome

Implemented the complete ranked-control / greedy-proposal increment for finalized byte-level BPE pieces. The proposal uses canonical ordinary-token surfaces, a forward longest-terminal byte trie, one exact ranked fallback per rejected piece, and these validator configurations:

- `pair_check=reencode`: V0, exact ranked re-encoding of every adjacent pair.
- `pair_check=cached`: V1 absent-adjacency certificate, then an exact ordered-pair V2 cache, then V0 for cache misses.

The validator never intentionally accepts on a hash, vocabulary membership, or a missing final-pair merge. Toy and real-model differentials found zero mismatches. Performance is nevertheless decisively negative on the available A725 host: the best cached-cold kernel lost 62.29% throughput, and the best cached-warm end-to-end English run lost 35.88%. **Keep `ranked` as the default; all E4 proposal modes remain experimental and are not recommended for production promotion.**

Base: `2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c`  
E4 measured implementation diff hash: `d2233a4dc1eb17da900a3e0a80ebce46b557effa6607e099a878b48360c59125`  
Zig: `0.17.1`  
Measured CPU: Cortex-A725, core 0, aarch64 Linux/WSL2; no X925 core was available. X925 and PMU cells are unmeasured.

## Controls and switches

The production default is unchanged semantically: `bpe_kernel=ranked`. Existing one-byte, certified whole-piece, and production piece-cache shortcuts run before residual BPE dispatch. The opt-in switches are:

```text
ZZTOK_BPE_KERNEL=ranked|propose       # default ranked
ZZTOK_PAIR_CHECK=reencode|cached      # default reencode
```

`WorkerOptions.bpe_kernel` and `WorkerOptions.pair_check` override the environment for deterministic tests. The CLI and C ABI install process-environment lookup explicitly; standalone Zig users retain libc-free worker construction and can use the explicit options. Invalid environment values reject worker initialization instead of silently selecting another backend. Ineligible models keep `bpe_kernel=propose` as the request but have `proposal == null` and execute ranked BPE; `eligible(model)` and `proposal_built` expose this dispatch outcome.

The original production control was frozen before edits on the English residual trace:

| Control | Trials | Input bytes | IDs | Median ns | Min–max ns | MB/s |
|---|---:|---:|---:|---:|---:|---:|
| `adaptive_tiny`, base `2cef2a0` | 5 | 533,685 | 172,093 | 16,908,899 | 15,243,799–21,195,399 | 31.5624 |

This freeze was not pinned to a core. Final candidate/control comparisons below were interleaved and pinned to A725 core 0 under `bench-lock.sh`. The frozen 16.91 ms control and integrated 24.48 ms ranked control were measured under different conditions; their drift establishes neither a production regression nor the absence of one. Only the interleaved candidate/control comparisons support the E4 decision.

## Exact model-stage semantics

For ordinary token `t`, `surface(t)` is `Model.vocabString(t)`. The independent oracle entry point is `bpe.encodeRanked`: deterministic ranked merges over one byte string, with leftmost selection when the same pair occurs more than once. It does not split, normalize, process added tokens, insert specials, use a worker/piece cache, or enter speculation.

```text
canonical(t)    := R(surface(t)) == [t]
compatible(a,b) := R(surface(a) ++ surface(b)) == [a,b]
```

`Proposal.build` runs this oracle for every multi-byte ordinary vocabulary entry; it does not reuse the existing whole-piece certificate as a substitute for R. A token is inserted only when it is canonical. Its external ID, merge rank, and trie node number remain independent.

### Qwen3.5-4B eligibility proof note

The pinned model identity is SHA-256 `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`. The loaded model has 248,044 ordinary IDs and 247,587 ranked merge entries. Runtime construction checks all of the following rather than relying on the model name:

1. All 256 byte atoms exist and each atom's external ID maps back to its exact one-byte surface.
2. Every vocabulary surface is nonempty.
3. Every merge result is exactly the byte concatenation of its left and right operands.
4. Exact pair-rank lookup returns the merge's own rank for every rule; pair identities therefore cannot alias.
5. The loaded engine has deterministic, fixed ranked-merge semantics and leftmost repeated-pair behavior. `ignore_merges` and a deliberately corrupted nonconcatenative toy model are rejected by dispatch tests. Dropout, continuation rewrites, suffix rules, unknown fusion, and other nonstandard semantics are not represented as eligible E4 execution modes.

For this fixture, 247,843 ordinary tokens are canonical and inserted; 201 are not. The trie has 590,571 nodes including the root and 590,570 edges.

**Boundary argument.** Let a proposed sequence consist of canonical tokens, and let every adjacent ordered pair be compatible. Consider the global ranked history on their concatenation and suppose its first operation crosses one intended token boundary. Until that operation, no merge has crossed a boundary, so restricting the history to the two adjacent spans preserves their isolated internal operations and relative order. The same crossing operation would therefore also win in the isolated two-token re-encoding, contradicting `compatible(a,b)`. Hence no accepted boundary is crossed. Internal canonical histories then leave exactly the proposed IDs. This argument uses one finalized piece only; it makes no claim across normalization, added-token, or scanner boundaries.

The minimal counterexample is a regression test: with `b+c→bc` at rank 0 and `a+b→ab` at rank 1, longest matching proposes `[ab,c]` on `abc`. There is no direct `ab+c` merge, but the earlier `b+c` operation crosses the boundary. V0 correctly rejects the proposal and the one exact fallback emits `[a,bc]`. The test explicitly asserts that the final-pair merge is absent and that the rejection ends at the final byte.

## Proposal and validator implementation

- `src/encode/bpe_proposal.zig` owns canonical filtering, trie construction, longest-terminal proposals, validation, counters, and tests.
- `src/encode/bpe.zig` exposes the pure ranked oracle R without changing the production default algorithm.
- `src/encode/encode.zig` dispatches residual pieces after existing exact shortcuts. Failed proposals have published no IDs; the wrapper calls the production ranked kernel directly on the entire original piece once. It cannot re-enter worker speculation or perform local repair.
- The default traversal/check allowance is `4 * input_bytes + 64`. Exhaustion, absent terminals, and incompatible pairs have separate counters. A dedicated test forces exhaustion and observes exactly one ranked invocation.
- Candidate IDs are retained in worker scratch until every boundary succeeds, so rejection does not leak a prefix into output.

Validator details:

| Layer | Implementation | Acceptance rule |
|---|---|---|
| V0 | Re-encode the exact concatenated pair with R | Accept only `[a,b]` in that order |
| V1 | Existing 8 KiB bitmap indexed by `(last(surface(a)), first(surface(b)))` | Only an absent adjacency accepts immediately |
| V2 | 16,384-entry direct-mapped worker cache; full 64-bit ordered ID pair, model identity, and mode | Exact key hit reuses either a positive or negative result; collisions replace and never approximate |

The bitmap is built from every merge rule's operand-boundary bytes, including operands that are intermediate merge outputs. It is not an immediate-byte-only proof table. A set bit is inconclusive and goes to V2/V0. Changing model or `pair_check` clears V2 state. A zero-capacity scratch safely uses V0 instead of indexing an empty cache. E4-internal proposals contain canonical operands by construction. The public E5 pair hook additionally caches per-ID canonical proofs and rejects noncanonical operands before V1 can accept an absent adjacency. Ignore-merges, nonconcatenative surfaces, and incorrect one-byte external-ID mappings fail closed to the non-speculative model semantics.

**V3/V4: blocked, not implemented.** No monotone edge-event ordering theorem was established for the complete Qwen rule graph, including repeated construction routes. V3 trajectory replay would therefore add an unproved acceptance path. V4 has no V3 uncertainty result to arbitrate; V0 already resolves every needed answer exactly, and a future budget expiry must fall back rather than accept. No trajectory speedup is claimed.

The E5 hook is `bpe_proposal.pairCompatible`: the same exact ordered-pair characterization over finalized model-stage surfaces. Canonical trie construction and `eligible(model)` are also reusable. No E5 prefix index, streaming commitment, or persistent-session behavior was implemented.

## Verification

Targeted safety-enabled tests were run without repo-wide gates or formatting:

```text
7/7 tests passed (one root import test plus six substantive E4 tests)
```

Substantive coverage:

- Minimal crossing-rank counterexample, both pair-check modes.
- Intermediate-symbol regression `b+c→bc`, `bc+d→bcd`, `a+bc→abc`: `[abc,d]` is rejected even without a direct `c+d` merge, and fallback emits `[a,bcd]`.
- Public V1 rejects a noncanonical `abc` operand despite absent `c+x` adjacency; incorrect one-byte external-ID mappings are ineligible.
- V1 absent-adjacency acceptance and exact IDs.
- Forced work exhaustion, output-prefix preservation, and exactly one fallback.
- Ignore-merges and nonconcatenative dispatch rejection.
- Worker default control, opt-in switch, reset, and cached end-to-end toy encoding.
- Appendix B ported to Zig: all 24 merge orders and 4,680 segmentations per order, **112,320 checks, zero mismatches**.
- Actual trie/validator differential on those 24 models with reversed, non-rank external IDs: all 2,976 binary inputs/mode combinations were checked against R; every accepted sequence matched exactly, and rejected sequences published no speculative IDs.
- Repeated bytes, equal-pair overlaps, conflicting prefixes, one-entry cache collisions, final-byte failure, and reserved/unreserved output paths are included in those tests.

Real Qwen finalized-piece differentials used both validator modes and added repeated-byte, long-identifier, raw non-UTF-8-byte, CJK, and emoji adversarial cases. The final run compared **8,105,480 piece/mode encodings with zero mismatches**:

| Corpus | Pieces including 5 adversarial cases | Raw/normalized bytes represented by stats | Accepted pieces | Accepted bytes | Fallback pieces | Mismatches |
|---|---:|---:|---:|---:|---:|---:|
| English | 1,087,276 | 5,247,860 | 97.1720% | 95.1373% | 2.8280% | 0 |
| Chinese | 330,602 | 5,245,929 | 90.6900% | 76.8872% | 9.3100% | 0 |
| math-latex | 1,271,932 | 5,243,551 | 96.3918% | 92.6802% | 3.6082% | 0 |
| agentic-swe | 1,362,930 | 5,243,860 | 95.3140% | 88.2540% | 4.6860% | 0 |

These full-scanner acceptance rates include the production one-token cases and overstate the residual opportunity. On the benchmark's actual residual BPE trace, coverage is:

| Metric | Value |
|---|---:|
| Attempted pieces / bytes | 77,113 / 533,685 |
| Accepted pieces / bytes | 46,367 / 278,622 |
| Accepted coverage | 60.1286% of pieces, 52.2072% of bytes |
| Fallback pieces / bytes | 30,746 / 255,063 |
| Fallback fraction | 39.8714% of pieces, 47.7928% of bytes |
| Boundary checks / trie steps | 85,091 / 628,695 |
| V0 reencode checks (valid / invalid) | 85,091 (54,345 / 30,746) |
| Cached V1 immediate accepts | 19,895 |
| Cached V2 hits / misses | 22,052 / 43,144 |
| Cached V0 checks (valid / invalid) | 43,144 (22,843 / 20,301) |
| Mean rejected right-token start | 5.3010 bytes |
| Rejections ending at final byte | 23,998 |
| No-terminal / work-limit failures | 0 / 0 in measured fixtures |

## Measurements

All timing commands were serialized through `/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh`. Values are medians of five rotated, interleaved in-process trials on A725 core 0, `ReleaseFast`, one worker, production piece cache disabled. These are screening measurements, not fifteen independent process-level promotion trials; no confidence interval is claimed. The large negative ranges do not overlap the corresponding control range. Model/worker and proposal construction complete before the timing loop. `cached_cold` clears only V2 between timed passes; it does not include model loading, canonical-trie startup, or worker creation, all of which remain separately unmeasured. Aggregate trial evidence and min/median/max spreads are in `/tmp/zztok-bench-runs/E4-*-20261214T001826Z.json`; console samples are in the logs cited under Reproduction.

### Isolated residual BPE — existing whole-piece shortcuts bypassed

| Variant | Median ns | Min–max ns | MB/s | Throughput vs ranked |
|---|---:|---:|---:|---:|
| ranked | 24,475,100 | 18,726,601–31,079,701 | 21.8052 | 1.000x |
| propose + V0 reencode | 71,840,601 | 51,205,601–81,898,301 | 7.4287 | −65.93% |
| propose + V1/V2 cold + V0 | 64,897,202 | 59,547,701–66,928,602 | 8.2235 | −62.29% |
| propose + V1/V2 warm + V0 | 73,162,201 | 60,258,301–109,692,402 | 7.2945 | −66.55% |

Every row processed 533,685 bytes and emitted the identical 172,093 IDs.

### Actual English pipeline — exact whole-piece shortcuts retained ahead of speculation

| Variant | Median ns | Min–max ns | Raw MB/s | Throughput vs ranked |
|---|---:|---:|---:|---:|
| ranked | 84,384,402 | 75,111,802–100,731,103 | 62.1874 | 1.000x |
| propose + V0 reencode | 151,394,505 | 132,287,204–168,647,605 | 34.6621 | −44.26% |
| propose + V1/V2 cold + V0 | 153,151,705 | 149,763,005–171,493,706 | 34.2644 | −44.90% |
| propose + V1/V2 warm + V0 | 131,598,704 | 119,727,504–175,350,605 | 39.8761 | −35.88% |

Every row processed the same 5,247,644 raw bytes and emitted the identical 1,182,251 IDs. Cached-cold English pipeline is the strongest failing workload: 1.8149x the ranked median time.

### Estimated conditional fallback cost

A separate counter-enabled pass measured proposal-plus-validation over the whole residual trace, then timed ranked fallback only on rejected pieces. Thus these costs include diagnostics and must not be substituted for the uninstrumented throughput medians. `E[cost]` and the phase-summed totals below are **ESTIMATES**, not independent integrated request timings.

| Mode | E[P+V] ns/piece | Pr(F) | E[ranked cost \| F] ns | ESTIMATED E[cost] ns/piece | ESTIMATED phase-sum ns |
|---|---:|---:|---:|---:|---:|
| reencode | 796.654287 | 0.398713576 | 336.401483 | 930.782125 | 71,775,402 |
| cached, initially cold | 993.094575 | 0.398713576 | 395.196156 | 1,150.664648 | 88,731,203 |

For example, the cached estimate is `993.094575 + 0.398713576 × 395.196156 = 1,150.664648 ns/piece`. Conditional costs are reported descriptively. Counter traffic and different cache/scratch states prevent them from establishing that rejected pieces are intrinsically more expensive, or from serving as an independent integrated timing.

### Memory and startup

The immutable proposal table is **11,812,436 bytes per worker**. It is currently duplicated for each worker, including parallel lanes; it is not a model-shared allocation. Cached mode adds 262,144 bytes for V2. Dynamic candidate/oracle scratch and total worker peak are unmeasured. Consequently the known extra allocation, excluding dynamic scratch, is:

| Mode | One worker | Ten workers |
|---|---:|---:|
| reencode | 11,812,436 B | 118,124,360 B |
| cached | 12,074,580 B | 120,745,800 B |

Default ranked workers allocate no E4 table or pair cache. Proposal build/startup time was not measured and is not claimed.

## Decisions

| Variant / model | Decision | Evidence and change condition |
|---|---|---|
| ranked production control | **enable** | Exact default, no E4 memory, fastest on every measured cell |
| greedy + V0 | **experimental; do not promote** | Correct, but −65.93% residual and −44.26% pipeline throughput |
| greedy + V1/V2 cold + V0 | **experimental; do not promote** | Strongest failure: 1.8149x English pipeline time; best residual candidate still lost 62.29% |
| greedy + V1/V2 warm + V0 | **experimental; do not promote** | Best pipeline candidate still lost 35.88%; residual throughput lost 66.55% |
| V3 trajectory / V4 arbitration | **blocked** | Requires a proven rule-graph/event-order property and a new V0 differential campaign |
| Qwen3.5-4B | **eligible, verified, performance-negative** | 247,843 canonical tokens; zero differential mismatches |
| GPT-2 | **blocked / unmeasured** | Fixture absent in this worktree; no eligibility, coverage, or speed claim |
| Llama 3 | **blocked / unmeasured** | Fixture absent; upstream grammar compatibility is not model-stage proof |
| DeepSeek v4 | **blocked / unmeasured** | Fixture absent; independent model proof and differential remain required |

A reconsideration needs a materially cheaper exact validator or a shared/precomputed compatibility representation, followed by fresh and warm measurements on disjoint held-out corpora. The current data does not justify a workload-specific production opt-in recommendation.

## Machine-readable rows

`shared_table_bytes` is zero because E4 tables are worker-owned. The additional `proposal_table_bytes_per_worker` field makes the actual ownership explicit. `trial:null` denotes an aggregate median, not a fabricated single trial. Pipeline `accepted_bytes` and `fallback_bytes` are null because the timing worker did not collect counters; the separate verified coverage table above supplies those measurements without mixing populations.

```json
[
  {
    "experiment": "E4", "variant": "ranked", "control": "ranked",
    "model_sha256": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "corpus_sha256": "dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196",
    "slice_manifest_sha256": "48720fce70a9e7015cbabea898ad4139f227e402b53525a100b71228ab342818",
    "source_commit": "2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c",
    "dirty_diff_sha256": "d2233a4dc1eb17da900a3e0a80ebce46b557effa6607e099a878b48360c59125",
    "cpu_part": "Cortex-A725", "cpu_index": 0, "worker_count": 1, "trial": null,
    "cache_policy": "off", "verified": true, "mismatches": 0,
    "input_bytes": 533685, "ids_emitted": 172093, "elapsed_ns": 24475100,
    "cycles": null, "accepted_bytes": null, "fallback_bytes": null,
    "shared_table_bytes": 0, "proposal_table_bytes_per_worker": 0,
    "worker_peak_bytes": null, "status": "measured"
  },
  {
    "experiment": "E4", "variant": "reencode", "control": "ranked",
    "model_sha256": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "corpus_sha256": "dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196",
    "slice_manifest_sha256": "48720fce70a9e7015cbabea898ad4139f227e402b53525a100b71228ab342818",
    "source_commit": "2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c",
    "dirty_diff_sha256": "d2233a4dc1eb17da900a3e0a80ebce46b557effa6607e099a878b48360c59125",
    "cpu_part": "Cortex-A725", "cpu_index": 0, "worker_count": 1, "trial": null,
    "cache_policy": "off", "verified": true, "mismatches": 0,
    "input_bytes": 533685, "ids_emitted": 172093, "elapsed_ns": 71840601,
    "cycles": null, "accepted_bytes": 278622, "fallback_bytes": 255063,
    "shared_table_bytes": 0, "proposal_table_bytes_per_worker": 11812436,
    "worker_peak_bytes": null, "status": "measured"
  },
  {
    "experiment": "E4", "variant": "cached_cold", "control": "ranked",
    "model_sha256": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "corpus_sha256": "dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196",
    "slice_manifest_sha256": "48720fce70a9e7015cbabea898ad4139f227e402b53525a100b71228ab342818",
    "source_commit": "2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c",
    "dirty_diff_sha256": "d2233a4dc1eb17da900a3e0a80ebce46b557effa6607e099a878b48360c59125",
    "cpu_part": "Cortex-A725", "cpu_index": 0, "worker_count": 1, "trial": null,
    "cache_policy": "fresh_V2", "verified": true, "mismatches": 0,
    "input_bytes": 533685, "ids_emitted": 172093, "elapsed_ns": 64897202,
    "cycles": null, "accepted_bytes": 278622, "fallback_bytes": 255063,
    "shared_table_bytes": 0, "proposal_table_bytes_per_worker": 11812436,
    "worker_peak_bytes": null, "pair_cache_bytes": 262144, "status": "measured"
  },
  {
    "experiment": "E4", "variant": "cached_warm", "control": "ranked",
    "model_sha256": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "corpus_sha256": "dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196",
    "slice_manifest_sha256": "48720fce70a9e7015cbabea898ad4139f227e402b53525a100b71228ab342818",
    "source_commit": "2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c",
    "dirty_diff_sha256": "d2233a4dc1eb17da900a3e0a80ebce46b557effa6607e099a878b48360c59125",
    "cpu_part": "Cortex-A725", "cpu_index": 0, "worker_count": 1, "trial": null,
    "cache_policy": "warm_V2", "verified": true, "mismatches": 0,
    "input_bytes": 533685, "ids_emitted": 172093, "elapsed_ns": 73162201,
    "cycles": null, "accepted_bytes": 278622, "fallback_bytes": 255063,
    "shared_table_bytes": 0, "proposal_table_bytes_per_worker": 11812436,
    "worker_peak_bytes": null, "pair_cache_bytes": 262144, "status": "measured"
  },
  {
    "experiment": "E4", "variant": "pipeline_ranked", "control": "ranked",
    "model_sha256": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "corpus_sha256": "dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196",
    "slice_manifest_sha256": null,
    "source_commit": "2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c",
    "dirty_diff_sha256": "d2233a4dc1eb17da900a3e0a80ebce46b557effa6607e099a878b48360c59125",
    "cpu_part": "Cortex-A725", "cpu_index": 0, "worker_count": 1, "trial": null,
    "cache_policy": "off", "verified": true, "mismatches": 0,
    "input_bytes": 5247644, "ids_emitted": 1182251, "elapsed_ns": 84384402,
    "cycles": null, "accepted_bytes": null, "fallback_bytes": null,
    "shared_table_bytes": 0, "proposal_table_bytes_per_worker": 0,
    "worker_peak_bytes": null, "status": "measured"
  },
  {
    "experiment": "E4", "variant": "pipeline_reencode", "control": "ranked",
    "model_sha256": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "corpus_sha256": "dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196",
    "slice_manifest_sha256": null,
    "source_commit": "2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c",
    "dirty_diff_sha256": "d2233a4dc1eb17da900a3e0a80ebce46b557effa6607e099a878b48360c59125",
    "cpu_part": "Cortex-A725", "cpu_index": 0, "worker_count": 1, "trial": null,
    "cache_policy": "off", "verified": true, "mismatches": 0,
    "input_bytes": 5247644, "ids_emitted": 1182251, "elapsed_ns": 151394505,
    "cycles": null, "accepted_bytes": null, "fallback_bytes": null,
    "shared_table_bytes": 0, "proposal_table_bytes_per_worker": 11812436,
    "worker_peak_bytes": null, "status": "measured"
  },
  {
    "experiment": "E4", "variant": "pipeline_cached_cold", "control": "ranked",
    "model_sha256": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "corpus_sha256": "dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196",
    "slice_manifest_sha256": null,
    "source_commit": "2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c",
    "dirty_diff_sha256": "d2233a4dc1eb17da900a3e0a80ebce46b557effa6607e099a878b48360c59125",
    "cpu_part": "Cortex-A725", "cpu_index": 0, "worker_count": 1, "trial": null,
    "cache_policy": "fresh_V2", "verified": true, "mismatches": 0,
    "input_bytes": 5247644, "ids_emitted": 1182251, "elapsed_ns": 153151705,
    "cycles": null, "accepted_bytes": null, "fallback_bytes": null,
    "shared_table_bytes": 0, "proposal_table_bytes_per_worker": 11812436,
    "worker_peak_bytes": null, "pair_cache_bytes": 262144, "status": "measured"
  },
  {
    "experiment": "E4", "variant": "pipeline_cached_warm", "control": "ranked",
    "model_sha256": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "corpus_sha256": "dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196",
    "slice_manifest_sha256": null,
    "source_commit": "2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c",
    "dirty_diff_sha256": "d2233a4dc1eb17da900a3e0a80ebce46b557effa6607e099a878b48360c59125",
    "cpu_part": "Cortex-A725", "cpu_index": 0, "worker_count": 1, "trial": null,
    "cache_policy": "warm_V2", "verified": true, "mismatches": 0,
    "input_bytes": 5247644, "ids_emitted": 1182251, "elapsed_ns": 131598704,
    "cycles": null, "accepted_bytes": null, "fallback_bytes": null,
    "shared_table_bytes": 0, "proposal_table_bytes_per_worker": 11812436,
    "worker_peak_bytes": null, "pair_cache_bytes": 262144, "status": "measured"
  }
]
```

## Reproduction

Run from `/home/mfuntowicz/workspace/zztok-rd/bpe`. Build the standalone tier objects once:

```bash
Z="$HOME/.zig/latest/zig"
$Z build-obj -OReleaseFast -fPIC -mcpu=baseline src/simd/tier_scalar.zig -femit-bin=/tmp/e4-tier-scalar.o
$Z build-obj -OReleaseFast -fPIC -mcpu=baseline+neon src/simd/tier_neon.zig -femit-bin=/tmp/e4-tier-neon.o
$Z build-obj -OReleaseFast -fPIC -mcpu=baseline+sve src/simd/tier_sve.zig -femit-bin=/tmp/e4-tier-sve.o
$Z build-obj -OReleaseFast -fPIC -mcpu=baseline+sve2 src/simd/tier_sve2.zig -femit-bin=/tmp/e4-tier-sve2.o
OBJS="/tmp/e4-tier-scalar.o /tmp/e4-tier-neon.o /tmp/e4-tier-sve.o /tmp/e4-tier-sve2.o"
```

Targeted tests (no repo-wide test gate):

```bash
cat > .e4_root.zig <<'EOF'
test {
    _ = @import("src/encode/bpe_proposal.zig");
    _ = @import("src/model/worker.zig");
}
EOF
$Z test -OReleaseSafe -Mroot=.e4_root.zig $OBJS --test-filter E4
```

Real-model differentials and environment dispatch:

```bash
for corpus in english chinese math-latex agentic-swe; do
  $Z run -lc -OReleaseSafe --dep zztok \
    -Mroot=tools/bench_bpe_proposal.zig -Mzztok=src/root.zig $OBJS -- \
    verify --corpus "fixtures/$corpus.txt"
done
ZZTOK_BPE_KERNEL=propose ZZTOK_PAIR_CHECK=cached \
  $Z run -lc -OReleaseSafe --dep zztok \
  -Mroot=tools/bench_bpe_proposal.zig -Mzztok=src/root.zig $OBJS -- env
```

Generate the exact residual trace and run the paired measurements:

```bash
$Z run -OReleaseFast --dep zztok \
  -Mroot=tools/bench_bpe_kernels.zig -Mzztok=src/root.zig $OBJS -- \
  capture --trace fixtures/english.bpe-trace
LOCK=/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh
$LOCK taskset -c 0 $Z run -lc -OReleaseFast --dep zztok \
  -Mroot=tools/bench_bpe_proposal.zig -Mzztok=src/root.zig $OBJS -- \
  bench --trace fixtures/english.bpe-trace --runs 5
$LOCK taskset -c 0 $Z run -lc -OReleaseFast --dep zztok \
  -Mroot=tools/bench_bpe_proposal.zig -Mzztok=src/root.zig $OBJS -- \
  pipeline --corpus fixtures/english.txt --runs 5
```

Observed logs: `/tmp/zztok-e4-control.log`, `/tmp/zztok-e4-verify-final.log`, `/tmp/zztok-e4-bench-integrated.log`, and `/tmp/zztok-e4-pipeline-integrated.log`. Benchmark manifests are `/tmp/zztok-bench-runs/E4-*-20261214T001826Z.json` and `/tmp/zztok-bench-runs/E4-cost-*-20261214T001826Z.json`; the frozen control manifest is `/tmp/zztok-bench-runs/E4-control-20261213T235852Z.json`.

Not run, deliberately: repo-wide `zig build test`, `zig fmt`, LSP, the full tokbench external-engine matrix, X925 measurements, PMU counters, and GPT-2/Llama-3/DeepSeek-v4 measurements. The integration owner should run the repository-wide gates over the combined research branches.

---

# E5 — Incremental prefixes, stable output, and persistent sessions

## Outcome and source identity

Implemented E5a, E5b, and a conservative E5c as additive APIs. Production `Worker.encodeSlice` and the E4 ranked/propose dispatch are unchanged. Current combined E4+E5 source hash is `b7d4c1241600d3061b0aaa25331be75b6147b1bdcb06278b1318b6b62f17c877` over base `2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c`.

- **E5a:** opt-in exact prefix index and forward AC overlay.
- **E5b:** opt-in conservative cut-window/LCA certificate, with the slow path-comparison oracle retained.
- **E5c:** experimental persistent sessions with reference-counted immutable chunks and private mutable suffixes. Ordinary gaps deliberately remain pending until a hard added-token boundary or END; this is safe but not a general low-latency ordinary-text streaming solution.

Final targeted verification: **9/9 E4 tests and 10/10 E5 tests passed** (including root imports, nested forks, boundary extension/overlap cases, and E4 worker integration), and `zig build lib -Doptimize=ReleaseSafe` succeeded after the advisor adjustments. No repo-wide gate, formatter, or LSP was run.

## E5a — Exact prefix index

`src/encode/bpe_prefix.zig` builds a forward Aho–Corasick overlay on the E4 canonical trie without modifying E4's hot tables. Each node stores failure, nearest proper terminal output, and byte depth. A runtime step follows failure links until an exact trie transition exists; a root miss returns the root. Empty token cycles are impossible because every canonical surface is nonempty.

For every byte prefix endpoint `i`, `PrefixIndex` enumerates all terminals on the AC output chain. A terminal of length `t` proposes predecessor `j=i-t`. It is accepted only when `j=0` or `pairCompatible(node[j].last,t)` is true. If no candidate is found, the exact ranked oracle reconstructs that prefix and every node on the resulting path. The public pair hook now certifies arbitrary operands before allowing V1, so a noncanonical external ID cannot exploit an absent bitmap adjacency.

`PrefixNode` contains `last`, `parent`, `depth`, and an explicit validity bit. Indices, lengths, parent validity, output-chain progress, and reconstruction bounds are checked. Snapshot materialization uses `depth` to fill IDs backward directly into their final positions; it never reverses a temporary vector. `reset` retains storage but restores the root, AC state, pair cache, and commitment frontiers.

**Uniqueness argument.** Induct on byte-prefix length. The predecessor node is the exact encoding of the preceding prefix by induction. Every token that can be last must be a canonical suffix ending at `i`, and exact pair compatibility selects the unique token that can extend that predecessor. Tests continue enumerating after the first compatible terminal and fail on a second candidate instead of relying on the production early break. Arbitrary bytes, including partial UTF-8 and NUL, exercise this byte-stage API; text-level validity is a separate Session concern.

### Real-model differential

The verifier sampled the first 4,096 scanner pieces per corpus, added long pieces separately, checked every byte prefix against R, compared slow versus LCA stable counts at every endpoint, emitted stable IDs after each append, and checked finalized output. Seven short adversarial byte strings per corpus added partial UTF-8, NUL/non-UTF-8 bytes, repeated bytes, and the E5 counterexample prefix; the separate 384-byte case covers long continuations.

| Corpus | Processed pieces | Prefixes | Endpoints over T | Over-T endpoints with nonempty stable prefix | Stable IDs over T | ID / stable / uniqueness mismatches |
|---|---:|---:|---:|---:|---:|---:|
| English | 4,104 | 20,433 | 0 | 0 | 0 | 0 / 0 / 0 |
| Chinese | 4,232 | 86,393 | 9,435 | 9,145 | 253,973 | 0 / 0 / 0 |
| math-latex | 4,107 | 21,545 | 216 | 0 | 0 | 0 / 0 / 0 |
| agentic-swe | 4,104 | 16,872 | 0 | 0 | 0 | 0 / 0 / 0 |
| **Total** | **16,547** | **145,243** | **9,651** | **9,145** | **253,973** | **0 / 0 / 0** |

Every endpoint, not only short/final endpoints, now compares slow path reconstruction with LCA. The verifier also includes up to 128 additional real pieces longer than T per corpus and a 384-byte `abcd` adversarial piece. The long piece exercises 256 endpoints over T, of which 252 have nonempty stable prefixes, and tests 128 `a` plus 64 `e` continuation bytes at eight probe endpoints. Thus the stable-output result is not based solely on the vacuous root-containing window below T. Exact fallbacks remained zero.

Candidate accounting is now exact rather than calling every AC output-state visit a terminal:

| Corpus | Output states | Terminal candidates | Nonterminal states | Selected | Skipped | Invalid parents |
|---|---:|---:|---:|---:|---:|---:|
| English | 63,593 | 60,789 | 2,804 | 20,433 | 40,356 | 0 |
| Chinese | 198,718 | 161,594 | 37,124 | 86,393 | 75,201 | 0 |
| math-latex | 104,154 | 101,482 | 2,672 | 21,545 | 79,937 | 0 |
| agentic-swe | 51,079 | 48,833 | 2,246 | 16,872 | 31,961 | 0 |

For every row, `output_states = terminal_candidates + nonterminal_states` and `terminal_candidates = selected + skipped + invalid_parents`; with zero fallbacks, `selected` also equals the number of prefixes. The earlier apparent discrepancies (English 22,853 and Chinese 84,943 non-skipped visits) were selected candidates plus nonterminal AC output states, not extra accepted tokens or a uniqueness failure.

## E5b — Conservative stable-prefix certificate

For a current piece length `n` and maximum canonical token length `T`, the implementation examines every endpoint in `[max(0,n-T+1),n]`. `stableCountSlow` materializes each path and computes its longest common token prefix. `stableCount` computes the same quantity as the lowest common ancestor of those prefix-tree nodes, aligning depths and walking parents. The optimized path writes no candidate ID arrays. It does not claim the ICML O(n log² t) bound or a PLDI streaming-delay bound.

**Certificate argument.** Any future final token crossing the current end must start in the cut window; otherwise there is a cut at `n`. Under the valid-subsequence property, IDs before that cut equal the isolated encoding for that prefix. Every possible final encoding therefore starts with the common path of all window endpoints. Including impossible cuts only shrinks the committed prefix. Finalization at a proven piece boundary makes the entire path stable.

The fixed-tail regression is explicit: ranks `de`, `cd`, `bc`, `ab` encode `abcd` as `[ab,cd]`, but `abcde` is `[a,bc,de]`. At `abcd`, the certificate returns zero stable tokens even though `T=2`. Exhaustive short continuations verify that every ID emitted by the certificate remains a prefix of the future encoding. Every prefix also checks fast LCA against the slow reference. A two-stack sliding-window queue and a published eager/bounded-delay implementation were not implemented and are marked blocked below.

### Incremental measurements

The benchmark treated the first 2,048 English bytes as one model-stage piece and interleaved no other workload inside an append. Re-encode control recomputed R for each prefix. Snapshot measurements used 15 interleaved iterations. Percentiles are preliminary because only 2,048 append samples were collected, not the 10,000 requested for stable p99 estimates.

| Metric | E5 prefix/LCA | Full re-encode control |
|---|---:|---:|
| Append p50 | 2,100 ns | 977,001 ns |
| Append p99 | 8,200 ns | 4,715,502 ns |
| Snapshot median | 2,500 ns | 3,610,102 ns |
| Final IDs | 525 | 525, exact match |

The first stable ID occurred at input byte 129. Before finish, 496 IDs had committed. Commit delay was p50 129 bytes, p99 137 bytes, maximum 141 bytes. This demonstrates delay greater than `T=128`, but it is largely a consequence of the conservative cut-window certificate: in the limiting case a token ending at `e` is not certified by this scheme until `e+127`. It is **not** an intrinsic BPE streaming lower bound. The optimized certificate took 4,326,625 parent/LCA steps; visited 2,556 output states, skipped 259 candidates, and made 2,306 pair checks, with zero exact fallbacks.

The immutable automaton is 18,899,288 bytes: the 11,812,436-byte E4 canonical trie plus three `u32` arrays of 590,571 entries each. A `PrefixIndex` additionally retains input bytes and 16-byte nodes per prefix endpoint, plus its configured pair/canonical caches and ranked scratch. Total worker peak and automaton startup time are unmeasured. The automaton is immutable and may be shared by pointer; it is not magically shared between independently constructed automatons.

## E5c — Persistent session API

`src/model/session.zig` provides:

| Operation | Implemented behavior |
|---|---|
| `append(bytes,out)` | Validates the new complete UTF-8 frontier, retains any incomplete scalar, appends only newly committed IDs, and reports pending UTF-8/added-prefix status. Malformed input restores the previous frontier. |
| `snapshot(out)` | Replaces output with the exact full-encode result for the complete current text prefix, using temporary finalization of only the uncommitted raw suffix. Future appends remain possible. |
| `checkpoint()` | Captures model identity, chunk mode, history references, raw pending bytes, incomplete-scalar frontier, input/committed counts, and finished state. There is no live ordinary prefix index to capture because ordinary model-stage execution is deferred. |
| `fork(cp)` | Shares immutable ID chunks, copies pending bytes, creates private worker scratch/caches, and supports checkpoints whose original session was destroyed. |
| `rollback(cp)` | Checks model/chunk identity, restores history and pending state, resets dependent worker scratch, and leaves other branches and outstanding copied views valid. |
| `finish(out)` | Validates final UTF-8, flushes once, commits the entire result, and is repeatable with identical output. `append` after finish returns `AppendAfterFinish`; incomplete finish returns `IncompleteUtf8` without marking finished. |

The conservative upstream rule is essential. Only the production literal, length-descending, non-overlapping matcher is eligible; empty literals and normalized/strip/context-sensitive configurations outside that immutable representation are rejected/deferred rather than speculatively committed. Once the longest literal is complete and no earlier pending literal or incomplete scalar can invalidate it, the preceding gap can be finalized independently and its IDs plus the added ID committed. Otherwise, ordinary raw bytes stay pending.

Regression cases now prove the revocation guard rather than assuming it. `a` remains pending while it can extend to `ab`; a following nonmatching byte commits `a`. An earlier partial `abc` suppresses a temporarily visible `b`, then either commits `abc` or, after a mismatch, the ordinary `a` plus `b`. Malformed UTF-8 rolls back to the prior partial scalar, which can subsequently complete. Divergent appends on both sides of a 64-ID chunk boundary preserve the base and both branch outputs. A plain conversation with no added token still commits nothing until finish; the implementation never disguises this as stable streaming progress.

Snapshots concatenate an immutable committed history that ended at a proven added boundary with a fresh full encoding of the pending suffix. This is exactly the production full encode of the original text at that END. Real Qwen `Hello<|im_start|>world<|im_end|>e + combining mark + space + CJK` was branched at every byte; every complete-prefix snapshot and committed prefix matched, with zero session mismatches.

### Persistent chunks and sharing

Chunk capacities 64, 256, and 1,024 IDs are supported. Full chunks and shared tails are immutable. A private append reuses only an unshared tail. A truncated shared tail is copied in place at its logical length before append, preventing physical chunk offsets from exposing stale IDs. History allocation is prepared before IDs or logical lengths are published.

The benchmark materialized a base of **589,834 bytes / 132,841 IDs** (at least the requested 128k tokens), followed by a **12,288-byte / 2,899-ID turn** (at least 2k tokens), for 135,740 total IDs. The base ends with `<|im_end|>`, making the history/turn boundary exact. Shared percentages refer to requested logical ID prefixes; physical post-COW sharing is measured separately below. Append percentiles use only 48 samples and are preliminary.

**Requested logical sharing and actual post-COW physical sharing are distinct.** A truncated shared tail is copied privately on divergence, so it no longer contributes shared physical IDs. For example, the 256-ID 99% row requests 131,512 logical IDs but retains 513 full shared chunks: 131,328 physical IDs and 541,728 bytes. This is correct accounting, not 131,512 physically shared IDs.

| Chunk | Requested logical IDs | Physical IDs post-COW | Shared chunks | Shared bytes | Private history bytes | Retained storage |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 119,556 | 119,552 | 1,868 | 537,984 | 84,944 | 655,552 |
| 256 | 0 | 0 | 0 | 0 | 554,416 | 587,040 |
| 256 | 66,420 | 66,304 | 259 | 273,504 | 280,912 | 587,040 |
| 256 | 119,556 | 119,552 | 467 | 493,152 | 61,264 | 587,040 |
| 256 | 131,512 | 131,328 | 513 | 541,728 | 12,688 | 587,040 |
| 1,024 | 119,556 | 118,784 | 116 | 478,848 | 59,480 | 570,952 |

`retained_storage_bytes` is computed from live chunk/pending capacities, not an allocator high-water mark. The former `worker_peak_bytes` label was wrong and is now null in machine rows. `shared + private` is history storage; retained storage additionally includes exactly 32,624 bytes of pending IDs/raw bytes/added-event capacity in every row. No unmeasured peak claim is made.

Performance now includes the preceding appends and a second control: a flat cached ID history plus turn-only encode, without persistent chunks.

| Chunk / logical share | Append p50 / p99 ns | Append total ns | Session snapshot ns | Flat history + turn ns | Append + snapshot ns | Full re-encode ns |
|---|---:|---:|---:|---:|---:|---:|
| 64 / 90% | 103,100 / 190,700 | 4,690,101 | 111,600 | 104,000 | 4,801,701 | 5,062,300 |
| 256 / 0% | 101,300 / 192,200 | 4,783,201 | 110,800 | 107,900 | 4,894,001 | 5,191,301 |
| 256 / 50% | 101,700 / 187,800 | 4,595,701 | 110,300 | 105,300 | 4,706,001 | 5,082,100 |
| 256 / 90% | 133,200 / 376,200 | 6,715,700 | 117,300 | 109,601 | 6,833,000 | 5,388,800 |
| 256 / 99% | 97,700 / 181,100 | 4,631,000 | 107,800 | 103,400 | 4,738,800 | 5,094,100 |
| 1,024 / 90% | 98,200 / 187,000 | 4,662,100 | 112,200 | 110,000 | 4,774,300 | 5,776,101 |

Every output matched the 135,740-ID control. Snapshot-only ratios omit append work and are not end-to-end speedups. Moreover, flat history + turn-only encode takes 103.4–110.0 µs, nearly the same as persistent snapshot's 107.8–117.3 µs; the large snapshot gain is predominantly **prefix reuse**, not a new benefit of persistent chunks. Cumulative append+snapshot was 5.1–17.4% faster in five screening cells and 26.8% slower at 256/90. No general end-to-end incremental speedup is claimed.

The ordinary turn produced **no committed IDs before finish** (`first_commit_byte=null`) and retained all 12,288 turn bytes pending. Private history retention still falls from 554,416 bytes at 0% requested sharing to 12,688 bytes at 99%. Only the 90% row compares capacities; 256 IDs is **not** established as best against 64/1,024 at 99%. All 48-sample append and 2,048-sample prefix p99 values are screening estimates, insufficient for promotion.

The separately frozen whole-document re-encode control was 67,757,900 ns for the 5,247,644-byte English corpus (min 59,135,300, max 77,585,100). It uses a different input population from the 589,834-byte session context and must not be compared directly to the session snapshot medians.

## E5 decisions

| Variant | Decision | Evidence / remaining blocker |
|---|---|---|
| E5a exact prefix index | **workload-specific opt-in** | Exact on 145,243 real prefixes, including 9,651 endpoints over T, plus toy continuations; strong per-prefix and snapshot wins require an 18.90 MB automaton plus per-prefix state. |
| E5b slow path comparison | **enable as reference** | Straightforward oracle used to check the optimized certificate. |
| E5b depth/LCA certificate | **workload-specific opt-in** | Zero stable mismatches, but p50 commit delay was 129 bytes and LCA work is substantial. No published asymptotic bound is claimed. |
| Published eager/bounded-delay streaming | **blocked** | Rule-specific delay preconditions and a separate implementation were not established. |
| Two-stack sliding LCA queue | **blocked** | Not needed for correctness of the depth/parent implementation; associativity and an independent queue oracle remain unimplemented. |
| E5c persistent chunks/session API | **experimental** | Boundary eligibility and rollback pass, but flat history+turn captures nearly all snapshot gain; cumulative 256/90 is 26.8% slower and ordinary streams commit nothing until an added boundary or END. |
| Chunk capacity selection | **experimental / workload-specific** | Private retention falls with sharing, but capacities are compared only at 90%; no 256-ID victory is established at 99%, and p99 samples are screening only. |
| Ordinary low-latency streaming commit | **blocked** | Requires a separate incremental NFC/split-boundary certificate; raw suffix deferral is the current exact fallback. |
| Production one-shot encode | **enable unchanged** | E5 is additive and no production hot-path timing is claimed. |

## E5 machine-readable rows

All rows use model SHA-256 `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`, source commit `2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c`, combined source hash `b7d4c1241600d3061b0aaa25331be75b6147b1bdcb06278b1318b6b62f17c877`, Cortex-A725 core 0, one worker, and zero mismatches. `trial:null` marks an aggregate rather than a fabricated trial. Prefix append p99 and session append p99 are preliminary. Cells not measured are null, not zero.

```json
[
  {
    "experiment": "E5a-E5b", "variant": "prefix_lca", "control": "full_reencode_per_prefix",
    "model_sha256": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "corpus_sha256": "dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196",
    "slice_manifest_sha256": null, "source_commit": "2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c",
    "dirty_diff_sha256": "b7d4c1241600d3061b0aaa25331be75b6147b1bdcb06278b1318b6b62f17c877",
    "cpu_part": "Cortex-A725", "cpu_index": 0, "worker_count": 1, "trial": null,
    "cache_policy": "cached_pairs_and_canonical_bits", "verified": true, "mismatches": 0,
    "input_bytes": 2048, "ids_emitted": 525, "elapsed_ns": null,
    "append_p50_ns": 2100, "append_p99_ns": 8200,
    "reencode_append_p50_ns": 977001, "reencode_append_p99_ns": 4715502,
    "first_stable_byte": 129, "stable_ids_before_finish": 496,
    "delay_p50_bytes": 129, "delay_p99_bytes": 137, "delay_max_bytes": 141,
    "snapshot_copy_median_ns": 2500, "snapshot_reencode_median_ns": 3610102,
    "lca_steps": 4326625, "exact_fallbacks": 0,
    "verified_prefixes": 145243, "over_t_endpoints": 9651,
    "over_t_stable_endpoints": 9145, "over_t_stable_ids": 253973,
    "cycles": null, "accepted_bytes": null, "fallback_bytes": null,
    "shared_table_bytes": 18899288, "worker_peak_bytes": null,
    "status": "measured_screening_percentiles"
  },
  {
    "experiment": "E5c", "variant": "chunks64_shared90", "control": "whole_context_reencode_and_flat_history_plus_turn",
    "model_sha256": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "corpus_sha256": "dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196",
    "slice_manifest_sha256": null, "source_commit": "2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c",
    "dirty_diff_sha256": "b7d4c1241600d3061b0aaa25331be75b6147b1bdcb06278b1318b6b62f17c877",
    "cpu_part": "Cortex-A725", "cpu_index": 0, "worker_count": 1, "trial": null,
    "cache_policy": "off", "verified": true, "mismatches": 0,
    "input_bytes": 602122, "ids_emitted": 135740, "elapsed_ns": 111600,
    "append_p50_ns": 103100, "append_p99_ns": 190700,
    "append_total_ns": 4690101, "incremental_total_ns": 4801701,
    "reencode_median_ns": 5062300, "flat_history_turn_median_ns": 104000,
    "chunk_size": 64, "requested_shared_ids": 119556,
    "physical_shared_ids_post_cow": 119552, "shared_chunks": 1868,
    "shared_bytes": 537984, "private_history_bytes": 84944,
    "cycles": null, "accepted_bytes": null, "fallback_bytes": null,
    "shared_table_bytes": 0, "worker_peak_bytes": null, "retained_storage_bytes": 655552,
    "status": "measured_screening_percentiles"
  },
  {
    "experiment": "E5c", "variant": "chunks256_shared0", "control": "whole_context_reencode_and_flat_history_plus_turn",
    "model_sha256": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "corpus_sha256": "dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196",
    "slice_manifest_sha256": null, "source_commit": "2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c",
    "dirty_diff_sha256": "b7d4c1241600d3061b0aaa25331be75b6147b1bdcb06278b1318b6b62f17c877",
    "cpu_part": "Cortex-A725", "cpu_index": 0, "worker_count": 1, "trial": null,
    "cache_policy": "off", "verified": true, "mismatches": 0,
    "input_bytes": 602122, "ids_emitted": 135740, "elapsed_ns": 110800,
    "append_p50_ns": 101300, "append_p99_ns": 192200,
    "append_total_ns": 4783201, "incremental_total_ns": 4894001,
    "reencode_median_ns": 5191301, "flat_history_turn_median_ns": 107900,
    "chunk_size": 256, "requested_shared_ids": 0,
    "physical_shared_ids_post_cow": 0, "shared_chunks": 0,
    "shared_bytes": 0, "private_history_bytes": 554416,
    "cycles": null, "accepted_bytes": null, "fallback_bytes": null,
    "shared_table_bytes": 0, "worker_peak_bytes": null, "retained_storage_bytes": 587040,
    "status": "measured_screening_percentiles"
  },
  {
    "experiment": "E5c", "variant": "chunks256_shared50", "control": "whole_context_reencode_and_flat_history_plus_turn",
    "model_sha256": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "corpus_sha256": "dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196",
    "slice_manifest_sha256": null, "source_commit": "2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c",
    "dirty_diff_sha256": "b7d4c1241600d3061b0aaa25331be75b6147b1bdcb06278b1318b6b62f17c877",
    "cpu_part": "Cortex-A725", "cpu_index": 0, "worker_count": 1, "trial": null,
    "cache_policy": "off", "verified": true, "mismatches": 0,
    "input_bytes": 602122, "ids_emitted": 135740, "elapsed_ns": 110300,
    "append_p50_ns": 101700, "append_p99_ns": 187800,
    "append_total_ns": 4595701, "incremental_total_ns": 4706001,
    "reencode_median_ns": 5082100, "flat_history_turn_median_ns": 105300,
    "chunk_size": 256, "requested_shared_ids": 66420,
    "physical_shared_ids_post_cow": 66304, "shared_chunks": 259,
    "shared_bytes": 273504, "private_history_bytes": 280912,
    "cycles": null, "accepted_bytes": null, "fallback_bytes": null,
    "shared_table_bytes": 0, "worker_peak_bytes": null, "retained_storage_bytes": 587040,
    "status": "measured_screening_percentiles"
  },
  {
    "experiment": "E5c", "variant": "chunks256_shared90", "control": "whole_context_reencode_and_flat_history_plus_turn",
    "model_sha256": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "corpus_sha256": "dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196",
    "slice_manifest_sha256": null, "source_commit": "2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c",
    "dirty_diff_sha256": "b7d4c1241600d3061b0aaa25331be75b6147b1bdcb06278b1318b6b62f17c877",
    "cpu_part": "Cortex-A725", "cpu_index": 0, "worker_count": 1, "trial": null,
    "cache_policy": "off", "verified": true, "mismatches": 0,
    "input_bytes": 602122, "ids_emitted": 135740, "elapsed_ns": 117300,
    "append_p50_ns": 133200, "append_p99_ns": 376200,
    "append_total_ns": 6715700, "incremental_total_ns": 6833000,
    "reencode_median_ns": 5388800, "flat_history_turn_median_ns": 109601,
    "chunk_size": 256, "requested_shared_ids": 119556,
    "physical_shared_ids_post_cow": 119552, "shared_chunks": 467,
    "shared_bytes": 493152, "private_history_bytes": 61264,
    "cycles": null, "accepted_bytes": null, "fallback_bytes": null,
    "shared_table_bytes": 0, "worker_peak_bytes": null, "retained_storage_bytes": 587040,
    "status": "measured_screening_percentiles"
  },
  {
    "experiment": "E5c", "variant": "chunks256_shared99", "control": "whole_context_reencode_and_flat_history_plus_turn",
    "model_sha256": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "corpus_sha256": "dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196",
    "slice_manifest_sha256": null, "source_commit": "2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c",
    "dirty_diff_sha256": "b7d4c1241600d3061b0aaa25331be75b6147b1bdcb06278b1318b6b62f17c877",
    "cpu_part": "Cortex-A725", "cpu_index": 0, "worker_count": 1, "trial": null,
    "cache_policy": "off", "verified": true, "mismatches": 0,
    "input_bytes": 602122, "ids_emitted": 135740, "elapsed_ns": 107800,
    "append_p50_ns": 97700, "append_p99_ns": 181100,
    "append_total_ns": 4631000, "incremental_total_ns": 4738800,
    "reencode_median_ns": 5094100, "flat_history_turn_median_ns": 103400,
    "chunk_size": 256, "requested_shared_ids": 131512,
    "physical_shared_ids_post_cow": 131328, "shared_chunks": 513,
    "shared_bytes": 541728, "private_history_bytes": 12688,
    "cycles": null, "accepted_bytes": null, "fallback_bytes": null,
    "shared_table_bytes": 0, "worker_peak_bytes": null, "retained_storage_bytes": 587040,
    "status": "measured_screening_percentiles"
  },
  {
    "experiment": "E5c", "variant": "chunks1024_shared90", "control": "whole_context_reencode_and_flat_history_plus_turn",
    "model_sha256": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "corpus_sha256": "dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196",
    "slice_manifest_sha256": null, "source_commit": "2cef2a0c1538b2a509f0c29093b4fb642b0f4453e0efe2fd931ac4f2dc0c5f9c",
    "dirty_diff_sha256": "b7d4c1241600d3061b0aaa25331be75b6147b1bdcb06278b1318b6b62f17c877",
    "cpu_part": "Cortex-A725", "cpu_index": 0, "worker_count": 1, "trial": null,
    "cache_policy": "off", "verified": true, "mismatches": 0,
    "input_bytes": 602122, "ids_emitted": 135740, "elapsed_ns": 112200,
    "append_p50_ns": 98200, "append_p99_ns": 187000,
    "append_total_ns": 4662100, "incremental_total_ns": 4774300,
    "reencode_median_ns": 5776101, "flat_history_turn_median_ns": 110000,
    "chunk_size": 1024, "requested_shared_ids": 119556,
    "physical_shared_ids_post_cow": 118784, "shared_chunks": 116,
    "shared_bytes": 478848, "private_history_bytes": 59480,
    "cycles": null, "accepted_bytes": null, "fallback_bytes": null,
    "shared_table_bytes": 0, "worker_peak_bytes": null, "retained_storage_bytes": 570952,
    "status": "measured_screening_percentiles"
  }
]
```

## E5 reproduction

From `/home/mfuntowicz/workspace/zztok-rd/bpe`, using the tier objects built in the E4 commands above:

```bash
cat > .e5_root.zig <<'EOF'
test {
    _ = @import("src/encode/bpe_proposal.zig");
    _ = @import("src/encode/bpe_prefix.zig");
    _ = @import("src/model/session.zig");
    _ = @import("src/model/worker.zig");
}
EOF
Z="$HOME/.zig/latest/zig"
OBJS="/tmp/e4-tier-scalar.o /tmp/e4-tier-neon.o /tmp/e4-tier-sve.o /tmp/e4-tier-sve2.o"
$Z test -OReleaseSafe -Mroot=.e5_root.zig $OBJS --test-filter E4
$Z test -OReleaseSafe -Mroot=.e5_root.zig $OBJS --test-filter E5
$Z build lib -Doptimize=ReleaseSafe

for corpus in english chinese math-latex agentic-swe; do
  $Z run -OReleaseSafe --dep zztok -Mroot=tools/bench_bpe_session.zig \
    -Mzztok=src/root.zig $OBJS -- verify --pieces 4096 --corpus "fixtures/$corpus.txt"
done

LOCK=/home/mfuntowicz/workspace/zztok-rd/bench-lock.sh
$LOCK taskset -c 0 $Z run -OReleaseFast --dep zztok \
  -Mroot=tools/bench_bpe_session.zig -Mzztok=src/root.zig $OBJS -- \
  prefix-bench --corpus fixtures/english.txt
$LOCK taskset -c 0 $Z run -OReleaseFast --dep zztok \
  -Mroot=tools/bench_bpe_session.zig -Mzztok=src/root.zig $OBJS -- \
  session-bench --corpus fixtures/english.txt
```

Verification logs: `/tmp/zztok-e5-verify-v2.log`; timing logs: `/tmp/zztok-e5-control.log`, `/tmp/zztok-e5-prefix-bench.log`, and `/tmp/zztok-e5-session-bench-v2.log`. Manifests are `/tmp/zztok-bench-runs/E5-control-20261214T003528Z.json`, `/tmp/zztok-bench-runs/E5-prefix-20261214T021927Z.json`, and `/tmp/zztok-bench-runs/E5-v2-session-*-20261214T082004Z.json`. `ZZTOK_E5_SESSION=1` is the additive environment gate for applications that choose environment-based Session construction; explicit `Session.init` does not consult global worker switches.
