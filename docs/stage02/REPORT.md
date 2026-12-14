# Stage 02 report — P4/P5/P6 integration

Baseline B: `11e76ff` (full suite green at entry). Host: Cortex-A725 aarch64
(SVE2), WSL2. The spec's primary cell (GB10 Cortex-X925) is **UNAVAILABLE** on
this machine; all performance numbers are A725 secondary-host measurements and
**no GB10 gate can pass here** ("an unavailable target cannot pass a gate").

## Disposition summary

| Component | Disposition | Reason |
|---|---|---|
| P4b dictionary | **BLOCKED** | No Stage 01 handoff (no P2 builder / P3 pair-map / P4a dictionary). Unqualified features stay off. |
| P5-1 packed-18 pair probe | **experimental, not promoted** | Advisor: "technically sound" (worker-owned). Benefit within host noise; auto stays generic. |
| P5-2 direct SVE2 scanner | **REVERTED** | Advisor HIGH: global scanner state leaks to automatic workers (production-affecting), per-thread SVE VL unsafe, counter races. Benefit non-reproducible. |
| P6 compiled image | **kept, TOCTOU fixed** | Real win: image load 2.74× faster than JSON. Staged-load TOCTOU fixed (validation bound to bytes). |
| P5 auto-promotion | **do not promote** | Advisor + independent confirmation: direction of K-vs-B flips between runs. |

## P4 — blocked (correct disposition)

No Stage 01 artifact exists in this checkout. Per the Stage 02 spec, unqualified
features stay off and P5/P6 proceed on the P4-disabled config. The measured
vocabulary-probe cost (24–25% of English encode) makes a future P4a worthwhile,
but the advisor correctly rejected building it here: the missing handoff is a
substantive dependency failure, an exact-lookup accelerator is not the same as
proving vocab membership implies a single BPE token, and even eliminating the
whole cost is only a ~1.32–1.33× Amdahl upper bound. P4a is a separate future
experiment with its own qualification.

## P5 — kernel specialization

Two measured single-axis candidates from stage profiling (pre-token loop 64.7%,
scanner/split 28.1% of English encode).

**P5-1 packed-18 sparse pair probe** (`index.zig`/`bpe.zig`/`worker.zig`):
comptime layout (18-bit IDs/ranks), worker-prep validates geometry + all operand
IDs/ranks fit or fails closed; outer switch once per pre-token into a fully
instantiated packed BPE path; no per-pair indirect call. Advisor: *technically
sound* under the validated-table invariant; no silent truncation (u64 pair
payload, rank+1 fits 55 bits). **Kept as experimental** (forced
`--p5-pair-lookup`), not promoted.

**P5-2 direct SVE2 scanner** (`dispatch.zig`/`ascii.zig`/`scanner_simd.zig`):
**REVERTED.** The advisor's HIGH findings: (1) process-global `scanner_request`/
`scanner_plan` atomics — a forced worker's plan leaks to automatic workers and
persists past `deinit`, violating "auto remains ladder" and changing ordinary
workers' behavior; a failed `Worker.init` can permanently pin the policy;
(2) the cached SVE vector length is per-thread state, resolved on the preparing
thread only — over-reads/guard-faults on hosts with differing thread VLs;
(3) the global diagnostic counter races across parallel lanes. The benefit was
also non-reproducible (below). Reverting removes all three with zero loss of
promoted value; the scanner is ladder-only again.

### A/B evidence (and why nothing was promoted)

5-run medians, A725. Agent run vs independent orchestrator confirmation:

| Config | Agent EN | Agent CN | Orchestrator EN | Orchestrator CN |
|---|---:|---:|---:|---:|
| B generic+ladder | 85.3 | 18.8 | 83.0 | 17.9 |
| K both specialized | 88.1 (+3.3%) | 19.5 (+3.9%) | 80.2 (**−3.4%**) | 16.7 (**−7.1%**) |

**The K-vs-B direction flips between runs** — the benefit is within host
variance. The mechanism itself verified correct in forced mode
(`bulk_classifier_calls=0`, `pair_plan_selections=77113` once per pre-token,
`scanner_plan_selections=1`, counters match). Perf-stat runs should not be
pooled with throughput runs (different baselines). The advisor's qualification
stands: do not promote; a qualified host (GB10 X925) with paired randomized
ordering + confidence intervals + per-axis + a comparison against `11e76ff`
(the default path itself acquires plan loads) is required before any promotion.

### P5-1 qualifications carried forward (documented, not blocking)

- Debug/safety builds still assert geometry per probe; the "no hot-loop checks"
  claim is for optimized builds.
- The packed switch applies only to the reserved-output adaptive-tiny path with
  statistics disabled; the statistics path runs the generic implementation
  (documented as a generic-reference pass, not a specialized measurement).
- `packed18-qwen` is a geometry selector, not model authentication.
- Differential tests should exercise the exact 18-bit operand-ID boundary
  (262143 accepted / 262144 rejected) and high-ID rank+1, not just large tables.
- Audit: the tiny-pair cache key must be the stable model/table identity, not a
  transient `PackedPairModel` stack-wrapper address (advisor 7.6).

## P6 — compiled image (kept; the real win)

Format `ZZTOKIMG` v1 unchanged; existing images loadable. Hardening added
bounded directory arithmetic, section bounds, alignment validation, semantic
validation, and fail-closed Identity matching.

**Startup economics (30 paired launches, A725, qwen35-4b):**

| metric | value | gate |
|---|---|---|
| J (JSON load → first encode) | 159.5 ms | — |
| M (image cache-hit) | 58.3 ms | **2.74× faster (−63.5%)**; gate ≥25% lower ✓ |
| C (auto-miss extra write) | +9.7 ms | break-even **1 hit**; gate ≤3 ✓ |
| steady-state ratio | 1.003 | **100.3%**; gate ≥98% ✓ |

**Qualified limitations (advisor):**
- **TOCTOU (fixed):** the staged `ValidatedImage` was not bound to its bytes; a
  validation token from image A could load image B. Fixed — validation now
  retains the originating slice (`validated.load(allocator)`), with a
  corrupt-magic / corrupt-digest regression test.
- **Payload integrity (not covered by v1 checksums):** the source digest
  protects declared identity, not the compiled payload. A same-length token
  substitution (`<s>`→`<r>`) preserves length/UTF-8/offsets/CRC/declared digest
  while changing semantics. Schema v1 cannot add a payload checksum without
  breaking compatibility; this is documented, and the gate's JSON→image→encode
  round-trip test is the equivalence guarantee. Do not claim source-digest
  verification establishes payload equivalence.
- **Compatibility:** `parseImage` now rejects non-default Unicode versions — a
  behavioral change; previously-accepted v1 images with a non-default Unicode
  version will not load. Qualify with a compatibility test on real prior images.
- **Startup economics are conditional:** the benchmark passes an externally
  available source digest; it is not an autonomous cache-hit that must read +
  hash the source. It validates token *count* (identity is covered by the gate's
  round-trip), and `--rotate` is not a balanced Latin-square (JSON/miss always
  positions 0/2). Label accordingly; the 2.74× gap is far larger than any
  plausible ordering bias, but it is not an end-to-end production-CLI result.

## .text gate (P5)

ReleaseFast lib main-member `.text`: HEAD(B) 1,110,300 → current 1,137,791 =
**+2.48%**, under the 10% stripped-text ceiling. (Dormant experimental code.)

## Reproduction / build equivalents

Zig 0.17's test binary has no `--suite` filter, so the proposed
`test-kernels`/`test-image` steps are delivered as working equivalents:

- **Full suite (covers kernel + image tests):** `zig build test`
- **Startup harness (P6 economics):** built and run standalone with the SIMD
  tier objects (the bare `zig run` line does not link the tier symbols):
  ```sh
  ZIG=$HOME/.zig/latest/zig
  for t in scalar neon sve sve2; do case $t in
    scalar) f=baseline;; neon) f=baseline+neon;;
    sve) f=baseline+sve;; sve2) f=baseline+sve+sve2;; esac
    $ZIG build-obj src/simd/tier_$t.zig -OReleaseFast -mcpu=$f \
      -femit-bin=/tmp/tier-$t.o; done
  $ZIG build-exe -OReleaseFast --dep zztok -Mroot=tools/bench_startup.zig \
    -Mzztok=src/root.zig /tmp/tier-*.o -femit-bin=/tmp/bench-startup
  /tmp/bench-startup --launches 30 --rotate --json-out /tmp/startup.jsonl
  ```
- **P5 A/B (packed pair):** `tools/bench_pipeline.zig` with
  `--p5-pair-lookup=generic|packed18-qwen|packed18` and `--p5-dispatch-stats`
  (the `--p5-scanner-dispatch` flag was removed with the P5-2 revert).
- Raw startup evidence: `docs/stage02/startup-benchmark.jsonl` (120 trials);
  summary `startup-summary.json`; A/B confirmation `p5-confirmation.json`;
  `.text` gate `text-gate.json`.

## Verification

- Original union gate (P5-1 + P5-2 + P6, debug): **GATE_EXIT=0** — full
  conformance + engine/tier differentials + P5 pair/scanner tests + P6 image
  matrix (truncation, mutations, versioning, fuzz, determinism, round-trip).
- Parity: the conformance suite compares against the pinned oracle; green.
- **Post-fixup re-verification: GATE_EXIT=0** — after the P5-2 scanner revert,
  the P6 staged-load TOCTOU fix, and the bench_startup caller update, the full
  suite is green (P5-1 pair tests, P6 image matrix incl. the corrupt-magic and
  corrupt-digest TOCTOU regressions, conformance). The revert left ascii.zig /
  scanner_simd.zig byte-identical to HEAD and dispatch.zig differing by one
  legitimate Zig 0.17 API line.

## Stage 03 handoff

Machine-readable export: `docs/stage02/stage03-handoff.json`. P7 must continue
to work from JSON without a P6 dependency. Production fallback (generic pair +
ladder scanner + JSON loading) is always available; P4/P5-specialized/P6-image
are opt-in or experimental.
