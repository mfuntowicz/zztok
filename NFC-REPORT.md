# NFC N1/N2 implementation report

## Scope and contract

- Base revision: `11d521646f53acdb1b70ba53964e8041f80c48c99e745fbb1e5045886ea225ed` (worktree `rd/nfc-n1n2`).
- Tested implementation source-set SHA-256: `f0b41f3b6dc3500afeb423c8e06a23e440e9d1ec3bd6dbe084fc4def7865ef84`. This covers the six implementation/generator files listed under Reproduction, rather than implying that the base commit contains the experiment.
- NFC oracle: `unicode-normalization` 0.1.25, **Unicode 17.0.0**. Scanner category tables remain Oniguruma/Unicode **16.0.0** and are not mixed into this contract.
- Qwen3.5-4B `tokenizer.json` SHA-256: `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` (matches `docs/qwen35.md`).
- Combined N1/N2 UCD digest: `44b2af0abe3974868f5af2d9c41deecdf4677b5b4d186461dd292832767192b0`.
- Generated source SHA-256: `d4a2d14f84f12f53255f45af33abc8dff1c30be47b016789b20e15c41c4c65b3`.
- Unicode manifest SHA-256: `bcb61c0db3d3fc2de5d72f7b011c9deb809d0f16b06a46179196603890aaebe6`.
- Fixture manifest SHA-256: `cf41e14a09c380ea1b483f1be349e37b16635fea6e248ade4a62491556e6f9e6`.
- Toolchain used for gates: Zig 0.17.1 at `~/.zig/latest/zig`.

The implementation is experimental and is not connected to production default dispatch. N1/N2 do not validate UTF-8; N2 decodes candidates from the complete validated slice and preserves exact offsets. Normalizer kind and Unicode version gate dispatch, never the model name.

## Derived Unicode 17.0.0 data

The generator parsed the pinned files, cross-checked every CCC value against `extracted/DerivedCombiningClass.txt`, skipped surrogate records, and re-derived all tables from the flat truth vector. No appendix count was used as an expected 17.0.0 value.

| Property | Derived count |
|---|---:|
| Valid scalars | 1,112,064 |
| Excluded surrogate code points | 2,048 |
| NFC_QC No | 1,120 |
| NFC_QC Maybe | 132 |
| Nonzero CCC | 968 |
| Distinct attention scalars | 2,177 |
| N1 lead bytes | 19 |
| Canonical decompositions | 2,081 |
| Full composition exclusions | 1,120 |
| Clear scalars failing the sufficient safe-before condition | 0 |

Derived lead set, identical here to the appendix's lead set but independently recomputed:

```text
CC CD CE D2 D6 D7 D8 D9 DB DC DD DF E0 E1 E2 E3 EA EF F0
```

The generated nibble tables are `hi={0,0,0,0,0,0,0,0,0,0,0,0,1,2,4,8}` and `lo={12,4,6,4,0,0,2,2,2,2,4,2,3,3,1,6}`. The generator rejects a lead set not representable by this C–F specialization rather than truncating it.

### Safe-cut certificate

`nfc_gen.Data.safeBefore`, `nfc_pages.safeBefore`, and `nfc_pages.boundaryCandidate` expose the certificate to the segmentation owner. For every one of the 1,112,064 valid scalars, construction checked the full canonical decomposition's first scalar, its CCC, reverse canonical-composition eligibility, and algorithmic Hangul L+V/LV+T rules. `clear(u) => safe_before(u)` holds on the effective 17.0.0 data; no stricter boundary extension was required.

## N2 layouts

All indices are `u8`; generation rejects overflow including the canonical zero row. Row zero is explicitly shared and all-zero. The pool uses first-occurrence deterministic ordering and byte comparison on every candidate duplicate.

| Scalars/page | Pages | Unique rows | Row bytes | Total bytes (u8 indices) |
|---:|---:|---:|---:|---:|
| 64 | 17,408 | 136 | 8 | 18,496 |
| 128 | 8,704 | 112 | 16 | 10,496 |
| 256 | 4,352 | 78 | 32 | 6,848 |
| 512 | 2,176 | 53 | 64 | 5,568 |
| 1,024 | 1,088 | 33 | 128 | 5,312 |
| Direct bitmap control | — | — | — | 139,264 |

**Selected-layout accounting only:** the selected 256-scalar layout plus N1 hi/lo and the 256-byte lookup control is 7,136 bytes, and the two boundary nibble tables bring the selected total to **7,168 bytes**. This is not a claim that a build containing every experimental artifact is below 8 KiB. Alternative page layouts, the 139,264-byte direct bitmap, ISA-specific duplicated table images, and alignment/section padding are not silently included in this selected-layout figure and must be charged separately if shipped. Production artifact selection, binary footprint, alignment padding, and per-worker workspace verification remain **pending integration**; no production build is declared G5-compliant. The smaller 1,024-scalar layout is **not** promoted without measurements. Zero-row early return and last-page caching are implemented only as charged optional controls and are off by default.

## Implemented kernels and controls

- Portable nibble classification and independent 256-entry lookup control.
- NEON 16-byte native blocks: one source load per chunk, AND-15, shift-4, two `tbl` operations, nonzero lane predicates, separate reduction/mask paths, scalar tails, and 16/32/64-byte loop-body controls.
- SVE2: runtime VL query, predicated loads/tails, two table lookups, `cmpne`/`cntp`, and no padding classification.
- AVX2: duplicated 128-bit tables, post-shift masking, two `vpshufb` operations, nonzero comparison and `vpmovmskb` in the emitted object.
- AVX-512BW: duplicated tables, `vpshufb`, `vptestmb`, and `kmovq` in the emitted object. VBMI is not required.
- Retained-block CTZ iterator: clears the lowest set bit and never restarts the document or block for each hit.
- N2 sparse candidate decoding and dense scalar-classifier controls at thresholds 1/2/4/8 candidates per 16 bytes, with identical candidate offsets.
- Diagnostic structs cover N1 cycles/bytes, masks, candidates, tail work and hit distribution; N2 cycles/candidate, decodes, cleared collisions, page repeats, optional cache operations and dense fallbacks. Cycle and hardware-cache fields are intentionally zero until an external diagnostic timing run fills them.

Assembly inspection found two native table shuffles in each ISA object and no per-lane function call. SVE2 table constants are reloaded per kernel call; keeping them live across a larger worker loop remains a performance experiment, not a claimed win.

## Gate results

Final targeted union: **42/42 tests passed** in debug/safety-enabled Zig at both `aarch64-native -mcpu baseline` and the native SVE2-enabled target. Baseline resolves to NEON; native resolves to SVE2. Clean `--check` regeneration matched the committed generated file byte-for-byte. No repository-wide build, test, formatter, or LSP command was run.

For every official row and each path `P ∈ {F, S, N1, N2}`, the five-column test asserts exact UTF-8 equalities `P(c1) = P(c2) = P(c3) = c2` and `P(c4) = P(c5) = c4`, then checks idempotence. Unlisted singletons are separately asserted unchanged through every path. This full scalar conformance suite uses `scalar_nibble + page256`. Native NEON/SVE2 results are separate SIMD primitive and combined iterator/N2 boundary qualifications; they are **not** represented as 100,170-column full-suite runs under each ISA.

| Gate | Result | Evidence |
|---|---|---|
| Generator reproducibility/integrity | Pass | Two independent parses and renders byte-identical; corrupt digest rejected; unknown property values rejected; clean `--check` passed. |
| §2.3 lead membership | Pass | All 256 bytes agree across lead set, nibble and lookup controls; native NEON/SVE2 also agree. |
| §2.3 exhaustive scalar implication | Pass | All 1,112,064 valid scalars checked; all 2,048 surrogates excluded. |
| §2.3 lanes/tails | Pass on A725 | Every byte in every native lane; simultaneous/alternating/all-hit/all-clear patterns; alignments 0–63; lengths 0–129, 255–257 and 4095–4097. |
| §3.3 page truth | Pass | Every layout matched flat truth for every valid scalar; bit 0/63, page edges, highest scalar and surrogate gap checked. |
| §3.3 N1-hit/N2-clear | Pass | U+2713 and U+1F600 are N1 candidates and N2-clear on 17.0.0. |
| Combined SIMD iterator + N2 boundaries | Pass on A725 | Independent scalar oracle compared offsets/scalars/attention for 2/3/4-byte candidates across 16/32/64/128-byte boundaries, final-scalar tails, logical-slice sentinels, and thresholds 1/2/4/8. |
| Guarded page-end combined paths | Pass on A725 | Scalar, NEON and SVE2 iterators/decoders passed with candidate-valued bytes in a following `PROT_NONE` page. |
| Root-imported baseline ISA safety | Pass | Compile-time feature guards exclude SVE/SVE2 and AVX assembly from baseline objects. The full 42-test union passed at AArch64 baseline and native SVE2; x86 baseline and specialized AVX2/AVX-512 objects also compiled. |
| §4.2 safe-before certificate | Pass | Zero violations on 17.0.0. |
| §5.1 five columns | Pass | Exact `c1/c2/c3 → c2` and `c4/c5 → c4` bytes for every F/S/N1/N2 path over 20,034 rows / 100,170 inputs; zero changed inputs bypassed. Scalar full-suite scope is distinguished from native SIMD qualification above. |
| §5.1 unlisted singletons | Pass | 280,248 assigned unlisted singletons through F/S/N1/N2; 1,045 were attention-but-unchanged. |
| §5.1 idempotence/version mismatch | Pass | Explicit tests passed; wrong kind/version falls back, forced mismatch errors. |
| §5.2 regressions/stress | Pass | Full requested vector table plus non-BMP marks, ideographs, selectors, ZWJ, regional indicators, Indic/Hebrew/Arabic and 32/256/4096/65536-mark runs. |
| x86 native qualification | **Pending** | AVX2/AVX-512 cross-compilation and assembly inspection passed; no x86 hardware was available or emulated. |
| G5 steady-state/workspace | **Pending integration** | Selected-layout arithmetic is 7,168 B; alternative tables, direct bitmap, ISA duplication and padding are excluded. Production footprint, worker integration and allocation instrumentation remain unverified. |
| G6 performance | **Unmeasured** | No timing, throughput, cache-counter, page-size sweep timing, or end-to-end token-ID benchmark was run. |
| X925 promotion | **Pending** | Host exposes only Cortex-A725 CPUs 0–19 (`MIDR 0x410fd871`). |

### Official NormalizationTest bypass accounting

Total input bytes: 535,092. Rates use mutually exclusive classes per input column.

| Class | Inputs | Input rate | Raw UTF-8 bytes | Byte rate |
|---|---:|---:|---:|---:|
| N1 bypass | 39,546 | 39.4789% | 112,397 | 21.0052% |
| Additional N2 bypass | 21,191 | 21.1550% | 70,245 | 13.1276% |
| Attention required | 39,433 | 39.3661% | 352,450 | 65.8672% |
| Attention but unchanged | 8,200 | — | 86,652 | — |
| Actually changed | 31,233 | — | 265,798 | 49.6733% of all bytes |
| Changed inputs incorrectly bypassed | **0** | — | — | — |

These are conformance-fixture rates, not prompt workload estimates.

## Machine-readable §8.2 records

`null` means not measured. Correctness records are not throughput trials and do not claim token-ID parity.

```jsonl
{"revision":"11d521646f53acdb1b70ba53964e8041f80c48c99e745fbb1e5045886ea225ed","implementation_digest":"f0b41f3b6dc3500afeb423c8e06a23e440e9d1ec3bd6dbe084fc4def7865ef84","variant":"F+S+N1-scalar+N2-page256","resolved_backend":"scalar_nibble+page256","ucd_digest":"44b2af0abe3974868f5af2d9c41deecdf4677b5b4d186461dd292832767192b0","fixture_digest":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42","manifest_digest":"cf41e14a09c380ea1b483f1be349e37b16635fea6e248ade4a62491556e6f9e6","cpu":"Cortex-A725","vector_bytes":1,"cache_policy":"n/a","trial_pair":null,"corpus":"NormalizationTest-17-five-columns","size_class":"all","raw_bytes":535092,"output_ids":null,"elapsed_ns":null,"parity":true,"fallback_reason":null}
{"revision":"11d521646f53acdb1b70ba53964e8041f80c48c99e745fbb1e5045886ea225ed","implementation_digest":"f0b41f3b6dc3500afeb423c8e06a23e440e9d1ec3bd6dbe084fc4def7865ef84","variant":"N1-NEON","resolved_backend":"NEON","ucd_digest":"44b2af0abe3974868f5af2d9c41deecdf4677b5b4d186461dd292832767192b0","fixture_digest":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42","manifest_digest":"cf41e14a09c380ea1b483f1be349e37b16635fea6e248ade4a62491556e6f9e6","cpu":"Cortex-A725","vector_bytes":16,"cache_policy":"n/a","trial_pair":null,"corpus":"lane-alignment-tail+combined-N2-boundary-gates","size_class":"0-129,255-257,4095-4097","raw_bytes":null,"output_ids":null,"elapsed_ns":null,"parity":true,"fallback_reason":null}
{"revision":"11d521646f53acdb1b70ba53964e8041f80c48c99e745fbb1e5045886ea225ed","implementation_digest":"f0b41f3b6dc3500afeb423c8e06a23e440e9d1ec3bd6dbe084fc4def7865ef84","variant":"N1-SVE2","resolved_backend":"SVE2","ucd_digest":"44b2af0abe3974868f5af2d9c41deecdf4677b5b4d186461dd292832767192b0","fixture_digest":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42","manifest_digest":"cf41e14a09c380ea1b483f1be349e37b16635fea6e248ade4a62491556e6f9e6","cpu":"Cortex-A725","vector_bytes":16,"cache_policy":"n/a","trial_pair":null,"corpus":"lane-alignment-tail+combined-N2-boundary-gates","size_class":"0-129,255-257,4095-4097","raw_bytes":null,"output_ids":null,"elapsed_ns":null,"parity":true,"fallback_reason":null}
{"revision":"11d521646f53acdb1b70ba53964e8041f80c48c99e745fbb1e5045886ea225ed","implementation_digest":"f0b41f3b6dc3500afeb423c8e06a23e440e9d1ec3bd6dbe084fc4def7865ef84","variant":"N2-all-layouts","resolved_backend":"page64+page128+page256+page512+page1024+direct","ucd_digest":"44b2af0abe3974868f5af2d9c41deecdf4677b5b4d186461dd292832767192b0","fixture_digest":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42","manifest_digest":"cf41e14a09c380ea1b483f1be349e37b16635fea6e248ade4a62491556e6f9e6","cpu":"Cortex-A725","vector_bytes":1,"cache_policy":"n/a","trial_pair":null,"corpus":"all-valid-scalars","size_class":"1112064-scalars","raw_bytes":null,"output_ids":null,"elapsed_ns":null,"parity":true,"fallback_reason":null}
{"revision":"11d521646f53acdb1b70ba53964e8041f80c48c99e745fbb1e5045886ea225ed","implementation_digest":"f0b41f3b6dc3500afeb423c8e06a23e440e9d1ec3bd6dbe084fc4def7865ef84","variant":"N1-AVX2","resolved_backend":"cross-compiled-only","ucd_digest":"44b2af0abe3974868f5af2d9c41deecdf4677b5b4d186461dd292832767192b0","fixture_digest":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42","manifest_digest":"cf41e14a09c380ea1b483f1be349e37b16635fea6e248ade4a62491556e6f9e6","cpu":null,"vector_bytes":32,"cache_policy":"n/a","trial_pair":null,"corpus":null,"size_class":null,"raw_bytes":null,"output_ids":null,"elapsed_ns":null,"parity":null,"fallback_reason":"native hardware qualification pending"}
{"revision":"11d521646f53acdb1b70ba53964e8041f80c48c99e745fbb1e5045886ea225ed","implementation_digest":"f0b41f3b6dc3500afeb423c8e06a23e440e9d1ec3bd6dbe084fc4def7865ef84","variant":"N1-AVX512","resolved_backend":"cross-compiled-only","ucd_digest":"44b2af0abe3974868f5af2d9c41deecdf4677b5b4d186461dd292832767192b0","fixture_digest":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42","manifest_digest":"cf41e14a09c380ea1b483f1be349e37b16635fea6e248ade4a62491556e6f9e6","cpu":null,"vector_bytes":64,"cache_policy":"n/a","trial_pair":null,"corpus":null,"size_class":null,"raw_bytes":null,"output_ids":null,"elapsed_ns":null,"parity":null,"fallback_reason":"native hardware qualification pending"}
```

### Throughput result table

| Corpus / size | Variant / ISA | Raw MB/s | M IDs/s | Ratio to R, 95% CI | p99 | Replayed/raw | Extra shared/worker bytes | Parity | Gate |
|---|---|---:|---:|---|---|---|---:|---|---|
| NormalizationTest / all | N1 scalar + N2-256 | unmeasured | n/a | unmeasured | unmeasured | n/a | 7,168 selected-layout / unmeasured | Byte parity | Correctness pass; performance pending |
| Lane/tail gates | N1 NEON | unmeasured | n/a | unmeasured | unmeasured | n/a | 288 shared / unmeasured | Pass | Native correctness pass |
| Lane/tail gates | N1 SVE2, VL=16 | unmeasured | n/a | unmeasured | unmeasured | n/a | 288 shared / unmeasured | Pass | Native correctness pass |
| All scalars | N2 every layout | unmeasured | n/a | unmeasured | unmeasured | n/a | See layout table | Pass | Native correctness pass |
| None | N1 AVX2/AVX-512 | unmeasured | n/a | unmeasured | unmeasured | n/a | unmeasured | Cross-compile only | Pending |

## Reproduction

The temporary root is required by Zig 0.17's cross-directory module-path rule and is covered by the repository's `.*_root.zig` ignore rule.

```bash
cd /home/mfuntowicz/workspace/zztok-rd/nfc1
tools/unicode-data/fetch.sh
cd tools/unicode-data && sha256sum -c MANIFEST.sha256 && cd ../..
cat > .nfc1_root.zig <<'EOF'
const std = @import("std");
const generator = @import("tools/nfc_gen.zig");
pub fn main(init: std.process.Init) !void { return generator.main(init); }
test { std.testing.refAllDecls(generator); }
EOF
~/.zig/latest/zig run .nfc1_root.zig -- --check
~/.zig/latest/zig test .nfc1_root.zig -target aarch64-native -mcpu baseline
~/.zig/latest/zig test .nfc1_root.zig
```

To regenerate instead of checking, use `~/.zig/latest/zig run .nfc1_root.zig` with no `--` argument. Focused suites also run directly:

```bash
~/.zig/latest/zig test src/unicode/nfc_scan.zig
~/.zig/latest/zig test src/unicode/nfc_pages.zig
~/.zig/latest/zig test src/unicode/nfc_regression.zig
~/.zig/latest/zig test .nfc1_root.zig --test-filter nfc_generator_is_reproducible
~/.zig/latest/zig test .nfc1_root.zig --test-filter nfc_ucd_unlisted_scalars
~/.zig/latest/zig test .nfc1_root.zig --test-filter nfc_safe_before_certificate
```

Reproduce the tested implementation source-set digest (the ordered paths are part of the hashed text):

```bash
sha256sum tools/nfc_gen.zig \
  src/unicode/nfc_gen.zig \
  src/unicode/nfc_attention_tables.zig \
  src/unicode/nfc_scan.zig \
  src/unicode/nfc_pages.zig \
  src/unicode/nfc_regression.zig | sha256sum
# f0b41f3b6dc3500afeb423c8e06a23e440e9d1ec3bd6dbe084fc4def7865ef84
```

Cross-compilation used these temporary export probes, calling `scan.kernelForBackend(.avx2/.avx512)` and `candidateMask` on 32/64-byte blocks:

```bash
cat > .nfc1_avx2_root.zig <<'EOF'
const scan = @import("src/unicode/nfc_scan.zig");
pub export fn nfc_test_avx2(block: [*c]const u8) u64 {
    const kernel = scan.kernelForBackend(.avx2) catch return 0;
    return kernel.candidateMask(block[0..32]).words[0];
}
EOF
cat > .nfc1_x86_root.zig <<'EOF'
const scan = @import("src/unicode/nfc_scan.zig");
pub export fn nfc_test_avx2(block: [*c]const u8) u64 {
    const kernel = scan.kernelForBackend(.avx2) catch return 0;
    return kernel.candidateMask(block[0..32]).words[0];
}
pub export fn nfc_test_avx512(block: [*c]const u8) u64 {
    const kernel = scan.kernelForBackend(.avx512) catch return 0;
    return kernel.candidateMask(block[0..64]).words[0];
}
EOF
~/.zig/latest/zig build-obj .nfc1_avx2_root.zig \
  -target x86_64-linux -mcpu=x86_64_v3 -OReleaseFast \
  -femit-bin=/tmp/zztok-nfc-avx2.o
~/.zig/latest/zig build-obj .nfc1_x86_root.zig \
  -target x86_64-linux -mcpu=x86_64_v4 -OReleaseFast \
  -femit-bin=/tmp/zztok-nfc-avx512.o
objdump -d /tmp/zztok-nfc-avx2.o
objdump -d /tmp/zztok-nfc-avx512.o
```

## Decisions

| Variant/target | Decision | Decisive evidence and fallback |
|---|---|---|
| N1 portable scalar / lookup | **experimental** | Exhaustive correctness passes; no measured benefit over R. Keep scalar classification as the safe fallback. |
| N1 NEON on A725 | **experimental** | All native gates pass and assembly is correct; no end-to-end or kernel timing. Do not enable by default yet. |
| N1 SVE2 on A725, VL=16 | **experimental** | Predicated native gates pass; no evidence it beats NEON at this VL. Keep one-choice-per-worker experimental dispatch only. |
| N1 on Cortex-X925 | **pending** | No X925 core is exposed on this host. |
| N1 AVX2 / AVX-512 | **pending** | Cross-compiled objects and expected instructions verified; native correctness and performance are unqualified. |
| N2 256-scalar starting layout | **experimental** | Exact on all scalars and official sequences; its 6,848-byte layout fits the selected-layout accounting. Full production G5 and measured page-repeat/cycles-per-candidate wins remain pending. |
| N2 64/128/512/1024 layouts | **experimental** | Correct and available for benchmarking; no timing-based selection has occurred. |
| N2 direct bitmap | **experimental control only** | Correct 139,264-byte control; not a resource-competitive default. |
| Zero-row early return / last-page cache | **pending** | Instrumented controls exist, but no measured win justifies enabling either. |

The simplest safe fallback remains the existing verified localized NFC path. No claim is made about cycles/byte, cache misses, throughput, token-ID parity on the pinned model, or the dominant end-to-end stage because those measurements were not run.
