# Stage 02 baseline freeze (B)

## Entry state

- Revision: `main` @ `11e76ff` (final NFC report corrections; tree clean at dispatch)
- Toolchain: Zig 0.17.1 (`~/.zig/latest/zig`), per `docs/CONTRACT.md` §1
- Model fixture: `models/qwen35-4b/tokenizer.json`, SHA-256
  `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`
- Host: A725 aarch64 (SVE2), WSL2, 20 cores — reported separately per spec;
  the spec's primary cell (GB10 Cortex-X925) is NOT available on this machine.
- Conformance: `zig build test` at entry **PASSED** (GATE_EXIT=0,
  /tmp/stage02-baseline-gate.log). B is green before any Stage 02 change.

## Stage 01 handoff: ABSENT

No Stage 01 artifact exists in this checkout:

- no `docs/p1-p4-results.md`
- no P2 perfect-hash builder, no P3 pair-map replacement, no P4a short-piece
  dictionary in `src/` (verified by grep: only `src/wordpiece/reverse_ac.zig`
  matches dictionary-adjacent terms, and that is the added-token Aho-Corasick)
- no machine-readable handoff manifest

Per the Stage 02 spec §1: "If the handoff is absent, re-establish baseline
parity on the target and keep unqualified optional features off."

## P4b decision: BLOCKED (P4 stays disabled)

P4b integrates a *qualified* P4a candidate. No candidate exists. Therefore:

- P4 remains disabled; configuration D coincides with B.
- P5 and P6 proceed on the P4-disabled configuration (spec: "A disabled or
  rejected P4 remains a valid configuration for P5 and P6").
- The dictionary-probe kernel is NOT a P5 candidate (no dictionary exists).
- Production fallback (existing exact piece encoder) is the only piece path.

## Variant matrix

| Variant | Definition | Status at entry |
|---|---|---|
| R0 | Original production build before Stage 01 | not preserved as a binary; `11e76ff` is the cumulative reference |
| B | Production default at entry to Stage 02 | `11e76ff`, all Stage 01/02 features off |
| D | B with P4 forced off | identical to B (P4 absent) |
| I | P4b integrated + original kernel selection | not applicable (P4 blocked) |
| K | P5 kernel selection, fixed model+dict config | Wave 2 target |
| J | Selected encoder loaded via JSON | existing `zztok compile`/run path |
| M | Same encoder from validated P6 image | existing `src/model/image.zig` path |

Controls that coincide with B: D == B (P4 blocked); I is not applicable.

## Measurement host note

Performance gates that require the GB10 X925 primary cell cannot pass on this
machine ("An unavailable target cannot pass a gate"). Local A725 measurements
are reported as the secondary host; x64 (HF cpu-upgrade, Zen2/AVX2) is
available on request. Correctness/parity gates are host-independent and run
locally.
