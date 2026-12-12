# zztok — a byte-level BPE tokenizer engine in Zig

A correctness-first, dependency-free tokenizer library and CLI for the
models measured by [huggingface/tokbench](https://github.com/huggingface/tokbench):
**Qwen3.5-4B** (Qwen2/GPT-2-style byte-level BPE), GPT-2, Llama-3,
DeepSeek-V4, BERT-base-uncased (WordPiece) and T5-base (SentencePiece
unigram). One core, one static library, a C ABI, and every id byte-verified
against the reference oracle.

## The claim, in order

1. **Conformance — 49/49 tested model–corpus cells verified.** Every model,
   every tokbench corpus cell, verified by tokbench's FNV-1a id gate —
   24/24 corpora for Qwen3.5-4B and 5/5 headline corpora for each of the
   other five models. 131-test suite: golden
   differentials through the engine path (30,382 records), exhaustive model
   verification (every merge, every dense entry, every byte id), adversarial
   cache batteries, zero-allocation steady state, official Unicode 17.0.0
   NormalizationTest (200,340 NFC checks), C ABI smoke.
2. **Speed vs the oracle.** 2.2–6.7× `hf-tokenizers` on every model
   (tokbench matrix, reps 1, WSL mixed-core scheduling).
3. **Standing (tokbench, WSL mixed-core scheduling).** Encode: substantial
   gap to tokie (59.2 MB/s median), **competitive with tiktoken** (21.6;
   the zztok-vs-tiktoken ordering is within trial noise — we do not claim
   it). Latency: second-lowest reported p50 (17.3 µs) and p99 (50.1 µs) —
   point estimates. Decode: 638 MB/s, within ~2% of tokie (649); pipeline
   leads (878). We do not claim encode leadership; `docs/REPORT.md` states
   every gap, its measured cause, and the review-pass wording discipline.

All numbers were measured on an ARM host with **heterogeneous cores**
(Cortex-X925 + Cortex-A725) under WSL mixed-core scheduling; an
exploratory affinity-constrained comparison showed a 2.74× difference
between two pinned runs (hedged in REPORT §5 — guest affinity is not a
verified physical-core mapping). Read [docs/REPORT.md](docs/REPORT.md)
before quoting any figure.

## Build

Requires Zig **0.17.1** (`~/.zig/latest/zig`).

```sh
zig build test                 # 131-test suite (protocol mode; direct
                               #   `zig test` also supported — see REPORT §7)
zig build -Doptimize=ReleaseFast   # lib/zztok + CLI
zig build run -- --help        # CLI: inspect / compile / encode / decode / verify
```

## Use

C API (frozen v1): [`include/zztok.h`](include/zztok.h) — model load,
worker creation, encode/decode, per-worker scratch, explicit error taxonomy.
Zig: `@import("zztok")` via the root module (`src/root.zig`).

```c
zztok_model *m;
zztok_status s = zztok_model_from_file("models/qwen35-4b/tokenizer.json", &m);
zztok_worker *w;
s = zztok_worker_new(m, (zztok_worker_options){0}, &w);

uint32_t ids[4096]; size_t n = 0, need = 0;
s = zztok_encode(w, (const uint8_t *)text, len, ids, 4096, &n, &need);
// ZZ_ERR_SPACE_LEFT -> need tells you the capacity to allocate; retry.
// Semantics: add_special_tokens=false; added tokens recognized, never auto-inserted.
```

## Repository map

| path | what |
|---|---|
| `src/` | engine: compiler (tokenizer.json → immutable tables), encode (scanner/BPE/cache), decode, unigram/wordpiece, NFC, model registry |
| `include/zztok.h` | frozen C ABI |
| `tests/` | golden, differential, property, adversarial, ABI, Unicode conformance |
| `tools/` | bench harnesses (pipeline, unigram, aggregation) |
| `vendor/tokbench/` | pinned tokbench + the `engines/zztok` Rust adapter |
| `bench/` | every measurement JSON cited by the report |
| `docs/REPORT.md` | performance + conformance report (the publishable one) |
| `docs/CONTRACT.md` | frozen integration contract (normative) |
| `DEV_BOOK.md` | the working journal: blockers, approaches, dispatch, SIMD, ablations |

## Reproduce

```sh
# engine + adapter
zig build -Doptimize=ReleaseFast
cd vendor/tokbench && cargo build --release -p tokbench --features rust-engines,zztok

# one tokbench cell (model × family × engines × corpora) — see REPORT §9
# for the full command set, fixtures, and the verify gate
```

License: not yet selected for zztok code (open item); competitor engines
keep their own licenses under `vendor/`.