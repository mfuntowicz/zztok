# zztok — a byte-level BPE tokenizer engine in Zig

A correctness-first, dependency-free tokenizer library and CLI for the
models measured by [huggingface/tokbench](https://github.com/huggingface/tokbench):
**Qwen3.5-4B** (Qwen2/GPT-2-style byte-level BPE), GPT-2, Llama-3,
DeepSeek-V4, BERT-base-uncased (WordPiece) and T5-base (SentencePiece
unigram). One core, one static library, a C ABI, and every id byte-verified
against the reference oracle.

## The claim, in order

1. **Conformance.** Every model, every tokbench corpus cell, verified by
   tokbench's FNV-1a id gate — 24/24 corpora for Qwen3.5-4B and 5/5 headline
   corpora for each of the other five models. 127-test suite: golden
   differentials through the engine path (30,382 records), exhaustive model
   verification (every merge, every dense entry, every byte id), adversarial
   cache batteries, zero-allocation steady state, official Unicode 17.0.0
   NormalizationTest (200,340 NFC checks), C ABI smoke.
2. **Speed vs the oracle.** 2.2–6.7× `hf-tokenizers` on every model
   (tokbench matrix, reps 1, WSL mixed-core scheduling).
3. **Standing (tokbench, 7 independent trials).** Encode **2nd of 7**
   engines (22.8 MB/s median vs tokie 58.5, tiktoken 21.0); latency **2nd**
   (p50 17.3 µs vs tokie 8.3); decode **3rd** (638 MB/s vs pipeline 878).
   We do not claim encode leadership; `docs/REPORT.md` states every gap and
   its measured cause.

All numbers were measured on an ARM host with **heterogeneous cores**
(Cortex-X925 + Cortex-A725; the same binary runs 2.7× apart pinned to each
cluster) under WSL mixed-core scheduling. Read
[docs/REPORT.md](docs/REPORT.md) before quoting any figure.

## Build

Requires Zig **0.17.1** (`~/.zig/latest/zig`).

```sh
zig build test                 # 127-test suite (protocol mode; direct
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