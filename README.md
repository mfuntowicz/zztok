# zztok

zztok is a dependency-free tokenizer library and CLI written in Zig.

One engine handles all six [tokbench](https://github.com/huggingface/tokbench) models,
with one SIMD binary per CPU architecture. Across five test corpora, its token IDs
matched Hugging Face `tokenizers` bit for bit on every model.

## Supported models

| Algorithm | Models |
|---|---|
| Byte-level BPE | Qwen3.5-4B, GPT-2, Llama-3, DeepSeek-V4 |
| WordPiece | BERT-base-uncased |
| SentencePiece unigram | T5-base |

Model-specific compilers turn `tokenizer.json` into tables for a shared engine
with a built-in worker pool and a [frozen C ABI](include/zztok.h).

## Build and test

Requires **Zig 0.17.1**.

```sh
zig build test
zig build -Doptimize=ReleaseFast  # static library + CLI
zig build run -- --help
```

The CLI supports `inspect`, `compile`, `encode`, `decode`, and `verify`.

## Encode from C

Load your `tokenizer.json` once and reuse the worker. Here, `text` is a
`const uint8_t *` and `len` is its length in bytes. Setup checks and cleanup omitted.

```c
zztok_model *model;
zztok_worker *worker;
zztok_model_from_file("tokenizer.json", &model);
zztok_worker_new(model, (zztok_worker_options){0}, &worker);

uint32_t ids[256];
size_t n = 0, need = 0;
zztok_status s = zztok_encode(worker, text, len, ids, 256, &n, &need);
```

On success, `n` is the number of IDs written. On `ZZ_ERR_SPACE_LEFT`,
allocate space for `need` IDs (not bytes) and retry with that capacity.

Encoding follows `add_special_tokens=false`: zztok recognizes added tokens
in the input but never inserts them automatically.

## SIMD at runtime

Each shared library (`.so`) contains all kernels for its architecture.
At load time, zztok checks CPU and OS support and selects the widest safe tier.

- **x86_64:** SSE2 → AVX2 → AVX-512
- **aarch64:** scalar → NEON → SVE → SVE2

For short chunks, zztok can choose narrower kernels and finish with scalar code.

## Correctness and performance

tokbench checks the full token ID sequence against the reference using FNV-1a.
The 229-test suite covers end-to-end reference comparisons, exhaustive model
checks, adversarial cache cases, Unicode 17.0.0 NFC conformance, C ABI smoke
tests, and bit-for-bit comparisons across SIMD tiers.

Across the tokbench matrix, zztok ran **2.2–6.7× as fast as `hf-tokenizers`**.
On five Hugging Face `cpu-upgrade` machines (Zen 2), zztok encoded faster than
`tokie` on all four BPE models but slower on BERT and T5.

Performance varies by machine and core. Compare medians of at least five runs.
Read [docs/REPORT.md](docs/REPORT.md) before quoting figures.

## Repository map

| Path | Contents |
|---|---|
| [`src/`](src/) | Engine, model compilers, encoders, SIMD kernels, Unicode |
| [`include/zztok.h`](include/zztok.h) | Frozen C ABI |
| [`tests/`](tests/) | ABI smoke tests and fixtures |
| [`oracle/`](oracle/) | Rust harness that generates reference fixtures |
| [`vendor/tokbench/`](vendor/tokbench/) | Pinned benchmark and Rust adapter |
| [`tools/`](tools/) | Benchmark harnesses |
| [`docs/REPORT.md`](docs/REPORT.md) | Performance and conformance results |
| [`docs/CONTRACT.md`](docs/CONTRACT.md) | Normative integration contract |
| [`docs/models/*.md`](docs/models/) | Per-model notes |

License: not yet selected.