# DEV_BOOK — zztok: a first-class CPU tokenizer engine for Qwen3.5 in Zig

> Working document for the zztok project. Everything meaningful gets recorded
> here: blockers, overcomers, approaches, architectures, dispatching, SIMD
> tricks, measurements. This file is the seed of a technical blog post.

## 0. Mission and success criteria

Build **zztok**, an exact, optimized byte-level BPE encoder/decoder for
Qwen/Qwen3.5-4B in Zig, and make it a first-class engine in
[huggingface/tokbench](https://github.com/huggingface/tokbench).

Success, in order:

1. **Conformance**: every ID zztok produces matches the tokbench oracle
   (`hf-tokenizers`, tokenizers 0.23.1) on every corpus cell. A `differ`
   mark is failure; correctness outranks every performance number.
2. **Ranking**: first place on the tokbench encode/decode/latency ranking for
   the `qwen35-4b` fixture on this machine, with the maximum verified
   coverage, measured over repeated independent runs.
3. **Evidence**: reproducible commands, pinned versions, per-corpus numbers,
   ablations, and honest reporting of what could not be measured.

The full assignment brief lives in
`/mnt/c/Users/mfuntowicz/Downloads/zig-tokenizers-qwen35-implementation-prompt.md`
(milestones M0 reproduction, M1 exact native engine, M2 CPU optimization,
M3 experiments). The library name everywhere is **zztok** — engine key,
crate, CLI, C header, image magic.

## 1. Frozen environment

| Item | Value |
|---|---|
| Date | 2026-12-12 |
| Machine | WSL2, aarch64, 20× ARM Cortex-A725, 1 thread/core, L1d 64 KiB/core, L2 512 KiB/core, L3 16 MiB, 22 GiB RAM |
| CPU features | `asimd fp asimdhp asimddp asimdrdm fcma fphp crc32 sha2 sha3 sm3 sm4 aes sha512 sve sve2 sveaes svebitperm svesha3 svesm4 i8mm bf16 ecv afp flagm flagm2 frint ilrcpc lrcpc paca pacg dcpop dcpodp sb` |
| ISA notes | ARMv9-A: NEON (ASIMD) baseline, **SVE2 available**, i8mm/bf16 dot-product available. No AVX. |
| Zig | 0.17.1 at `~/.zig/latest/zig` (binary `~/.zig/latest/zig`, stdlib `~/.zig/latest/lib`) |
| Rust | rustc/cargo 1.100.0 (`~/.cargo/bin`) |
| Python | 3.15.2, venv available, uv/uvx available |
| tokbench | `vendor/tokbench` @ `76d9f254678d52fb7bd8765b7a3af9eb4b91699e` (2026-11-18) |
| Oracle | `hf-tokenizers` engine = `tokenizers =0.23.1` (features `onig`), the REFERENCE in `driver/src/registry.rs` |
| Reviewer model | `openai-codex/gpt-6.3-astra:max` via eval roles `@advisor`/`@plan` (stateless `completion()` calls) |

Cortex-A725 specifics that shape the design: 64 KiB L1d per core means the
256 KiB dense pair-rank table will miss L1 constantly — keep hot structures
small (8 KiB boundary bitmap, packed merge arrays), and treat the dense table
as L2-resident (512 KiB L2 — it just fits, barely). SVE2 is present but of
questionable value for byte tokenization; NEON (128-bit) is the workhorse.

## 2. Model identity — Qwen/Qwen3.5-4B (verified)

Fetched from snapshot `1eef1f4e0bc57dec8f814d1e4c714c8e0065d261`:

| File | SHA-256 | Status |
|---|---|---|
| `models/qwen35-4b/tokenizer.json` | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` | ✅ matches the expected digest from the brief |
| `models/qwen35-4b/tokenizer_config.json` | `aefe82b6d1bfb01fcb2a889986fb99e4cec84ee84327116887d883d0b9e7f1e6` | recorded |

Model facts (inspected from the actual file, not assumed):

- `model.type` = BPE, `version` "1.0", `byte_fallback=false`, `fuse_unk=false`,
  `ignore_merges=false`, `dropout=null`, `unk_token=null`,
  `continuing_subword_prefix=""`, `end_of_word_suffix=""`.
- **vocab**: 248,044 entries, IDs 0..248,043 dense (no holes). All 256
  byte-level symbols present under the standard GPT-2 `byte_to_unicode`
  bijection (verified programmatically) → every byte is a valid token,
  byte-fallback never triggers on valid UTF-8.
- **merges**: 247,587, rank-ordered, each `"A B"` with byte-level-unicode
  strings (e.g. `"Ġ Ġ"`, `"i n"`). Last merges are CJK ( Japanese kana etc.).
- **pre_tokenizer**: `Sequence` of
  1. `Split` with regex (verbatim):
     `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
     behavior `Isolated`, invert false. This is the canonical GPT-2/Qwen
     grammar: contractions, letter+mark runs with optional single
     non-letter/non-digit prefix, single `\p{N}` chars, space-optional
     punctuation runs with trailing newlines, newline runs, and the two
     whitespace rules.
  2. `ByteLevel` (`add_prefix_space=false`, `trim_offsets=false`,
     `use_regex=false`) — UTF-8 bytes of each split, no prefix space.
- **normalizer**: `NFC`.
- **post_processor**: `ByteLevel` (same flags). **decoder**: `ByteLevel`
  (same flags).
- **added_tokens**: 26 entries, IDs 248,044..248,069 (sparse above vocab):
  - 14 `special=true`: `<|endoftext|>`, `<|im_start|>`, `<|im_end|>`,
    `<|object_ref_start|>`, `<|object_ref_end|>`, `<|box_start|>`,
    `<|box_end|>`, `<|quad_start|>`, `<|quad_end|>`, `<|vision_start|>`,
    `<|vision_end|>`, `<|vision_pad|>`, `<|image_pad|>`, `<|video_pad|>`.
  - 12 `special=false`: `<tool_call>`, `</tool_call>`, `<|fim_prefix|>`,
    `<|fim_middle|>`, `<|fim_suffix|>`, `<|fim_pad|>`, `<|repo_name|>`,
    `<|file_sep|>`, `<tool_response>`, `</tool_response>`, `<think>`,
    `</think>`.
  - All 26: `normalized=false`, `lstrip=false`, `rstrip=false`,
    `single_word=false`.
- Longest vocab entry: 128 bytes (all `Ġ`). Next: 114-byte dash runs.
- The brief's warning applies: this is **not** cl100k, not Qwen2/3 — the
  grammar was read from the file, and the digest pins the revision.

## 3. The tokbench contract (what "ranked first" requires)

Read from the pinned checkout (authoritative):

- `Engine` trait: `info()`, `encode(&mut self, text: &str, out: &mut Ids)`
  where `Ids = Vec<u32>`, optional `decode(&mut self, ids: &[u32], out:
  &mut String) -> Result<(), Unsupported>`, `set_threads`, `encode_batch`,
  `has_native_batch`, `set_padding`.
- `Build` trait: `build`, `build_with_cache_capacity(model, Option<usize>)`,
  `build_without_cache` (+ `_with_capacity`). The registry auto-registers
  `<name>` and `<name>-no-cache`; the no-cache row must hold **less live
  heap** than its twin or it is not an ablation (heap-verified).
- Verification: ids are FNV-1a hashed against the `hf-tokenizers` reference
  per cell; mismatch → `differ` → excluded from ranking. Decode is timed over
  the *reference's* ids and the decoded text hashed against the reference's
  decode (not the corpus).
- Policy the reference engines use (from `engines/pipeline/src/lib.rs`):
  `EncodeOptions::no_specials()` → **add_special_tokens = false**;
  `decode(ids, false)` → **special tokens included in decode output**;
  padding `Off`; threads 1 by default.
- Models: `Model { name, dir }`, `tokenizer_json()` = `dir/tokenizer.json`.
  Model dirs come from `data/models/<name>`; `--model` selects by directory
  name. `qwen35-4b` is NOT in the Makefile's `BENCH_MODELS`
  (`gpt2 llama-3 deepseek-v4 bert-base-uncased t5-base`) — we stage and
  register it ourselves.
- Corpora: `huggingface/tokbench-corpora`, public fixtures
  `data/fixtures/<name>.txt`, pin `CORPORA_REVISION`. The driver chunks text
  (`chunk(text, CHUNK_BYTES, MAX_CHUNKS)`), timed slices disjoint, warmup on
  separate text.
- Families: `encode`, `decode`, `latency`, `recurrence`, `scaling`, `memory`,
  `crate-size`. Ranking uses median MB/s over verified cells; cross-engine
  medians use only cells every compared engine ran and verified.
- Fairness rules we must honor: load is not encode (build before the clock);
  no timed pass re-encodes seen text; ordinary public API only — no private
  fast entry points; conversions the public path forces stay in the number.

## 4. Architecture — zztok

```
zztok/
  build.zig build.zig.zon        # Zig 0.17 build
  include/zztok.h                # frozen C ABI (v1)
  docs/CONTRACT.md               # frozen internal contract: image format,
                                 #   module interfaces, semantics spec
  src/
    root.zig                     # public Zig API surface
    main.zig                     # CLI: inspect/compile/encode/decode/verify
    compiler/                    # tokenizer.json -> Model + image (de)serialize
      json.zig compile.zig image.zig index.zig
    model/
      model.zig                  # immutable shared state
      worker.zig                 # scratch + pretoken cache, one call at a time
    unicode/
      nfc_tables.zig             # GENERATED, committed (tools/gen_unicode.zig)
      nfc.zig                    # NFD + NFC (UAX #15)
      cat_tables.zig             # GENERATED category ranges for the scanner
    encode/
      scanner.zig                # GPT-2 split grammar as a specialized scanner
      added.zig                  # added-token matcher
      bpe.zig                    # scalar exact BPE kernel
      encode.zig                 # pipeline orchestration
    decode/decode.zig            # ids -> bytes
    simd/ascii.zig               # M2: NEON block classifier
    abi.zig                      # C ABI exports over the Zig API
  tests/                         # unit + differential (golden fixtures)
  tools/
    gen_unicode.zig              # UCD data -> Zig tables (pinned Unicode ver)
    fetch_model.zig              # digest-verified fetch/offline check
    bench                        # tokbench wrapper: prepare/verify/run/report
  oracle/                        # fixture generator (Rust tokenizers 0.23.1)
    fixtures-rs/                 # standalone cargo project, NOT in tokbench ws
  fixtures/                      # fetched corpora (gitignored except golden)
  bench/tokbench/                # Rust adapter crate + apply script (our repo)
    engines-zztok/               # tokbench-zztok crate (build.rs + lib.rs)
    apply.zig                    # patches a clean pinned tokbench checkout
  models/qwen35-4b/              # fetched assets (gitignored, digest-pinned)
  vendor/tokbench/               # pinned clone (gitignored; tools/bench recreates)
```

Design rules (TigerStyle-derived, see docs/CONTRACT.md §Style):

- **Model** immutable after construction; shareable across workers; no locks
  on the encode path. **Worker** owns scratch + cache; one call at a time.
- **Zero allocator calls in steady-state encode/decode** given reserved
  capacity; asserted with an instrumented allocator in tests.
- Exactness gates every shortcut: scalar path is the differential target;
  every optimization has force-on/force-off paths and equivalence tests.
- Fail closed: unsupported grammar/config → explicit error, never a silent
  wrong answer. Short buffers → structured error + required capacity, never
  truncated success.

### The encode pipeline (semantics contract)

For `add_special_tokens=false` (tokbench policy):

1. Recognize added tokens in the raw text (matching order/overlap rules per
   oracle probes — `docs/oracle-semantics.md` is authoritative once written).
2. NFC-normalize the remaining text (added-token content is `normalized=false`).
3. Split with the GPT-2 grammar scanner (§2 regex, exact alternation priority).
4. ByteLevel: UTF-8 bytes of each split, no prefix space.
5. BPE each pre-token's bytes: start from the 256 byte tokens, repeatedly
   merge the lowest-rank adjacent pair until no pair is mergeable.
6. Emit IDs in order, splicing recognized added tokens at their positions.

Decode: id → vocab string (byte-level unicode) → inverse byte map → bytes;
special tokens included (`skip=false`), matching the reference.

### Performance design (M2, after correctness)

- Pre-token cache (bounded, direct-mapped, worker-local, exact verify) —
  the single biggest lever on both fresh documents (common words repeat
  within them) and the recurrence sweep. `zztok-no-cache` variant required.
- BPE kernel: dense 256×256 u32 rank table for first-round byte pairs
  (256 KiB, L2-resident), 8 KiB boundary bitmap (negative ⇒ not mergeable),
  open-addressing hash for multi-byte piece pairs, linked-list pieces over a
  contiguous byte buffer.
- ASCII fast path: NEON block classification into bit masks (letter/digit/
  space/punct/non-ASCII), boundary derivation with boolean ops + bit scans.
- Safe cuts, independent merges, SVE2 experiments: M3, keep only proven wins.

## 5. Dispatch plan (phase 1)

Contracts frozen first (docs/CONTRACT.md, include/zztok.h, build.zig), then
six parallel tracks, integration owned by the orchestrator:

| Track | Scope | Files |
|---|---|---|
| T1 oracle+fixtures | Rust tokenizers 0.23.1 fixture generator, semantics probes, corpora fetch | `oracle/`, `fixtures/`, `docs/oracle-semantics.md` |
| T2 unicode tables | UCD-pinned NFC + category tables, NFC/NFD algorithms | `tools/gen_unicode.zig`, `src/unicode/` |
| T3 compiler+image | JSON parse → Model, image format, runtime indexes | `src/compiler/`, `src/model/image.zig`, `src/model/index.zig` |
| T4 encode kernel | scanner, added tokens, BPE, orchestration, worker | `src/encode/`, `src/model/worker.zig` |
| T5 decode+ABI+CLI | decode, C ABI exports, CLI | `src/decode/`, `src/abi.zig`, `src/main.zig` |
| T6 tokbench adapter | Rust crate, build glue, apply script, tools/bench | `bench/tokbench/`, `tools/bench` |

Review checkpoints with `openai-codex/gpt-6.3-astra` (via `@advisor`):
after the scalar engine is differential-green, after each major optimization,
and before final ranking claims.

## 6. Running log

### 2026-12-12 — P0 ingest
- Verified model digest against the brief before anything else. Match.
- Cloned tokbench at 76d9f25; read README, DECISIONS.md, core contract,
  pipeline adapter, registry, Makefile, driver features. Key findings:
  oracle is tokenizers 0.23.1 with `onig`; policy is no-specials encode and
  specials-included decode; engines register twice (plain + `-no-cache`);
  cache ablations are heap-verified; `qwen35-4b` must be staged+registered.
- Inspected tokenizer.json fully (§2 above). The grammar is the canonical
  GPT-2 split regex — well-understood, but the `(?i:...)` contraction group,
  the single-char `\p{N}` alternative, and the `\s+(?!\S)` lookahead all need
  exact treatment; a naive "split on regex" port would be a bug farm.
- Hardware read: Cortex-A725 ×20, SVE2/i8mm present. The 256 KiB dense rank
  table vs 64 KiB L1d is the first locality question to measure.
- Review model resolved: `openai-codex/gpt-6.3-astra:max` is wired as the
  `advisor`/`plan` roles; reachable via stateless `completion(model="@advisor")`.
- Blocker (minor): the brief's working name `ztok` is overridden — the user
  fixed the name as **zztok**; every artifact uses zztok.

### 2026-12-12 — contract freeze + dispatch
- Wrote include/zztok.h (ABI v1), docs/CONTRACT.md (image format, module
  interfaces, semantics spec + probe list), minimal build.zig skeleton,
  git init + baseline commit.
- Dispatched T1..T6 in parallel (edit-only subagents; orchestrator verifies
  and integrates per phase rules).
- Dispatch detail: six `task` subagents (Kimi-K3.1-Pro:max), one message,
  shared context carrying the mission + the frozen-contract reading list +
  the Zig 0.17 API pitfall list. Only T1 (oracle) and T2 (unicode tables)
  may run data-generation commands (their deliverables ARE generated data);
  everyone else is strictly edit-only. Orchestrator owns root.zig wiring,
  build.zig, DEV_BOOK.md, docs/qwen35.md, and every gate.
- Coordination rule given to tracks: relative imports only (no package
  name), frozen signatures implemented verbatim with concerns reported,
  never reinterpret the contract unilaterally.

### 2026-12-12 — P1 model inspection closed
- Full jq verification of the merge structure beyond the obvious:
  **0 duplicate merge pairs** (no rank ties possible), **0 merge results
  missing from vocab** (the `(left_id, right_id, result_id)` triple
  representation is exact), **0 merges with ≠2 space-separated parts**
  (space-split is unambiguous: no byte-level char is U+0020 — space maps
  to `Ġ`), **0 merge sides outside vocab**. This de-risks the compiler:
  the BPE pair space is fully captured by the rank table.
- Wrote docs/qwen35.md (inspection report per the brief's §1.1 checklist:
  pipeline order, grammar notes, BPE facts, added-token inventory,
  raw-JSON-vs-oracle-vs-wrapper differences, Unicode pinning policy,
  ASCII NFC-bypass safety analysis) + models/qwen35-4b/MANIFEST.json +
  MANIFEST.sha256 (offline verification).
- Key design consequence recorded: `byte_fallback=false` + complete 256
  byte symbols ⇒ every byte is a token; the kernel never needs an unk path
  on valid UTF-8 input.

## 7. Blockers and overcomers

| # | Blocker | Overcame by | Status |
|---|---|---|---|
| 1 | Brief names the engine `ztok`; user mandates `zztok` | Name fixed in all contracts before any code | overcome |
| 2 | Review model name not directly resolvable in eval | Found it wired as `modelRoles.advisor/plan`; use `@advisor` | overcome |
| 3 | `qwen35-4b` absent from tokbench's BENCH_MODELS | Stage fixture + register via apply script (T6) | open |
| 4 | Added-token pipeline order (special vs non-special, NFC timing) unknown a priori | Oracle probes (T1) settle it empirically; differential tests gate | open |
| 5 | Unicode version alignment: tokenizers 0.23.1's `unicode-normalization` vs Python 3.15 unicodedata | Pin UCD data to the crate's Unicode version; cross-check vs oracle | open |

## 8. Performance journal

(filled from P5 onward — per-corpus MB/s, ablations, reviews)

## 9. Blog-post outline (seed)

1. Why a Zig tokenizer: no GC pauses, no runtime, comptime kernels, C ABI.
2. Freezing the experiment: digest-pinned model, oracle-first correctness.
3. The grammar is the product: compiling a regex into a scanner.
4. NFC without the baggage: pinned UCD tables, UAX #15 in ~500 lines.
5. BPE on a 64 KiB L1: table sizes that fit the cache hierarchy.
6. Dispatching six agents against one frozen contract.
7. What tokbench's fairness rules forced us to disclose.
8. Numbers, ablations, and the honest misses.