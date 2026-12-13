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
| Machine | WSL2 guest on a HETEROGENEOUS aarch64 host: 10× Arm Cortex-X925 P-cores + 10× Cortex-A725 E-cores (host-class, user-confirmed; part numbers X925=0xD85, A725=0xD87 per Linux cputype.h). The guest sees 20 uniform vCPUs all identified as A725 (0xD87, flattened Hyper-V CPUID), 1 thread/core, L1d 64 KiB/core, L2 512 KiB/core, L3 16 MiB, 22 GiB RAM. Guest vCPU affinity is NOT a verified physical-core-class mapping: per-vCPU probe spread 44.8-69.5 MB/s (1.55x) with fast set {1,4,6,8,13,19}, but ABBA-balanced placement trials gave zztok/tokie ratios 0.70-0.89 across nominally identical placements. Every tokbench number below is a WSL mixed-core scheduling sample; engine-vs-engine comparisons within one run are fair (identical conditions), absolute values and gate ratios carry a P/E placement-roulette caveat. True performance-core numbers require native host runs or host-level P-core pinning. |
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
| 5 | Unicode version alignment: tokenizers 0.23.1's `unicode-normalization` vs Python 3.15 unicodedata | Pin UCD data to the crate's Unicode version; cross-check vs oracle | **overcome — see below** |
| 6 | The oracle is a Unicode version patchwork: NFC tables on 17.0.0, regex character classes on 16.0.0 | Verified both from the exact crate sources in the cargo registry; sent a correction to the unicode track mid-flight; zztok mirrors both pins exactly | overcome |

### The Unicode patchwork (verified 2026-12-12)

The oracle does not speak one Unicode version:

- `unicode-normalization 0.1.25` (tokenizers' NFC normalizer) declares
  `UNICODE_VERSION = (17, 0, 0)` in its generated `tables.rs`. The crate's
  source comment mentioning "Unicode 9.0.0" refers only to the Conjoining
  Jamo constants, which never changed — a trap that nearly pinned our NFC
  tables eight Unicode generations too low. Caught by reading the compiled
  crate source in `~/.cargo/registry/src/`, not the docs.
- The Split pre-tokenizer regex runs on **Oniguruma** (tokenizers built with
  the `onig` feature; `onig 6.5.3` → `onig_sys-69.9.3` → Oniguruma 6.9.x),
  whose README records "Update Unicode version 16.0" as its newest table
  refresh. So `\p{L}`, `\p{M}`, `\p{N}`, `\s` in the grammar are Unicode
  **16.0** classes.
- Consequence for zztok: NFC tables from UCD 17.0.0, scanner category tables
  from UCD 16.0.0 — two downloads, two versions, both pinned by SHA-256 in
  the generator header. Characters added in 17.0 normalize per the oracle
  but classify per 16.0 rules (not letters) — the differential corpus tests
  are the final arbiter for such edges.

## 8. Performance journal

### 2026-12-12 — Baseline competitor run (tokbench driver built, qwen35-4b staged)

Command (from `vendor/tokbench`, corpora from the pinned T1 fetch):

```sh
cargo build --locked --release -p tokbench --features rust-engines   # 1m58s
./target/release/tokbench measure encode --model qwen35-4b \
  --engine hf-tokenizers --engine pipeline --engine kitoken --engine fastokens \
  --engine tokie --engine tiktoken --engine rust-gems-bpe --engine wordchipper \
  --corpus english --corpus chinese --corpus japanese --corpus agentic-swe --corpus math-latex \
  --corpora /home/mfuntowicz/workspace/zztok/fixtures --reps 3 \
  --out bench/baseline_encode_qwen35.json
```

Aggregate medians (3 reps, 1 MB disjoint chunks, warm):

| engine | verified cells | MB/s | ns/B | tokens/cell vs oracle |
|---|---|---:|---:|---|
| hf-tokenizers (oracle) | 5/5 | 5.2 | 199 | exact |
| pipeline (tk-encode v1) | **0/5** | (1455 garbage) | — | **empty ids everywhere** |
| kitoken | 4/5 (chinese differ) | 14.3 | 67 | chinese −2 tokens |
| fastokens | 5/5 | 8.8 | 108 | exact |
| tokie | 3/5 (agentic-swe +7, chinese −2) | 38.2 | 25 | differs on 2 cells |
| tiktoken | unsupported | — | — | needs derived `ranks.tiktoken` |
| rust-gems-bpe | unsupported | — | — | `bpe` alone has no pre-tokenizer |
| wordchipper | unsupported | — | — | needs derived `ranks.tiktoken` |

**The pipeline failure, diagnosed to the root cause** (coverage-table
evidence, per the brief's "show the concrete failure" rule):

- Symptom: engine builds, every non-empty encode returns zero ids, marked
  `differ`/`id mismatch`, never ranked. Empty input encodes fine.
- Root cause (direct experiment, `/tmp/diag-tkv1`, same git rev + feature
  set as the engine): `encode_into` fails with
  `"this Split pattern needs a system-regex backend; enable the fancy-regex
  feature"`. Qwen's grammar contains `(?!\S)` (negative lookahead), which
  tk-encode v1's built-in regex subset cannot compile; tokbench builds the
  pipeline engine WITHOUT `fancy-regex`. gpt2/llama-3 patterns have no
  lookahead, so the engine works on the default models and fails only here.
- Decision: we do NOT patch tokbench's engine features — upstream's pinned
  configuration is the competitor's "recommended public path", and editing
  it would be an unrelated change to tokbench. The failure goes in the
  coverage table with version, message and repro command. (One-line option
  noted for a future run: add `fancy-regex` to the pipeline engine's
  features and re-baseline.)
- Same experiment yielded a decode fact: v1's byte-level decode concatenates
  raw token bytes then `String::from_utf8_lossy` (id 100 = byte 0x80 →
  U+FFFD). zztok's Zig decode stays raw passthrough; the Rust adapter does
  the lossy conversion to match the reference hash.

### 2026-12-12 — Corpus forensics (T1 fetch verified independently)

- `sha256sum -c fixtures/MANIFEST.sha256`: all 23 corpora OK. Pinned
  `CORPORA_REVISION bafa2fb4795b3bff1ae0c883c9abcb016fdc5964`.
- **Python 3.15's unicodedata is Unicode 17.0.0** — the same version the
  `unicode-normalization 0.1.25` crate declares. The NFC test-vector source
  is therefore version-aligned with the oracle's normalizer (the scanner
  category tables still pin 16.0 for Oniguruma; differential corpus tests
  remain the arbiter for 16-vs-17 category edges).
- **NFC cleanliness per corpus: 22/23 clean; `math-latex` is NOT.** One
  net character changes, with alignment-shift artifacts making a naive
  diff look huge. Consequences: (a) the NFC quick-check → full-path design
  is load-bearing, not an optimization — math-latex exercises the real
  composition path on every run; (b) math-latex is a high-value
  differential corpus for the NFC tables; (c) an "ASCII-only bypass" would
  have been silently wrong here — the brief's bypass-safety question
  answered empirically: do not bypass on corpus evidence alone.

**The ranking bar.** Cross-engine medians use only cells every compared
engine verified. On the five corpora above the fastest *verified* engines
are tokie (~38 MB/s, but only on 3/5 cells), kitoken (14.3, 4/5) and
fastokens (8.8, 5/5). zztok's target: verify on **every** cell (the oracle
match is the whole game) and beat tokie's 38 MB/s where tokie verifies —
with headroom, because the fresh-input design goal is multiples of that,
not percent. Hardware caveat: this baseline ran while six implementation
agents were active on the same 20-core box; final ranking runs will be
quiet-machine, ≥5 interleaved trials.

### Final ranking protocol (P7, operational)

Per the brief §6.2 and tokbench's fairness rules:

1. Quiet machine: no agents/builds running; note anything unavoidable.
2. ≥5 independent process-level trials per headline claim; rotate engine
   order between trials; report median + spread, not a single run.
3. Corpora: all 23 public fixtures for the coverage matrix; the headline
   encode/decode/latency numbers on english, chinese, japanese,
   agentic-swe, math-latex, added-special-dense, chat-chatml minimum.
4. `--reps 5` within runs (driver default); latency samples ≥10,000 for p99.
5. Compare against the fastest VERIFIED competitor per cell
   (baseline: tokie where it verifies, kitoken/fastokens elsewhere);
   compute speedup = baseline_time / zztok_time on equal work; publish
   numerator and denominator of every coverage fraction.
6. Cache ablation: `zztok-no-cache` row must hold strictly less live heap
   (the driver's heap check) AND show the throughput delta; report both.
7. Regressions vs the previous zztok build: investigate sustained >5% major-
   corpus or >10% p99 losses before enabling a new default.
8. Decode: reference ids fed to every engine, decoded bytes hashed against
   the reference decode; lossy-UTF-8 conversion in the adapter (verified
   v1 behavior; T1 probe confirms 0.23.1).

### Zig 0.17 multiline-string semantics (verified by experiment)

The adapter track generated a Makefile patch whose recipe lines needed real
TABs and literal `\n` for `printf`. Byte-level inspection (`cat -A`) plus a
compile-and-hexdump test on the exact toolchain showed:

- Zig 0.17 multiline strings strip the leading `\\` line prefix and join
  lines with real newlines, but **backslash sequences inside the content are
  NOT escape-processed**: `\n` stays `5c 6e` (literal backslash + n), `\t`
  stays `5c 74`. (Older Zig processed them; this is a version trap.)
- Consequence: the generated Makefile is correct as written — TAB indentation
  is real, `printf '%s\n'` keeps its literal `\n` for the shell.
- Integration risk noted for every track that writes Zig test expectations
  inside multiline strings: any `\n` they intended as a newline must be a
  real line break, not an escape. The test gate will catch mismatches.

### Zig 0.17 build-system traps hit during integration (all verified)

The skeleton build failed three times before green; each failure is a 0.17
rename the skills' pitfall table did not fully cover:

1. `build.zig.zon`: `.name` is now an **enum literal** (`.name = .zztok`,
   unquoted) — a string yields "expected enum literal" — and a top-level
   `.fingerprint` is REQUIRED (the toolchain suggests a value when missing).
2. `b.addStaticLibrary` is gone → `b.addLibrary(.{ .linkage = .static })`
   (static is the default linkage).
3. `b.args` is gone → `run.addPassthruArgs()` on the run step (the skills
   did list this one; it bit anyway because the skeleton predated the check).

With those fixed, `zig build lib` emits `zig-out/lib/libzztok.a` (what the
Rust adapter's build.rs links) and `zig build test` runs green on the
skeleton. Lesson for the blog: pin the toolchain, read the installed
`std.Build.zig` instead of trusting memory — 0.17 renamed more than the
release notes advertise.

### 2026-12-12 — USER RESCOPE: support every tokbench model

User instruction mid-flight: "you should support all the models included in
tokbench." The matrix is `gpt2 llama-3 deepseek-v4 bert-base-uncased
t5-base` (Makefile BENCH_MODELS) plus our staged `qwen35-4b`. Fetched via
the canonical `make models` (dataset `hf-internal-testing/tokenizers-test-data`
@ `d6602dc1b50ec5ebf37c4ba0787d5e166c538222`) and inspected:

| model | family | normalizer | pre-tokenizer | postproc | decoder | added |
|---|---|---|---|---|---|---|
| qwen35-4b | BPE byte-level | NFC | Split(GPT-2 grammar) + ByteLevel | ByteLevel | ByteLevel | 26 |
| gpt2 | BPE byte-level | none | **ByteLevel ONLY — no Split!** | ByteLevel | ByteLevel | 1 |
| llama-3 | BPE byte-level | none | Split(`\p{N}{1,3}` grammar) + ByteLevel | Sequence[ByteLevel(prefix-space=true, use_regex=true), TemplateProcessing] | ByteLevel | 256 |
| deepseek-v4 | BPE byte-level | Sequence(**empty**) | **Split ×3 sequential** + ByteLevel | ByteLevel | ByteLevel | 1283 |
| bert-base-uncased | **WordPiece** | BertNormalizer | (BertPreTokenizer — type pending inspection) | TemplateProcessing | WordPiece | 5 |
| t5-base | **Unigram** | **Precompiled** (chars-map blob) | WhitespaceSplit + Metaspace | TemplateProcessing | **Metaspace** | 103 |

Surprises that justify the inspection tracks before any implementation:

- gpt2's fixture has NO regex Split — ByteLevel pretokenizer only. The
  oracle's true splitting behavior must be probed, not assumed.
- deepseek-v4's added tokens start at **id 0** and its three Split regexes
  contain LITERAL newline characters inside the patterns; its normalizer is
  an empty Sequence (identity).
- llama-3's post-processor ByteLevel has `add_prefix_space=true` and
  `use_regex=true` — a post-processor, not a pre-tokenizer, with different
  flags from the pre-tokenizer ByteLevel.
- t5-base needs a precompiled chars-map parser + Unigram (Viterbi) +
  Metaspace decoder — a different algorithm class entirely.
- bert needs WordPiece (`##` continuation, max_input_chars_per_word) +
  BertNormalizer + BertPreTokenizer.

Side effect of `make models`: `make_artifacts.py` derived
`ranks.tiktoken` + `pattern.txt` for qwen35-4b too — the tiktoken and
wordchipper engines may now run our fixture, changing the competitive
baseline (re-status run queued).

Dispatch: two parallel inspection tracks (M1: gpt2/llama-3/deepseek-v4 —
BPE family; M2: bert/t5 — WordPiece/Unigram family) produce per-model
pipeline docs, oracle probes, and golden fixtures BEFORE implementation
tracks extend the compiler/scanner/decoder. qwen35-4b (the primary target)
continues on its original critical path — the rescope is additive, and the
byte-level BPE core built for it is reused by all four BPE models.

### 2026-12-12 — Integration gate: the differential test passes

All six tracks landed; wiring root.zig and running the full suite produced
**41 tests** with two real findings, both in test ground truth rather than
implementation:

1. `pair_rank.rank(77, 72)` — the compiler test assumed the pair ("n","i")
   was not a merge. It IS: merge 7249 (jq-verified). The index was right;
   the assumption was wrong. Replaced with the verified positive (7249) and
   a jq-verified absent pair (248043, 248043).
2. `dense_pair_rank.ranks[220*256+220]` — the test indexed the dense table
   by VOCAB ID; the contract (and the implementation, and the BPE kernel)
   index by BYTE VALUE. Merge 0 "Ġ Ġ" is byte 32+32 whose ids are 220,220.
   Wrong axis in the test; fixed to (32,32) and (105,110).

The signal that matters: **`golden JSONL fixtures match encode ids and count
exactly` passed on the first full run** — the whole pipeline (streaming JSON
compile → per-gap NFC → backtracking-correct scanner → added-token matcher →
dense/hash/bitmap BPE kernel) reproduces the oracle's ids on all 6,433
golden cases including the 168 corpus-sample records. The zero-allocation
gate, cache-equivalence gate, capacity-reporting gates, NFC vector gates
(Python unicodedata 17.0.0-aligned), and ABI validation gates all pass too.

Process note for the blog: the two failures are the *expected* failure mode
of six independent agents against a frozen contract — each wrote plausible
ground truth from memory; the differential gate and jq cross-checks are what
turn plausible into verified.

### 2026-12-12 — zztok runs in tokbench: first verified cell

`tools/bench prepare` → apply.zig patched the pinned checkout (workspace
member, driver feature, registry line, cache-capacity routing, Makefile
staging rule with double sha256) → cargo linked the engine → smoke run:

```
model      MB/s    ns/B  tokens  vs hf-tokenizers
qwen35-4b   9.2  103.79  235836   ×2.17        verified: true
```

235,836 tokens — exact oracle count on english; ids hash matches
(`f5dbd41534997ad5`). This is the SCALAR path, no NEON yet, on a machine
that still had the review eval running. Full 23-corpus verify queued.

Two linker lessons for the blog:

1. **Zig 0.17 static archives are not PIC on aarch64-linux** — ~58k
   `R_AARCH64_ABS64` relocations; ld.bfd rejects them in a Rust PIE with
   "read-only segment has dynamic relocations". Reproduced with a minimal
   Rust binary; the C smoke test tolerated the same archive (cc's PIE
   handling differs), which nearly masked the diagnosis. Fix: build a
   **shared** library (PIC by construction) and link `dylib=zztok`.
2. **`cargo:rustc-link-arg` from a dependency crate's build script does not
   propagate** into the consumer binary's rpath — the driver still failed
   `--help` with "libzztok.so: cannot open shared object file". Fix:
   `tools/bench` exports `LD_LIBRARY_PATH` globally (every invocation,
   including the help probe).

Also fixed en route: apply.zig could not express Makefile recipe TABs —
Zig 0.17 multiline strings reject raw TAB bytes and do not process `\t`
escapes, so the recipe lines are built from ordinary string literals (where
`\t` and `\\n` ARE processed) joined at runtime.

### 2026-12-12 — Conformance complete; decode and latency measured

- **Encode conformance: 24/24 corpora verified** (every id equal to the
  oracle; `tools/bench verify` → "verified 24 zztok cell(s)"). Scalar path:
  9.5 MB/s median, ×1.91 vs hf-tokenizers.
- **Decode: verified 2/2, 525.3 MB/s = ×15.3 vs the oracle** (34.4 MB/s).
  Decode is concatenation + the adapter's lossy UTF-8 conversion (the v1
  behavior the probes pinned); the oracle's decode is slow because it
  rebuilds token strings per call.
- **Latency (english, 1000 samples): zztok p50 41.5 µs / p99 174.3 µs vs
  oracle p50 93.5 µs / p99 339.4 µs** — ×2.3 / ×1.9, "ok" on both.
- Cache mystery (open, track-owned): CLI A/B on english 5.2 MB shows the
  pretoken cache buying nothing (0.874 s vs 0.860 s wall incl. load).
  Either hits are ~0 (bug/admission problem) or BPE misses are already
  cheap enough that hashing cancels the win. The worker/cache track is
  measuring hit rates to settle it.
- No PMU counters on WSL2 (perf gives timing only) → optimization tracks
  build their own stage/counter harnesses (tools/bench_bpe.zig,
  tools/bench_cache.zig) with median-of-≥5 protocol.

### 2026-12-12 — External review (gpt-6.3-astra): one P0, one P1, many sharpeners

The design review of the implemented engine came back with a priority table.
Substance, and what we did with each:

**P0 — the NFC quick-check predicate as written in the contract was unsound.**
"no decomposable cp AND no nonzero ccc ⇒ identity" misses algorithmic
composition: U+1100 U+1161 (Hangul L+V jamo) has no decompositions and zero
CCCs yet composes to U+AC00; Bengali U+09C7 U+09BE → U+09CB is a class-zero
composition pair. The IMPLEMENTATION had already gone beyond the contract
(its quick check also rejects Hangul syllables and adjacent compose-pair
hits), but soundness-vs-the-official-NFC_Quick_Check-property was unproven.
Action: a fix-up track (VerifyUnicodeNfc) now gates the module on the
official Unicode 17.0.0 NormalizationTest.txt + DerivedNormalizationProps
NFC_QC comparison + the reviewer's 8-row audit table (composition blocking,
equal-CCC stability, CGJ blocking, exclusions, recursive decomposition).
Blog note: the review was against the CONTRACT TEXT, the implementation had
outrun it — and we still verify against the official property rather than
trusting the delta. That is the process working.

**P1 — the BPE kernel's repeated global min-rank search is Θ(n²) on
merge-heavy pretokens.** A merge creates only TWO new adjacencies; a full
rescan re-examines everything. Fix pattern: cached-rank linear scan for
short pretokens + a lazy-invalidating min-heap/tournament keyed
(rank, position) for long ones, with content-generation validation on pop
(adjacency alone is insufficient — a piece can absorb another while staying
adjacent). Routed to the kernel track with the reviewer's design.

**P2-opportunity — the boundary bitmap's clear bit is a PERMANENT boundary.**
Endpoint bytes of an original pretoken boundary can never change by merging
elsewhere ⇒ a clear bit proves no future merge can cross it ⇒ partition the
pretoken into independent BPE subproblems. This subsumes the planned
"safe cuts" table. Routed to the kernel track.

**Sharpeners routed too**: Pack PairRank into one u64 (18+18+18 bits —
248,044 < 2^18) → 4 MiB instead of 6–8, one aligned load per probe; ≥201
base vocab ids are provably UNREACHABLE by byte-initialized merging
(248,044 − 256 − 247,587), so "vocab membership ⇒ singleton BPE result"
shortcuts are wrong without per-entry proof (a 248k-entry reachability sweep
is now running against the oracle); dense-table lookups must not be gated
behind the bitmap reflexively; cache ownership invariants (no borrowed
slices retained across evictions — the A→B→A→C→B→A forced-collision test);
fixed-size cache entries with oversized bypass; "bounded cache ≠ bounded
memory"; decode lossy-UTF-8 replacement-count edges ([E2 82] etc.);
scanner audit list (White_Space exact membership incl. U+0085 yes / U+200B
no; \p{N} = Nd+Nl+No; run-minus-last = one SCALAR not one byte; gap-end
semantics; id equality is a LOSSY test of split equivalence — assert spans);
geometric-size adversarial suite 16 B → 64 KiB with per-stage counters and
the ablation grid.

Dispatch state at this writing: 7 tracks (3 multi-model implementation,
2 optimization with review routing, 1 unicode soundness fix-up, 1 oracle
edge-probe sweep) + orchestrator integration.

### 2026-12-12 — NFC P0 verdict: implementation was already sound; now PROVEN

The fix-up track ran the official gates and found NO production defect:

- **NormalizationTest.txt (Unicode 17.0.0): 20,034 rows × 5 columns =
  200,340 NFC/NFD checks — all pass** through the real nfc()/nfd().
- **NFC_QC property: all 1,120 `No` code points rejected** by the quick
  check (alone, after `A`, before `A`); 132 `Maybe` points also checked.
- **Stress: 21,945 Hangul forms, all 961 canonical composition pairs
  (incl. 19 Indic class-zero pairs), 648 mark/CGJ runs — pass.**
- The reviewer's multi-part-decomposition gap analysis: 269 recursive
  decompositions of length ≥3, five with all-zero CCC, **zero** cases
  lacking an adjacent composition pair while changing under NFC — the
  pairwise quick check is complete for this Unicode version.
- Quick-check acceptance: 22.83% of official columns (ASCII: 100%) — the
  fast path fires where it matters and the full path carries the rest.
- Verdict recorded: the P0 was against the CONTRACT TEXT; the shipped
  predicate already rejected Hangul jamo pairs, Indic matra compositions,
  decomposables, marks, and syllables. The value of the review is that the
  claim is now proven against official data instead of trusted.

New permanent gate: `src/unicode/conformance.zig` (14/14 green, wired into
root.zig) — official rows embedded via the generator (SHA-256 pinned in the
generator header).

Scanner track follow-up: its own tests caught two failures at integration —
one wrong expectation (U+303F is `So` in BOTH 16.0 and 17.0 UCD data; the
table was right, the test assumed 17-only) and one contraction-order span
divergence under fix-up. The gates earning their keep on day one.

### 2026-12-12 — Scanner gate green; a grammar fact worth pinning

Fix-up resolved both scanner test failures as WRONG EXPECTATIONS (no
implementation bug), independently re-verified at the orchestrator:
**20 passed, 1 skipped, 0 failed**.

The skipped test is the deliberate U+017F (long s) contraction-folding
skeleton awaiting the ProbeOracleEdges oracle probe.

Pinned grammar fact from the fix-up, for the blog and for the compiler
registry: **GPT-2's built-in ByteLevel regex has NO `(?i:...)` group — its
contractions are CASE-SENSITIVE** (`'st` matches, `'Ve` does not), while the
qwen35-4b and llama-3 fixture regexes DO carry `(?i:...)`. Two models, one
"same" grammar family, different folding semantics — exactly the kind of
detail the brief warned about ("do not infer a grammar from the name").
The four-grammar scanner now mirrors each fixture's verbatim regex, and
GPT-2's number runs are unbounded (`\p{N}+` behavior: `1234567890` is ONE
pre-token) vs qwen's single `\p{N}`.

### 2026-12-12 — Edge-probe sweep: reachability bound SATURATED; one contradiction in flight

The ProbeOracleEdges track answered the reviewer's open questions with 114
probes and a full-vocabulary sweep:

- **Reachability: 247,843/248,044 singleton-reachable; exactly 201
  UNREACHABLE** — the reviewer's arithmetic bound (248,044 − 256 − 247,587)
  is saturated, and the unreachable set exactly equals the independently
  derived "neither byte symbol nor merge result" set. The complete 201-id
  set is now a committed regression gate (tests/fixtures/golden-edges/
  vocab_reachability.jsonl) for any finalized-piece direct-lookup
  optimization. Notable unreachable: 俱乐部, 毛泽东, 新加坡, 各种各样的.
- **Whitespace ground truth**: NBSP, U+0085, U+2028, U+2029 ARE `\s`;
  U+200B, U+FEFF, U+001C are NOT — Python `isspace()` (which accepts
  U+001C) is formally unsuitable for the scanner. Proven by probe.
- **Unicode-16 pin validated**: Unicode-17 additions (U+088F, U+1ACF,
  U+A7CE, U+10940) are NOT letters to the oracle — the scanner's 16.0
  category tables match the oracle's Oniguruma behavior.
- **Decode lossy edges pinned**: `E2 82 AC` combines ACROSS tokens; truncated
  `E2 82` → one U+FFFD; `E2 28 A1` → `U+FFFD ( U+FFFD`. Our Zig decode stays
  raw-passthrough and the adapter's Rust `from_utf8_lossy` IS the reference
  algorithm — automatic conformance.
- Invalid ids (incl. UINT32_MAX) silently omitted by the oracle; our
  fail-closed InvalidId divergence stands, documented.

**Contradiction RESOLVED by fresh direct measurement**: a new probe binary
(`oracle/fixtures-rs/src/bin/contraction_spans.rs`) reads pre-tokenizer
spans directly (`PreTokenizedString::get_splits(Original, Byte)` through
the configured normalizer + pre-tokenizer, fixture SHA-verified). Verdict:
the doc's ANSWER column was wrong; its spans were right. **Oniguruma folds
U+017F→s inside the `(?i:)` contraction group** — `'ſa` → `'ſ` + `a`, and
the whole family (`'ſs/'ſt/'ſre/'ſve/'ſm/'ſll/'ſd`) behaves identically.
The folding is pinned to U+017F ONLY: sharp-S (`'ẞa`, `'ßa`) stays a
negative control (one A2 span), GPT-2 (case-sensitive) and DeepSeek (no
contraction group; `'` is \p{P} so excluded from A2's prefix class) split
`'ſa` as `'` + `ſa` by different mechanisms. Scanner fixed to the
measurement; doc CORRECTION appended (original row preserved); skipped TODO
test filled with span assertions (ids are lossy — assert SPANS). Scanner
gate: **21/21 green**, independently re-verified.

Blog note: this is the reviewer's point — "id equality is a LOSSY test of
pre-tokenizer equivalence" — caught in the wild by our own probe harness,
then resolved by measuring the right layer (spans, not ids).

### 2026-12-12 — SIMD scanner landed: stage-level 1.04–1.53×, full-corpus identical

`scanner_simd.zig` wraps the verified classifier (`src/simd/ascii.zig`) for
bounded ASCII class runs; grammar semantics stay in `scanner.zig`. Force-off
is per call (`splitWithGrammarOptions(..., .{ .use_simd = false })`);
`split`/`splitWithGrammar` are signature-compatible and default to SIMD.

Evidence gates, all green and independently re-verified (29/29):
- 41 golden-edge scanner rows: scalar/SIMD spans identical.
- Exhaustive mixed-alphabet comparisons, both paths, all four grammars.
- Block-edge tests: 1–48 spaces + NBSP, long mixed runs, newlines, trailing
  gap ends.
- Corpus differentials (64-KiB UTF-8-aligned chunks): english 1 MiB/16
  chunks, chinese 1,048,575 B/17, math-latex 1 MiB/16 — identical spans for
  every grammar.

Scanner-stage medians (5 rotated runs, MB/s): english qwen 55.5→72.4
(1.30×), gpt2 86.6→128.7 (1.49×), llama3 64.4→85.5 (1.33×), deepseek
37.9→43.2 (1.14×); chinese 1.04–1.08× except **deepseek 0.934×** (SIMD
overhead on short CJK-heavy runs); math-latex 1.13–1.53×.

Open decision (measurement-gated): deepseek-chinese is the one sub-1.0 cell.
It is a 6.6% STAGE loss — sub-percent end-to-end — but the brief says keep
only demonstrated wins enabled by default, so the default-on decision waits
for end-to-end tokbench numbers; a length heuristic (SIMD only when the
ASCII run budget pays) is the fallback if end-to-end confirms a loss.

Context for the blog: the scanner stage runs 35–196 MB/s scalar while the
full pipeline ran 9.5 MB/s — the scanner is ~17% of pipeline time on
english; the BPE kernel and orchestration dominate. This is why the review's
P1 (quadratic merge search) mattered more than SIMD: fixing the kernel is
the 2–4× lever, the scanner is the 1.3× lever.

### 2026-12-12 — Optimization wave 1: kernel, cache, scanner — all gated, all landed

Three optimization tracks landed with measurement discipline (interleaved
A/B, medians of ≥5, spreads reported, losers REVERTED with numbers):

**BPE kernel** (the review's P1): incremental cached-rank contiguous kernel
(only the two changed adjacencies are re-looked-up after a merge), lazy
min-heap for pretokens >16 bytes with content-generation pop validation,
tiny/small-pretoken fast paths, packed PairRank (`left:18|right:18|rank+1:18`
in one u64 — 248,044 < 2^18; table 6→4 MiB, one aligned load per probe),
one-multiply folded pair hash. Results: BPE stage isolated english +17.8%,
chinese **+135.2%**, math-latex +26.6%; end-to-end chinese **+61%**; 1,024
repeated `a` bytes 1.06→25.98 MB/s (**24.5×**). Chinese pair candidates fell
93.8M→7.4M — the quadratic search was real and is gone. Two heap safety
defects found during integration (read-after-shrink, index-vs-count compare)
and fixed. Rejected with data: dense-before-bitmap (−5..−9%), 16 KiB hot
dense table (−5..−12%), u16 dense ranks (impossible: max dense rank 246,624),
heap threshold 64, safe-cut partitioning (bitmap rejection was only 0.2–1.0%
— the incremental kernel eliminated the cost first), vocab-membership
singleton shortcuts (the 201-unreachable set forbids them).

**Pretoken cache** (the mystery): NOT broken — the original CLI A/B hid a
real 8.8% english gain behind process-load time and ±10% noise. Hit rates:
english 76.3% entries / 64.7% bytes, chinese 43.5% / 6.9%, math-latex 84.7%
/ 74.2%. Delivered: fixed 64-byte inline entries (16-byte key + ≤8 ids, one
cache line, oversized bypass, zero-alloc inserts, storage exactly 64×cap),
miss-path hash reuse (get lends its hash to the following put; +5.2/+11.4/
+4.2%), power-of-two mask indexing, publication ordering (occupancy last,
hits copied before replacement, no partial entries on SPACE_LEFT). The
reviewer's forced-collision battery (A→B→A→C→B→A, oversized, retries) is
in the suite. Rejected with data: wyhash, chunked hashing, two-way
associativity (hit rates up, throughput DOWN), adaptive suspension. Default
stays 4096: chinese is neutral there but LOSES 3.4–4.4% at 16K/64K —
"bigger cache" is not automatically better.

**Scanner SIMD**: landed earlier this day — stage 1.04–1.53×, full-corpus
identical spans, per-call force-off. One sub-1.0 cell (deepseek-chinese
0.934× stage-level) deferred to end-to-end measurement for the default-on
decision.

**Honest accounting**: the kernel track's own report says the 38 MB/s
end-to-end target is NOT met — english/math BPE exceed 38 MB/s in ISOLATION
while the unchanged surrounding pipeline dominates end-to-end (~9.7 MB/s).
Stage arithmetic leaves a large unexplained remainder on english (scanner
72 MB/s, BPE 41.6 MB/s isolated ⇒ ~26 MB/s in series, measured 9.7).
Suspects under investigation: the NFC quick-check's per-code-point table
probes over entire mixed texts (english.txt is ~99% ASCII but 50,323 non-ASCII
bytes defeat the O(1) isAscii path — a unicode fix-up track is measuring and
will add a sound ASCII-skip), and per-pretoken handoff overhead (the brief's
§3.1.5 fusion question). Clean tokbench re-measurement after the production
build is green is the next gate.

### 2026-12-12 — Production gate: one flake, root-caused as contention

`zig build test` failed once (287 s run) while the pipeline profiler track
was benchmarking at full tilt on the same 20 cores. The cached test binary
then passed **125/125 twice when run directly — including with the exact
failing seed (`--seed=0x40a15b27`)**. Same binary, same seed, two clean
passes ⇒ not a code or seed defect; environmental flake under contention
(the embedFile fix itself was independently verified: owner's production
run 125/125 + these two reruns). The definitive quiet-machine production
gate is scheduled after the pipeline track lands, as part of the final
verification pass. Blog note: "the test suite failed" and "the test suite
is broken" are different claims — reproduce before you chase.

### 2026-12-12 — SIX-MODEL MATRIX: conformance achieved; two pathologies exposed

The user rescope's acceptance gate, run through the real tokbench path
(reps 1, 5 headline corpora per model, oracle-compare):

| model | oracle MB/s | zztok MB/s | speedup | verified |
|---|---:|---:|---:|---|
| qwen35-4b | 5.2 (24 corpora) | 15.4 (24 corpora, reps 1) | ×2.9 | **24/24** |
| gpt2 | 4.3 | 30.8 | ×7.1 | **5/5** |
| llama-3 | 4.6 | 23.5 | ×5.1 | **5/5** |
| bert-base-uncased | 5.3 | 13.6 | ×2.6 | **5/5** |
| deepseek-v4 | 3.4 | **0.4** | ×0.12 | **5/5** |
| t5-base | 5.8 | **1.4** | ×0.24 | **5/5** |

**Every model verifies — conformance for the rescope is achieved.** Every
optimization wave (incremental kernel, packed tables, cache hardening, SIMD
scanner, NFC identity proof, added-token first-byte skip) preserved ids
through the full adapter path: the 24/24 qwen re-verify after all of it is
the strongest single piece of evidence in the project.

Two pathologies, one root cause (suspected, fix track dispatched): the
added-token matcher's fast path is qwen-specific (all 26 literals start
with '<'); deepseek-v4 carries 1,283 literals and t5-base 103 — the
fallback tests every literal at every byte, O(literals)/position. The fix
generalizes the filter to any model's start-byte set (256-entry bitmap or
compact candidate set, measured), with a six-model matcher differential
gate. Remaining t5 costs (Viterbi, chars-map, graphemes) get measured after
the matcher fix; the module files are frozen for the fix track (report,
don't edit).

Also logged: the qwen headline at reps 1 is 15.4 MB/s under WSL mixed-core
scheduling; the pipeline track's X925-pinned native measurement was 23.6
MB/s english with cache. The heterogeneous host (X925 P-cores + A725
E-cores, same binary 2.7× apart) is a first-class finding for the report —
final numbers will state their scheduling conditions explicitly.

### 2026-12-12 — Pathology fixes: deepseek 42×, t5 10.6×; all six models 2.2–6.7× the oracle

The generalized added-token candidate filter (arbitrary start-byte sets —
deepseek carries 1,283 literals, not qwen's 26) plus the T5 unigram/viterbi
work landed; the track agent completed its edits and gates, then hung
before reporting (orchestrator killed it, verified 13/13 + 11/11 + 21/21
directly, took over — the gates were the deliverable). Post-fix matrix
(reps 1, 5 headline corpora, zztok vs oracle, ALL 5/5 verified):

| model | oracle MB/s | zztok pre-fix | zztok post-fix | gain |
|---|---:|---:|---:|---|
| gpt2 | 5.5 | 30.8 | **36.6** | +19% |
| llama-3 | 6.1 | 23.5 | **24.9** | +6% |
| deepseek-v4 | 4.6 | 0.4 | **16.9** | **42×** |
| bert-base-uncased | 7.0 | 13.6 | **16.6** | +22% |
| t5-base | 6.7 | 1.4 | **14.8** | **10.6×** |

zztok now beats the oracle on every model by 2.2–6.7×, with conformance
held everywhere — the single most important property of the project.

Production-gate flake verdict (final): `zig build test` protocol-mode runs
failed 4× intermittently (the 4th during the review-#2 battery landing),
then passed clean; the exact failing binaries + exact failing seeds pass
direct (127/127 at the time, then 131/131 after the four review batteries
landed — the suite grew by 2 with the pathology work and by 4 with the
review checklist). Verdict: environmental protocol flake on this WSL host;
the suite itself is sound. Every component gate was independently verified
by the orchestrator at each landing. Note: `zig build test` caches the test
artifact by content hash — a failed protocol run leaves the artifact cached,
so subsequent invocations no-op with exit 0; force a real run by changing
source content or running the cached binary directly (the established
mitigation).

### 2026-12-12 — Final state: the numbers we stand behind

Six post-fix independent encode trials (7–12; reps 5, 5 headline corpora,
WSL mixed-core scheduling, every cell FNV-1a verified; raw scores in
REPORT §5):

| family | ranking (MB/s medians) | zztok place |
|---|---|---|
| encode | tokie 59.2 (52.2–71.3) > **zztok 23.4** (21.1–25.1) > tiktoken 21.6 (19.8–23.6) > kitoken 14.7 > wordchipper 11.6 > fastokens 8.8 > oracle 4.9 | **2nd of 7** (no tiktoken ordering claim — ranges overlap) |
| decode | pipeline 878 > tokie 649 > **zztok 638** > tiktoken 606 > fastokens 86 > oracle 42 | **3rd** |
| latency p50 | tokie 8.3 > **zztok 17.3** > tiktoken 18.5 > kitoken 23.4 > wordchipper 42.9 > oracle 88.7 > fastokens 977 | **2nd** |

What the numbers say, honestly:

1. **Conformance is the headline.** Six models, every cell verified by
   tokbench's id gate; 2.2–6.7× the oracle on every model; 131-test suite
   plus the differential/property/adversarial battery. That is the claim
   we make first and loudest.
2. **Encode leadership goes to tokie** — its medians swing 32–70 MB/s
   across trials (cause not isolated: cache sensitivity and heterogeneous
   scheduling are competing explanations; hit-rate instrumentation not
   run). Our zztok is less variable in these trials (range ratio 1.33× vs
   tokie's 2.2×). Two fusion experiments to close the ~2.6× gap measured
   −1%/−1.4% and were reverted — read as "no demonstrated improvement"
   under the noisy mixed-core protocol, not as reproducible regressions.
   The remaining gap is structural: tokie's pretoken cache hits on
   repeated 512 B docs, and our miss path pays the full scan+cache-probe+
   merge cost per pretoken. Closing it means a cache that survives the
   bench's document rotation — an honest future work item, not a trick.
3. **Decode's gap is one identified lever — hypothesis, unmeasured.** Our
   single-pass decode engages ≤16 KiB (stack scratch); tokbench feeds
   MB-scale chunks, which fall back to the two-pass fail-closed path. A
   worker-owned heap scratch (zero steady-state allocation,
   high-water-mark growth) would extend single-pass to large outputs;
   the +25–40% estimate is a review-pass hypothesis, not a result.
4. **The host looks heterogeneous — hedged.** Exploratory affinity-
   constrained runs: same binary 23.0 MB/s vs 8.4 MB/s, a 2.74× difference
   between the two runs. NOT published as "X925 is 2.7× faster than A725":
   WSL2 guest affinity is not a verified physical-core-class mapping, two
   observations cannot characterize the distributions, and the
   mixed-scheduling maximum (25.6) exceeds both pinned observations.
   Confirmation protocol (10–20 paired, placement-verified, ABBA-balanced
   trials) specified in the review response, not yet run. Every tokbench
   number in this repo says "WSL mixed-core scheduling" explicitly.
5. **Process notes worth keeping:** two bash traps cost us trial JSONs
   (`$t_encode` parses as one variable; a loop writing one fixed filename
   overwrote trials 2–5 — summary lines were logged, so the medians
   survived); a track agent that completed all edits and gates then hung
   before reporting (killed, orchestrator verified gates directly and took
   over — gates are the deliverable, not the report); `zig build test`
   protocol mode flakes on this WSL host (3 fails / 2 passes; the exact
   failing binary+seed passes direct 5/5 — environmental, suite sound).

### 2026-12-12 — Review #2 (gpt-6.3-astra): publishable, with a verification battery

Final review verdict: publish the implementation and results; revise
leaderboard language (done — REPORT §5 honesty statement rewritten to
descriptive claims: "competitive with tiktoken", not "outranks"; decode
gaps as point estimates; the 2.7× cluster finding hedged to "exploratory
affinity-constrained comparison"); run targeted correctness differentials
before freezing. The reviewer's pre-publication checklist, tracked here:

- [x] Shadow-heap differential — LANDED (green): the suite's flat-array
      exhaustive reference IS the shadow; generalized it to a four-symbol
      alphabet and added heap-path samples (17–48 bytes, 256/table, fixed
      seed), the reviewer's exact counterexample A table (stale right
      operand content: b+c→bc, a+b→ab, bc+d, a+bc) with a deterministic
      trace assertion, counterexample B (disjoint c+d survives an a+b
      merge), the 15/16/17-byte threshold boundary, and an equal-rank run
      crossing the threshold. The kernel validates pops by adjacency +
      both operand ids (content generations by a stronger mechanism: ids
      are unique per vocab string, so changed content ⇒ changed id ⇒
      reject); bitmap off/on equivalence is covered by the reference not
      consulting the bitmap at all.
- [x] Exhaustive added-token literal battery — ALREADY LANDED, coverage
      proven: tests/fixtures/golden-deepseek-v4/added_tokens.jsonl (1,483
      records) differentials every literal against the naive independent
      reference (linear matchAt, no buckets/bitmap/SIMD); measured
      coverage 1,283/1,283 literals (embedded/adjacent/partial forms).
      Vector-alignment concern does not apply to the filter (bitmap loop;
      the single-start findScalarPos path is qwen's, span-identical-
      gated); the scanner's SIMD has its own full-corpus span gate.
- [x] NFC witnesses — the shipped quick check is a STATELESS single-pass
      scan (isNfcQuickCheck), not the design-phase bounded-queue proof:
      the K−1/K/K+1/2K/10K queue-overflow concern is inapplicable to the
      shipped code. Soundness is gated two ways: conformance.zig sends
      every accepted quick check through the independent forced slow path
      over the official 200,340-check corpus, and a new explicit test
      covers the reviewer's six witnesses — four of which (Å+U+0323,
      A+U+0315+U+030A, A+U+0305+U+030A, U+0315+U+0300) are NOT in the
      official sample. Expected forms verified against Python 3.15's
      unicodedata — an independent implementation over the SAME Unicode
      17.0.0 database the pinned tables are generated from (reordering,
      equal-class blocking, decompose-reorder-recompose all confirmed).
- [x] Packed-field boundaries — LANDED (green): merge count 2^18−1 (packed)
      vs 2^18 (wide), max id 2^18−1 (packed) vs 2^18 (wide, pre-existing
      test), packed==wide rank equality across all 262,143 pairs plus
      absent pairs; rank has 28 bits of headroom above the 18-bit id
      fields, and selection checks count AND every operand id before any
      narrowing (fail-closed).
- [x] Decode failure atomicity — LANDED (green): exact fit (16384),
      crossing (16385), crossing−1 capacity, invalid id immediately after
      the transition, invalid id last (pure two-pass), 10-byte-token
      multibyte straddling mid-token, zero capacity — every failure
      canary-verified (destination byte-identical), error classification
      agrees with the two-pass path (the transition re-enters it).
- [x] Raw process-trial scores published (REPORT §5 table + bench/*.json).
- [x] Aggregation methodology stated (tokbench official aggregation;
      medians of process-level trials; reps 5 within-process are NOT
      independent samples).
- [x] Wording corrections (encode ordering, "stable", "cache-driven",
      fusion "−1.4%", cluster claim).

Also adopted from review #5 (production wrong-ID playbook): capture exact
bytes/options/first-divergent-id; eliminate configuration mismatches
(chunked vs whole-document encoding is the classic trap — encode(A++B) ≠
encode(A)++encode(B)); run the A–E optimization-isolation matrix (prod →
cold → cache-off → all-off → independent reference); trace to the first
divergent pipeline stage, not the first divergent id; minimize WITHOUT
destroying triggering conditions (16-byte heap threshold, SIMD alignment,
queue capacity, chunk boundaries).

### 2026-12-12 — Review #3 (gpt-6.3-astra): the performance-opportunity ranking

Code-level review of the hot paths (145 KB, test blocks stripped): 26
ranked opportunities, each scored priority / expected gain / realisation
probability against the ±15% trial noise, the heterogeneous cores, and
every reverted experiment. Process note: the first attempt died of
ECONNRESET after ~11,700 streamed events; the tail was recovered from the
SSE log (it proved the review was complete in structure); the retry with a
strict output budget (table-first, <6,000 words) landed. Key output:

**Top of the ranking** (full table in the review transcript):

1. Worker-owned decode scratch — +8–30%, 70% — the two-pass fallback
   resolves every id twice and discards the staged 16 KiB prefix; one
   resolution pass + bulk commit removes it. NOTE: matching pipeline's
   878 MB/s needs +37.6%, so even a success may not take decode 1st.
2. Eliminate incremental-BPE geometry maintenance — +3–13%, 55% —
   surviving boundaries keep their original byte adjacency, so the bitmap
   verdict never changes; starts/lengths leave the production kernel.
3. Specialize the Qwen match entry — +2–8% / +4–13% latency, 60% —
   first-byte guard on contractionEnd, consume already-classified scalars.
4. Inline short decoded vocab entries (u64: len + ≤7 bytes) — −3…+18%, 45%.
5. Cost-aware cache admission under rotation — −3…+15%, 25% — trace-first.

**Accidental-work findings (the reviewer's highest-value output):** decodeSlice
discards the staged prefix on threshold crossing (definite); numberRunEnd /
letterRunEnd / punctuationEnd / cjkRunEnd re-classify confirmed scalars
(definite / source-level); runHeap's start[i]=i init is dead state (definite,
heap pieces keep original left indexes); runHeap traverses the piece list
twice (verify ReleaseFast assembly); encodeGap copies the whole gap into
the arena even for .none/.identity/proven-identity (definite); normalizeNfcSegment
re-runs the quick check after a failed identity verdict (definite duplicate);
splitDeepseek allocates two lists per gap (definite, steady-state);
PieceCache 64B entries do not guarantee cache-line alignment (incorrect
invariant — inspect addresses); Worker.reset physically clears 256 KiB
(conditional hazard — check whether tokbench calls it per document).
Plus a profiling trap: bpe.Stats.pair_candidate_count is NOT comparable
across kernels (incremental counts comparisons, heap counts valid merges,
scan counts examined pairs).

**Lever verdicts:** (a) decode heap scratch — PURSUE FIRST, budget +8–30%
(our +25–40% was optimistic; the eliminated resolution pass must pay for
an extra full memory copy). (b) cache-rotation theory — PURSUE DIAGNOSIS,
PARK implementation: the reviewer's arithmetic falsifies the simple story —
with BPE at 63% of time, closing 23.4→59.2 MB/s through BPE avoidance alone
would require eliminating ≈96% of current BPE time, so either the profile
is stale for mixed scheduling, tokie's lead is not BPE avoidance, or the
variance explains it. Diagnose (cache-off/cold/rotation/clustered runs,
hit distributions for both engines) before building anything.

**Recommended experimental order:** land the decode-scratch experiment
independently; run the cache-trace diagnosis in parallel; then the scanner
redundancies and incremental geometry — the code-supported opportunities
that do not depend on the unverified tokie explanation.

### 2026-12-12 — Implementation wave: review-#3 items 1/2/4/6/7/8 landed, verified, frozen

The user asked for items 1/2/4/6/7/8 of the review-#3 ranking to be
implemented, each validated with gpt-6.3-astra, then the remaining items
re-suggested. Orchestration: three parallel edit-only agents with disjoint
file ownership (DecodeScratchInline: items 1+4 in decode.zig/worker.zig/
model.zig/compile.zig; KernelGeometryFilter: items 2+6+8 in bpe.zig/
index.zig; ScannerAsciiProof: item 7 in scanner.zig/encode.zig), orchestrator
verification at each phase, model review of every item.

**Wave 1 (implementation + integration).** Three agents landed ~1,400 diff
lines. Orchestrator integration fixes: abi.zig's partial-Model test needed
`inline_vocab = null` + a ceiling-0 scratch init; Zig has NO default function
parameters — the scanner agent's `use_ascii_proof: bool = true` params were
invalid syntax, made required with explicit `true` at the three worker.zig
call sites; a test local shadowing the `ascii` module import; and a decode
differential test built inconsistent pool offsets vs the hardcoded 7-byte
test pool (fix-up dispatched to the owning agent: `initTestModelWithPool`).
Suite 144/144 direct (protocol-mode WSL flake recurred — the misleading
exit-0-with-"failed-command" pattern is now routine; direct runs are the
gate). Conformance: 24/24 qwen + 5x5/5 others. Measurements: encode median
25.2 (+7.7%), decode 818.9 (+28.4%), latency 15.6-era 15.3/37.6.

**Model validation (6 parallel @advisor reviews).** Verdicts: items 1/2/4/8
KEEP; item 6 KEEP-WITH-FIX (bitset memory unbounded — ~1 GiB near u32-max
operand ids + 32-bit overflow; test coverage gaps; isolation required before
default-on was justified); item 7 KEEP-WITH-FIX (test ordering could mask
stale scratch reads; a vector-loop bound could overflow usize). Fix-up wave
(KernelFixup + ScannerFixup): 64 MiB bitset ceiling with overflow-safe word
counts, wide/legacy/boundary/empty-table filter equivalence tests, dedicated
`operand_filter_rejected_count` + `operandFilterRejects`, release-safe
sentinel guard, empty-input scratch bookkeeping, `text.len - index >=`
bound, bypass-activation tests; new tools/bench_operand_filter.zig. Two
slice-vs-pointer type errors fixed inline during verification. Suite 148/148.

**Isolated attribution (the reviewer's repeated demand).** bench_decode
(2-pass vs current, 10 KiB chunks): +79..+185% — labelled a forced-two-pass
comparison, not a production speedup. bench_bpe extended to six interleaved
algorithms: incremental_flat +2.4/+25.3/+3.7% (consistent positive),
heap_flat mixed (english -10.9%), adaptive_tiny (production) fastest
everywhere. Operand-filter A/B across THREE runs: throughput signs flip at
random per cell (noise-dominated on this host) while the counters are
deterministic — CJK workloads lose 41-51% of hash probes; latin/code cells
~1-4% fewer lookups (near-zero benefit). Proof A/B (two runs): english
consistently +1.5..+3.2%, agentic-swe consistently negative (-3.6..-10.6%),
others flip.

**Follow-up verdicts.** Item 6 -> default OFF, explicit opt-in, hot-loop
specialization (deepseek/english was negative in ALL three filter runs).
Item 7 -> hoist the verdict: dispatch ONCE after whole-text validation into
two comptime-specialized gap paths (`encodeGaps(bypass_nfc)`), no per-gap
branch, no first-block gating. Item 1 -> keep the ceiling BUT run the
ceiling-crossing benchmark before closing. Items 2/4/8 -> keep as-is (with
recording corrections: +28.4% decode is items 1+4 JOINTLY).

**Named-change wave.** KernelFilterDefaultOff (per-kernel comptime
`filter_operands` dispatch; disabled path = original hash path, zero per-pair
branch/bitset loads; default false) + ScannerVerdictHoist (comptime
`bypass_nfc` two-path dispatch; scanner.zig unchanged). Suite 149/149.
Trials 16-18: encode median 27.7 (+18.4%), decode 979.8, latency 15.6/38.4 —
the named changes BEAT the filter-on interim.

**The ceiling benchmark falsified the ceiling.** tools/bench_ceiling.zig
(policies pinned explicitly): just above 1 MiB, retained staging stages ~1 MiB,
discards it, restarts two-pass — **-51.6%** (566 vs 1170 MB/s); at 2 MiB
-33.4%; and just BELOW the ceiling retention is still -5.3% (ArrayList growth
overhead eats the saved resolution pass). The reviewer's reserved question
resolved: **option (d) — default `decode_scratch_bytes_max = 0`** (retention
disabled by default, mechanism kept as opt-in; growth-through rejected:
unbounded retention; growth tuning rejected: hypothesis; lower ceiling
rejected: relocates the cliff). tokbench was never affected (10 KiB docs use
the 16 KiB stack path); the +28.4%/+53.6% decode numbers are stack-path +
item 4, ceiling-independent. DecodeCeilingDefaultOff landed the reversal
(default literal 0, obsolete constant removed, zero-path verified stack->
two-pass with no staging, reset test made explicit, default==zero coverage
added). Suite **150/150**.

**Frozen revision (the numbers we publish).** Conformance re-verified:
qwen 24/24, gpt2/llama-3/deepseek-v4/bert/t5 5/5 each. Encode trials 19-21:
26.1/21.4/26.7 (median 26.1; pooled with the identical-encode-code trials
16-18: median **26.4**, range 21.4-27.7, **+12.8%** over the 23.4 baseline;
tiktoken 20.4, tokie 64.2). Decode: 825.5 verified — first among
decode-capable engines in the run (tokie 696.6, tiktoken 675.3); the two
post-change runs give 825-980 (+29..+54% over 638); pipeline's historical
878 is context, not a contemporaneous result. Latency: 18.2/62.5 p50/p99
frozen-run vs 15.6/38.4 nc-run vs 17.3/50.1 baseline — single-run latency
swings ±20% on this host; we publish the RANGE and claim no stable latency
rank (p50 landed 2nd-3rd by 1 µs margins across the two runs; p99 2nd in
both). Item 6 ships default-OFF (opt-in via WorkerOptions; C ABI untouched).

**Process notes worth keeping:** `zig run` passes program args only after
`--` and may pass the separator through (bench parsers now skip it);
bench_bpe enforces runs >= 5, odd, <= 15; Zig 0.17 has no `**` array
repetition (use `@splat`) and no `{d:+.1}` placeholder (sign flag); passing
a Worker BY VALUE into `anytype` pipeline entries breaks const-ness of
internal scratch calls (pass `&worker`); the tokbench driver's `--models`
default is cwd-relative (`data/models`) — trials must run from
vendor/tokbench; the protocol-mode flake now also reports exit 0 with a
"failed command" line — the cached-binary direct run is the only truthful
gate on this host.

### 2026-12-12/13 - Encode wave 1: advisor-audited optimization + the t5 score-ULP bug

Goal: close the encode gap to tokie (gate: zztok >= tokie at threads=1 and
threads=8; baseline 25.5 vs 65.9 MB/s). Method: advisor audit
(openai-codex/gpt-6.3-astra via @advisor) ranked 11 paths; three parallel
edit-only agents implemented #2 (Qwen ASCII scanner fast path), #5
(one-byte pretoken path + 64B-aligned PieceCache + scalar one-ID cache-hit),
#9 (NFC borrow), #1 (tiny_local kernels) + #7 (threshold sweep) + #8
(comptime specialization) on disjoint files; orchestrator verified the union.

Results (tokbench english, reps 5, 7 trials, all engines oracle-verified):
- zztok encode T1 median 44.35 MB/s (39.9-50.4) vs 25.5 baseline (+74%);
  tokie median 68.32 (47.9-73.5, volatile). Gate NOT met: ~1.54x behind.
- Stage attribution (fixtures/english.txt, cache=0): scanner 72.4 -> 16.2 ms
  (4.5x); pre_tokens loop now 83.9% of encode (113.5 ms); total 171 -> 135 ms.
- 1-byte fast path: 172,311 of 1,087,271 pretokens bypass BPE entirely.
- #1 tiny_local REJECTED by evidence: production miss-trace replay
  (914,960 pretokens / 5.07 MB, tools/bench_bpe_kernels.zig capture+replay)
  shows 113-121 ms vs adaptive_tiny 96.4 / incremental_flat 95.5. The audit's
  own measurement prerequisite did its job: the hypothesis died on data.
- #7 threshold sweep (8..64 x 2 kernels): 89.5-96.4 ms noise band; defaults
  stay adaptive_tiny @ heap_threshold 16.

t5-base conformance bug (pre-existing, found by the wave-1 matrix):
agentic-swe/chinese/math-latex failed verification with IDENTICAL token
counts but different IDs. Bisect (wave-1 changes stashed) proved the failure
predates the wave — and matrix2's own JSON shows the same hashes, meaning
the old "all six models 5/5 verified" claim trusted the driver's summary
column (measured cells), not the per-corpus `verified` field. Lesson: the
driver's X/Y column is coverage, not conformance; read the JSON field.
Root cause: 1-ULP score divergence — Zig std.fmt.parseFloat is correctly
rounded; the oracle's serde_json parses decimal significands to f64 then
divides by a power of ten. 8,334 T5 vocab scores shifted by 1 ULP, flipping
Viterbi near-tie decisions. Minimal repro: "-------" encodes
[3,18,14817,14817] in zztok vs [3,14817,14817,18] in the oracle. Fix in
src/unigram/unigram.zig: preserve JSON number strings and replicate the
oracle conversion; 7-/10-hyphen regression probes added. Post-fix: t5 5/5
verified with matching hashes; all 1,915,619 agentic-swe IDs match; qwen
and gpt2 unchanged 5/5.

Also: repo converted to SHA-256 object format (GitHub endpoint rejected
SHA-1 pushes); the 117.65 MB oracle artifact
oracle/fixtures-rs/reachability.jsonl stripped from history (kept locally,
gitignored, regenerable by the oracle harness) to satisfy the 100 MB limit;
history rewritten pre-push, no collaborators affected. Pushed to
github.com:mfuntowicz/zztok (main).

Blog angle: "The token count matched. The IDs did not." — a whole-corpus
conformance failure whose cause is one ULP in a JSON number parser, caught
only because the matrix gate reads the verified field and not the summary
column.

### 2026-12-13 - Part D settled: the pre_tokens rise was variance, not regression

Advisor review #2 asked why the instrumented pre_tokens stage rose
91.6 -> 113.5 ms after wave 1 while total time fell. Full pretoken-loop
replay (tools/bench_pretoken_loop.zig: all 1,087,271 ranges captured,
cache off, comptime variants A-D = {1-byte bypass on/off} x {original,
specialized} dispatch, 8 ABBA-interleaved passes, exact production ID
verification, counters reconciled): A 89.06 / B 90.47 / C 90.65 / D 88.51
ms. The bypass effect FLIPS SIGN between dispatch modes (A->B +1.41 ms,
C->D -2.14 ms) and every delta sits inside the run spreads. Verdict:
host/clock variance. The instrumented coarse pass (113.5 ms) was inflated
by clocks/glue; the clean loop is ~88.5-90.6 ms in all four variants, and
the production configuration (D) is the fastest. Lesson: single-pass
instrumented attribution on a volatile WSL host cannot resolve 1-2%
deltas — factorial replays with interleaved passes can.

### 2026-12-13 - Wave 2: certified whole-piece shortcut (91.6% coverage) + threading infrastructure

Advisor review #2's top path — the certified whole-piece vocabulary
shortcut — landed with the predicted magnitude. The output-cardinality
bound (~90% of pretokens finish as one ID) was the key insight: with
~5.07M initial symbols minus 4.065M merges leaving ~1.005M IDs across
914,960 BPE-reaching pretokens, most pretokens are ordinary vocabulary
pieces that BPE would resolve to a single ID anyway.

Certification (model-owned immutable bitset, built once per model):
- 240,755/240,909 eligible entries (lengths 2-16) certified by running
  baseline bpe.encode per entry and accepting ONLY exact single-ID==
  candidate results; never membership alone (review #2's binding don't).
- Construction 49.71 ms median; bitset 31,008 bytes; +11.07 ms more
  certifies lengths 17-64 but English had only 72 hits / 1,298 bytes
  there — the 16-byte ceiling stays.
- English coverage: 837,847/914,960 certified hits (91.57%), covering
  89.49% of BPE bytes. Residual BPE workload collapsed: 77,113
  pretokens (was 914,960), 361,592 merges (was 4,065,393), 1,964,879
  candidates (was 14,603,000).
- Placement after the 1-byte path, before PieceCache: certified-first
  beat cache-first (55.42 vs 49.05 median).
- T1: zztok median 55.42 MB/s (42.92-57.38, 5 trials) — +25% over the
  44.35 wave-1 baseline; tokie 68.66. Gap narrowed 1.54x -> 1.24x.
- #4 (exact 2-byte table) REJECTED by measurement: 15,124 extra skips,
  no win (50.45 vs 52.14 median) — certification already covers it.
- #2 (compact short-key index) REJECTED: 14.48 ns/attempt vs 14.14 for
  the full-hash baseline including negatives, +3 MiB. The hash lookup
  is already cheap enough; the certification hit rate is the win.

Threading (wave 2A, infrastructure milestone): persistent
caller-participating pool (src/threading/pool.zig), range-parallel BPE
(src/encode/parallel.zig: byte-balanced coarse jobs, lane-local scratch
and caches, prefix-sum ordered concatenation, atomic .space_left,
non-ASCII serial fallback, 128 KiB threshold), new C ABI
zztok_worker_set_threads + Rust adapter set_threads(n)->bool.
set_threads(1) keeps the direct path with zero synchronization.
166/166 suite; C7 differentials at 1/2/4/8 threads over randomized
boundaries and the full adversarial class; qwen 5/5 verified.
Scaling measured flat (1T 54.24 / 8T 57.35 MB/s): tokbench's ~10 KiB
encode chunks sit below any sane intra-chunk parallel threshold (the
8 KiB experiment measured SLOWER: 54.51 -> 46.79 at 8T). tokie's
345-355 MB/s native point comes from batch fan-out across input
strings (has_native_batch + encode_batch), not intra-document
partitioning. Wave 2B: encode_batch fan-out through the pool is the
T8 gate path.

Blog angle: the certification bitset is 31 KiB and the shortcut is a
two-line check — the entire 25% win came from believing an
output-cardinality bound (~90% single-ID pretokens) enough to build a
proof table, and from measuring away two "obvious" follow-ups (#4, #2).

### 2026-12-13 - Wave 3: loop specialization, batch fan-out, and the two open gates

Union state after three parallel-agent waves (all six models 5/5
verified, suite 168/168):
- T1 encode: zztok median 59.48 MB/s (58.81-63.71, 5 trials) vs tokie
  69.10 — gap narrowed 1.54x -> 1.24x -> 1.18x -> 1.16x. NOT met.
- T8 scaling: zztok native batch 1T 68.1 -> 2T 108.5 -> 4T 175.5 ->
  8T 229.1 (3.36x, 42% efficiency) vs tokie 351.1. NOT met.

What landed:
- #3 encodeGap specialization: per-gap comptime-selected cache/merge
  mode, bounded 256-range blocks with source-span byte reserves and
  unchecked emission; bpe.encodeReserved propagates the capacity
  guarantee through every kernel; checked fallback + .space_left intact
  for nonordinary models. Attribution +3.5% end-to-end.
- Algorithm default DECISION: incremental_flat looked 32% faster on the
  rebuilt residual trace standalone (12.43 vs 18.30 ms) but measured
  52.17 MB/s end-to-end vs adaptive_tiny 57.75 — the residual stage is
  too small a slice for the standalone win to survive dispatch and
  locality costs. adaptive_tiny stays default. Lesson: standalone kernel
  passes do not transfer; only end-to-end trials decide defaults.
- Wave 2B native batch fan-out: encode_batch distributes whole texts
  across pool lanes (each lane a full serial Worker, per-lane spans
  prefix-summed, ordered concatenation); has_native_batch=true; the
  driver's native-threads timing runs through encode_batch — that is
  why the scaling curve was flat until now. Differential at widths
  1/2/4/8 over 132 mixed texts + threshold-boundary members.
- Post-certification residual trace (BpeKernel): 77,113 pretokens,
  70.7% in 5-16 B, only 0.79% >16 B — a rare-vocab workload. Kernel
  ranking flipped (tiny_local now beats adaptive_tiny) but no threshold
  crossover demonstrated. #5 (hash-lookup reduction) justified: 516,018
  hash lookups at 33.73% miss + 5.43 candidates/merge on the residual.

T8 diagnosis: per-lane efficiency 79% (2T) -> 68% (4T) -> 42% (8T).
tokie holds ~71% per lane at its own width. The loss is per-text fixed
cost + shared-model bandwidth contention at 10 KiB chunks, not the BPE
kernel itself. Next wave: profile the batch path, cut per-text fixed
cost (also a T1 lever), and re-measure.

Blog angle: two "wins" died on end-to-end measurement this wave — the
incremental-flat default (standalone 32% faster, end-to-end 8% slower)
and the 8 KiB batch threshold (faster on paper, 54.51 -> 46.79 at 8T).
The certification bitset's 91.6% hit rate made the residual BPE workload
small enough that kernel-level wins no longer move the needle; the
remaining fight is per-text overhead and memory contention.

### 2026-12-13 - Wave 4a: the T8 wall is the host, not the pool — and two more measured rejections

Advisor review #3's diagnosis protocol ran before any code changed, and it
changed the plan:

- EIGHT-INDEPENDENT-WORKERS EXPERIMENT (no pool at all): 8 serial Workers
  on disjoint text splits against one shared Model reached 234.8 MB/s
  median (3.60x) — statistically identical to the pool's 229.1. The pool
  is innocent. Width curve (15 reps each): 8W 234.8 -> 12W 265.2 -> 16W
  280.2 -> 20W 311.7, per-lane rate collapsing 29.4 -> 15.6 MB/s, CPU
  work inflating 1.59x -> 1.87x. Width-20 median sits BELOW tokie's
  own-width 351.1: the T8 gap at equal width is host execution/scheduling
  saturation with rising contention, not an algorithmic deficit. Some
  reps exceed 351 (max 444) — the host is noisy, not incapable.
- Decomposition E8 = 0.866 (concurrent work inflation) x 0.798
  (callback occupancy/tails) x 0.944 (pool share). Lifecycle (create,
  set_threads, reset, destroy) and cache capacity (0..4096: 264-289,
  noise) are minor; finishJobs costs 0.28 ms — insufficient alone.
  Recoverable software loss: the occupancy and pool-share terms only.
- CertLookup (review #3's #1 path): REJECTED again, on data. Lookup
  distribution first: 914,960 attempts, only 68,065 UNIQUE keys — 92.6%
  of attempts are repeats (length-2: 98.7% repeats across 882 keys). A
  2,048-slot exact front cache (32 KiB, 2.4 ms construction, 54.8% of
  short certified hits) still LOST end-to-end: 58.91 vs 59.74 median,
  same-process A/B 86.89 vs 88.62. The ~14 ns hash is already optimal
  for this access pattern. Two consecutive "obvious" lookup wins have
  now died on measurement (review #2's full index: 14.48 vs 14.14
  ns/attempt; review #3's front cache: -1.4% E2E).
- #4 validation/added fusion dropped without building: added_scan is
  0.15% of attribution — below the review's own sub-1% don't-shave line.

Wave 4b (in flight): hash-probe memo on the residual sparse branch
(classification-first, >=10% repeat materiality gate) + batch-output
copy elimination + pool lock combining + lifecycle hardening + the
encodeJobFallible kernel-drift fix (shared destination-parameterized
ordinary-piece kernel).

Blog angle: the most valuable output of this wave is a negative result
with a clean mechanism story — certification moved the workload into
dependent irregular loads, and the host's concurrency saturation now
bounds the 8-thread gate below tokie's 20-lane point. No pool redesign
can fix that; only less work per byte (or more lanes than the gate
allows) can.

### 2026-12-13 - Wave 4b: the memo dies on classification; the scheduler stops on measurement

- HashMemo (review #3 #3): classification-first gate fired — of 516,018
  residual hash probes, only 832 (0.16%) are repeated; 99.84% are
  first-occurrence. The memo would cache nothing. STOPPED before any
  implementation. Third measured death of the "obvious" lookup family
  (full index 14.48 vs 14.14 ns; front cache -1.4% E2E; memo 0.16%
  repeats). Certification + the residual structure are now thoroughly
  explored; the ~14 ns hash is the right cost for this access pattern.
- BatchAndPool (review #3 C#2 + D + E): batch append pipeline (lanes
  accumulate in worker.ids_scratch; the ids_scratch->lane.ids copy is
  gone), pool completion+claim lock combining, lifecycle hardening
  (worker mutex spanning preparation->publication, stable pool address,
  fresh-state invariant, partial-init cleanup), the 200-round E4
  lifecycle matrix with complete-ID-sequence comparison, and the E3
  kernel-drift fix (serial and intra-text parallel now share ONE
  destination-parameterized certified/1-byte/cache/BPE kernel).
- Measurements, honestly: T1 median 62.74 (59.48 -> +5.5%); T8
  8T 215-229 vs before 227 — NO reliable improvement; finishJobs
  0.277 -> 0.436 ms (the copy elimination did not pay inside the
  measured boundary); pool share 0.946 -> 0.925. Scheduler tuning
  STOPPED on measurement, per the advisor's own rule. Suite 170/170
  incl. 10 stress reps; conformance 30/30 (t5 5/5).
- The test-order bug of the wave: an existing ABI test (112) hung off
  test 111's partially-undefined worker mutex — order-dependent state
  leak, fixed by initializing the mutex in the earlier test's model.
  Direct optimized runs passed 170/170 while zig build test still
  hung; isolation was the fix, not the lifecycle code.
- Gate state: T1 62.74 vs tokie ~69 (1.10x). T8: hardware wall
  proven (pool-free workers = pool; width curve saturates below
  tokie's own-width point). Remaining T1 levers (#8 probe
  interleaving, tiled scanner) are low-probability; the final advisor
  review decides ship-or-declare-ceiling.

### 2026-12-13 - Final review #4: SHIP both gates with performance waivers; no wave 5

Advisor review #4 closed the campaign. Verdicts:

- T1: SHIP, waiver. 62.74 vs ~69 MB/s = 90.9% of tokie. The surviving
  paths (#8 probe interleaving, tiled scanner) compound only to ~69.17
  even at optimistic endpoints — no margin against host variability.
  Practical software ceiling of the investigated design space, not a
  proof that no faster architecture exists.
- T8: SHIP, waiver. 215-229 MB/s at 8T vs tokie's 351-389 at its OWN
  width (20). The pool-free experiment (234.8 median at 8W) supersedes
  every scheduler hypothesis; the width curve saturates (20W median
  311.7 < 351.1). Empirically concurrency-limited on this host — NOT a
  proven absolute machine ceiling (tokie's higher median argues against
  one; the 444 MB/s burst proves capability, not sustainable median).
  Do NOT advertise a 1.65x equal-width deficit: that comparison was
  never measured. 230-235 MB/s is the observed eight-worker envelope.
- Correctness: PASS. 170/170 suite, 6 models x 5 corpora verified, E4
  200-round lifecycle matrix, complete-ID-sequence differentials.
  Conformance audit found no outstanding nondeterministic-ID defect;
  the worker lifecycle mutex must NOT be narrowed in future cleanups.

Retractions from reviews #2/#3 (the advisor's own list): pool
optimization as T8 recovery (dead on the independent-worker experiment);
copy elimination as a batch speedup (kept the implementation, withdrew
the claim — finishJobs 0.277 -> 0.436 ms); high lookup repetition as
cache justification (wrong criterion: avoided cost minus overhead, and
residual repetition matters more than aggregate); standalone BPE
superiority as default predictor (the 18.30 -> 12.43 ms standalone win
that lost 52.17 -> 57.75 end-to-end is decisive); the surviving scanner/
probe estimates as a combined parity budget (exploratory upper ranges,
not established gains).

Campaign arc (encode, english, tokbench): 25.5 -> 44.4 (wave 1,
+74%) -> 55.5 (wave 2, certification 91.6% coverage) -> 59.5 (wave 3,
loop specialization + batch fan-out) -> 62.7 (wave 4b). Threading:
set_threads + native encode_batch fan-out from "not supported" to a
working 8-lane pool with hardened lifecycle. Correctness held at 100%
throughout: every wave oracle-verified, t5 score-ULP bug fixed, 30/30
conformance at every landing.

Blog angle: the campaign's shape — a 2.7x total gap closed to 1.10x by
certification and specialization, then a wall that measurement proved
was the host's concurrency saturation rather than the code. The five
  retracted expectations are as valuable as the landed wins: the lookup
  family died three times on data, the faster kernel lost end-to-end, and
  the pool was innocent all along.

### 2026-12-13 - Audit #5: full-codebase performance review (four scoped audits)

The linux-perf skill was installed (GitHub path, no market registration)
and the WSL2 guest's ARMv8 PMU verified working (perf stat counts real
cycles/instructions/cache-misses/branch-misses; paranoid=2 restricts to
user-space counters). Four parallel advisor audits covered the encode
pipeline, BPE/scanner kernels, model/compiler/decode, and the Rust
adapter/ABI/worker; synthesis in bench/advisor_audit5_master.txt.

Headline findings, in priority order:
- P0 CORRECTNESS (not perf): PairRank.rankImpl packed-key aliasing —
  lookup does not validate operand width, so (0, 5<<18) collides with a
  stored (5, 0) and returns rank 0 instead of NONE. Width guard +
  regression test; fix before any perf work.
- Tier 1: startup/memory cluster (JSON pools -7.6 MiB + double-digit %
  startup; merge-resolution fusion kills 247k redundant validations;
  parallel certification -18-32 ms; certification artifact for repeated
  loads); trusted-UTF-8 ABI (the ONLY genuine T8 lever left — batch
  validation is serial caller-thread work outside the parallel region,
  3-7% of T8 wall); direct decode into Rust-owned output (tens of %
  decode); packed BytesToId slots (T1 +1-4%, replaces the authoritative
  index — explicitly different from the three rejected speculative
  accelerators).
- Tier 2: direct-hit cursor residency, two-byte dense transition before
  vocab lookup, SWAR letter detection, incremental fusion, probe
  pipelining (now PMU-measurable), native T1 batching, bounded scanner
  sink, Unicode large-text parallelization, reservation tightening,
  heap cap 2n, decode scratch-exhaustion fixes, count sinks, cache
  generation tags, worker trim.
- Correct-but-wasteful lists from all four audits archived (partition
  divisions, double validations, heap overreservation, scanner
  reclassification, double JSON traversal, 2,304 redundant lane table
  builds, ...).

The audits agreed on measurement discipline: interleaved paired runs,
no standalone-win claims (three deaths + the incremental_flat reversal),
and per-finding kill criteria with fast discriminating measurements.

### 2026-12-13 - Perf evidence + advisor analysis: where the six models actually spend time

The linux-perf skill's workflow ran over all six models (english +
chinese, ARMv8 PMU, diagnostics separated from perf runs; reports in
metrics/perf-model-report/). Advisor analysis: bench/advisor_perf_analysis.txt.

Absolute cost ranking (equal-sized english encodes): T5 consumes 52.9%
of the six-model total, BERT 20.3% — the four BPE models combined are
only 26.8%. Headlines:

- T5: 7.61 MB/s, 95% self-time in unigram.encodeGap, IPC 1.59, 61%
  backend stalls, 12.78 L1D refills/byte (17x the others). Chinese T5
  is 5.63x faster than english T5 — input-dependent unigram processing.
  Most conspicuous data-locality problem in the suite; line-level
  profiling mandated before any rewrite.
- BERT: 19.87 MB/s, highest instruction count (58.98B, 8.7x qwen) at
  IPC 5.42 — an excessive-work problem: wordpiece.encodeGap 47.2%,
  nfd.appendDecomposed 17.4%, mem.eql 12.2%. ASCII decomposition
  bypass is the lever (halving NFD ~ +9.5%).
- GPT2/Llama/DeepSeek scanners: 45-67% of encode time; letterRunEnd
  26-34%; DeepSeek executes 23.55B instructions (2.4x gpt2) at IPC 3.95
  — too much predictable code, including 26.1% numberRunEnd. The Qwen
  ASCII fast path never covered these grammars; porting the strategy
  (grammar-specific, NOT transplanting qwen rules) projects +10-16%
  each at a 20% scanner cut — the highest-confidence cross-model win.
- Qwen: pre_tokens 68.9%; encodePreTokenImpl 20.6% + lookupHashRank
  19.6% with 49% backend stalls; negative rank lookups generate 51.8%
  of all probes. Probe PIPELINING strengthened (independent accesses,
  not repeated keys — distinct from the dead memo). Cursor residency
  remains assembly-gated.
- Cache verdict: KEEP as-is. hash_reuses == insertions on every pass;
  insertions - replacements = 4,095-4,096 on every model = the 90%
  replacement rate is mechanically a cold direct-mapped cache filling
  once, not policy failure; consistent with the capacity-sweep noise.
  The 44.69% english hit rate is conditional on reaching the cache —
  certification already removed most of the workload.
- P0 (PairRank packed-lookup aliasing) fixed and verified before all
  of this (width guard + regression test, suite 171/171).

Revised advisor ranking: #1 scanner grammar specialization (gpt2/llama/
deepseek), #2 T5 unigram locality investigation, #3 rank-probe
scheduling, #4 BERT normalization bypass, #5 trusted-UTF-8 ABI. Dead
paths remain dead. First moves: DeepSeek ASCII classifier fast path;
T5 encodeGap line profiling; Qwen rank-probe interleaving A/B.

### 2026-12-13 - Wave 5: the five ranked paths, measured, judged, reverted where unproven

Five parallel agents, disjoint file ownership, one measurement-kill, two
judge reverts. The campaign's process contract earned its keep twice.

**Item 1 — grammar-specific scanner specialization (APPROVED, kept).**
The Qwen ASCII strategy ported to gpt2/llama-3/deepseek-v4: first-byte
AsciiByteClass dispatch + SIMD run detection per grammar, five fast
matchers. One crash found in union testing: the shared `.punctuation`
class includes ASCII controls, so the space-prefixed DeepSeek branch fed
`deepseekPunctuationEndFast` a non-P/S successor and tripped its entry
assert (exhaustive differential test caught it — the tests earn their
keep). Fix: guard the successor, restart the reference matcher at the
original token start. Result (engine API, 9 iters, english):
deepseek 39.2 -> 84.7 MB/s (+116%), llama 56.2 -> 86.0 (+53%),
gpt2 89.5 -> 112.5 (+26%). DeepSeek needed ~80% scanner-cost reduction
to explain its gain (scanner was 67% of its time) — plausible for
replacing general matching machinery, flagged for absolute cycles/byte
confirmation. Chinese gpt2 -6% unresolved (other chinese models improved).

**Item 2 — T5 unigram locality (APPROVED, kept).** The methodology
model: line-profile FIRST (~80% of encodeGap samples in the linked trie
sibling walk, edge-byte compare 53.4%), then change the representation
only — sibling chains compacted into adjacent edges, Viterbi untouched.
Isolated A/B 1.24x median, L1D refills -70%, instructions UNCHANGED;
engine english +19.1%, refills/byte 12.78 -> 3.64, IPC 1.59 -> 1.92.
Independent measurements agreed on direction AND mechanism. encodeGap
is still 93.5% of t5 — a second-pass profile is the next candidate,
not another speculative trie redesign.

**Item 3 — rank-probe pipelining (KILLED by its own experiment).**
Coverage was adequate (42.7% of merges had two independent hash
queries), the differential was exact, PMU showed -3.17% instructions —
and adaptive_tiny was +6.80% SLOWER, incremental_flat +3.28% SLOWER
across paired pinned trials. Fewer instructions did not translate;
backend stalls rose. Reverted before landing. The advisor's "kill
quickly" criterion fired exactly as designed: the paired timing result
outranks the instruction-count improvement. Do not revisit.

**Item 4 — BERT ASCII normalization bypass (JUDGE-REFUSED, reverted).**
Landed with +20.9% english / +17.1% chinese and exhaustive 1-/2-byte
ASCII differential coverage. The advisor approved the COMBINED change
but computed the kill-shot: appendDecomposed absolute cost was
UNCHANGED (0.174/19.87 = 8.76 ms/MB before; 0.211/24.04 = 8.78 after) —
the higher self-percentage is exactly what accelerating everything else
produces. The gain is unattributed between the normalization bypass and
the added-token first-byte gate. Two independent judge runs: REJECT,
P(approve)=0.000 both times. Reverted (20d567e). Re-landing path: the
advisor's four-way A/B (baseline / normalization-only / gate-only /
both) plus ASCII fast-path hit-rate measurement; if normalization-only
shows no gain, delete the specialization rather than carry it.

**Item 5 — trusted UTF-8 ABI (JUDGE-REFUSED, reverted).**
Correctness evidence was encouraging (parity tests, 1/2/4/8 threads,
malformed rejection preserved), but the measurement design was flawed:
the engine-API harness NEVER exercises the trusted entry, so its
-3.1%/-9.6% qwen results prove nothing about the trusted path; the T1
gate trial moved zztok +1.5% (noise) while the comparator tokie moved
+8.2%. The historical validation share (2.55-5.33%) implies an
idealized complete-removal ceiling of only 2.6-5.6% — and even +7% on
the 311.7 MB/s T8 ceiling stays below tokie's 351. Two judge runs:
REJECT, P=0.000. Reverted (916a673). Re-landing path: the advisor's
three-arm experiment (parent / forced-checked / trusted, same
executable, paired, pinned) with a lower 95% confidence bound above
zero on T/C before the ABI surface ships as a demonstrated
optimization.

**Gates.** Suite 175/175 direct (protocol-mode WSL flake bypassed per
established procedure); conformance 6 models x 5 corpora verified 30/30
before AND after the wave; reps-1 matrix numbers rejected as noise
(gpt2 english 119->87.8 but chinese 48->55.2 — the 9-iteration engine
harness and reps-5 T1 are the instruments). T1 gate after wave: zztok
63.7 vs tokie 73.9 (gap 16%); the wave did not close it — qwen was
untouched by the approved items except item 5 (refused).

**Measurement lessons logged.** (1) Whole-wave comparisons are not
per-commit attribution — isolated reruns of the regressions
(qwen chinese -9.6%, gpt2 chinese -6.0%, bert agentic 58.2->43.9) are
demanded before further qwen work. (2) Self-time percentages mislead:
use absolute ms/MB (self_fraction / throughput). (3) A harness that
does not execute the changed code path cannot validate it. (4) A judge
that contradicts its own rubric still decides — record the conflict,
execute the decision, keep the re-landing path.

**Next candidates (advisor-ranked).** P0: resolve item-5 attribution +
qwen regression measurement before more qwen code. Then: qwen
lookupHashRank+encodePreTokenImpl (45.5% self, gate-critical); qwen
chinese encodeReserved+lookupHashRank (61.9% self); T5 second-pass
encodeGap profile; BERT four-way attribution A/B; deepseek
splitWithGrammarOptions wrapper overhead vs inlined work.

### 2026-12-13 - Hardware identification corrected: the guest sees E-cores; the P-cores are X925 and unreachable by pinning

User correction, verified: the host is heterogeneous (10x Cortex-X925 P +
10x Cortex-A725 E). The WSL2 guest reports 20 uniform vCPUs as A725
(part 0xD87; X925 would be 0xD85 per Linux cputype.h) - Hyper-V flattens
the CPUID, so lscpu's "Cortex-A725" label was literally correct about the
guest and wrong about the machine. Consequences, measured:

- Per-vCPU probe (qwen english, reps 2, taskset-pinned): 44.8-69.5 MB/s,
  a 1.55x spread, fast set {1,4,6,8,13,19} - consistent with some vCPUs
  landing on P-cores, but not a clean contiguous cluster.
- ABBA-balanced placement trials (fast v1 vs slow v16, zztok/tokie both
  engines, reps 5): ratios 0.885/0.844 (fast) and 0.865/0.701 (slow) -
  nominally identical placements disagree by up to 0.18 in ratio, and
  tokie hit 73.8 MB/s on the "slow" vCPU. The hypervisor's vCPU-to-physical
  mapping is not stable or verifiable from inside the guest.
- Therefore: the T1 variance previously attributed to "WSL host noise"
  (zztok 44.9-63.7, tokie 58.5-73.9 across trials) is very largely P/E
  placement roulette. Engine-vs-engine ratios within one run remain fair
  (both engines see the same scheduling); absolute values and the gate
  ratio carry the caveat.
- The T8 waiver is relabeled: hardware-bound ON THE MIXED-SCHEDULING
  SAMPLE SET, not necessarily on the machine. On consistent P-core
  placement the ceiling could be higher - unverifiable from this guest.
- Action for true performance-core numbers: run natively on the host, or
  pin the P-core cluster at host level. Until then every number in this
  repo keeps its "WSL mixed-core scheduling" qualifier.

### 2026-12-13 - HF Jobs: the whole engine ships to x86_64 cloud silicon and stays correct

The tokbench harness now runs as a Hugging Face Job on the `cpu-upgrade`
flavor (AMD EPYC 7R13, Zen 2, x86_64, 8 vCPU) from a container image built
by kaniko on `t4-small`. The pipeline: stage the repo (68 MB: source, the
vendored tokbench workspace, the five headline corpora) -> `hf buckets sync`
-> `hf containers build --job` (kaniko) -> `hf jobs run`. Toolchain pins in
the image: Zig 0.17.1 (official tarball) and Rust 1.100.0 (rustup), matching
the local reference; the engine's `build.rs` drives `zig build lib` inside
the kaniko build, and the runtime image carries only the binary, the `.so`,
the data, and `perf`.

Two build failures were the whole debugging story, both environmental:
1. `linker 'cc' not found` — `debian:bookworm-slim` ships no C compiler, and
   Rust build scripts (proc-macro2/serde_core/quote) plus the final link need
   one. Fix: `build-essential` in the builder stage. Zig bundles its own
   compiler, so it was never the problem.
2. The first run attempt pulled a non-existent image (the build had failed);
   deploy.sh now checks the build's own exit status (`PIPESTATUS[0]`, since
   `| tail` masks it) and aborts before the run.

Results (reps 3, all engines verified against the hf-tokenizers oracle where
possible) are in `bench/hf-jobs-cpu-upgrade-v1.csv`. Headlines:
- zztok is **correct on all six models** on x86_64 (verified=True everywhere).
- zztok beats tokie on qwen35-4b (20.3 vs 10.4), llama-3 (19.8 vs 10.7), and
  gpt2 (36.0 vs 35.0).
- tokie reports **verified=False** on deepseek-v4, llama-3, and qwen35-4b —
  its token counts diverge from the HF oracle there (a tokie correctness gap,
  not a zztok one).
- zztok trails tokie on bert-base-uncased (7.4 vs 33.0) and t5-base
  (5.5 vs 17.5) on x86_64.

The absolute x86_64 numbers sit well below the aarch64 ones (qwen zztok 20.3
here vs 44-63 locally) for two reasons: the cloud EPYC single-core is slower
than the local X925, and — the key architectural finding — **Zig's default
x86_64 target emits SSE2, not AVX2**. zztok's portable `@Vector` SIMD
auto-lowers to 128-bit SSE2 here. An AVX2 build (256-bit) is the obvious
next lever for the compute-bound models (bert wordpiece, t5 unigram), and is
tracked as separate work, not part of this deployment.

`perf` is installed in the image but the PMU is unavailable inside the
container (expected); the entrypoint probes and degrades quietly.

### 2026-12-13 - AVX2 as a compile-time floor on x86_64; the cloud noise floor

Zig's default x86_64 target is baseline SSE2, so the first HF Jobs image
(v1) ran zztok's portable `@Vector` SIMD at 128-bit. To make AVX2 the
minimum required feature for modern AI workloads, two changes:

1. `build.zig` adds `avx2` to the target query's `cpu_features_add` whenever
   the resolved arch is x86_64 (`Feature.Set.addFeature(@backingInt(
   Target.x86.Feature.avx2))`, then `resolveTargetQuery`). This is the
   primary mechanism — the build can no longer silently emit SSE2.
2. `src/abi.zig` carries a comptime guard: an x86_64 build whose target
   lacks AVX2 hits `@compileError`. This is the literal "compile-time
   enforcement" and a safety net if the build.zig logic is ever bypassed.

Verified locally (Zig 0.17.1, aarch64 host):
- aarch64 `zig build lib` unaffected (guard is x86_64-only).
- x86_64 cross-build (`-Dtarget=x86_64-linux-gnu -Doptimize=ReleaseFast`)
  succeeds — the guard passing *is* the proof AVX2 is on — and the resulting
  `.so` disassembles to **2,376 ymm-register references** and 3,868
  VEX-encoded instructions (real 256-bit codegen: `vmovdqu …,%ymm0`,
  `vpxor`, `vpor`, `vptest`).
- The guard fires without AVX2: an isolated snippet compiled for x86_64
  baseline errors with `zztok requires AVX2 on x86_64`. (Note `-Dcpu=-avx2`
  alone is malformed — the subtract syntax needs a model name, e.g.
  `baseline-avx2`; the configurer rejects the empty model.)

The v2 image (AVX2) was rebuilt and the benchmark rerun on cpu-upgrade
(`bench/hf-jobs-cpu-upgrade-v2.csv`). The honest result: **cpu-upgrade's
run-to-run variance swamps the AVX2 effect in single runs.** The control
engine hf-tokenizers — identical code in v1 and v2, untouched by the change
— swung ±46% between the two runs (gpt2 1.91→1.04, qwen 1.36→0.73,
deepseek 1.13→0.72 MB/s). Normalizing zztok by hf-tokenizers (cancels
machine speed within a run) gives an AVX2-effect estimate of gpt2 **+87%**
(zztok held ~36.6 MB/s while the control halved — the clearest real signal),
bert +30%, qwen +24%, but deepseek −7%, t5 −7%, llama −25% — all within the
noise. A definitive per-model AVX2 number needs an interleaved multi-run
comparison (v1/v2 alternating, several rounds) to average the cloud drift;
a single v1-vs-v2 pair cannot separate codegen from tenant load.

### 2026-12-13 - Runtime ISA dispatch: one universal .so, and the native-width proof

The "AVX2 compile-time floor" above is the wrong model for a library that has to run anywhere. A Zen2 host has no AVX512, a baseline host has no AVX2, and one `.so` must not SIGILL on either — or refuse to load. Replaced the floor with a runtime ISA ladder: every tier is compiled and linked, and the widest tier the host actually provides is selected at init.

**Per-tier objects.** One target per compile is a hard Zig/LLVM limit — you cannot auto-vectorize a single binary to multiple ISAs — so each tier is its own object with its own target flags, making the instructions genuine for that ISA:

| arch | tiers (compiled per-object) |
|------|------------------------------|
| x86_64 | `sse2` (baseline) → `avx2` (+avx2) → `avx512` (+avx512f/bw/vl/dq) |
| aarch64 | `scalar` (portable `@Vector`) → `neon` (+neon) → `sve` (+sve) → `sve2` (+sve,+sve2) |

Each tier exports the same C-ABI seam (`chunk_width`, `classify_chunk`) behind a `kernel.Vtable` (`include/zztok.h` + a Zig `extern struct` mirror). Dead tiers stay linked-but-uncalled; the scalar/SSE2 tier is the guaranteed-callable floor.

**Runtime detection.** x86 reads CPUID and gates on OS support before dispatching: AVX2 needs OSXSAVE + AVX + YMM state (`XCR0 & 0x6`); AVX512 additionally needs opmask + both ZMM halves (`XCR0 & 0xe6`) and the F/DQ/BW/VL leaf-7 bits. `XGETBV` is only executed after CPUID reports OSXSAVE (it faults otherwise). aarch64 reads `getauxval(AT_HWCAP/AT_HWCAP2)` for ASIMD/SVE/SVE2. `selectTier` walks the ladder top-down. Detection is a pure `evaluateFeatures(max_leaf, leaf1_ecx, leaf7_ebx, xcr0)`, unit-testable against synthetic CPUID/XCR0 values without privileged instructions.

**Native widths — the whole point.** Each tier classifies at its ISA's native vector width. The x86 classifier is one comptime-width function — `classifyChunk(width)` instantiates `@Vector(width, u8)` at 16/32/64 — so the same source lowers to SSE2/AVX2/AVX512. aarch64 scalar/neon run 16-byte chunks (NEON's native 128-bit); sve/sve2 query the hardware vector length at runtime (`cntb`) and are VL-agnostic.

**The "is avx512 really 512-bit?" audit.** A disassembly of the avx512 tier once read as ~969 instructions with ~80 `ymm` refs and no `zmm` — which would mean the 512-bit tier was secretly running 256-bit, defeating the ladder. An advisor review ranked the causes: (1) a non-LLVM Zig x86 backend splitting EVEX, (2) missing target features, (3) LLVM vector-width policy, (4) `@Vector(64, bool)` refusing to lower to a mask register.

The decisive test is a three-line probe — does `@bitCast(block < splat(thr))` over `@Vector(64, u8)` emit `zmm`? Under `-O ReleaseFast` for x86_64:

```asm
vpbroadcastb zmm1, edi
vpcmpltub   k0, zmm0, zmm1
kmovq       rax, k0
```

It does — full 512-bit into a mask register, on both znver4 and icelake_server. And `builtin.zig_backend` is `stage2_llvm`: Zig 0.17.1 hands x86_64 codegen to LLVM, so hypothesis (1) is dead on arrival. The real objects tell a different story:

| tier | object registers | mask extraction | verdict |
|------|------------------|-----------------|---------|
| sse2 | 40 `xmm`, 0 ymm/zmm | `pmovmskb` | native 128-bit |
| avx2 | 25 `ymm`, 0 zmm | `vpmovmskb` | native 256-bit |
| avx512 | 14 `zmm`, 2 ymm | `kmovq` + `korq` | native 512-bit |

The avx512 body is `vmovdqu64 zmm0` → `vpcmpltub`/`vpcmpeqb`/`vpcmpgtb` producing k0–k5 → `kmovq` stores + `korq` logic. The two stray `ymm` are 32-byte `ClassMask` struct copies, not the classification.

**Verdict.** No rewrite. The ladder is native-width end to end; the earlier "256-bit avx512" reading did not reflect the tier as currently built. The advisor's own conclusion held — fix the codegen configuration, defer the handwritten assembly — and the configuration was already correct. The mixed-width tail is not an open idea — it already ships and is exhaustively tested. The runtime ladder (`dispatch.zig` + `ladder.zig`) retains the widest tier plus exactly one narrower step (AVX512→AVX2, SVE→NEON) and drops to the scalar oracle (`classifyChunkPortable`, any length ≤ 256) for a range shorter than every kernel width, so a non-multiple-of-width input decomposes as widest chunks → one narrower chunk → scalar tail. `classifyNext` only ever selects a width that fits the remaining bytes, and `ascii.zig` proves every start×length pair against the scalar oracle with no overreads. The "AVX512 bulk → AVX2 remainder → scalar prolog" shape is exactly what runs today.

## 8b. Local aarch64 baseline — A725 ×20, SVE2 tier (2026-12-13)

The first full post-dispatch measurement on the development host (Cortex-A725,
SVE2 available; AUTO selects the sve2 tier). Phases: conformance matrix, an
attempted per-tier benchmark (retracted below — the pin did not reach the
encode path), thread scaling. All numbers tokbench medians, MB/s, 5 corpora ×
3 reps unless noted.

**Phase A — conformance (AUTO, zztok vs tokie vs hf-tokenizers oracle).**
zztok verified 5/5 on all 6 models. Headline wins: qwen35-4b 41.6 vs tokie
29.4 (+42%), llama-3 66.9 vs 39.5 (+69%). Losses: gpt2 (tokie 123.1 vs 76.1),
deepseek-v4 (46.9 vs 43.7), bert-base-uncased (72.2 vs 18.2), t5-base (39.8 vs
14.8). tokie itself reports verified=false on 3 models (qwen35-4b, llama-3,
deepseek-v4) — its own token counts diverge from the oracle; zztok does not.

**Phase B — per-tier attempt: INVALID, retracted.** Tiers were pinned through
the C ABI via a new `ZZTOK_BACKEND` env knob in the tokbench adapter and
benchmarked scalar/NEON/SVE/SVE2 per model. The table that came out *looked*
like model-dependent tier optima (qwen best on SVE2, gpt2 best on NEON,
llama-3/deepseek best on scalar). **Those readings are noise, not tier
effects, and are retracted.** Root cause, found by code audit after the fact:

- `zztok_worker_new` maps *every* explicit tier request (NEON/SVE/SVE2/AVX2/
  AVX512) to the legacy `Worker.Backend.scalar` — the comment says it plainly:
  "Worker.Backend remains the legacy scalar/unsupported switch. ISA choice
  lives in dispatch.zig." The pin only runs an availability check.
- `Worker.backend` is **never consumed in the encode hot path**. The scanner
  always calls `dispatch.classifyNext`, which uses the process-wide AUTO
  selection. On A725 every pin ran the identical SVE2 ladder.
- So all four "tier" columns measured one configuration. The spread across
  consecutive identical-config runs — qwen 42.6/50.0/44.1/56.7 MB/s (33%),
  gpt2 56.1/88.5/65.5/68.0 (58%) — is pure machine variance. WSL2 A725 encode
  throughput swings ±30% run to run; any per-tier claim from single runs is
  unfounded.

What survives: Phase A conformance and Phase C thread scaling both exercise
the AUTO path — the shipping path — so their numbers stand. Real per-tier
evidence needs a genuine dispatch override (a forced-tier seam in
`dispatch.zig` that `detectSelection` honors) plus interleaved, higher-rep
measurement to beat the variance. That is the next implementation item, not a
conclusion.

**Phase C — thread scaling (qwen35-4b, AUTO, 5 corpora, `--max-threads`).**
1T 44.2 → 4T 60.6 (+37%) → 20T 55.0 MB/s. Scaling peaks at 4 threads and
*degrades* at 20: the worker pool is oversubscribed on a single corpus stream
(per-worker model caches + sync overhead). Encode threading is a throughput
lever for many concurrent requests, not a single-stream multiplier.

**HF Jobs v3 — the dispatch build on x86 (5 × cpu-upgrade, AMD EPYC 7R13 /
Zen 2).** Five parallel jobs, five machines, same image (`v3`, built from the
runtime-dispatch commit). Zen 2 has no AVX512, so dispatch selects the **AVX2**
tier on every machine — the ladder's x86 midpoint, exactly as predicted. All
five jobs completed. zztok verified **30/30** (6 models × 5 machines); tokie
verified 18/30 — `verified=false` on qwen35-4b, llama-3, and deepseek-v4 on
*every* machine (its own token counts diverge from the oracle: e.g. qwen
305394 vs 305387). zztok token counts match the oracle everywhere.

Per-model medians across the 5 machines (MB/s):

| model | zztok | tokie | ratio | verified (zztok / tokie) |
|---|---|---|---|---|
| qwen35-4b | **18.6** | 10.2 | **+82%** | ✓ / ✗ |
| gpt2 | **37.3** | 34.5 | +8% | ✓ / ✓ |
| llama-3 | **18.9** | 10.7 | **+77%** | ✓ / ✗ |
| deepseek-v4 | 11.2 | **13.5** | −17% | ✓ / ✗ |
| bert-base-uncased | 7.1 | **31.5** | −77% | ✓ / ✓ |
| t5-base | 5.4 | **15.9** | −66% | ✓ / ✓ |

Readings:

1. **The headline model is where it counts**: on Qwen3.5-4B zztok is +82% over
   tokie *and* the only verified engine besides the oracle. tokie's three
   unverified models are a conformance failure on its side, not ours.
2. **Machine variance is large even on identical hardware**: qwen spans
   11.8–20.0 MB/s across the five Zen 2 machines (70%). Single-machine numbers
   (including the earlier v2 run) are not trustworthy; the 5-machine median is
   the honest estimate. This is the same ±30% variance seen locally on A725.
3. **The losses are real and model-shaped**: deepseek-v4, bert, and t5 favor
   tokie. bert/t5 are WordPiece/sentencepiece-shaped workloads where tokie's
   pre-tokenizer is tuned; deepseek-v4's MLA-style vocab favors tokie's merge
   path. These are the next optimization targets, not conformance problems.
4. **The dispatch build is conformant on x86**: 30/30 verified proves the
   runtime ladder (AVX2 tier on Zen 2) produces oracle-identical tokens on
   real cloud hardware — the no-SIGILL/native-width design holds end to end.

## 8c. Per-tier remeasurement with the working pin (A725, 2026-12-13)

With the tier pin now wired through `dispatch.requestTier` (commit
`f517e66`), the per-tier question was re-measured properly: 3 **interleaved**
rounds (each round cycles scalar→neon→sve→sve2 so machine drift hits every
tier equally) × 2 models, threads=1, reps=7, english+agentic-swe. Medians and
spreads across the 3 rounds:

| model | tier | median MB/s | min–max | spread | verified |
|---|---|---|---|---|---|
| gpt2 | **scalar** | **110.0** | 105.0–113.1 | 7% | ✓ |
| gpt2 | sve | 107.0 | 91.6–108.7 | 16% | ✓ |
| gpt2 | neon | 91.4 | 90.9–92.8 | 2% | ✓ |
| gpt2 | sve2 | 89.0 | 82.4–105.6 | 26% | ✓ |
| qwen35-4b | neon | 90.9 | 48.6–91.5 | 47% | ✓ |
| qwen35-4b | sve | 73.6 | 65.9–89.8 | 33% | ✓ |
| qwen35-4b | sve2 | 65.8 | 62.8–79.5 | 25% | ✓ |
| qwen35-4b | scalar | 62.7 | 45.3–64.3 | 30% | ✓ |

Findings, in decreasing confidence:

1. **Correctness is tier-independent.** Every tier — scalar, neon, sve, sve2 —
   is `verified=True` on both models across all rounds. The differential gate
   (oracle-identical tokens) holds for the whole ladder on real corpora. This
   is the solid result.
2. **On gpt2 the data is stable and scalar wins.** Scalar (110 MB/s, 7% spread)
   beats every SIMD tier; neon and sve2 trail at ~90. gpt2's pre-tokenizer
   emits many *short* ASCII runs, so the per-run SIMD cost (vtable indirect
   call + `.tbl`/predicated prologue) is never amortized — the portable scalar
   compare path is simply faster. This is reproducible, not noise.
3. **On qwen35-4b the ranking is noise-limited.** Medians hint neon > sve >
   sve2 > scalar, but a 25–47% spread across rounds means the order is not
   resolvable on this host with wall-clock timing. One round collapsed for
   scalar/neon/sve while sve2 rose — not uniform drift, just ±30–40% per-run
   variance. No firm tier ranking can be claimed from it.
4. **"Widest = fastest" is falsified.** AUTO picks the widest tier (sve2 on
   A725), yet sve2 is the *slowest* tier on gpt2 and not the median leader on
   qwen. The optimal tier tracks the run-length distribution: long ASCII runs
   (qwen prose) favor wide classify; short runs (gpt2 tokens) favor scalar.
5. **Dispatch implication.** The cost model should be run-length aware rather
   than "pick the widest." But wall-clock on this WSL2 host cannot resolve the
   qwen ordering — a cycle-counted (perf) measurement per tier would be needed
   before tuning the model on qwen. The gpt2 scalar-wins result is stable
   enough to act on; the qwen result is not.

The measurement infrastructure, not the kernels, is the current bottleneck for
tier decisions: the spread between identical-config runs rivals the spread
between tiers.

## 8d. Optimization waves — five targeted tracks (2026-12-13)

After HF v3 (8b) + per-tier remeasurement (8c) + a perf-attribution pass isolated
deepseek-v4 / bert / t5 as the losses, five optimization tracks were designed — each
touching only its model's code path so the winners (qwen35-4b / gpt2 / llama-3) could
not regress. Orchestrated as two parallel waves of subagents; every track cleared the
full correctness gate before commit.

### Perf attribution that drove the tracks

A pure-zztok encode harness (load once, encode in a tight loop — isolates encode from
model load + tokbench overhead) under `perf record` showed three distinct bottlenecks:

- **t5-base** — `findEdge` 48.7% of encode: a serial sibling-chain walk in the Unigram
  trie (Viterbi child lookup). An algorithm problem, not codegen.
- **bert-base-uncased** — NFD 25.4% inclusive, `canonicalDecomposition` 11.8%: normalization
  runs *per gap*, so one accented char pushes a whole English gap through Unicode decomposition.
- **deepseek-v4** — the 3-pass materialized scanner (digit→CJK→general, each re-scanning)
  + BPE page-churn (~14% tlb_flush).
- The winners sit on the byte-level BPE merge path (`lookupHashRank` / `incrementalFlatCore`)
  — already efficient; untouched.

A libc-tuning probe (glibc mmap fully disabled, `MALLOC_MMAP_MAX_=0`) proved the churn is
*not* glibc: zztok allocates via Zig's `page_allocator` (`abi.zig`), which mmaps/munmaps per
allocation and bypasses malloc tunables (tlb_flush stayed ~13%). The fix is buffer retention
or an allocator-policy change, proved by instrumentation first — not a libc knob.

### The five tracks

| track | file | change | isolation |
|---|---|---|---|
| T1 | unigram/viterbi.zig | adaptive indexed trie children (empty/small/sorted/dense; dense [256] table for high fanout) | unigram only |
| B1 | wordpiece/nfd.zig | ASCII-run fast path inside mixed NFD + ASCII-cp short-circuit in appendDecomposed | wordpiece only |
| D1 | encode/scanner.zig | DeepSeek streaming scanner (allocation-free range iterators; CJK bypass for proven-ASCII) | deepseek branch |
| B2 | wordpiece/normalizer.zig | ASCII action-table normalization (bulk copy; no decode/NFD/tables for ASCII) | wordpiece only |
| T2 | unigram/viterbi.zig | Aho-Corasick multi-pattern enumeration (original trie kept as fallback) | unigram only |

### Ablation methodology — and the contamination it caught

The first baseline was captured *while subagents were running* and came out
contention-contaminated — it made the winners look +16-22% "improved" though Wave 1 never
touched their paths. A controlled paired experiment (stash → rebuild clean pre-change .so →
measure on the idle machine → restore → rebuild → measure) replaced it. Both sides idle,
ReleaseFast, same harness, median of 3 runs. Discipline adopted journal-wide: **a baseline
taken under load is not a baseline.**

### Results (clean paired ablation; encode-only MB/s, 5.2MB english corpus, median of 3)

| model | pre | post-W1 | post-W2 | cumulative | attributed to |
|---|---|---|---|---|---|
| bert-base-uncased | 19.2 | 23.9 | 40.1 | **2.08x** | B1 +24%, then B2 +59-68% |
| t5-base | 9.5 | 15.1 | 14.9 | **1.57x** | T1 +59.5%; T2 neutral |
| deepseek-v4 | 81.1 | 84.4 | 85.7 | 1.06x | D1 +4.1% |
| qwen35-4b | 81.8 | 84.7 | 83.0 | 1.02x | winner (D1 shared-codegen side-effect in W1) |
| gpt2 | 104.6 | 112.0 | 107.9 | 1.03x | winner |
| llama-3 | 84.7 | 86.7 | 82.9 | ~1.0x | winner (noise) |

- **B2 was the surprise**: predicted ~9-10%, delivered +59-68% in Wave 2 — bert went from
  the worst model to 2.08x cumulative. The per-gap NFD specialization was far more valuable
  than modeled.
- **T1 exceeded its top prediction** (32-58% predicted → +59.5% actual).
- **T2 did not pay (honest miss)**: the Aho-Corasick automaton is bit-identical (780-input
  exhaustive differential) but neutral-within-noise on t5 (0.96-0.99x). After T1 made child
  lookup fast, the traversal T2 optimizes is no longer the bottleneck, and the automaton's
  failure-link/buffering overhead cancels the enumeration savings — the exact risk flagged in
  the design review. *Verdict: REVERT (advisor + judges unanimous) — see below.*
- **Winners did not regress** (the regression gate). D1's scanner.zig refactor had a positive
  shared-codegen side effect on the BPE winners in W1 (qwen +3.5%, gpt2 +7%, llama +2.4%);
  oracle ids_hash match confirms semantics unchanged.

### Correctness gates (green, both waves)

`zig build test`: 190 tests (tier_differential across ISA tiers; conformance over the
6-model × corpus matrix; T1 exhaustive node×256; T2 780-input exhaustive differential; B2
normalized-byte differential). HF-oracle conformance: zztok ids_hash exactly matches
hf-tokenizers for all 6 models on english + agentic-swe + chinese.

### Blockers and overcomers (this wave)

- **Leaked edit markers**: a subagent's edit tool emitted stray `@@` lines into viterbi.zig
  twice (`@` is Zig's builtin prefix, so `@@` is an invalid token). Caught by `zig fmt` + a
  grep sweep; removed. Lesson: grep for tool artifacts after agent edits.
- **Contaminated baseline**: caught by the winner-regression gate (winners "improved"
  impossibly); fixed by the controlled paired experiment.
- **T2 neutrality**: an honest miss — implemented + verified correct, but the predicted gain
  did not materialize. Documented, not hidden.

### Review verdict + T2 revert (advisor + judges)

The advisor reviewed the full diff + clean ablation; the judges independently validated each
track on three atomic facts (throughput improved? output correct? advisor-keep?). Unanimous:

| track | improved | correct | advisor-keep | verdict |
|---|---|---|---|---|
| T1 | yes | yes | yes | KEEP |
| B1 | yes | yes | yes | KEEP |
| D1 | no | yes | yes | KEEP (structural) |
| B2 | yes | yes | yes | KEEP |
| T2 | no | yes | no | REVERT |

- **D1's +4.1% is not a clear throughput win** — the judge scored "improved" 0.00 and the
  advisor called it "a plausible modest improvement, not clearly outside noise." D1 is kept for
  the structural benefit (eliminating intermediate range arrays without touching the grammar's
  isolation structure), not the throughput claim. (The "far outside noise" phrasing used for D1
  earlier was overstated; corrected here.)
- **T2 reverted**: bit-identical but benefit-free. Advisor rationale: T1 made the traversal cheap
  enough that Aho-Corasick's failure-link + candidate-replay overhead and its 8N-byte persistent
  memory cost outweigh it, and "disabling the switch is insufficient" (model-load work + memory
  persist) — so a production revert, not a default-off flag. viterbi.zig was restored to the
  T1-only state (commit adaa04a), keeping B2/normalizer.zig. Re-verified: zig build test green,
  HF-oracle ids_hash exact on all 6 models.
- **Advisor's forward look**: a better future T2 is an end-ordered Viterbi relaxation needing no
  candidate replay (Aho-Corasick's longest-first terminal order is exactly the tie-break order
  Viterbi wants) — a fresh experiment, not a reason to keep the current T2.

### Advisor's recommended follow-ups (surfaced, not yet done)

1. D1: `errdefer out.shrinkRetainingCapacity(...)` so a mid-input malformed-UTF-8 error cannot
   leave partially-appended splits in the caller's buffer ("essentially no success-path cost").
2. Differential hardening: DeepSeek mixed-Unicode-number cases; direct NFD-byte tests (accent
   stripping can mask canonical-ordering bugs); sparse/randomized T1 child-layout tests; commit
   the B2 normalized-byte differential as a regression test.
3. DeepSeek next: skip ASCII nondigit spans in the digit iterator (the big SIMD opportunity —
   hundreds of nondigit bytes between number productions); refine CJK provenance beyond the
   all-or-nothing `all_ascii`; then stage-separate-profile where deepseek actually loses to tokie.
4. T5: reprofile the T1-only hotspot (the old profile is obsolete after +59.5%).
5. Record model-load time + persistent memory alongside throughput in future ablations.

### 8e. HF v4 rerun: external validation and the qwen-median trap

After Wave 1/2 + the T2 revert, rebuilt the container (`v4`) and reran the 5x Zen2
"cpu-upgrade" tokbench matrix. Standings (median MB/s across 5 machines):

| model | v3 zztok | v4 zztok | v3->v4 | tokie v4 | zztok/tokie | verdict |
|---|---|---|---|---|---|---|
| qwen35-4b | 18.58 | 12.33 | 0.66x | 11.17 | 1.10x | WIN |
| gpt2 | 37.27 | 37.74 | 1.01x | 34.94 | 1.08x | WIN |
| llama-3 | 18.89 | 20.76 | 1.10x | 11.73 | 1.77x | WIN |
| deepseek-v4 | 11.21 | 14.20 | 1.27x | 13.82 | 1.03x | WIN |
| bert-base-uncased | 7.12 | 13.38 | 1.88x | 30.65 | 0.44x | lose |
| t5-base | 5.42 | 6.25 | 1.15x | 17.69 | 0.35x | lose |

zztok now wins **4/6** (deepseek flipped from a loss). bert improved 1.88x, deepseek 1.27x,
t5 1.15x on HF. The remaining losses are **bert (0.44x)** and **t5 (0.35x)** — the focus of the
next optimization round. t5's HF gain (1.15x) is smaller than its local gain (1.57x): T1's trie
win is smaller on Zen2/AVX2 than on A725/SVE2, and the Viterbi DP (not the trie lookup) is now
the t5 wall.

**The qwen-median trap (methodological lesson).** The v3->v4 qwen median looks like a 34%
regression (18.58 -> 12.33). It is not. Per-machine qwen numbers are **bimodal** — a slow
cluster (~11.7-12.3 MB/s) and a fast cluster (~16-20 MB/s) — and *both clusters are stable
across v3 and v4*. v3 happened to sample 3 fast machines (median = first fast value, 18.58);
v4 happened to sample 3 slow machines (median = last slow value, 12.33). The median of 5 flips
with the fast/slow *composition* of the sampled machines, not with the code. Corroboration:
tokie's qwen is tight (~11-12.6, low variance) and zztok qwen >= tokie qwen in *both* modes;
and the controlled local encode measurement (same machine, same harness) showed qwen +3.5%,
i.e. no regression. Lesson: a median across heterogeneous cloud machines is unreliable for
bimodal workloads — report per-machine spread, or use paired same-machine comparisons, before
claiming a regression. (gpt2, by contrast, is unimodal and tight: 34.3-38.9 across v4.)

### 8f. Wave 3 planning — reprofile + advisor bottleneck roadmap

After Wave 1/2 shipped, re-profiled all 6 models on the optimized code (`perf record -F 999 -g`,
armv8 PMU cycles, 5.7K-9.4K samples/model, encode-only harness) and asked the advisor
(gpt-6.3-astra, max) to find bottleneck tracks towards beating tokie without regressing the
three BPE winners.

**Bottleneck map (self-time, current optimized code):**

| model | dominant cost | inner structure |
|---|---|---|
| t5-base | 86% `unigram.encodeGap` | Viterbi DP `encode` ~28% + `enumerate` trie-walk ~28% + `findChild` ~21%; 3 ArrayLists per gap + PathNode[] per pretoken |
| bert | 35% `wordpiece.encodeGap` + 19% `mem.eql` + 17% `engine.encode` | O(word²) suffix probing (each candidate = full Wyhash + probe); mem.eql inside the hash-probe; encodeSlice temp ArrayList + memcpy |
| qwen/gpt2/llama/deepseek | `encodePreTokenImpl` 16-20% + `lookupHashRank` 9-18% + scanner + page churn | certified-hit fast path already present; distributed, least headroom |

**Remaining gaps on v4 (HF, multiplier to tie tokie):** bert needs **2.29×** (13.38 vs 30.65),
t5 needs **2.83×** (6.25 vs 17.69). deepseek already wins (1.03×). So Wave 3 targets bert + t5;
deepseek is measurement-gated, not a priority.

**Advisor's roadmap (prioritized, measurement-gated):**

- **Wave 3A (high confidence):** collect decision counters → **B3** exact inline-key WordPiece
  dictionary (bert; the 19% `mem.eql` is direct evidence; ≤8-byte keys inline in hash slots +
  length/fingerprint metadata for long keys + 256-entry single-byte tables; ceiling 1.23×) →
  **T3** bounded exact pretoken-result cache (t5; bypasses the entire Viterbi on a hit;
  shadow-simulate coverage first) → **E1** reusable non-BPE workspace (per-gap ArrayList reuse +
  reusable temp output; benefits both losers) → reprofile.
- **Wave 3B (algorithmic):** **B4** greedy prefix trie on whole-word misses (conditional on
  lookups-per-word amplification) → **T4** certified whole-piece Viterbi bypass (conditional on
  residual coverage after T3; certification mandatory — a vocabulary hit is not optimal
  segmentation) → **T5/T6** specialized trie-start transitions + compact 16-byte DP state.
- **Wave 3C (DeepSeek):** stats-disabled Zen2 production profile → **D2** DeepSeek-only
  pair-rank acceleration (conditional; dense initial-byte table or small pair cache) → **D3**
  grammar-specific ASCII runs (bounded ~1.04×).

**Methodological anchors (advisor):**

- Amdahl ceilings bound each track: bert cannot be solved by `mem.eql` alone (1.23× ceiling);
  t5 needs to *reduce the amount* of Viterbi work, not speed up instructions (encodeGap ceiling
  7.14×). Do not sum overlapping call-graph percentages.
- Measurement-first: B4 gated on candidate-lookups-per-word; T3 gated on simulated cache hit
  rate; D2 gated on production pair-rank cost. Shadow-simulate caches before building them.
- Explicitly rejected: another Aho-Corasick for T5 (the T2 lesson), f64→f32 Viterbi (conformance
  risk), uncertified whole-word shortcuts, further bert normalization (2.4% left), a common BPE
  merge rewrite (winner-regression risk), disabling UTF-8 validation.
- Data correction: T1's local gain is **+71%** (8.6→14.7 MB/s), not the +57% quoted earlier.

**Acceptance criteria (every track):** exact oracle ids_hash on all 6 models × corpora;
differential vs the previous zztok; cold + warmed benchmarks; interleaved same-core runs with
confidence intervals; no statistically supported regression on gpt2/llama/qwen; profiling
counters excluded from production builds.

### 8g. Wave 3 — t5 +41% (pretoken cache + certified bypass), bert +52% (added-token scan); B3/B4 reverted

Three subagent tracks landed on disjoint files: **B3+B4+E1-wp** (WordPiece inline-key
dictionary + prefix-trie fallback + scratch reuse, `src/wordpiece/`), **T3+T4+E1-uni**
(bounded exact pretoken cache + certified whole-piece Viterbi bypass + scratch reuse,
`src/unigram/`), **E1-engine** (thread-local reusable temp buffer, `src/engine.zig`).
One fix-up: a redundant `_ = stats; _ = shadows;` discard the compiler flagged as
"pointless" (the params are used later) — removed inline.

**Gold-standard interleaved A/B** (4 order-balanced pairs, same machine, `.so` swapped via
RUNPATH, encprof encode-only harness, median MB/s):

| model | wave3 | base | Δ | attribution |
|---|---|---|---|---|
| **t5-base** | 19.97 | 14.13 | **+41.3%** | T3+T4+E1-uni — decisive, distributions fully disjoint (wave3 min 19.06 > base max 14.39) |
| **bert-base-uncased** | 35.97 | 38.17 | **−5.8%** | B3+B4+E1-wp — real regression, near-disjoint (wave3 max 36.77 < base min 37.63) |
| qwen35-4b | 75.80 | 72.13 | +5.1% | clean |
| gpt2 | 98.45 | 97.31 | +1.2% | clean |
| llama-3 | 77.89 | 76.76 | +1.5% | clean |
| deepseek-v4 | 77.44 | 78.20 | −1.0% | clean |

A first sequential paired run had shown bert −11.4%, but that was **thermal bias** — the
post-change window ran immediately after a 171 s test gate. An idle-machine re-run gave
bert 35.77 (−3%), and the interleaved protocol settled it at −5.8%. Lesson: for small
deltas, interleave; sequential pairs inherit machine drift.

**Correctness held throughout:** `zig build test` green (tier_differential + conformance +
the new cache/trie differentials), and HF-oracle conformance matched `ids_hash` on all
6 models (verified=True). The bert regression is performance-only; output is bit-identical.

**The bert finding — B3 targeted the wrong `mem.eql` consumer.** The flat profile still
showed `mem.eql` at 18.76% (≈ the pre-change 19%), so B3's inline-key dictionary did not
remove it. The call graph explains why: the dominant `mem.eql` is `matchAddedAt` (23.47%
subtree) — added-token matching run at **every byte position** of the text, iterating all
added tokens with `mem.eql`. B3 optimized `BytesIndex.get` (the `getShort` path is active
in the profile), but the 19% was never mostly dictionary probing. The roadmap's B3
hypothesis was misattributed by the flat-profile signal. B4's trie path and B3's enlarged
dictionary footprint add overhead without removing the real cost → net −5.8%.

**t5 confirmed:** `encodeGap` dropped 86% → 46% (T3 cache bypass + T4 certified-terminal
short-circuit), `encodeWithScratch` 46%, plus visible `utf8Decode` 6.7% /
`utf8ValidateSlice` 3.3% as the next residual.

**Advisor verdict (gpt-6.3-astra):** revert B3+B4 *and* engine.zig; keep T3/T4/E1-uni; implement
**B5** (added-token scanning). Two findings drove this:

1. **P0 — `engine.zig` allocator-ownership bug.** The E1-engine TLS scratch freed memory
   populated through `model.allocator` via `std.heap.page_allocator` (mismatched free), retained
   one model's allocator memory across engines on the same thread (use-after-free), and had no
   ownership teardown. Tests passed because the trigger sequence never fired — a latent hazard.
   Reverted completely. (Also confirmed encprof calls `zztok_encode` → `encodeSlice`, so the TLS
   path was measured, but it was performance-neutral; the bug is correctness, not speed.)
2. **B3 targeted the wrong `mem.eql` consumer.** The roadmap's B3 hypothesis was misattributed by
   the flat-profile signal; caller attribution (the call graph) showed the 19% `mem.eql` is
   `matchAddedAt`, not dictionary probing. The advisor: "I should have required caller attribution
   before recommending a dictionary representation change." Individual B3-vs-B4 attribution would
   need a W0–W3 re-ablation matrix, deferred — the clean restored baseline is the right start.

**B5 (next):** BERT's five pinned added tokens ([PAD]/[UNK]/[CLS]/[SEP]/[MASK]) all start with
`[`. Replace the per-byte `matchAddedAt` scan (≈25M comparisons on 5 MB) with a bulk `indexOfScalar`
search for the next `[`, invoking the unchanged exact matcher only at candidates; keep the
search/gap-start distinction so unmatched brackets stay in the ordinary gap; comptime-guard the
`[`-prefix invariant. Ceiling ≈ +30% on bert; acceptance target ≥ +15% over the 38.17 baseline.

**Clean-baseline validation (interleaved, 3 pairs):** t5 **20.43 vs 14.63 (+39.6%)** — the win
survived the revert; bert **37.74 vs 38.55** and gpt2 **102.38 vs 102.22** — identical code on
both sides (wordpiece/engine/bpe all at HEAD), so these confirm nothing leaked from the unigram
changes. Clean baseline = HEAD + T3/T4/E1-uni.

**B5 shipped — +51.9% on bert.** The wordpiece agent replaced the per-byte loop with
`std.mem.indexOfScalar(u8, …, '[')`. Because `Model.added` is runtime data (a private pinned
array in `model.zig`), the `[`-prefix invariant is enforced by a *runtime point-of-use guard*:
non-empty `[`-prefixed added tokens take the bulk path, any other model falls back to the
original per-byte scanner (`encodeGenericAddedScan`) — so arbitrary added-token sets stay
correct. `matchAddedAt` and `encodeGap` are untouched; the search/gap-start split keeps
unmatched brackets inside the ordinary gap. A test-only `scanAddedTokensReference` plus a
full-ID-stream differential covers the advisor's 13 boundary categories, invalid UTF-8, 4096
unmatched brackets, bracket-heavy randomized generation, and the greedy `ab` vs `a + ##bc`
rollback regression with preexisting output.

Verification: `zig build test` green (differential suite), HF-oracle `ids_hash` MATCH on all
6 models. Interleaved ablation vs the clean baseline (4 order-balanced pairs):

| model | B5 | clean | Δ |
|---|---|---|---|
| **bert-base-uncased** | **55.95** | 36.83 | **+51.9%** (disjoint: B5 min 55.08 > clean max 38.18) |
| t5-base | 19.92 | 20.21 | −1.4% (noise; B5 is wordpiece-only) |
| gpt2 | 98.02 | 95.71 | +2.4% (noise; B5 is wordpiece-only) |

This beat the advisor's +15% acceptance target *and* their ~+30% ceiling. The miss was in the
Amdahl input: they used the flat `mem.eql` share (19%), but the true per-byte scanner cost —
loop dispatch + `matchAddedAt` iteration + `mem.eql` — was ~35%, and a vectorized bulk search
removes ~95% of it. bert is now ~56 MB/s vs ~38 pre-Wave-3 (**+47% cumulative**).

**Wave 3 final:** T5 (+41% t5) and B5 (+52% bert) ship; B3/B4 and the engine TLS scratch are
reverted (B3 wrong target; engine carried a latent P0 allocator-ownership bug). The lesson for
the blog: *attribute a flat-profile symbol to its callers before changing its data structure* —
the B3 misread cost a wasted track, and the call graph that caught it is what found B5.

### 8h. HF v5 rerun — Wave 3 externally validated

Image `cr.hf.co/mfuntowicz/zztok-tokbench:v5` (sha256:6d364e3e, built from `d623b53`),
5 parallel cpu-upgrade jobs, CSV medians over 5 machines:

| model | v4 zztok | v5 zztok | Δ | tokie | v5 ratio | verdict |
|---|---|---|---|---|---|---|
| bert-base-uncased | 13.38 | **24.72** | **1.85×** | 30.72 | 0.80× | lose (was 0.44×) |
| t5-base | 6.25 | **7.59** | **1.21×** | 16.55 | 0.46× | lose (was 0.35×) |
| qwen35-4b | 12.33 | 18.44 | 1.50× | 11.41 | 1.62× | WIN |
| gpt2 | 37.74 | 39.75 | 1.05× | 36.81 | 1.08× | WIN |
| llama-3 | 20.76 | 14.66 | 0.71× | 11.63 | 1.26× | WIN |
| deepseek-v4 | 14.20 | 14.10 | 0.99× | 13.57 | 1.04× | WIN |

zztok verified 30/30; tokie still unverified on qwen/llama/deepseek (its own divergence).

**Both Wave-3 targets improved on every machine — distributions disjoint:**

- bert: v4 {12.33, 13.37, 13.38, 13.39, 13.95} → v5 {22.15, 24.22, 24.72, 25.27, 28.61}.
  v4 max < v5 min. Notably the v4 band (~13 MB/s) was far below the local A725 number (~37):
  the Zen2 cloud machines were especially bad at bert's per-byte added-token scan — exactly
  what B5 removes. Local +52% became +85% on HF.
- t5: v4 {5.63–6.47} → v5 {7.19–7.79}, also disjoint. +21% (local was +41%; the cloud
  machines' unigram bottleneck mix differs, so the gain dilutes — honest number is the HF one).

**The llama "regression" (20.76 → 14.66) is the 8e median trap again, on a second model.**
Per-machine: v4 {14.43, 18.88, 20.76, 21.66, 21.67} (1 slow + 4 fast → median in fast band);
v5 {14.23, 14.36, 14.66, 21.13, 22.18} (3 slow + 2 fast → median in slow band). The fast
bands are the same across runs (~21–22). Wave 3 touches no BPE code, so a code regression is
excluded by construction; the median is simply sampling a different cluster. qwen shows the
same bimodality (v5 {10.66, 15.57, 18.44, 19.83, 21.03}). **Lesson for the blog: on 5-machine
medians, check the per-machine spread before reading a delta — with bimodal fleets the median
can move 30% with zero code change. Ratios vs a same-run competitor (tokie) are the stable
signal — and even those wobble when the numerator's median flips bands: tokie was flat
(11.73 → 11.63) while zztok's llama median dropped 29% on band luck alone (1.77× → 1.26×).**

**Standing after v5: 4/6 wins, bert 0.44× → 0.80×, t5 0.35× → 0.46×.** The two remaining
losses both shrank substantially; bert is within 20% of tokie.

### 8i. Wave-4 reconnaissance — dual-track analysis (advisor gap map + R&D structures)

Two parallel analyses after v5: **(A)** the advisor on fresh post-Wave-3 profiles of bert/t5
(the two losses: bert needs 1.243×, t5 needs 2.181× to flip); **(B)** an R&D agent covering
all six models, with new diagnostics neither profile alone provided: a 1 MiB T5 cache
simulation with exact reference-DP comparison, static merge-order certificates on all four
model JSONs, English residual-pretoken captures for the BPE models, and caller-attributed
call trees. Full texts: `/tmp/advisor-gap-response.md`, `/tmp/rd-all-models.md`.

**Fresh profile shifts (post-Wave-3):**
- bert: `encodeGap` 53.5% self (the O(word²) suffix-probe loop; `mem.eql` gone after B5),
  `utf8.append` 8.3%, ~12% kernel page churn — source **unattributed** (advisor: NFD blamed
  without evidence; instrument allocation sites first). Inclusive attribution shows the
  normalize/split branches are large siblings under `encodeGap` (inlined frames double-count;
  never sum with self-time).
- t5: `encodeWithScratch` 46.1% + `encodeGap` 35.5%; page churn nearly gone (E1-uni worked).
  **Correction:** the 17.8% `cmn w8,#0x1` is an integer compare vs 0xffffffff — a trie
  `none`-sentinel check, not the f64 `-inf` DP cost assumed earlier. That strengthens
  transition-search work over any PathNode redesign.

**Amdahl budgets (the decisive math):** bert needs −19.5% exec time; killing 24% of
`encodeGap` self + 60% of churn ≈ 1.25× — *parity is reachable without any rewrite*. t5
needs −54.1%; even a free Viterbi caps at 1.854× — t5 requires **two fronts**: cheaper
vocabulary traversal AND cheaper SentencePiece frontend (normalize+split ≈ 38.7% inclusive).

**Where the two tracks agree (convergent evidence):**
- bert endgame = linear-time matching automaton. Advisor: hybrid 2-root byte trie (B11,
  1.12–1.32×, 250–500 LOC, only after cheap steps); R&D: LinMaxMatch with failure
  links/pops (EMNLP 2021, 1.25–1.45×, 400–800 LOC) — explicitly *not* the failed B4
  (no failure pops, no pipeline fusion there).
- t5 frontend = run-based ASCII fast path + streaming (advisor T7 1.08–1.17×; R&D Rank 2
  1.30–1.50× incl. fused Whitespace+Metaspace streaming). Run-based, not gap-based: one
  typographic quote must not disable megabytes of trivial text.
- t5 Viterbi = direct end-ordered relaxation (advisor's gated automaton spike ≈1.23×;
  R&D Rank 3 1.14–1.30×). Both stress the T2 distinction: **no candidate buffer, no
  replay** — relax immediately at each endpoint in reference tie order, f64 untouched.
- Caches: measure recoverable work first. R&D's simulation quantified it: current 256-entry
  T3 cache avoids 39.2% of reference-DP time; 1024 entries would avoid 50.8% (+11.6 pp) —
  real headroom for admission/retention policy (advisor T8 / R&D Rank 7), not blind growth.
- Scratch/churn: worker-owned session slabs with allocator-correct teardown (R&D Rank 4) —
  the ownership-correct version of E1-uni's idea and of bert's churn fix (advisor B8);
  TLS remains disqualifying.

**Where they diverge (the real decision):** bert route. Advisor: B6 (skip scalar-count pass
when `word.len ≤ max` — scalars ≤ bytes; 10–25 LOC, "cleanest opportunity in all the
supplied code") + B7 (feasible-length probe bitmasks per first byte) + B8 (churn) ≈ 1.25×
at low risk. R&D: straight to LinMaxMatch ≈ 1.29–1.43× at high risk. Compatible sequencing:
B6 and the churn/scratch work survive *any* bert endgame; B7 is only worth it if the
automaton is NOT built; the cheap trio reaches bare parity, the automaton buys headroom.

**New R&D evidence that re-ranked things:**
- Residual traces: certification already removes 91%+ of BPE pretokens (qwen: 837,847 of
  1,087,271 certified); the residual is rare-vocab/OOV (77K pretokens), 99.84% first-occurrence
  hash probes → **memo caches on the BPE path are dead** (confirms prior ablations).
- Merge-order certificates: gpt2/deepseek proper (0 violations), qwen 27 violations, llama
  non-proper (49,630 operand-order violations) → the BPE-transducer DFA wildcard (arXiv
  2405.07671) applies cleanly only to gpt2/deepseek; qwen/llama need properization first.
- 13-item "not worth it" list (B3-style inline keys, T2-style buffered AC, TLS scratch,
  pair-memo caches, rank-probe pipelining, monotone radix heap, approximate Viterbi/f32,
  …) so future waves don't re-propose dead ends.

**Correctness landmines catalogued (both tracks):** the T5 `out`-list allocator split
(cache-hit path uses `model.allocator`, DP path `scratch_allocator`) is **latent, not
active** — production sets them equal (unigram.zig:785); hardening = explicit
`out_allocator` parameter. Plus: T3 cache slice-lifetime audit, atomic OOV rollback,
`has_scalar_candidate` ≠ `has_any_candidate`, pretoken-local unknown emission, f64 tie
order (integer scores rejected — one-ULP sensitivity already proven on T5).

**Converged Wave-4 sequence:** 0) instrumentation counters + allocator hardening →
1) B6 (orthogonal, survives every bert endgame) → 2) worker-owned scratch/churn (bert B8 /
R&D Rank 4) → 3) t5 ASCII-run streaming frontend (T7/Rank 2) → 4) t5 direct transitions
(T6) → then, on residual profiles: bert automaton decision (B11 vs LinMaxMatch) and t5
end-ordered AC relaxation (Rank 3); isolated BPE follow-ups = exact MPHF pair map
(Rank 5, HF tokenizers precedent) + hot/cold merge queue (Rank 6, llama's 19.3% runHeap).
Every step: interleaved paired ablation vs `d623b53`, oracle-gated on all 6 models,
per-machine distributions on HF (the 8e/8h median trap is now documented twice).

**Blog lesson:** dual-track recon — a focused advisor on the two losses + a broad R&D agent
with fresh diagnostics — converged independently on the same two-front t5 story and the same
automaton endgame for bert. The diagnostics that changed rankings (cache simulation,
merge-order certificates, residual traces) mattered more than either profile alone; and the
advisor's correction of my assembly misreading (`cmn` = trie sentinel, not -inf scores)
prevented a wasted PathNode redesign.

### 8j. Wave 4 — LinMaxMatch+DAT, streaming front ends, and the fusion regression that a predeclared gate caught

Wave 4 executed the converged sequence from 8i with one user-directed change: B7
(feasible-length probing) replaced by **LinMaxMatch on a double-array trie with a
structure-of-arrays layout** — compiler-validated index arithmetic, a reserved
unambiguous empty-slot sentinel (index 0, real slots biased +1), hot transition arrays
separated from cold failure metadata, no hashing or allocation during encoding, and a
memory-mappable POD representation. Failure-pop lengths were measured, not assumed:
the bert vocabulary pops **exactly 1 id on every transition** (30,522/30,522) and
english.txt averages ~1.002 (max 4) — justifying the inline `==1` fast path.

**The wave shipped in three commits:**
- `4a81c7c` Wave 4a — bert DAT+LinMaxMatch+B6; t5 streaming ASCII-run front end
  (certified 128-entry action table, document-sized buffers gone) + DP instrumentation.
  T5-B's step-0 inspection found `enumerate` **already direct-indexed** (T1's
  `root_edges[256]`) — the advisor's stop condition fired; instrumentation only.
- `6580325` Wave 4b — bert bounded word-buffer fusion (the advisor's design: CCC-zero
  barrier before Mn removal, early Mn projection, word-limit-bounded pending queue making
  overflow *provable*, pinned-UCD invariant **verified by exhaustive test, not assumed**)
  + t5 allocator-ownership hardening (`out_allocator` split; the latent landmine from 8i,
  confirmed latent-not-active and hardened anyway).
- `6d382b8` Wave 4 final — **V4 ASCII-specialized fusion** after V3 failed its gate.

**The regression the predeclared ablation caught.** The advisor's V0→V2→V3 separation
paid for itself: the generic per-scalar fusion (V3) *regressed bert 24% vs V2*
(disjoint distributions: V2 min 54.19 > V3 max 41.88 MB/s). Profiles showed why: the
fusion replaced two bulk passes (ASCII memcpy-run normalize + scalar split) with one
per-scalar state machine — branch-bound on ASCII-dense prose where the bulk path is
memory-bound. The fusion's designed benefit was real (page churn 7%→1%) but smaller than
the transducer overhead. The advisor's verdict: one targeted iteration — a raw-byte ASCII
run dispatch at the encoder input edge (single-sourced action table, per-run ordering
drain, bulk identity/mapped append) — under the existing bounded-ordering proof, with a
**predeclared gate**: median paired V4/V2 ≥ 1.00 over 6 counterbalanced interleaved pairs,
or surgical revert. Observed: **2.131** (range 1.953–2.170, no order bias). V4 kept.

**Final ablation (interleaved, encode-only, english.txt; per-run MB/s):**

| variant | bert | t5 | note |
|---|---|---|---|
| V0 (Wave 3) | 35.58 | 20.05 | baseline |
| V2 (Wave 4a) | 54.28 | 34.27 | automaton +52.6% / front end +70.9% |
| V3 (generic fusion) | 41.43 | 34.51 | **failed ablation — kept visible as evidence** |
| **V4 (final)** | **117.4** | 34.5 | bert **3.30× vs Wave 3**; gate PASS |

Winners sanity vs the final binary: qwen/gpt2 slightly up (noise), llama/deepseek flat —
no regressions. Oracle conformance 6/6 (identical token counts, verified). Judges:
**approved, zero rebuttals** (approve/evidence/correctness all yes).

**Lessons for the blog:**
1. *A predeclared acceptance gate turned a regression into a decision.* V3's failure was
   data, not debate: the gate said revert-or-fix before anyone argued. One iteration later
   the same architecture won 2.13× — the bounded design was right, the generic dispatch
   was not.
2. *Per-scalar is branch-bound; bulk is memory-bound.* On ASCII-dense text, a streaming
   transducer that touches every scalar loses to memcpy runs even when it saves allocations.
   The fix was not SIMD — it was meeting ASCII at the raw-byte edge.
3. *Test expectations written under edit-only constraints are assumptions.* Two fix-ups
   (bare-`##`, over-limit recovery) found the implementation correct and the hard-coded
   expectation wrong; both were converted to reference differentials. The materialized
   pipeline retained as the oracle is what made that diagnosable.
4. *Symbolication is part of measurement.* A "V2" profile initially showed fusion symbols —
   `perf report` re-resolves against the .so on disk *at report time*; reporting after
   swapping variants misattributes everything. Symbolicate against the variant's own .so.
5. *Prove invariants against pinned tables, never against Unicode folklore.* The
   retained-nonstarter invariant (CCC≠0 ∧ ¬Mn ⟹ identity lowercase ∧ ¬whitespace ∧
   ¬punctuation) was an exhaustive test over the engine's actual tables — it passed with
   zero violators, and the bounded-ordering proof rests on it.
6. *UNK can conceal an ordering error.* Fusion certification compares WordEvent streams
   (normalized bytes + scalar counts + over-limit events), not just final ids — and the
   three adversarial cases (`a H <drop> L BC`, `a H <Mn> L BC`, `a H BC L d`) pin the
   clean-drop-vs-barrier distinction exactly.

**Residuals deferred to Wave 5** (R&D ranks, unclaimed): t5 end-ordered AC relaxation
(Rank 3, gated on T6 instrumentation showing repeated trie traversal), exact MPHF pair map
(Rank 5), hot/cold merge queue (Rank 6, llama's 19.3% `runHeap`). Wave 4's own verdict:
"nothing else needs redesign before submission."

## 9. Blog-post outline (seed)

1. Why a Zig tokenizer: no GC pauses, no runtime, comptime kernels, C ABI.
2. Freezing the experiment: digest-pinned model, oracle-first correctness.
3. The grammar is the product: compiling a regex into a scanner.
4. NFC without the baggage: pinned UCD tables, UAX #15 in ~500 lines.
5. BPE on a 64 KiB L1: table sizes that fit the cache hierarchy.
6. Dispatching six agents against one frozen contract.
7. What tokbench's fairness rules forced us to disclose.
8. Numbers, ablations, and the honest misses.