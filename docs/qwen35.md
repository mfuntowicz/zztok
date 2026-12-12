# Qwen3.5-4B tokenizer inspection report

Machine-readable companion: `models/qwen35-4b/MANIFEST.json`.
Source of every fact below: the pinned `tokenizer.json` itself, inspected
with jq — never inferred from the name "Qwen".

## 1. Provenance

| Field | Value |
|---|---|
| Hub repository | Qwen/Qwen3.5-4B |
| Snapshot | `1eef1f4e0bc57dec8f814d1e4c714c8e0065d261` |
| tokenizer.json SHA-256 | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` (matches the assignment brief's expected digest) |
| tokenizer_config.json SHA-256 | `aefe82b6d1bfb01fcb2a889986fb99e4cec84ee84327116887d883d0b9e7f1e6` |
| Fetch command | `curl -sL -o tokenizer.json https://huggingface.co/Qwen/Qwen3.5-4B/resolve/1eef1f4e0bc57dec8f814d1e4c714c8e0065d261/tokenizer.json` |
| Offline verification | `sha256sum -c models/qwen35-4b/MANIFEST.sha256` |

No model weights were fetched; no remote code executed.

## 2. Pipeline, in execution order

1. **Added tokens** (26 entries, see §5). Matching policy is fixed by the
   oracle, not by this file — `docs/oracle-semantics.md` records the probe
   evidence. All 26 have `normalized=false`, `lstrip=false`, `rstrip=false`,
   `single_word=false`, so literal byte matching applies to all of them.
2. **Normalizer**: `{"type": "NFC"}` — a single canonical-composition
   normalizer (UAX #15). Effective Unicode behavior: the tables version is
   whatever `unicode-normalization` (resolved in tokbench's Cargo.lock) pins;
   zztok pins the same UCD release (see DEV_BOOK §6 for the version evidence).
3. **Pre-tokenizer**: `Sequence` of exactly two components:
   1. `Split`, behavior `Isolated`, invert `false`, regex verbatim:
      ```
      (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
      ```
      This is the canonical GPT-2/Qwen grammar. Component semantics
      (alternation order, greedy/lookahead behavior) are compiled into
      zztok's scanner per docs/CONTRACT.md §2.5.
   2. `ByteLevel` with `add_prefix_space=false`, `trim_offsets=false`,
      `use_regex=false`: each split becomes its UTF-8 byte sequence; no
      prefix space is added; offsets are irrelevant to tokbench.
4. **Model**: byte-level BPE (§4).
5. **Post-processor**: `ByteLevel`, same flags as above.
6. **Decoder**: `ByteLevel`, same flags — inverse byte mapping per token,
   concatenation; tokbench calls it with `skip_special_tokens=false`, so
   special tokens appear in decoded output.

**Normalization bypass safety.** NFC is the identity on ASCII (no ASCII
character has a canonical decomposition or combining class), so an ASCII-only
input can skip the full NFC path after a cheap check. For mixed input the
quick check (`isNfcQuickCheck`: no decomposable code point and no non-zero
combining class anywhere ⇒ identity) is sound but conservative; anything else
takes the full composition path. The corpus-level question — whether the
tokbench corpora are NFC-clean — is answered empirically in DEV_BOOK §8
(oracle NFC delta per corpus) before any bypass is enabled by default.

## 3. Pre-tokenizer grammar notes

- `\p{L}`, `\p{M}`, `\p{N}`, `\s` are Unicode properties (Rust regex
  unicode mode); zztok's category tables are generated from the pinned UCD
  release, not from Python's (possibly newer) unicodedata.
- `\p{N}` matches **one** code point per split: digit runs are split at the
  grammar level and re-merged by BPE ranks (this is why long numbers still
  produce merged tokens).
- The contraction group is case-insensitive (`(?i:...)`).
- ` ?` in alternative 4 is a literal U+0020, not `\s`.
- `\s+(?!\S)` only matches trailing whitespace runs (greedy run + lookahead).
- The grammar consumes every input position (proved by exhaustive scanner
  tests over a small alphabet + full-corpus coverage checks).

## 4. BPE model

| Field | Value |
|---|---|
| type | BPE (`model.type` absent from the JSON's model object keys — the file declares vocab/merges directly; zztok's compiler requires the exact fixture shape and rejects anything else) |
| version | "1.0" |
| vocab | 248,044 entries; ids 0..248,043; **dense, no holes** (min 0, max 248,043, count 248,044) |
| byte symbols | all 256 present under the standard GPT-2 `byte_to_unicode` bijection (verified programmatically) — every byte is a token; `byte_fallback=false` never triggers on valid UTF-8 |
| merges | 247,587, rank-ordered (index = rank) |
| merge representation | `"A B"` byte-level-unicode strings; **no rank ties**: 0 duplicate pairs (verified); **every merge side and result is a vocab entry** (verified 0 missing) — so zztok stores merges as `(left_id, right_id, result_id)` triples and the space-split is unambiguous (no byte-level char is U+0020; space maps to `Ġ`) |
| dropout | null (no BPE dropout) |
| ignore_merges | false |
| unk_token | null; fuse_unk false |
| continuing_subword_prefix | "" (empty) |
| end_of_word_suffix | "" (empty) |
| longest token | 128 bytes (all `Ġ`); next 114 (dash runs) |
| tie-breaking | ranks are unique per pair content; left-to-right iteration on equal-rank adjacency is documented in the kernel |

## 5. Added tokens (26)

IDs 248,044..248,069, contiguous above the base vocab. All flags
`normalized=false, lstrip=false, rstrip=false, single_word=false`.

**special=true (14):** `<|endoftext|>` (248044), `<|im_start|>` (248045),
`<|im_end|>` (248046), `<|object_ref_start|>` (248047),
`<|object_ref_end|>` (248048), `<|box_start|>` (248049), `<|box_end|>`
(248050), `<|quad_start|>` (248051), `<|quad_end|>` (248052),
`<|vision_start|>` (248053), `<|vision_end|>` (248054), `<|vision_pad|>`
(248055), `<|image_pad|>` (248056), `<|video_pad|>` (248057).

**special=false (12):** `<tool_call>` (248058), `</tool_call>` (248059),
`<|fim_prefix|>` (248060), `<|fim_middle|>` (248061), `<|fim_suffix|>`
(248062), `<|fim_pad|>` (248063), `<|repo_name|>` (248064),
`<|file_sep|>` (248065), `<tool_response>` (248066), `</tool_response>`
(248067), `<think>` (248068), `</think>` (248069).

The brief's literal-string requirement (`<|im_start|>`, `<|im_end|>`,
`<think>`, `<tool_call>`) is covered in both isolated and adversarial
contexts by the golden fixtures (T1: `added_tokens.jsonl`).

## 6. Raw JSON vs tokbench oracle vs wrapper defaults

- The tokbench **reference** (`hf-tokenizers`) loads the raw
  `tokenizer.json` through `tokenizers 0.23.1` (`Tokenizer::from_file`),
  features `onig`. zztok compiles from the same raw file.
- The `pipeline` engine additionally runs `tk-convert canonicalize_file`
  before `tk-serialize`; canonicalization fills in missing config fields but
  must not change semantics for this fixture (the oracle on the raw file is
  the correctness target either way).
- tokbench policy (from `engines/pipeline/src/lib.rs`): encode with
  `EncodeOptions::no_specials()` (no auto-insertion), decode with
  `skip_special_tokens=false`, padding `Off`, 1 thread. zztok's adapter
  mirrors exactly this policy.
- Qwen's `tokenizer_config.json` carries chat-template and generation
  metadata; it does not change the encode contract (no BOS/EOS auto-insert
  is exercised by tokbench). It is fetched and digest-recorded for the next
  release's Transformers drop-in work.

## 7. Unicode tables pinning

zztok's NFC and category tables are generated from the UCD release matching
the `unicode-normalization` crate version resolved in
`vendor/tokbench/Cargo.lock` (evidence recorded in `tools/gen_unicode.zig`
header and DEV_BOOK §6). Python 3.15's unicodedata (Unicode 16.x) is used
only for secondary cross-checks, never as the primary oracle.