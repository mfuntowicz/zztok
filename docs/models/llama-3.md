# llama-3: pinned pipeline and oracle semantics

## Reproducibility

- Model: `vendor/tokbench/data/models/llama-3/tokenizer.json`
- SHA-256: `76e48799b099d43365bd24ccd8ecc5aedac831718da780552f03b0a6eb4412aa`
- Dataset: `hf-internal-testing/tokenizers-test-data` @ `d6602dc1b50ec5ebf37c4ba0787d5e166c538222`
- Oracle: `tokenizers = "=0.23.1"`, `default-features = false`, `features = ["onig"]`
- Full evidence: `oracle/fixtures-bpe-models/probes.json`, model key `llama-3` (48 probes)
- Regenerate: `cd oracle/fixtures-bpe-models && cargo run --release --locked`

Encodes use `add_special_tokens=false` unless explicitly marked otherwise;
decodes use `skip_special_tokens=false`. Offsets below are byte offsets. `Ġ`
is ByteLevel space.

## 1. Complete pipeline

### BPE model

| Field | Value |
|---|---|
| `vocab` | 128,000 entries, dense ids 0..127999 |
| `merges` | 280,147 rank-ordered entries |
| `dropout` | `null` |
| `unk_token` | `null` — no unknown token |
| `continuing_subword_prefix` / `end_of_word_suffix` | `null` / `null` |
| `fuse_unk` | `false` |
| `byte_fallback` | **`false`**, not true |
| `ignore_merges` | **`true`** |

`ignore_merges=true` is semantic, not metadata to discard: tokenizers 0.23.1
first checks whether the entire pre-token is a vocabulary key and, if so,
returns that id immediately; otherwise it runs ordinary ranked BPE merges.
The compiler must preserve this whole-pre-token fast path before its merge
loop. All 256 byte symbols exist, so valid UTF-8 input never needs an unk or
byte-fallback path.

Encode order is literal added-token extraction, identity normalization,
explicit Split, ByteLevel conversion without another regex, BPE, then the
post-processor sequence. Added-token spans remain isolated from ordinary
spans.

### Normalizer

`null`: no NFC or other normalization. Decomposed `e + U+0301` gives
`[68,54939]`; precomposed U+00E9 gives `[978]`.

### Pre-tokenizer, in exact order

1. `Split`, `behavior="Isolated"`, `invert=false`, with this verbatim regex:

   ```text
   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
   ```

   Here `\r` and `\n` are backslash-letter regex escapes, not literal control
   characters in the stored pattern. Important differences from GPT-2 are the
   case-insensitive contraction group, one optional non-CR/LF/non-letter/
   non-number prefix, **letters without marks**, 1-to-3-number grouping, and
   trailing CR/LF handling.

2. `ByteLevel(add_prefix_space=false, trim_offsets=true, use_regex=false)`.
   It converts each existing Split result to byte symbols. `use_regex=false`
   means there is no second hidden GPT-2 split.

Direct pre-tokenizer evidence:

| Input | Exact final pre-token spans | Interpretation |
|---|---|---|
| `1234567890` | `123`(0,3), `456`(3,6), `789`(6,9), `0`(9,10) | Left-to-right groups of three, then the remainder. |
| `don't don'T` | `don`(0,3), `'t`(3,5), `Ġdon`(5,9), `'T`(9,11) | Attached lowercase and uppercase contractions both use the case-insensitive alternative. |
| `a + U+0301 U+0302 + b` | `a`(0,1), two combining marks(1,5), `b`(5,6) | Marks are not part of the `\p{L}+` run; the probe's middle ByteLevel string is `ÌģÌĤ`. |
| `a   b\r\nc` | `a`, `ĠĠ`, `Ġb`, `čĊ`, `c` at (0,1),(1,3),(3,5),(5,7),(7,8) | Two spaces form trailing whitespace; only the final space joins `b`; CRLF is one split. |

The final ids for `1234567890` are `[4513,10961,16474,15]`, exactly one per
pre-token in this case. In the mixed sentence `hello world, 123! don't stop`,
the space before the digit group is separate (`Ġ`, id 220), unlike GPT-2's
`Ġ123` pre-token.

### Post-processor, including the BOS answer

The post-processor is a `Sequence` in this order:

1. `ByteLevel(add_prefix_space=true, trim_offsets=false, use_regex=true)`.
   This stage inserts no token and does not prepend a space to token text;
   those fields do not turn a post-processor into the pre-tokenizer.
2. `TemplateProcessing`, whose special token is `<|begin_of_text|>`, id
   128000. Its templates are:

   ```text
   single: [BOS(type_id=0), A(type_id=0)]
   pair:   [BOS(type_id=0), A(type_id=0), BOS(type_id=1), B(type_id=1)]
   ```

**Under `add_special_tokens=false`, TemplateProcessing inserts no BOS. Under
`true`, it inserts one BOS for a single input, including empty input.** Raw
added-token recognition is independent of the flag.

| Input | Flag | Ids | Interpretation |
|---|---:|---|---|
| `hello` | false | `[15339]` | No BOS; tokbench's no-specials policy starts with ordinary text. |
| `hello` | true | `[128000,15339]` | Template inserts BOS at zero-width offset (0,0). |
| empty | false | `[]` | No template insertion. |
| empty | true | `[128000]` | BOS is inserted even for empty input. |
| `<|begin_of_text|>hello` | false | `[128000,15339]` | The literal raw token is still recognized. |
| `<|begin_of_text|>hello` | true | `[128000,128000,15339]` | Template BOS is additional; no deduplication. |

### Decoder

`ByteLevel(add_prefix_space=true, trim_offsets=true, use_regex=true)`. The
decode chain inverse-maps ByteLevel vocabulary symbols to bytes, concatenates
all token bytes, and applies UTF-8-lossy conversion. Added ids produce their
literal spellings. These three configuration fields do not add a prefix or
run a regex during decode.

## 2. Id-space layout

| Namespace | Ids | Count | Notes |
|---|---:|---:|---|
| BPE vocabulary | 0..127999 | 128,000 | Dense. |
| Added tokens | 128000..128255 | 256 | Entirely above the vocabulary; no overlap. |
| Valid union | 0..128255 | 128,256 | Dense. |
| First invalid id | 128256 | — | Silently omitted by oracle decode. |

The added range begins exactly at `vocab_len`, not one above it and not inside
it. Ordinary `hello` emits base id 15339; BOS and the other added tokens emit
128000..128255.

## 3. Added-token inventory and evidence

All 256 entries are `special=true`, `normalized=false`, `lstrip=false`,
`rstrip=false`, `single_word=false`.

| Ids | Contents |
|---|---|
| 128000 | `<|begin_of_text|>` |
| 128001 | `<|end_of_text|>` |
| 128002..128255 | 254 tokens `<|reserved_special_token_0|>` through `<|reserved_special_token_247|>` |

Representative extraction probes (the fixture separately checks **all 256**
alone):

| Input | Ids | Interpretation |
|---|---|---|
| `<|begin_of_text|>` | `[128000]` | Exact token alone. |
| `x<|begin_of_text|>y` | `[87,128000,88]` | Embedded literal extraction. |
| two adjacent BOS spellings | `[128000,128000]` | No coalescing. |
| `<|begin_of_text|` | `[27,91,7413,3659,4424,91]` | Partial spelling stays ordinary. |
| `<|BEGIN_OF_TEXT|>` | `[27,91,38688,14568,10454,91,29]` | Matching is case-sensitive. |
| `<|reserved_special_token_247|>` | `[128255]` | Last added id is valid and exact. |

## 4. Grammar and decode evidence

| Input or ids | Ids or decode | Evidence |
|---|---|---|
| empty | `[]` → empty | Empty no-specials baseline. |
| `hello` | `[15339]` | Single ASCII word. |
| `a   b\tc\r\nd  ` | `[64,256,293,1470,319,67,256]` | Whitespace survives; `ĠĠ` and `Ġb` reflect Split boundaries. |
| `don't stop 'Re 'LL` | `[15357,956,3009,364,697,364,4178]` | Space-led apostrophes are separate from following letters because the earlier space+punctuation match wins. |
| `hello!!!...??? world` | `[15339,12340,1131,34115,1917]` | Punctuation runs. |
| `中文字 ひらがな カタカナ` | `[16325,88435,220,104328,33503,29295,26854,106555,47307,71493,96452]` | Chinese and both kana scripts. |
| `English 中文 العربية हिन्दी 한국어` | `[23392,73958,17161,110356,85410,100556,101102,44747,104008,32179]` | Mixed-script probe. |
| `hello world, 123! don't stop` | `[15339,1917,11,220,4513,0,1541,956,3009]` | Separate space before `123`, then attached `'t`. |
| `e + U+0301` | `[68,54939]` → original NFD | Identity normalization. |
| U+00E9 | `[978]` → `c3a9` | Precomposed comparison. |
| `[128000]` | `<|begin_of_text|>` | Special id included by decode false. |
| `[128255]` | `<|reserved_special_token_247|>` | Last valid id decodes literally. |
| `[128256]` | empty | Invalid id omitted without error. |
| `[128000,128256,128255]` | BOS immediately followed by reserved token 247 | Invalid middle id omitted. |
| `[222]` | hex `efbfbd` | Raw 0x80 continuation becomes U+FFFD. |
| `[127]` | hex `efbfbd` | Raw 0xc3 lead becomes U+FFFD. |
| `[127,102]` | `é`, hex `c3a9` | UTF-8 code point can span adjacent ids. |

## 5. Golden fixtures

Every JSONL record has exactly `input_hex`, `ids`, `decoded_hex`, and `note`;
timestamps live only in manifests. All encodes use no-specials and every
non-empty input was checked for nonempty ids.

| Category | Records | Coverage |
|---|---:|---|
| `core_grammar` | 1,337 | Shared byte/whitespace/control matrix plus digit lengths/grouping, non-ASCII digits, contractions, marks, punctuation, CJK, and mixed scripts. |
| `added_tokens` | 456 | All 256 tokens alone (each asserted to its declared singleton id) plus 200 embedded/adjacent/partial/case/repeat samples. |
| `pathological` | 15 | Long repeats, base64, hex, URLs, nested JSON, minified JS, long identifier, no-space CJK, whitespace-only. |
| `vocab_sample` | 600 | 300 byte-length-stratified entries, alone and in sentence. |
| `corpus_sample` | 40 | 20 records each from deterministic partitions of the first 64 KiB of English and Chinese fixtures. |
| **Total** | **2,448** | Root and per-category manifests carry all pins and counts. |

U+0080..U+00FF substitutes for byte values 0x80..0xff are stored as their real
UTF-8 bytes, not as invalid one-byte inputs. Model, probe, JSONL, and manifest
SHA-256 values are listed in `docs/models/bpe-family.sha256`.

## 6. Contradictions resolved and remaining limits

- No-specials really means **no synthetic BOS**; `true` adds exactly one for a
  single sequence, and a literal BOS already in input is separate.
- `byte_fallback=false` and `unk_token=null`, contrary to the initial family
  assumptions.
- Added ids are above, not overlapping, the 128,000-entry vocabulary.
- `ignore_merges=true` requires the whole-pre-token vocabulary check.
- No requested single-sequence behavior remains unresolved. The pair template
  is recorded verbatim above but tokbench uses single-input encoding. Invalid
  UTF-8 encode behavior remains a native-API test because the oracle accepts
  Rust `&str`.
