# gpt2: pinned pipeline and oracle semantics

## Reproducibility

- Model: `vendor/tokbench/data/models/gpt2/tokenizer.json`
- SHA-256: `8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6`
- Dataset: `hf-internal-testing/tokenizers-test-data` @ `d6602dc1b50ec5ebf37c4ba0787d5e166c538222`
- Oracle: `tokenizers = "=0.23.1"`, `default-features = false`, `features = ["onig"]`
- Full evidence: `oracle/fixtures-bpe-models/probes.json`, model key `gpt2` (30 probes)
- Regenerate probes, fixtures, and digests: `cd oracle/fixtures-bpe-models && cargo run --release --locked`

Every encode below uses `add_special_tokens=false` unless the row says `true`.
Every decode uses `skip_special_tokens=false`. Offsets are byte offsets. `Ġ`
is the ByteLevel spelling of ASCII space; it is not raw input text.

## 1. Complete pipeline

### BPE model

| Field | Value |
|---|---|
| `vocab` | 50,257 entries, dense ids 0..50256 |
| `merges` | 50,000 rank-ordered entries |
| `dropout` | `null` |
| `unk_token` | `null` — there is **no** unknown token |
| `continuing_subword_prefix` / `end_of_word_suffix` | `""` / `""` |
| `fuse_unk` | `false` |
| `byte_fallback` | absent, hence the BPE default `false`; not enabled |
| `ignore_merges` | absent, hence `false` |

All 256 GPT-2 byte symbols are present. Consequently every valid UTF-8 input
has a base-vocabulary path and neither byte fallback nor an unknown token is
needed. Rust `&str` cannot represent invalid UTF-8 encode input.

The encode order is: literal added-token extraction, no normalization,
ByteLevel pre-tokenization, BPE within each pre-token, ByteLevel
post-processing. Added-token spans are not merged with adjacent ordinary
spans.

### Normalizer

`null`: byte-for-byte identity. There is no NFC pass. The probes distinguish
`e + U+0301` (`[68,136,223]`) from precomposed U+00E9 (`[2634]`).

### Pre-tokenizer: the splitting question, settled

The serialized component is exactly:

```json
{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true}
```

There is no `Split` component and no serialized `use_regex`. **This does not
mean pass-through.** In tokenizers 0.23.1, ByteLevel's missing `use_regex`
deserializes with `default_true`. The effective pre-tokenizer therefore runs
this built-in regex with `Isolated` behavior before converting each match to
ByteLevel symbols:

```text
's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
```

This regex lives in the oracle's ByteLevel implementation, not in the model
JSON. It has no case-insensitive contraction group, uses `\p{N}+` rather than
`\p{N}{1,3}`, and has no `\p{M}` in its letter alternative. The subsequent
ByteLevel conversion does not add a prefix space.

Direct `PreTokenizer::pre_tokenize` evidence, before BPE, is decisive:

| Input | Exact pre-tokens `(text, byte offsets)` | Conclusion |
|---|---|---|
| `hello world, 123! don't stop` | `hello`(0,5), `Ġworld`(5,11), `,`(11,12), `Ġ123`(12,16), `!`(16,17), `Ġdon`(17,21), `'t`(21,23), `Ġstop`(23,28) | Eight splits, not one pass-through pre-token. |
| `1234567890` | `1234567890`(0,10) | The entire digit run is one pre-token even though BPE later emits four ids. |
| `DON'T 'RE` | `DON`(0,3), `'`(3,4), `T`(4,5), `Ġ'`(5,7), `RE`(7,9) | Uppercase `'T` does not use the case-sensitive `'t` alternative. |

The first input's final encoding is
`[31373,995,11,17031,0,836,470,2245]`, with token strings
`["hello","Ġworld",",","Ġ123","!","Ġdon","'t","Ġstop"]`. The digit-only final ids are
`[10163,2231,30924,3829]` (`123`, `45`, `678`, `90`): **BPE token boundaries
must not be mistaken for pre-token boundaries.** A compiler for this fixture
needs the built-in GPT-2 ByteLevel grammar fingerprint, not a pass-through and
not llama-3's explicit Split grammar.

### Post-processor

Serialized as ByteLevel with `add_prefix_space=true`, `trim_offsets=false`, and
no `use_regex` field (default `true`). ByteLevel post-processing adds no ids;
`add_prefix_space` and `use_regex` do not rewrite token text at this stage.
With `trim_offsets=false`, it does not trim the final offsets either.

| Input | Flag | Ids |
|---|---:|---|
| `hello` | false | `[31373]` |
| `hello` | true | `[31373]` |
| empty | true | `[]` |

There is no BOS, EOS, or template insertion.

### Decoder

Serialized as ByteLevel with `add_prefix_space=true`, `trim_offsets=true`, and
default `use_regex=true`. Base-vocabulary strings are inverse-ByteLevel mapped
to bytes, adjacent token bytes are concatenated, and the result is converted
with UTF-8-lossy semantics. Added ids decode to their literal content. The
`add_prefix_space`, `trim_offsets`, and `use_regex` fields do not change that
decode-chain algorithm.

## 2. Id-space layout

| Namespace | Ids | Count | Notes |
|---|---:|---:|---|
| BPE vocabulary | 0..50256 | 50,257 | Dense; includes raw string `<|endoftext|>` at 50256. |
| Added tokens | 50256 | 1 | **Overlaps** the vocabulary; it is not id 50257. |
| Valid union | 0..50256 | 50,257 | Dense. |
| First invalid id | 50257 | — | Oracle decode silently omits it. |

The vocabulary and added entry at 50256 have identical content. Ordinary text
uses ordinary BPE ids (for example `hello` → 31373); exact added-token matching
uses the shared id 50256. There is no extra id above the vocabulary.

## 3. Added-token inventory and evidence

The only entry is `<|endoftext|>`, id 50256, `special=true`,
**`normalized=true`**, with `lstrip=false`, `rstrip=false`, and
`single_word=false`. Since the model normalizer is null, `normalized=true`
does not introduce NFC or any other normalization. Extraction is literal and
case-sensitive.

| Input | Ids | Interpretation |
|---|---|---|
| `<|endoftext|>` | `[50256]` | Alone produces exactly its declared id. |
| `x<|endoftext|>y` | `[87,50256,88]` | Embedded extraction needs no boundaries. |
| `<|endoftext|><|endoftext|>` | `[50256,50256]` | Adjacent occurrences do not coalesce. |
| `<|endoftext|` | `[27,91,437,1659,5239,91]` | A strict prefix remains ordinary text. |
| `<|ENDOFTEXT|>` | `[27,91,10619,46,9792,13918,91,29]` | Case variants do not match. |

The fixture checks the alone case as exactly `[50256]`, not merely as nonempty.

## 4. Grammar and decode evidence

| Input or ids | Ids or decode | Evidence |
|---|---|---|
| empty | `[]` → empty | Empty stays empty with no-specials. |
| `hello` | `[31373]` → `hello` | Single ASCII word. |
| `a   b\tc\r\nd  ` | `[64,220,220,275,197,66,201,198,67,220,220]` | Every whitespace byte survives; the last space joins `b`. |
| `don't stop 'Re 'LL` | `[9099,470,2245,705,3041,705,3069]` | Lowercase attached `'t` is one split; space-led apostrophes split separately. |
| `hello!!!...??? world` | `[31373,10185,986,28358,995]` | Punctuation runs remain in the byte stream. |
| `中文字 ひらがな カタカナ` | `[40792,23877,229,27764,245,23294,110,36853,35585,26945,17433,104,23376,21763,26229]` | Chinese and both kana scripts. |
| `English 中文 العربية हिन्दी 한국어` | `[15823,220,40792,23877,229,28981,44690,26897,39848,22654,45632,28225,117,11976,123,11976,101,24231,235,11976,99,24231,222,220,47991,250,166,113,255,168,244,112]` | Mixed-script probe. |
| `1234567890` | `[10163,2231,30924,3829]` | BPE subdivides one unbounded digit pre-token. |
| `e + U+0301` | `[68,136,223]` → original NFD bytes | No normalization. |
| U+00E9 | `[2634]` → `c3a9` | Different spelling, different encoding from NFD. |
| `[50256]` | `<|endoftext|>` | Special content included by decode false. |
| `[50257]` | empty | Invalid id is silently omitted, not an error. |
| `[50256,50257,50256]` | two adjacent `<|endoftext|>` strings | Invalid id amid valid ids is omitted. |
| `[222]` | hex `efbfbd` | Vocabulary id 222 is raw byte 0x80; lone continuation becomes U+FFFD. |
| `[127]` | hex `efbfbd` | Raw unterminated lead 0xc3 becomes U+FFFD. |
| `[127,102]` | `é`, hex `c3a9` | Bytes 0xc3 and 0xa9 join across ids before UTF-8 validation. |

## 5. Golden fixtures

All records contain exactly `input_hex`, `ids`, `decoded_hex`, and `note`, with
no per-record timestamps. All use no-specials encode and specials-included
decode. Every non-empty input was checked to produce nonempty ids.

| Category | Records | Coverage |
|---|---:|---|
| `core_grammar` | 1,336 | Empty, all ASCII bytes, U+0080..U+00FF substitutes, 1,024-pair grid, whitespace/control matrix, contractions, digits, punctuation, CJK, mixed scripts, GPT-2-specific cases. |
| `added_tokens` | 201 | The one added token alone plus 200 embedded/adjacent/partial/case/repeat contexts. |
| `pathological` | 15 | 256×`a`, 256 spaces, merge conflicts, base64, hex, URLs, nested JSON, minified JS, 512-char identifier, no-space CJK, whitespace-only. |
| `vocab_sample` | 600 | 300 byte-length-stratified vocabulary entries, each alone and in a sentence. |
| `corpus_sample` | 40 | 20 deterministic chunks from each first-64-KiB prefix of `english.txt` and `chinese.txt`. |
| **Total** | **2,192** | Manifests carry model/oracle/dataset pins, counts, timestamp, and generation command. |

For bytes 0x80..0xff, core fixtures use U+0080..U+00FF and record their real
multi-byte UTF-8 encodings; they are not claims of invalid one-byte `&str`
inputs. Digests for the model, probes, every JSONL file, and every manifest are
in `docs/models/bpe-family.sha256`.

## 6. Contradictions resolved and remaining limits

- **No Split did not mean no splitting:** omitted `use_regex` defaults to true.
- The added id is not above the vocabulary: it aliases vocabulary id 50256.
- The fixture has `unk_token=null`; byte fallback is not enabled.
- No requested encode/decode behavior remains unresolved. Invalid UTF-8 encode
  behavior is outside the oracle's `&str` API and must be tested natively, not
  inferred from these fixtures.
