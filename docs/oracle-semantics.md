# Oracle semantics: Qwen3.5-4B with hf-tokenizers 0.23.1

## Scope and reproducibility

These results were measured directly with `tokenizers = "=0.23.1"`,
`default-features = false`, `features = ["onig"]`, using
`Tokenizer::from_file` on the pinned `models/qwen35-4b/tokenizer.json`.
The compiler was `rustc 1.100.0 (0ef1bc386 2026-11-09)`. The model SHA-256 is
`5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`.
All encode examples use `add_special_tokens=false` unless explicitly marked
otherwise; all decode examples use `skip_special_tokens=false`.

The generator and its committed lockfile are in `oracle/fixtures-rs/`.
`oracle/fixtures-rs/probes.json` contains the complete inputs, ids, token
strings, offsets, decode results, and interpretations for all 42 probes.
Reproduce from the crate directory with:

```text
cargo run --release --locked
```

In the tables below, `decode` is shown as text when unambiguous and as
lowercase hexadecimal bytes where the byte-level behavior matters. Token
strings such as `Ġa` are the model's ByteLevel vocabulary spelling, not raw
UTF-8.

## 1. Are non-special added tokens extracted like special ones?

**Yes.** Both sets are recognized literally in the raw input. The
`special=false` flag does not disable extraction and does not require token
boundaries or surrounding whitespace.

| Input | Resulting ids | Decoded output | Interpretation |
|---|---:|---|---|
| `<tool_call>` | `[248058]` | `<tool_call>` | Non-special token alone becomes one id. |
| `x<tool_call>y` | `[87, 248058, 88]` | original input | Extraction occurs between two letters. |
| `before <think>reasoning</think> after` | `[14372, 220, 248068, 19290, 286, 248069, 1238]` | original input | Both non-special think tokens are isolated. |
| `<|im_start|>hello<|im_end|>` | `[248045, 14556, 248046]` | original input | Special added tokens behave the same way. |

This is extraction before the ordinary NFC/Split/ByteLevel/BPE pipeline, not
an accidental BPE merge: the added ids are outside the base vocabulary range
`0..248043`.

## 2. Where and how is NFC applied?

**NFC is applied independently to each ordinary-text gap between added-token
matches. Gaps are not concatenated before normalization, and normalization
never crosses an added-token span.** Added-token content itself is matched
and emitted literally (`normalized=false` for all 26 entries). All added-token
spellings in this model are ASCII, so their content is NFC-stable in any case.

| Input | Resulting ids | Decoded bytes/text | Interpretation |
|---|---:|---|---|
| `é` (U+00E9) | `[933]` | `c3a9` | Precomposed reference. |
| `e` + U+0301 | `[933]` | `c3a9` | The decomposed spelling normalizes to the same ids. |
| `e` + U+0301 + `<|im_end|>` | `[933, 248046]` | `é<|im_end|>` | NFC applies in the ordinary gap before the token. |
| `e<|im_end|>` + U+0301 | `[68, 248046, 52033]` | `653c7c696d5f656e647c3ecc81` | The final combining acute remains U+0301; it does **not** compose with the `e` before the added token. |
| U+0301 + `<|im_end|>e` | `[52033, 248046, 68]` | `cc813c7c696d5f656e647c3e65` | The two gaps are independent in the opposite direction too. |

If the implementation instead concatenated the gaps and ran one NFC pass,
the fourth row would incorrectly become `[933, 248046]`. The required
algorithm is therefore: scan raw text into ordinary/added spans; NFC each
ordinary span separately; then Split, ByteLevel, and BPE each normalized gap
without joining it to another gap.

## 3. Added-token order, adjacency, overlap, and partial matches

The observed matching rule is **literal, case-sensitive, left-to-right, and
non-overlapping**. A successful match consumes its entire spelling and scanning
resumes immediately after it. Incomplete or altered spellings stay in the
ordinary stream.

| Input | Resulting ids | Interpretation |
|---|---:|---|
| `<tool_call></tool_call>` | `[248058, 248059]` | Adjacent distinct matches need no separator. |
| `<|im_start|><|im_start|>` | `[248045, 248045]` | Repetition emits one id per occurrence. |
| `<|im_start|<|im_start|>` | `[27, 91, 316, 4747, 91, 248045]` | The incomplete first candidate is ordinary text; the complete later occurrence still matches. |
| `<|im_star` | `[27, 91, 316, 30642]` | A strict prefix does not match. |
| `<|im_start|extra` | `[27, 91, 316, 4747, 91, 15006]` | A missing `>` does not match. |
| `<|IM_START|>` | `[27, 91, 1728, 12671, 91, 29]` | Matching is case-sensitive. |
| `<Tool_Call>` | `[27, 7494, 73427, 29]` | The same is true for non-special tokens. |
| `<|endoftext|> < |im_start|>` | `[248044, 361, 735, 316, 4747, 91, 29]` | Whitespace inserted into a spelling prevents its match; the exact first token still matches. |

The golden `added_tokens.jsonl` also covers every ordered adjacent pair among
all 26 tokens, every token alone/embedded/prefixed/suffixed/repeated, partials,
case variants, and interleaving with ordinary text.

**Limit of what this model can prove:** none of the 26 token contents is a
proper prefix of another, so this fixture cannot create two successful matches
that start at the same position and have different lengths. The probes prove
leftmost non-overlapping behavior, but cannot empirically distinguish
longest-first from shortest-first for that hypothetical tie. Longest-first is
consistent with every observation and is the safe deterministic rule for the
implementation; no stronger empirical claim is made.

## 4. Decode with specials, added ids, and adversarial vocab bytes

With `skip_special_tokens=false`, special and non-special added ids decode to
their exact literal contents, with no inserted separators.

| Ids | Decode result | Hex bytes |
|---:|---|---|
| `[248044]` | `<|endoftext|>` | `3c7c656e646f746578747c3e` |
| `[248058]` | `<tool_call>` | `3c746f6f6c5f63616c6c3e` |
| `[248069]` | `</think>` | `3c2f7468696e6b3e` |
| `[248044, 248045]` | `<|endoftext|><|im_start|>` | `3c7c656e646f746578747c3e3c7c696d5f73746172747c3e` |

Base-vocabulary entries are first mapped from ByteLevel Unicode back to raw
bytes, and the bytes of adjacent ids are concatenated **before** conversion to
the Rust `String` returned by `decode`. Invalid UTF-8 is replaced with U+FFFD;
it is not returned as arbitrary bytes and is not an error.

| Ids | Raw vocab bytes | Decode result | Decode hex |
|---:|---|---|---|
| `[222]` | `80` (lone continuation) | U+FFFD | `efbfbd` |
| `[127]` | `c3` (unterminated lead) | U+FFFD | `efbfbd` |
| `[127, 102]` | `c3 a9` | `é` | `c3a9` |

The final row is important: a valid code point split across token boundaries
must survive. For byte-exact oracle compatibility, decode all base-vocab and
added contents into one byte stream, then apply UTF-8 lossy conversion
semantics to invalid subsequences. An API that returns bytes rather than a
Rust `String` must at least reproduce the oracle's replacement bytes when used
for tokbench's decoded-text comparison.

## 5. Invalid ids at or above 248070

**The 0.23.1 oracle silently omits unknown ids. It neither returns an error nor
inserts U+FFFD for the unknown id.**

| Ids | Decode result | Hex bytes |
|---:|---|---|
| `[248069]` | `</think>` | `3c2f7468696e6b3e` |
| `[248070]` | empty string | empty |
| `[250000]` | empty string | empty |
| `[248044, 250000, 248045]` | `<|endoftext|><|im_start|>` | `3c7c656e646f746578747c3e3c7c696d5f73746172747c3e` |

This is a deliberate divergence from the frozen zztok C ABI, which specifies
`ZZ_ERR_INVALID_ID`, no partial output, and fail-closed handling for ids above
248069. The oracle result is recorded here rather than hidden. Tokbench feeds
reference-generated valid ids to decode, so the stricter zztok policy does not
change ordinary benchmark decode cells, but an arbitrary-id differential test
must encode this policy difference explicitly.

## 6. Does `add_special_tokens=true` insert anything?

**No. For this tokenizer's ByteLevel post-processor, true and false produce the
same ids. There is no automatic BOS/EOS/template insertion.**

| Input | Flag | Ids |
|---|---|---:|
| `hello` | `false` | `[14556]` |
| `hello` | `true` | `[14556]` |
| `<|im_start|>hello<|im_end|>` | `false` | `[248045, 14556, 248046]` |
| `<|im_start|>hello<|im_end|>` | `true` | `[248045, 14556, 248046]` |

Thus the flag does not control whether already-present added tokens are
recognized; it only permits a post-processor to add special ids, and this
post-processor adds none.

## 7. Split + ByteLevel at boundaries

A single ASCII space is absorbed into the following letter or punctuation
split. With multiple spaces before ordinary text, the preceding whitespace is
separate and only the final space joins that text. ByteLevel then maps each
split independently to bytes and BPE ids. Whitespace is never silently dropped.

| Input | Ids | Token strings | Boundary interpretation |
|---|---:|---|---|
| ` a` | `[264]` | `["Ġa"]` | Space + letter is one unit. |
| ` !` | `[729]` | `["Ġ!"]` | Space + punctuation is one unit. |
| `  a` | `[220, 264]` | `["Ġ", "Ġa"]` | First space separate, second attached. |
| `a   b` | `[64, 256, 292]` | `["a", "ĠĠ", "Ġb"]` | Two spaces separate, final space joins `b`. |
| `a   ` | `[64, 262]` | `["a", "ĠĠĠ"]` | All trailing spaces remain in one trailing-whitespace token. |
| `a\r\nb` | `[64, 317, 65]` | `["a", "čĊ", "b"]` | CRLF is one newline split. |
| `\tword` | `[64061]` | `["ĉword"]` | A tab is the optional non-letter prefix of the letter split. |

The contraction apostrophe is specifically ASCII U+0027. For comparison,
`don't 'Re` produced `[14572, 914, 359, 674]`, whereas replacing the
apostrophes with U+02BC produced `[14572, 134, 120, 83, 220, 134, 120, 674]`.
Unicode case folding does not turn U+02BC into the contraction delimiter.

## Invalid UTF-8 encode inputs and fixture interpretation

Rust `&str` makes invalid UTF-8 encode inputs unrepresentable, so no such input
is claimed in the oracle fixtures. The core category contains all 128 ASCII
single-byte inputs. For numeric byte values `0x80..0xff`, it uses U+0080 through
U+00FF and records the **actual multi-byte UTF-8 encoding** in `input_hex`;
these are coverage substitutes, not invalid one-byte inputs. The 1024-pair grid
uses the same explicitly documented convention. This limitation is also in the
category manifests. The zztok API's invalid-UTF-8 rejection needs separate
native unit tests, not an hf-tokenizers encode golden.

Every golden line has exactly `input_hex`, `ids`, `decoded_hex`, and `note`.
`decoded_hex` is the UTF-8 output of `decode(ids, false)`. Oracle/version,
model digest, timestamp, counts, and limitations live in the manifests rather
than being duplicated on every record.
