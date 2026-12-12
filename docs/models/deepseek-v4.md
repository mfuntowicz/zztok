# deepseek-v4: pinned pipeline and oracle semantics

## Reproducibility

- Model: `vendor/tokbench/data/models/deepseek-v4/tokenizer.json`
- SHA-256: `8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf`
- Dataset: `hf-internal-testing/tokenizers-test-data` @ `d6602dc1b50ec5ebf37c4ba0787d5e166c538222`
- Oracle: `tokenizers = "=0.23.1"`, `default-features = false`, `features = ["onig"]`
- Full evidence: `oracle/fixtures-bpe-models/probes.json`, model key `deepseek-v4` (57 probes)
- Regenerate: `cd oracle/fixtures-bpe-models && cargo run --release --locked`

Encodes use `add_special_tokens=false` unless marked `true`; decodes use
`skip_special_tokens=false`. Offsets are byte offsets. In added-token content,
`｜` is fullwidth vertical line U+FF5C and `▁` is lower one eighth block
U+2581.

## 1. Complete pipeline

### BPE model

| Field | Value |
|---|---|
| `vocab` | 128,000 entries, dense ids 0..127999 |
| `merges` | 127,741 rank-ordered entries |
| `dropout` | `null` |
| `unk_token` | `null` — there is no unknown token |
| `continuing_subword_prefix` / `end_of_word_suffix` | `null` / `null` |
| `fuse_unk` | `false` |
| `byte_fallback` | **`false`**, not true |
| `ignore_merges` | absent, hence `false` |

All 256 byte symbols are present, so every valid UTF-8 input has an ordinary
BPE representation without byte fallback or unk. Vocabulary entries 0..2 are
literal added-token spellings rather than ordinary ByteLevel-only strings;
the decoder's whole-token literal fallback handles them exactly.

Encode order is literal added-token extraction, empty-Sequence normalization,
three sequential isolated Splits, ByteLevel without a further regex, BPE, and
ByteLevel post-processing. Added-token matches remain barriers between
ordinary spans.

### Normalizer: empty Sequence is identity

Serialized exactly as:

```json
{"type":"Sequence","normalizers":[]}
```

Direct `Normalizer::normalize` probes, rather than inference from the type
name, show byte-for-byte identity:

| Input | Output hex | `identity` |
|---|---|---:|
| `e + U+0301`, U+00E9, Hangul U+1100 U+1161 | `65cc81c3a9e18480e185a1` | true |
| `a`, NUL, CR, LF, U+0301, U+200D | `61000d0acc81e2808d` | true |

Encoding also distinguishes NFD `e + U+0301` (`[71,17793]`) from precomposed
U+00E9 (`[619]`). There is no hidden NFC. The 46 added entries marked
`normalized=true` consequently also have identity-normalized match content.

### Pre-tokenizer: three sequential Splits, then ByteLevel

Every Split has `behavior="Isolated"`, `invert=false`. Each runs on the
pre-tokens produced by the preceding stage: stages can subdivide but never
rejoin earlier boundaries.

1. **Digit Split**, verbatim:

   ```text
   \p{N}{1,3}
   ```

2. **CJK Split**, verbatim:

   ```text
   [一-龥぀-ゟ゠-ヿ]+
   ```

   Exact ranges: U+4E00..U+9FA5 (`一`..`龥`), U+3040..U+309F
   (`぀`..`ゟ`), and U+30A0..U+30FF (`゠`..`ヿ`). U+9FA6 and
   U+9FFF are outside the Han range; U+3100 is outside the kana ranges.

3. **General Split**. The following is the exact regex in escaped display
   form. **Here only, `\r` denotes one literal stored carriage-return byte
   U+000D and `\n` one literal stored line-feed byte U+000A.** Those control
   characters really occur inside the pattern string; raw JSON serializes them
   as `\r` and `\n`. The other backslashes shown here are literal regex
   backslashes.

   ```text
   [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
   ```

   Alternatives, in priority order, are: one listed ASCII punctuation character
   followed by ASCII letters; an optional non-CR/LF/non-letter/non-punctuation/
   non-symbol prefix followed by letters **and marks**; optional ASCII space
   plus punctuation/symbols and trailing literal CR/LF; whitespace plus CR/LF;
   trailing whitespace lookahead; then remaining whitespace. There is no
   dedicated contraction alternative.

4. `ByteLevel(add_prefix_space=false, trim_offsets=true, use_regex=false)`.
   It performs byte-symbol conversion only; there is no fourth hidden regex.

### What the triple Split actually composes to

Direct pre-tokenizer probes give these final spans after **all three** Splits
and ByteLevel conversion (shown using their original input slices):

| Input | Final pre-token spans | Interpretation |
|---|---|---|
| `1234567890` | `123`(0,3), `456`(3,6), `789`(6,9), `0`(9,10) | First-stage digit boundaries persist; later stages never merge them. Final ids `[6895,18009,25744,18]`. |
| `中文abcひらがな123カタカナ!hello` | `中文`, `abc`, `ひらがな`, `123`, `カタカナ`, `!hello` at (0,6),(6,9),(9,21),(21,24),(24,36),(36,42) | CJK grouping, general letters, digit grouping, and punctuation+ASCII-word grouping compose left to right. |
| `a + U+0301 U+0302 + b` | one span (0,6) | Unlike llama-3, the general letter alternative includes marks. |
| `!hello ?World !é` | `!hello`(0,6), ` ?`(6,8), `World`(8,13), ` !`(13,15), `é`(15,17) | The punctuation+ASCII-word alternative works at position zero. An earlier space+punctuation match consumes ` ?`, so later `?World` is not one match; `!é` cannot use the ASCII-letter alternative. |
| U+4DFF U+4E00 U+9FA5 U+9FA6 U+303F U+3040 U+309F U+30A0 U+30FF U+3100 | individual spans (0,3), (3,9), (9,12), (12,15), (15,21), (21,24), (24,27), (27,30) | Range-edge evidence after stage three: U+4E00+U+9FA5 and U+3040+U+309F remain grouped; outside characters do not join them; U+30A0 punctuation is separated from U+30FF by stage three even though stage two includes both. |

The last example is important: the second Split can form a CJK span which the
third subsequently subdivides. Implementing only a union of the three regexes,
or running them in parallel, is not equivalent.

### Post-processor

`ByteLevel(add_prefix_space=true, trim_offsets=false, use_regex=true)` adds no
ids and does not prepend a space to token text. No template follows it.

| Input | Flag | Ids |
|---|---:|---|
| `hello` | false | `[33310]` |
| `hello` | true | `[33310]` |
| empty | true | `[]` |

There is no automatic BOS/EOS. Literal added tokens in the raw input are still
recognized under both flag values.

### Decoder

`ByteLevel(add_prefix_space=true, trim_offsets=true, use_regex=true)`. Ordinary
ByteLevel vocabulary strings are inverse-mapped to bytes; a token containing
characters outside that alphabet uses the whole token's literal UTF-8 bytes.
Added ids decode literally. All bytes are concatenated before UTF-8-lossy
conversion. The configuration fields do not alter that decode-chain behavior.

## 2. Id-space layout: added ids do not start at 1283

| Namespace | Ids | Count | Notes |
|---|---:|---:|---|
| BPE vocabulary | 0..127999 | 128,000 | Dense, including ids 0, 1, and 2. |
| Added tokens, low block | 0..2 | 3 | Exact aliases of vocabulary entries with identical content. |
| Added tokens, high block | 128000..129279 | 1,280 | Immediately above the vocabulary. |
| Total added entries | two blocks | **1,283** | **Not** a contiguous 0..1282 range. |
| Valid union | 0..129279 | 129,280 | Dense; no holes and no extra offset. |
| First invalid id | 129280 | — | Oracle decode silently omits it. |

The low aliases are:

| Id | Vocabulary string = added content |
|---:|---|
| 0 | `<｜begin▁of▁sentence｜>` |
| 1 | `<｜end▁of▁sentence｜>` |
| 2 | `<｜▁pad▁｜>` |

Ordinary BPE ids start at zero too; they are **not** rebased by 1283. Id 3 is
the ordinary vocabulary string `!` and decodes to hex `21`. `hello` emits base
id 33310, and the mixed sentence emits `!` as id 3. Exact added spellings emit
their added ids; for the low three, vocabulary and added representations are
indistinguishable in the external id stream and have identical decode output.

## 3. Complete added-token inventory summary

All 1,283 entries have `lstrip=false`, `rstrip=false`, and
`single_word=false`. Six contiguous flag blocks cover the complete inventory:

| Ids | Count | `special` | `normalized` | Contents / endpoints |
|---|---:|---:|---:|---|
| 0..2 | 3 | true | false | begin-of-sentence, end-of-sentence, pad |
| 128000..128799 | 800 | true | false | `<｜place▁holder▁no▁0｜>` through `<｜place▁holder▁no▁799｜>` |
| 128800..128845 | 46 | **false** | **true** | `<｜fim▁hole｜>` through `<｜read_url｜>`; FIM, chat, tool, repository, and related control spellings |
| 128846..129263 | 418 | true | false | `<｜end_of_query｜>` through `<｜rl_image_start｜>` |
| 129264..129270 | 7 | **false** | **false** | `<｜image2｜>` through `<｜tr｜>` |
| 129271..129279 | 9 | true | false | `<｜/polygon｜>` through `<｜image｜>` |

Totals are 1,230 special + 53 non-special; 46 normalized=true + 1,237
normalized=false. Non-special status does not disable literal extraction.
Identity normalization makes the normalized=true block byte-stable.

Representative probes; the golden fixture separately checks every one of the
1,283 spellings alone:

| Input | Ids | Interpretation |
|---|---|---|
| `<｜begin▁of▁sentence｜>` | `[0]` | Low overlapping id alone. |
| `x<｜begin▁of▁sentence｜>y` | `[90,0,91]` | Embedded extraction between letters. |
| two adjacent begin-of-sentence spellings | `[0,0]` | Adjacent occurrences stay separate. |
| `<｜fim▁hole｜>` | `[128800]` | Non-special + normalized=true entry is still extracted. |
| `x<｜fim▁hole｜>y` | `[90,128800,91]` | Same behavior in an ordinary-text gap. |
| `<｜image｜>` | `[129279]` | Last valid added id. |
| `<｜image｜` | `[30,28217,10253,28217]` | Partial spelling remains ordinary text. |
| `<｜IMAGE｜>` | `[30,28217,108623,28217,32]` | Case variant does not match. |

## 4. Grammar and decode evidence

| Input or ids | Ids or decode | Evidence |
|---|---|---|
| empty | `[]` → empty | Empty no-specials baseline. |
| `hello` | `[33310]` | Ordinary base-vocabulary id, not rebased. |
| `a   b\tc\r\nd  ` | `[67,262,291,28544,204,201,70,262]` | CR and LF are separate final ids here; all whitespace survives. |
| `don't stop 'Re 'LL` | `[20385,1664,6409,905,2167,905,3699]` | Attached `'t` is grouped by punctuation+ASCII letters; space-led apostrophes split separately. |
| `hello!!!...??? world` | `[33310,34513,1613,50640,2058]` | Punctuation/symbol runs. |
| `中文字 ひらがな カタカナ` | `[525,10541,223,40259,4970,2936,2942,223,15961,11767,15961,27071]` | Chinese and both kana scripts after all three Splits. |
| `English 中文 العربية हिन्दी 한국어` | `[17530,223,21134,55595,17278,112789,8714,51345,9227]` | Mixed-script probe. |
| `hello world, 123! don't stop` | `[33310,2058,14,223,6895,3,2090,1664,6409]` | Separate space before digit group; `!` is base vocab id 3. |
| `e + U+0301` | `[71,17793]` → original NFD | Empty normalizer is identity. |
| U+00E9 | `[619]` → `c3a9` | Precomposed comparison. |
| `[0]` | `<｜begin▁of▁sentence｜>` | Low alias decodes exactly. |
| `[129279]` | `<｜image｜>` | Last valid added id decodes literally. |
| `[129280]` | empty | Invalid id silently omitted. |
| `[0,129280,129279]` | begin-of-sentence immediately followed by image token | Invalid middle id omitted. |
| `[225]` | hex `efbfbd` | Vocabulary id 225 produces raw 0x80, then U+FFFD. |
| `[130]` | hex `efbfbd` | Raw unterminated 0xc3 becomes U+FFFD. |
| `[130,105]` | `é`, hex `c3a9` | Raw 0xc3 0xa9 joins across ids before validation. |

## 5. Golden fixtures

All records have exactly `input_hex`, `ids`, `decoded_hex`, and `note`; no
fixture line carries a timestamp. Every non-empty input produced nonempty ids.
All added-token alone records were additionally checked to be the declared
singleton id.

| Category | Records | Coverage |
|---|---:|---|
| `core_grammar` | 1,339 | Shared byte/whitespace/control matrix, digit groups, punctuation+words, exact CJK range edges, all-three-Split cases, marks, and mixed scripts. |
| `added_tokens` | 1,483 | **All 1,283 alone** plus exactly 200 deterministic embedded/adjacent/partial/case/repeat samples. |
| `pathological` | 15 | Long repeats, base64, hex, URLs, nested JSON, minified JS, long identifier, no-space CJK, whitespace-only. |
| `vocab_sample` | 600 | 300 byte-length-stratified entries, each alone and in a sentence; literal-fallback entries are eligible. |
| `corpus_sample` | 40 | 20 records each from deterministic partitions of the first 64 KiB of English and Chinese fixtures. |
| **Total** | **3,477** | Root and per-category manifests carry oracle/model/dataset pins, counts, timestamp, and generation command. |

For byte values 0x80..0xff, core fixtures use U+0080..U+00FF and record actual
multi-byte UTF-8, never invalid Rust strings. The model, probes, all JSONL
files, and all manifests are digest-listed in
`docs/models/bpe-family.sha256`.

## 6. Contradictions resolved and remaining limits

- Added ids are **0..2 plus 128000..129279**, not 0..1282; vocabulary ids are
  not shifted and only 0..2 overlap.
- `byte_fallback=false` and `unk_token=null`, contrary to the initial family
  assumptions.
- The normalizer is proven identity, not an implied NFC stage.
- The three Splits are sequential, and the third can subdivide CJK spans made
  by the second. Their regexes contain real CR/LF characters as documented.
- No requested pipeline, id-space, or decode behavior remains unresolved.
  Invalid UTF-8 encoding is outside the oracle's `&str` API and needs native
  tests rather than fabricated golden inputs.
