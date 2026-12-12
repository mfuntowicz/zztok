# t5-base: Precompiled + Metaspace + Unigram oracle semantics

## 1. Scope and reproducibility

This document describes the pinned fixture, not an arbitrary SentencePiece or T5
export. The model is `vendor/tokbench/data/models/t5-base/tokenizer.json` from
`hf-internal-testing/tokenizers-test-data` at revision
`d6602dc1b50ec5ebf37c4ba0787d5e166c538222`.

| Item | Value |
|---|---|
| Model SHA-256 | `d2acde0d8d71dd30a711834b07781b9c89feaac33fd332f60507699282740066` |
| Oracle | `hf-tokenizers/tokenizers 0.23.1` |
| Cargo dependency | `tokenizers = "=0.23.1", default-features = false, features = ["onig"]` |
| Additional features needed | **None.** This configuration builds and runs Unigram, Precompiled, WhitespaceSplit, Metaspace, TemplateProcessing, and the Metaspace decoder. |
| Chars-map parser resolved by the lockfile | `spm_precompiled 0.1.4` |
| Probe file | `oracle/fixtures-nlmodels/probes.json` (75 probes for this model) |
| Golden tree | `tests/fixtures/golden-t5-base/` |
| Reproduction | `cd oracle/fixtures-nlmodels && cargo run --release --locked` |

Unless a row explicitly says otherwise, encode probes use
`add_special_tokens=false` and decode probes use `skip_special_tokens=false`.
The JSON probes include token strings, original offsets, type ids, both decode
modes, and hexadecimal bytes. The golden records carry exact input/output bytes.
The generator uses a fixed manifest timestamp, so repeated locked runs reproduce
all outputs and `docs/models/nl-family.sha256` byte-for-byte.

## 2. Complete serialized pipeline

### 2.1 Model and vocabulary

The legacy fixture has **no `model.type` member**. Tokenizers 0.23.1 selects its
Unigram implementation through its legacy/untagged model deserializer. The
complete `model` key set is exactly `unk_id` and `vocab`:

```json
{ "unk_id": 2 }
```

There is no serialized `byte_fallback` member; deserialization defaults it to
**false**. There is no `merges` member. `vocab` is an array of exactly 32,100
entries, and every entry is a two-element `[string, score]` array. Array index
is the token id, so ids are dense `0..32099`. Scores are numbers, with minimum
`-13.590115547180176` and maximum `0.0`. Exactly 103 entries have score zero:
the three base specials and the 100 extra specials listed below. There are
21,987 strings beginning with U+2581 `▁`.

The first entries illustrate the representation (values quoted here are the
exact JSON values):

```json
[
  ["<pad>", 0.0],
  ["</s>", 0.0],
  ["<unk>", 0.0],
  ["▁", -2.0122928619384766],
  ["X", -2.486478805541992],
  [".", -3.5449328422546387],
  [",", -3.649247407913208],
  ["s", -3.9033992290496826],
  ["▁the", -3.9598512649536133]
]
```

### 2.2 Normalizer: Precompiled chars-map

The normalizer object has type `Precompiled` and one other field:

```text
.normalizer.precompiled_charsmap = <base64 string>
```

The base64 field is present; this is not an optional or absent-map case.

| Property | Measured value |
|---|---|
| Base64 characters | 316,720 |
| Decoded binary size | 237,539 bytes |
| Decoded binary SHA-256 | `0942789e0111452f1cc446f70036e26d24458c3c7858c53cc12ca4d87531279b` |
| First 32 bits, little-endian | 177,152 = trie byte length |
| Trie units | 44,288 little-endian `u32` values |
| Normalized-string table | Remaining 60,383 bytes, starting at binary offset 177,156 |

The binary layout used by `spm_precompiled` is:

```text
u32_le trie_byte_length
u32_le trie_units[trie_byte_length / 4]
utf8 normalized_string_table[remaining bytes]
```

The trie is SentencePiece's Darts double-array. A matched value is an offset
into the normalized-string table; bytes from that offset to the next NUL are the
replacement. A value may point into the middle of an existing NUL-terminated
entry. The parser validates that the complete normalized table is UTF-8.

The tokenizers 0.23.1 wrapper iterates extended grapheme clusters. For a
grapheme shorter than six UTF-8 bytes, it first calls `transform` on the complete
grapheme byte string. `transform` uses the first result from the double-array's
ordered common-prefix search; there is no separate check that the match consumed
the whole grapheme, and the returned replacement substitutes for the entire
grapheme passed to `replace`. If that lookup fails (or the grapheme is six bytes
or longer), the wrapper attempts a lookup for each Unicode scalar independently
and leaves unmatched scalars unchanged. Rewrites are accompanied by offset
transformations so the oracle can map token offsets back to the original input;
an exact implementation that exposes offsets must preserve those transformations
as well as the text.

Direct normalizer probes establish what this particular blob does:

| Input | Normalized output | Interpretation |
|---|---|---|
| `Hello WORLD` | `Hello WORLD` | ASCII letters and case are unchanged. |
| `CAFÉ ÉCOLE` | `CAFÉ ÉCOLE` | Precomposed Latin and uppercase are unchanged. |
| decomposed `café résumé` | `café résumé` | Combining acute sequences compose to precomposed Latin. |
| `ＡＢＣ １２３` | `ABC 123` | Fullwidth ASCII compatibility-folds to ASCII. |
| `oœuf ﬁnance` | `oœuf finance` | U+FB01 `ﬁ` folds to `fi`; `œ` is not folded. |
| `Привет мир` | `Привет мир` | Cyrillic letters and case are unchanged. |
| `hello▁world` | `hello world` | Literal U+2581 becomes ASCII space **before** pre-tokenization. |
| `▁▁` | two ASCII spaces | This explains why literal Metaspace markers can disappear from encoding. |
| `a` U+00A0 `b` U+3000 `c` | `a b c` | NBSP and ideographic space become ASCII spaces. |

This is not BertNormalizer: it does not lowercase ASCII/Cyrillic and does not
strip precomposed Latin accents. It is also not safe to replace it with an
assumed generic NFC/NFKC pass; the embedded trie and its grapheme lookup rules
are normative.

### 2.3 Pre-tokenizer: Sequence[WhitespaceSplit, Metaspace]

The exact serialized object is:

```json
{
  "type": "Sequence",
  "pretokenizers": [
    {"type":"WhitespaceSplit"},
    {
      "type":"Metaspace",
      "replacement":"▁",
      "str_rep":"▁",
      "add_prefix_space":true
    }
  ]
}
```

The legacy Metaspace deserializer defaults `split` to **true** and
`prepend_scheme` to **Always**; `add_prefix_space=true` is consistent with that
default. `str_rep` is the legacy serialized spelling of the same U+2581
replacement and is not a second independent option. There is no serialized
`add_separator` or separate whitespace-removal option: removal belongs to
WhitespaceSplit, while Metaspace supplies replacement/prepending/splitting.

The components run in order:

1. `WhitespaceSplit` splits at Rust `char::is_whitespace` and **removes** every
   delimiter. It does not isolate punctuation and does not preserve a count of
   spaces. Consequently, empty input and whitespace-only input have no
   pretokens.
2. Metaspace processes each remaining word independently: replace any internal
   ASCII space with `▁`, prepend `▁` unless the split already starts with it,
   then split on `▁` with `MergedWithNext`. After WhitespaceSplit, the ordinary
   result is one `▁`-prefixed pretoken per nonempty whitespace-delimited word.

Because Precompiled first converts literal U+2581 to ASCII space, a literal `▁`
is a separator here, not a way to force vocabulary id 3. Multiple spaces,
leading spaces, and trailing spaces are lost before Unigram runs.

### 2.4 Added-token inventory and matching

There are exactly 103 added entries. Every one has `special=true`,
`single_word=false`, `lstrip=false`, `rstrip=false`, and `normalized=false`.
Every added id aliases the string at the same index in `model.vocab`; there is
no external added-id range.

| Id(s) | Content(s) |
|---|---|
| 0 | `<pad>` |
| 1 | `</s>` |
| 2 | `<unk>` |
| 32000..32099 | `<extra_id_99>` through `<extra_id_0>` respectively |

Equivalently, for every decimal `n` from 0 through 99, id `32099-n` has content
`<extra_id_n>`. This compact rule is the complete 100-token extra inventory;
there are no gaps or non-special exceptions.

For **every** added entry, encoding its content alone gives exactly its id and
`decode([id], false)` returns its exact content. For every entry, the exhaustive
golden probe `before CONTENT after` gives `[274,id,227]` and decodes as
`beforeCONTENT after`: the special itself has no `▁`, while the following word
does. Representative rows are:

| Input | Ids | Decoded, specials included |
|---|---|---|
| `<pad>` | `[0]` | `<pad>` |
| `</s>` | `[1]` | `</s>` |
| `<unk>` | `[2]` | `<unk>` |
| `<extra_id_99>` | `[32000]` | `<extra_id_99>` |
| `<extra_id_0>` | `[32099]` | `<extra_id_0>` |
| `before <pad> after` | `[274,0,227]` | `before<pad> after` |
| `before </s> after` | `[274,1,227]` | `before</s> after` |
| `before <unk> after` | `[274,2,227]` | `before<unk> after` |
| `before <extra_id_99> after` | `[274,32000,227]` | `before<extra_id_99> after` |
| `before <extra_id_0> after` | `[274,32099,227]` | `before<extra_id_0> after` |
| `<pad></s><unk><extra_id_0>` | `[0,1,2,32099]` | `<pad></s><unk><extra_id_0>` |

Matching is exact, case-sensitive, raw-text extraction and needs no surrounding
word boundary. `x</s>y<extra_id_0>z` gives
`[3,226,1,3,63,32099,3,172]`. Partial `<extra_id_0` is ordinary text and gives
`[3,2,25666,834,23,26,834,632]`; `</S>` is also ordinary and gives
`[3,2,87,134,3155]`. The golden category exhausts all 103 tokens in 11
alone/embedded/repeat/partial contexts and all 10,609 ordered adjacent pairs.

### 2.5 Post-processor: TemplateProcessing

The exact serialized templates and EOS binding are:

```json
{
  "type": "TemplateProcessing",
  "single": [
    {"Sequence":{"id":"A","type_id":0}},
    {"SpecialToken":{"id":"</s>","type_id":0}}
  ],
  "pair": [
    {"Sequence":{"id":"A","type_id":0}},
    {"SpecialToken":{"id":"</s>","type_id":0}},
    {"Sequence":{"id":"B","type_id":0}},
    {"SpecialToken":{"id":"</s>","type_id":0}}
  ],
  "special_tokens": {
    "</s>":{"id":"</s>","ids":[1],"tokens":["</s>"]}
  }
}
```

The pair template deliberately has type id zero for both A and B in this
fixture. `add_special_tokens=false` suppresses the automatic EOS only; raw
special-token recognition remains active.

| Input | Flag | Ids | Type ids | Decoded, specials included |
|---|---:|---|---|---|
| `hello` | false | `[21820]` | `[0]` | `hello` |
| `hello` | true | `[21820,1]` | `[0,0]` | `hello</s>` |
| empty | false | `[]` | `[]` | empty |
| empty | true | `[1]` | `[0]` | `</s>` |
| `hello</s>` | true | `[21820,1,1]` | `[0,0,0]` | `hello</s></s>`; literal and template EOS both survive. |
| pair `hello`, `world` | false | `[21820,296]` | `[0,0]` | `hello world` |
| pair `hello`, `world` | true | `[21820,1,296,1]` | `[0,0,0,0]` | `hello</s> world</s>` |

### 2.6 Decoder: Metaspace

The exact serialized decoder is:

```json
{
  "type":"Metaspace",
  "replacement":"▁",
  "str_rep":"▁",
  "add_prefix_space":true
}
```

As in the pre-tokenizer, legacy defaults make `prepend_scheme=Always` and
`split=true` (the latter does not affect decode). Decode each token in sequence:

- In token index zero, **drop every U+2581** when the prepend scheme is not
  Never.
- In every later token, replace every U+2581 with one ASCII space.
- Concatenate the results. Other characters, including special-token angle
  brackets, are unchanged.

With `skip_special_tokens=true`, all 103 special ids are removed first. This
includes id 2 generated for OOV input. Unknown out-of-range ids are silently
omitted by the oracle.

| Ids | Decoded, skip=false | Decoded, skip=true | Interpretation |
|---|---|---|---|
| `[21820,296]` (`▁hello`,`▁world`) | `hello world` | same | Initial marker dropped; later marker becomes space. |
| `[7276,296]` (`world`,`▁world`) | `world world` | same | No marker is required in the first token. |
| `[21820,7276]` (`▁hello`,`world`) | `helloworld` | same | No marker in the second token means no inserted space. |
| `[3,7276,3,7276]` | `world world` | same | Standalone `▁` ids obey the same rule. |
| `[3,21820]` | ` hello` | same | First standalone marker drops; the second token's marker leaves one leading space. |
| `[21820,296,1]` | `hello world</s>` | `hello world` | EOS is literal with skip=false. |
| `[0,1,2,32000,32099]` | `<pad></s><unk><extra_id_99><extra_id_0>` | empty | Representative specials; all 103 were also probed together. |
| `[32100]` | empty | empty | First invalid id is silently omitted. |
| `[1,32100,2]` | `</s><unk>` | empty | Invalid middle id is omitted; valid specials still decode. |

## 3. Unigram algorithm required for reimplementation

Run Unigram independently on each `▁`-prefixed pretoken. The constructor builds
a byte trie over every vocabulary string and retains each entry's `f64` score.
It sets `fuse_unk=true`; `byte_fallback=false` comes from the absent serialized
field.

For deterministic encoding (`alpha=None`, `nbest_size=None` in this fixture),
the optimized oracle performs Viterbi dynamic programming over UTF-8 byte
positions:

1. At every Unicode-scalar start position, enumerate all vocabulary strings that
   are prefixes of the remaining byte string. Each candidate ends at
   `start + token_byte_length` and has candidate path score
   `best_score[start] + token_score`.
2. Replace the best node at the candidate end only when the candidate score is
   strictly greater. Thus ties retain the path discovered first.
3. If no vocabulary candidate has exactly the current scalar's UTF-8 length,
   add an unknown arc for that one scalar using id 2 and score
   `min_vocabulary_score - 10.0`, here `-23.590115547180176`. The existence of a
   longer candidate does not suppress this fallback when no one-scalar entry
   exists.
4. Backtrack the best path from the end of the pretoken. Concatenate adjacent
   unknown arcs into one surface string (`fuse_unk=true`). At id conversion,
   that fused surface is absent from the vocabulary, so the whole contiguous
   unknown span becomes one id 2. There is no `<0xNN>` byte fallback.

Encoding token strings for an unknown span retain the original surface text,
but decoding uses id 2's vocabulary string `<unk>`. This distinction is visible
in `token_strings` and explains the lossy round trip.

### Segmentation and OOV evidence

| Input | Ids | Token strings | Decoded | Interpretation |
|---|---|---|---|---|
| `unbelievable` | `[25525]` | `▁unbelievable` | `unbelievable` | Whole-word candidate wins. |
| `tokenization` | `[14145,1707]` | `▁token`,`ization` | `tokenization` | Best path splits the compound-like word. |
| `internationalization` | `[1038,1707]` | `▁international`,`ization` | `internationalization` | A different best path uses the longer prefix. |
| `a` | `[3,9]` | `▁`,`a` | `a` | Standalone prefix plus single character. |
| `X` | `[3,4]` | `▁`,`X` | `X` | Case is preserved. |
| `.` | `[3,5]` | `▁`,`.` | `.` | Punctuation is not pre-isolated; Unigram chooses it. |
| `!!!?.,;:` | `[3,3158,58,5,6,117,10]` | `▁`,`!!!`,`?`,`.`,`,`,`;`,`:` | `!!!?.,;:` | The three-exclamation vocabulary piece wins within the run. |
| `hello🤖world` | `[21820,2,7276]` | `▁hello`,`🤖`,`world` | `hello<unk>world` | Known pieces surround one unknown scalar. |
| `🤖` | `[3,2]` | `▁`,`🤖` | `<unk>` | Prefix remains; emoji maps to unk id 2. |
| `🤖😀🚀` | `[3,2]` | `▁`,`🤖😀🚀` | `<unk>` | Three adjacent unknown scalars fuse to one unk id. |
| `a🤖b😀c` | `[3,9,2,115,2,75]` | `▁`,`a`,`🤖`,`b`,`😀`,`c` | `a<unk>b<unk>c` | Separated unknown spans produce separate unk ids. |
| `中文` | `[3,2]` | `▁`,`中文` | `<unk>` | This fixture lacks a one-scalar CJK path and fuses the unknown run. |
| `한국어 텍스트` | `[3,2,3,2]` | `▁`,`한국어`,`▁`,`텍스트` | `<unk> <unk>` | Each whitespace-delimited unknown word gets its own id 2. |

## 4. Normalization, whitespace, and round-trip evidence

| Input | Ids | Token strings | Decoded | Interpretation |
|---|---|---|---|---|
| empty | `[]` | `[]` | empty | No EOS with the flag false. |
| `hello` | `[21820]` | `▁hello` | `hello` | Automatic word prefix. |
| `hello world` | `[21820,296]` | `▁hello`,`▁world` | `hello world` | One prefix per word. |
| `Hello WORLD` | `[8774,3,30944]` | `▁Hello`,`▁`,`WORLD` | `Hello WORLD` | ASCII case is not folded. |
| `The quick brown fox jumps over the lazy dog.` | `[37,1704,4216,3,20400,4418,7,147,8,19743,1782,5]` | `▁The ▁quick ▁brown ▁ fox ▁jump s ▁over ▁the ▁lazy ▁dog .` | original text | Viterbi chooses both whole words and subwords. |
| ` hello` | `[21820]` | `▁hello` | `hello` | Leading whitespace is discarded; prefix is still automatic. |
| `hello ` | `[21820]` | `▁hello` | `hello` | Trailing whitespace is discarded. |
| `hello   world` | `[21820,296]` | `▁hello`,`▁world` | `hello world` | Three spaces collapse to one decoded space. |
| mixed whitespace around/between `hello`,`world` | `[21820,296]` | `▁hello`,`▁world` | `hello world` | TAB/CR/LF runs are also discarded. |
| whitespace-only ` \t\r\n  ` | `[]` | `[]` | empty | No pretokens survive. |
| `hello` NBSP `world` | `[21820,296]` | `▁hello`,`▁world` | `hello world` | NBSP becomes an ordinary separator. |
| `hello` U+3000 `world` | `[21820,296]` | `▁hello`,`▁world` | `hello world` | Ideographic space becomes an ordinary separator. |
| `▁` | `[]` | `[]` | empty | Precompiled turns the literal marker into whitespace. |
| `▁hello` | `[21820]` | `▁hello` | `hello` | Literal leading marker acts as a discarded separator, then one prefix is synthesized. |
| `hello▁world` | `[21820,296]` | `▁hello`,`▁world` | `hello world` | Literal embedded marker becomes a word boundary. |
| `▁▁hello` | `[21820]` | `▁hello` | `hello` | Repeated markers do not create repeated output spaces. |
| `café résumé` | `[11949,1417,4078,154]` | `▁café`,`▁ré`,`sum`,`é` | `café résumé` | Precomposed Latin survives. |
| decomposed `café résumé` | `[11949,1417,4078,154]` | same | `café résumé` | Composition produces identical ids. |
| `ＡＢＣ １２３` | `[14213,3,14574]` | `▁ABC`,`▁`,`123` | `ABC 123` | Fullwidth compatibility folding. |
| `oœuf ﬁnance` | `[3,32,2,76,89,4747]` | `▁`,`o`,`œ`,`u`,`f`,`▁finance` | `o<unk>uf finance` | `ﬁ` folds to `fi`; unmapped `œ` becomes unk. |
| `Привет мир` | `[3,2,14709,6609,15042,3,21325,8452]` | `▁`,`П`,`ри`,`в`,`ет`,`▁`,`ми`,`р` | `<unk>ривет мир` | Cyrillic is preserved by normalization but uppercase `П` has no one-scalar vocabulary token here. |
| `0123456789 1,234.56 -42` | `[7088,2773,2128,3708,3914,1914,2773,12451,948,3,18,4165]` | `▁01 23 45 67 89 ▁1, 23 4.5 6 ▁ - 42` | original text | Unigram, not a digit regex, determines numeric pieces. |

Encode/decode is intentionally not an identity transform for whitespace,
unknown text, or literal U+2581. With `skip_special_tokens=true`, the OOV rows
lose even the `<unk>` placeholder because id 2 is special.

## 5. Id-space layout

| Range | Meaning | Oracle emission/decode behavior |
|---|---|---|
| `0..32099` | Entire dense Unigram vocabulary | Every valid model and added-token id is in this range. |
| `0`, `1`, `2` | `<pad>`, `</s>`, `<unk>` | Raw matches use these ids; template insertion uses 1; OOV fused spans use 2. |
| `3..31999` | Ordinary scored Unigram pieces | Includes id 3 `▁`; not every entry is necessarily reachable for a given raw spelling after normalization/pre-tokenization. |
| `32000..32099` | `<extra_id_99>` through `<extra_id_0>` | Raw exact matches emit these ids; all are special and skipped on request. |
| `>=32100` | Outside this tokenizer | Decode silently omits the id; golden encodes never emit it. |

There is **no separate added-token id range**. Raw `<unk>` and an OOV-generated
id 2 are numerically indistinguishable downstream even though their encoding
token strings and offsets differ. An implementation must not apply Qwen's
external-added-id layout here.

## 6. Golden fixture inventory

Every JSONL record has exactly `input_hex`, `ids`, `decoded_hex`, and `note`.
Every category has a manifest; the root manifest records the oracle, exact crate
features, model digest, dataset revision, command, counts, and tree size.

| Category | Records | Content |
|---|---:|---|
| `core_grammar.jsonl` | 1,346 | Empty, all U+0000..U+00FF singletons, 1,024 ordered-pair grid entries, shared Unicode/boundary basics, normalization/whitespace/literal-▁ matrices, compounds, unknowns, digits, punctuation, and specials. |
| `added_tokens.jsonl` | 11,742 | All 103 tokens in 11 contexts/truncations each (1,133 records) plus all 10,609 ordered adjacent pairs. |
| `pathological.jsonl` | 20 | Long words/runs, unknown emoji, CJK/Hangul, 256 literal ▁ characters, Unicode whitespace, URLs, JSON, JavaScript, deterministic base64 and hex. |
| `vocab_sample.jsonl` | 600 | Exactly 300 deterministically id-stratified `[string,score]` vocabulary strings, each alone and in a sentence. |
| `corpus_sample.jsonl` | 40 | Exactly 20 valid UTF-8 windows from each of `fixtures/english.txt` and `fixtures/chinese.txt`. |
| **Total** | **13,748** | Tree size 3,353,317 bytes including manifests. |

Corpus inputs are pinned by `fixtures/MANIFEST.sha256` to
`huggingface/tokbench-corpora` revision
`bafa2fb4795b3bff1ae0c883c9abcb016fdc5964`; exact sampling offsets and counts
are in the manifests. Invalid UTF-8 cannot cross the oracle's Rust `&str` encode
API, so no invalid-UTF-8 encode vector is claimed. Native invalid-UTF-8 rejection
must be tested separately.

## 7. Contradictions, limitations, and open questions

- Literal U+2581 is **not** simply looked up as id 3. The Precompiled map rewrites
  it to ASCII space before WhitespaceSplit, and the probes show `▁` alone gives
  no ids. This is the largest difference from a hand-written “T5 uses Metaspace”
  assumption.
- WhitespaceSplit runs before Metaspace, so leading/trailing whitespace and
  separator counts are discarded. Decoded single spaces are synthesized from
  token markers, not preserved from the input.
- Unknown handling is not one unk per byte or necessarily one per character:
  `fuse_unk=true` collapses each contiguous best-path unknown span to one id 2.
  There is no byte fallback.
- All 103 added ids overlap the base vocabulary and have zero Unigram scores.
  This contradicts a Qwen-style assumption that added ids start at `vocab_len`.
- The fixture omits `model.type` and `byte_fallback`; the 0.23.1 legacy
  deserializer selects Unigram and defaults byte fallback to false. Requiring
  either field would reject the pinned model.
- Precompiled normalization preserves `œ` while folding `ﬁ`; vocabulary lookup
  then maps `œ` to unk. Normalization behavior and vocabulary coverage must not
  be conflated.
- Oracle decode silently drops invalid ids. A fail-closed zztok public ABI is a
  deliberate policy difference and needs a per-model valid-id limit of 32,100;
  arbitrary-id differential tests must encode this difference explicitly.
- No chars-map presence/layout, ASCII/Latin/Cyrillic normalization, Metaspace,
  whitespace, Unigram segmentation, unk, template, added-token, or valid-id
  decode question remains open for this fixture. The only intentional coverage
  boundary is invalid UTF-8 input, described above.
