# bert-base-uncased: WordPiece oracle semantics

## 1. Scope and reproducibility

This document describes the pinned fixture, not a generic BERT configuration.
The model is `vendor/tokbench/data/models/bert-base-uncased/tokenizer.json` from
`hf-internal-testing/tokenizers-test-data` at revision
`d6602dc1b50ec5ebf37c4ba0787d5e166c538222`.

| Item | Value |
|---|---|
| Model SHA-256 | `ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98` |
| Oracle | `hf-tokenizers/tokenizers 0.23.1` |
| Cargo dependency | `tokenizers = "=0.23.1", default-features = false, features = ["onig"]` |
| Additional features needed | **None.** This configuration builds and runs WordPiece, BertNormalizer, BertPreTokenizer, TemplateProcessing, and the WordPiece decoder. |
| Probe file | `oracle/fixtures-nlmodels/probes.json` (76 probes for this model) |
| Golden tree | `tests/fixtures/golden-bert-base-uncased/` |
| Reproduction | `cd oracle/fixtures-nlmodels && cargo run --release --locked` |

Unless a row explicitly says otherwise, encode probes use
`add_special_tokens=false` and decode probes use `skip_special_tokens=false`.
`decoded` in the tables is text; the JSON probe and golden records also carry
exact hexadecimal bytes. The generator uses a fixed manifest timestamp, so the
probe file, fixtures, manifests, and `docs/models/nl-family.sha256` are
reproduced byte-for-byte.

## 2. Complete serialized pipeline

### 2.1 Model and vocabulary

The legacy fixture has **no `model.type` member**. Tokenizers 0.23.1 selects its
WordPiece implementation through its legacy/untagged model deserializer. There
is no `merges` member and no merge algorithm.

The complete `model` key set is exactly `continuing_subword_prefix`,
`max_input_chars_per_word`, `unk_token`, and `vocab`, with these scalar values:

```json
{
  "continuing_subword_prefix": "##",
  "max_input_chars_per_word": 100,
  "unk_token": "[UNK]"
}
```

`vocab` is an object mapping strings to ids. It has 30,522 unique strings and
30,522 unique, dense ids `0..30521`; the pinned JSON and its digest are the
authoritative full mapping. There are 5,828 strings beginning with `##` and 994
`[unusedN]` strings. The five special strings are also ordinary entries in this
same object: `[PAD]=0`, `[UNK]=100`, `[CLS]=101`, `[SEP]=102`, and `[MASK]=103`.

### 2.2 Normalizer: exact configuration and order

The serialized normalizer is exactly:

```json
{
  "type": "BertNormalizer",
  "clean_text": true,
  "handle_chinese_chars": true,
  "strip_accents": null,
  "lowercase": true
}
```

The oracle applies these stages in this order to each ordinary-text segment:

1. **Clean text.** Remove U+0000, U+FFFD, and characters for which the Rust
   `unicode_categories::is_other` test is true, except TAB, LF, and CR. Then
   replace characters satisfying the BERT whitespace test (TAB/LF/CR explicitly,
   otherwise Rust `char::is_whitespace`) with ASCII U+0020. Filtering precedes
   whitespace replacement, so controls such as VT and FF are removed rather than
   retained as whitespace.
2. **Handle Chinese characters.** Insert one ASCII space on each side of every
   character in these exact ranges: `4E00..9FFF`, `3400..4DBF`,
   `20000..2A6DF`, `2A700..2B73F`, `2B740..2B81F`, `2B920..2CEAF`,
   `F900..FAFF`, and `2F800..2FA1F`. Adjacent ideographs consequently have two
   normalized spaces between them; the pre-tokenizer later removes whitespace.
   Hiragana, Katakana, and Hangul are not in these special ranges.
3. **Resolve and apply accent stripping.** The effective setting is
   `strip_accents.unwrap_or(lowercase)`. Here `null` therefore means **true**, not
   false. The oracle applies NFD and removes Unicode nonspacing marks.
4. **Lowercase.** Apply Unicode lowercase conversion after accent removal.

Direct calls to the fixture's normalizer produced:

| Input | Normalized output | Interpretation |
|---|---|---|
| `Hello WORLD` | `hello world` | ASCII case folding. |
| `CAFÉ ÉCOLE` | `cafe ecole` | Lowercase plus accent stripping. |
| `cafe` + U+0301, `re` + U+0301 + `sume` + U+0301 | `cafe resume` | Decomposed accents give the same result as precomposed accents. |
| `abc中文xyz` | `abc 中  文 xyz` | Spaces surround each CJK ideograph; the double space between 中 and 文 is real. |
| `a` NUL `b` U+0001 VT `c` U+FFFD `d` | `abcd` | NUL, non-TAB/LF/CR controls, and U+FFFD disappear. |
| `a` U+00A0 `b` U+3000 `c` | `a b c` | Unicode whitespace canonicalizes to ASCII space. |

### 2.3 Pre-tokenizer: BertPreTokenizer

The complete configuration is just:

```json
{ "type": "BertPreTokenizer" }
```

It has no hidden regex or configuration fields. Its two splitting passes are:

1. Split on Rust `char::is_whitespace`, **removing** delimiters.
2. Split every character that is either ASCII punctuation or Unicode punctuation
   (`unicode_categories::is_punctuation`) into an **isolated** one-character
   pretoken. A punctuation run is therefore not one WordPiece word.

This happens after normalization. In particular, CJK spaces inserted by the
normalizer make each ideograph an independent word, while Japanese kana and
Hangul are handled by the same whitespace/punctuation rules as other text.

### 2.4 Added-token inventory and matching

There are exactly five entries. Every entry has `special=true`,
`single_word=false`, `lstrip=false`, `rstrip=false`, and `normalized=false`.

| Id | Content | Alone → ids | `before CONTENT after` → ids | Decoded embedded form |
|---:|---|---|---|---|
| 0 | `[PAD]` | `[0]` | `[2077,0,2044]` | `before [PAD] after` |
| 100 | `[UNK]` | `[100]` | `[2077,100,2044]` | `before [UNK] after` |
| 101 | `[CLS]` | `[101]` | `[2077,101,2044]` | `before [CLS] after` |
| 102 | `[SEP]` | `[102]` | `[2077,102,2044]` | `before [SEP] after` |
| 103 | `[MASK]` | `[103]` | `[2077,103,2044]` | `before [MASK] after` |

Exact spellings are recognized literally in the raw input before normalization,
without requiring word boundaries. They are not normalized, and their ids alias
base-vocabulary ids rather than occupying an external range. For example,
`x[CLS]y[SEP]z` gives `[1060,101,1061,102,1062]`. By contrast, `[CLS` gives
`[1031,18856,2015]` (`[`, `cl`, `##s`) and `[cls]` gives
`[1031,18856,2015,1033]`; neither is extracted as id 101. The golden added-token
category includes every token alone, in multiple embedded contexts, all 25
ordered adjacent pairs, repeats, and prefix/suffix truncations.

### 2.5 Post-processor: TemplateProcessing

The serialized templates and special-token bindings are:

```json
{
  "type": "TemplateProcessing",
  "single": [
    {"SpecialToken":{"id":"[CLS]","type_id":0}},
    {"Sequence":{"id":"A","type_id":0}},
    {"SpecialToken":{"id":"[SEP]","type_id":0}}
  ],
  "pair": [
    {"SpecialToken":{"id":"[CLS]","type_id":0}},
    {"Sequence":{"id":"A","type_id":0}},
    {"SpecialToken":{"id":"[SEP]","type_id":0}},
    {"Sequence":{"id":"B","type_id":1}},
    {"SpecialToken":{"id":"[SEP]","type_id":1}}
  ],
  "special_tokens": {
    "[CLS]":{"id":"[CLS]","ids":[101],"tokens":["[CLS]"]},
    "[SEP]":{"id":"[SEP]","ids":[102],"tokens":["[SEP]"]}
  }
}
```

`add_special_tokens=false` suppresses only the template insertion; it does not
disable recognition of special spellings already present in the input. Probes:

| Input | Flag | Ids | Type ids | Decoded, specials included |
|---|---:|---|---|---|
| `hello` | false | `[7592]` | `[0]` | `hello` |
| `hello` | true | `[101,7592,102]` | `[0,0,0]` | `[CLS] hello [SEP]` |
| empty | false | `[]` | `[]` | empty |
| empty | true | `[101,102]` | `[0,0]` | `[CLS] [SEP]` |
| `[CLS]hello[SEP]` | true | `[101,101,7592,102,102]` | `[0,0,0,0,0]` | Literal and template-inserted copies both survive. |
| pair `hello`, `world` | false | `[7592,2088]` | `[0,1]` | `hello world` |
| pair `hello`, `world` | true | `[101,7592,102,2088,102]` | `[0,0,0,1,1]` | `[CLS] hello [SEP] world [SEP]` |

### 2.6 Decoder: WordPiece with cleanup

The complete decoder configuration is:

```json
{ "type": "WordPiece", "prefix": "##", "cleanup": true }
```

For token index zero, emit the token unchanged. For every later token, remove a
leading `##` and concatenate directly; if there is no `##`, concatenate one ASCII
space and then the token. A continuation token at index zero therefore retains
its `##`. With `cleanup=true`, apply these literal replacements to each resulting
token string: `" ."→"."`, `" ?"→"?"`, `" !"→"!"`, `" ,"→","`,
`" ' "→"'"`, `" n't"→"n't"`, `" 'm"→"'m"`, `" do not"→" don't"`,
`" 's"→"'s"`, `" 've"→"'ve"`, and `" 're"→"'re"`.

With `skip_special_tokens=true`, all five special ids are removed before this
process, including id 100 when WordPiece generated it for OOV input. With false,
they decode literally. Unknown out-of-range ids are silently omitted by this
oracle rather than producing an error.

| Ids | Decoded, skip=false | Decoded, skip=true | Interpretation |
|---|---|---|---|
| `[7592,2088]` | `hello world` | same | Ordinary words receive a separating space. |
| `[2377,2075]` (`play`,`##ing`) | `playing` | same | Continuation joins without a space. |
| `[2015]` (`##s`) | `##s` | same | Index-zero continuation prefix is retained. |
| `[7592,1010,2088,999]` | `hello, world!` | same | Cleanup removes spaces before comma and exclamation mark. |
| `[101,7592,2088,102]` | `[CLS] hello world [SEP]` | `hello world` | CLS/SEP inclusion is controlled by the skip flag. |
| `[0,100,101,102,103]` | `[PAD] [UNK] [CLS] [SEP] [MASK]` | empty | Every special id is skipped. |
| `[30522]` | empty | empty | First invalid id is silently omitted. |
| `[100,30522,101]` | `[UNK] [CLS]` | empty | Invalid middle id is omitted; remaining specials still decode. |

## 3. WordPiece algorithm required for reimplementation

For each BertPreTokenizer word, first count Unicode scalar values with
`sequence.chars().count()`, not UTF-8 bytes. If the count exceeds 100, return one
`[UNK]` (id 100) covering the entire word immediately.

Otherwise use greedy longest-match-first:

1. Set `start=0`. While `start < sequence.len()` (byte offsets), initialize
   `end=sequence.len()`.
2. Test `sequence[start..end]`. At `start=0`, look it up directly in `vocab`; at
   later positions, look up `"##" + substring`.
3. If found, emit that id, set `start=end`, and continue. Otherwise move `end`
   back by one complete UTF-8 scalar and retry until `start==end`.
4. If no candidate is found at any position, discard **all** pieces tentatively
   emitted for this word and return one id 100 for the whole word. This is
   all-or-nothing WordPiece failure, not per-character fallback.

The 99/100/101-character probes settle the overflow boundary. In this table
`11057×48` means exactly 48 repetitions, and `a×N` is N ASCII `a` characters:

| Input | Exact ids | Decoded | Interpretation |
|---|---|---|---|
| `a×99` | `[13360, 11057×48]` | `a×99` | `aaa` plus 48 `##aa` pieces; 49 ids. |
| `a×100` | `[13360, 11057×48, 2050]` | `a×100` | The final `##a` makes 100 characters; 50 ids. |
| `a×101` | `[100]` | `[UNK]` | More than 100 scalars overflows to one id. |
| `a×128`, `a×256` | `[100]` each | `[UNK]` | Same overflow rule. |

The emoji length probes all return id 100, but they are not independent evidence
for the threshold because emoji are OOV even below the limit. The scalar-count
rule above is also directly visible in tokenizers 0.23.1; the ASCII probes are
the clean empirical boundary proof.

## 4. Encode and round-trip evidence

| Input | Ids | Token strings | Decoded | Interpretation |
|---|---|---|---|---|
| empty | `[]` | `[]` | empty | No template tokens with the flag false. |
| `hello` | `[7592]` | `hello` | `hello` | Single known word. |
| `Hello WORLD` | `[7592,2088]` | `hello`,`world` | `hello world` | Exactly the lowercase comparison's ids. |
| `hello world` | `[7592,2088]` | `hello`,`world` | `hello world` | Case-fold equivalence established. |
| `The quick brown fox jumps over the lazy dog.` | `[1996,4248,2829,4419,14523,2058,1996,13971,3899,1012]` | `the quick brown fox jumps over the lazy dog .` | `the quick brown fox jumps over the lazy dog.` | Final period is isolated, then cleanup restores it. |
| `é` | `[1041]` | `e` | `e` | Precomposed accent stripped. |
| `e` + U+0301 | `[1041]` | `e` | `e` | Decomposed spelling gives identical ids. |
| `café résumé` | `[7668,13746]` | `cafe`,`resume` | `cafe resume` | Accents are not preserved. |
| `café résumé` | `[7668,13746]` | `cafe`,`resume` | `cafe resume` | Same ids from combining spellings. |
| `Привет мир` | `[1194,16856,10325,25529,15290,22919,1191,10325,16856]` | `п ##р ##и ##в ##е ##т м ##и ##р` | `привет мир` | Cyrillic lowercases and segments; it is not accent-stripped. |
| `中文` | `[1746,1861]` | `中`,`文` | `中 文` | CJK ideographs are separate words. |
| `abc中文xyz` | `[5925,1746,1861,1060,2100,2480]` | `abc 中 文 x ##y ##z` | `abc 中 文 xyz` | Inserted CJK boundaries split surrounding ASCII words. |
| `日本語のテキスト` | `[1864,1876,1950,1671,30239,30227,30233,30240]` | `日 本 語 の ##テ ##キ ##ス ##ト` | `日 本 語 のテキスト` | Kana are not given the Chinese-character spacing treatment. |
| `!!!?.,;:` | `[999,999,999,1029,1012,1010,1025,1024]` | `! ! ! ? . , ; :` | `!!!?., ; :` | Every punctuation character is isolated; cleanup covers only its fixed replacement list. |
| `hello,world!can't` | `[7592,1010,2088,999,2064,1005,1056]` | `hello , world ! can ' t` | `hello, world! can ' t` | Apostrophe is punctuation, not a GPT-style contraction rule. |
| `0123456789 1,234.56 -42` | `[5890,21926,19961,2575,2581,2620,2683,1015,1010,22018,1012,5179,1011,4413]` | `01 ##23 ##45 ##6 ##7 ##8 ##9 1 , 234 . 56 - 42` | `0123456789 1, 234. 56 - 42` | Greedy WordPiece operates inside digit runs; punctuation remains separate. |
| whitespace ` \t\r\n  ` | `[]` | `[]` | empty | Nonempty whitespace-only input can produce no ids. |
| `a` NUL `b` | `[11113]` | `ab` | `ab` | Cleaning joins text across a removed control. |
| `a` U+FFFD `b` | `[11113]` | `ab` | `ab` | U+FFFD is removed too. |
| `qzxwvukj` | `[1053,2480,2595,2860,19722,2243,3501]` | `q ##z ##x ##w ##vu ##k ##j` | `qzxwvukj` | A rare word is not necessarily OOV if a complete greedy path exists. |
| `hello🤖world` | `[100]` | `[UNK]` | `[UNK]` | One missing path invalidates the entire word; no partial `hello`/`world` survives. |
| `🤖` | `[100]` | `[UNK]` | `[UNK]` | Single unknown character maps to unk id 100. |
| `##ing` | `[1001,1001,13749]` | `#`,`#`,`ing` | `# # ing` | Raw `##` does not force a continuation id; punctuation is isolated first. |

These examples also show why encode/decode is deliberately lossy: case, accents,
removed controls, and original whitespace cannot in general be reconstructed.

## 5. Id-space layout

| Range | Meaning | Oracle emission/decode behavior |
|---|---|---|
| `0..30521` | Entire dense base vocabulary | Every valid model and added-token id is in this range. |
| `0`, `100`, `101`, `102`, `103` | `[PAD]`, `[UNK]`, `[CLS]`, `[SEP]`, `[MASK]` | Both raw added-token matches and (for 100) model-generated OOV use these same ids. Template insertion uses only 101 and 102. |
| `1..99`, other non-special entries | Ordinary strings, including `[unusedN]` | They are not added-token matches merely because their spelling looks bracketed. |
| `>=30522` | Outside this tokenizer | Decode silently omits the id; no id in the golden encodes reaches this range. |

There is **no separate added-token id range** for this model. An implementation
must not apply Qwen's `added_id >= vocab_len` layout here. It should also
distinguish the id from its provenance when offsets/token strings matter: a raw
`[UNK]` match and an OOV-generated id 100 have the same numeric id but different
pipeline origins.

## 6. Golden fixture inventory

Every JSONL record has exactly `input_hex`, `ids`, `decoded_hex`, and `note`.
Every category has a manifest; the root manifest records the oracle, exact crate
features, model digest, dataset revision, command, counts, and tree size.

| Category | Records | Content |
|---|---:|---|
| `core_grammar.jsonl` | 1,344 | Empty, all U+0000..U+00FF singletons, 1,024 ordered-pair grid entries, shared Unicode/boundary basics, case/accent/CJK/punctuation/digit matrices, and WordPiece length boundaries. |
| `added_tokens.jsonl` | 80 | All five tokens in 11 contexts/truncations each plus all 25 ordered adjacent pairs. |
| `pathological.jsonl` | 20 | Long words and runs, unknown emoji, CJK/Hangul, literal Metaspace characters, whitespace-only Unicode, URLs, JSON, JavaScript, deterministic base64 and hex. |
| `vocab_sample.jsonl` | 600 | Exactly 300 deterministically id-stratified vocabulary strings, each alone and in a sentence. |
| `corpus_sample.jsonl` | 40 | Exactly 20 valid UTF-8 windows from each of `fixtures/english.txt` and `fixtures/chinese.txt`. |
| **Total** | **2,084** | Tree size 1,353,348 bytes including manifests. |

Corpus inputs are pinned by `fixtures/MANIFEST.sha256` to
`huggingface/tokbench-corpora` revision
`bafa2fb4795b3bff1ae0c883c9abcb016fdc5964`; sampling offsets and all counts are
in the manifests. Invalid UTF-8 cannot cross the oracle's Rust `&str` encode API,
so no invalid-UTF-8 encode vector is claimed. Native invalid-UTF-8 rejection must
be tested separately.

## 7. Contradictions, limitations, and open questions

- `strip_accents:null` is easy to misread as disabled; it is enabled because
  `lowercase=true`. Both direct normalization and encode probes confirm this.
- The fixture omits `model.type`; it is nevertheless loaded as WordPiece by the
  0.23.1 legacy deserializer. Adding a requirement for an explicit type would
  reject the pinned model.
- Added ids are inside, not above, the dense vocabulary. This contradicts the
  Qwen-specific external-added-id layout.
- The initially suspicious ASCII string `qzxwvukj` is fully segmentable, so it
  must not be used as an OOV example. `hello🤖world` is the all-or-nothing OOV
  proof.
- Oracle decode silently drops invalid ids. A fail-closed zztok public ABI is a
  deliberate policy difference and needs a per-model valid-id limit of 30,522;
  arbitrary-id differential tests must encode this difference explicitly.
- No WordPiece splitting, normalization, overflow, template, added-token, or
  valid-id decode question remains open for this fixture. The only intentional
  coverage boundary is invalid UTF-8 input, described above.
