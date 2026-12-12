# Qwen3.5-4B full-vocabulary reachability

## Verdict

**Exactly 247,843 of the 248,044 base-vocabulary ids are singleton-reachable
by canonical byte-initialized BPE. Exactly 201 are unreachable.** The measured
set saturates the reviewer's arithmetic lower bound of **at least 201**; there
are no additional direct-BPE unreachable entries.

The primary test is the reviewer's model-isolating operation for every dense
base id `0..248043`:

```text
tokens = tokenizer.get_model().tokenize(tokenizer_json.model.vocab[id])
singleton_reachable(id) <=> tokens.len() == 1 && tokens[0].id == id
```

The input is the entry's stored **byte-level glyph string** (for example `Ġ`,
not ASCII space). Calling the BPE `Model::tokenize` directly bypasses NFC,
added-token extraction, Split, and ByteLevel pre-processing, leaving the same
byte-symbol initialization and ranked merging whose reachability is in
question. No vocabulary-membership shortcut was used to produce the verdict.
The serialized configuration used for this test has `dropout=null`,
`ignore_merges=false`, empty `continuing_subword_prefix` and
`end_of_word_suffix`, `byte_fallback=false`, ByteLevel
`add_prefix_space=false` / `use_regex=false`, isolated non-inverted Split,
and all added-token `normalized` / `single_word` / `lstrip` / `rstrip` flags
false. These are pinned model properties, not assumptions inferred from the
sweep.

| Direct-BPE result | Count |
|---|---:|
| Base ids tested | 248,044 |
| Singleton result with the same id | **247,843** |
| Not singleton-reachable | **201** |
| Non-singleton results among the unreachable | 201 |
| Singleton result with a different id | 0 |

All 201 unreachable entries split into 3–6 tokens: 168 split into 3, 30 into
4, 2 into 5, and 1 into 6. Their raw vocabulary byte lengths range from 6 to
45 bytes.

## Why the bound is exact for this model

The reviewer's arithmetic is:

```text
base vocabulary                  248,044
initial byte symbols                 256
merge rules                      247,587
                               --------
maximum possible reachable       247,843
minimum unreachable                  201
```

An independent provenance calculation over `tokenizer.json` found:

- 256 distinct initial byte-symbol ids;
- 247,587 distinct merge-result ids, where a rule's result is the
  concatenation of its left and right glyph strings;
- zero overlap between initial byte symbols and merge results;
- exactly 201 ids belonging to neither set.

That provenance-derived 201-id set is **exactly equal** to the oracle sweep's
observed unreachable set. Thus every merge result is in fact reachable, every
merge result is distinct, and no merge rule is rendered ineffective by an
unreachable prerequisite. The arithmetic bound is not merely a loose lower
bound for this fixture.

The complete 201 vectors are in
`tests/fixtures/golden-edges/vocab_reachability.jsonl`; this is the full set,
not a sample. The complete set of ids is also explicit in
`oracle/fixtures-rs/reachability-summary.json`.

## Notable unreachable examples

The “decoded text” below is the valid UTF-8 text represented by the raw
vocabulary bytes. The token strings and offsets are from direct BPE of the
stored glyph string, so offsets refer to that glyph string's UTF-8 bytes, not
to the decoded text's bytes.

| Id | Decoded text (raw-byte length) | Direct BPE ids | Direct token strings with glyph offsets | Raw vocabulary / decoded hex |
|---:|---|---|---|---|
| 104328 | `俱乐部` (9) | `[98112,96404,95938]` | `ä¿±[0:6]`, `ä¹Ĳ[6:12]`, `éĥ¨[12:18]` | `e4bfb1e4b990e983a8` |
| 105115 | `毛泽东` (9) | `[97008,98340,96265]` | `æ¯Ľ[0:6]`, `æ³½[6:12]`, `ä¸ľ[12:18]` | `e6af9be6b3bde4b89c` |
| 108918 | `加拿大` (9) | `[95984,97048,95779]` | `åĬł[0:6]`, `æĭ¿[6:12]`, `å¤§[12:18]` | `e58aa0e68bbfe5a4a7` |
| 109160 | `新加坡` (9) | `[95882,95984,98091]` | `æĸ°[0:6]`, `åĬł[6:12]`, `åĿ¡[12:18]` | `e696b0e58aa0e59da1` |
| 111843 | `各种各样的` (18) | `[97702,96139,97570]` | `åĲĦç§į[0:12]`, `åĲĦ[12:18]`, `æł·çļĦ[18:30]` | `e59084e7a78de59084e6a0b7e79a84` |
| 107517 | `承担一切因您的行为而` (30) | `[102870,97157,96051]` | first `[0:42]`, second `[42:54]`, third `[54:60]` | `e689bfe68b85e4b880e58887e59ba0e682a8e79a84e8a18ce4b8bae8808c` |
| 138563 | `承担一切因您的行为而直接或间接` (45) | `[102870,97157,96051,106891]` | `[0:42]`, `[42:54]`, `[54:60]`, `[60:90]` | full hex is in the sweep record |
| 208897 | ` задолженности` (27, leading space) | `[149593,148294,148942,65360]` | `ĠÐ·Ð°Ð´[0:14]`, `Ð¾Ð»[14:22]`, `Ð¶ÐµÐ½[22:34]`, `Ð½Ð¾ÑģÑĤÐ¸[34:54]` | full hex is in the sweep record |
| 168665 | `สังหาริมทรัพย์` (42) | `[150402,148819,158714]` | `[0:18]`, `[18:36]`, `[36:84]` | full hex is in the sweep record |
| 238468 | `อสังหาริมทรัพย์` (45) | `[22216,150402,148819,158714]` | `[0:6]`, `[6:24]`, `[24:42]`, `[42:90]` | full hex is in the sweep record |

These are concrete counterexamples to the tempting rule “if a whole pretoken
is in the vocabulary, emit that id immediately.” For example, that rule would
emit 104328 for `俱乐部`, while canonical BPE emits
`[98112,96404,95938]`.

Reachable controls include id 0: direct BPE of `!` returns `[0]`, token string
`!` at `[0:1]`, decoded byte `21`. Direct BPE of the stored glyph `Ġ` returns
`[220]` and decodes to raw ASCII space (`20`), illustrating why glyph text and
raw vocabulary bytes must not be confused.

## Supplementary end-to-end `Tokenizer::encode` sweep

To remove any ambiguity about the phrase “glyph text is encoded,” the same
248,044 records also contain a second, independent result:

```text
tokenizer.encode(stored_glyph, add_special_tokens=false)
```

This is deliberately **not** the primary canonical-BPE test. Full encoding
applies NFC, Split, and ByteLevel to the Unicode glyph text itself. Non-ASCII
glyphs are consequently UTF-8-byte-level transformed a second time. For
example, the stored glyph `¡` is id 94 under direct BPE, but full encoding
returns `[38511]` with token string `Â¡`; direct decode of id 94 maps raw byte
`a1` to U+FFFD, while full encoding's id 38511 decodes to the literal `¡`
UTF-8 bytes `c2a1`.

| Full-pipeline glyph result | Count |
|---|---:|
| Singleton result with the same id | 57,495 |
| Not singleton-reachable | 190,549 |
| Non-singleton result | 190,425 |
| Singleton result with a different id | 124 |
| Also unreachable in direct BPE | 201 |
| Additional failures caused by the full pipeline | 190,348 |
| Direct-BPE-unreachable but full-pipeline-singleton | 0 |

The large full-pipeline count must not be presented as a defect in BPE merge
reachability. It measures a different, intentionally included pipeline and is
why both results are retained instead of silently choosing one interpretation.

## Artifacts and reproduction

| Artifact | Contents |
|---|---|
| `oracle/fixtures-rs/reachability.jsonl` | All 248,044 ids in order; stored glyph and hex, raw vocabulary hex, direct ids/tokens/offsets/decoded hex, and full-pipeline ids/tokens/offsets/decoded hex |
| `oracle/fixtures-rs/reachability-summary.json` | Definitions, arithmetic, both result-count sets, the complete direct-BPE unreachable-id set, and notable records |
| `tests/fixtures/golden-edges/vocab_reachability.jsonl` | All 201 direct-BPE-unreachable vectors in the standard four-field golden format |
| `tests/fixtures/golden-edges/vocab_reachability.manifest.json` | Category counts and direct-BPE interpretation warning |
| `tests/fixtures/golden-edges/manifest.json` | Oracle/model/revision/command pins and artifact SHA-256s |

For the direct-BPE golden category, `input_hex` is the stored glyph string's
UTF-8 and `ids`/`decoded_hex` describe the direct BPE result. Each note also
carries `raw_vocab_hex` and the full-pipeline singleton verdict. These vectors
are intentionally model-isolating, not end-to-end encode fixtures.

Regenerate everything, including all scanner/normalization/decode probes, with:

```text
cd oracle/fixtures-rs && cargo run --release --locked -- --edge-probes
```

The oracle is `tokenizers =0.23.1` (`default-features=false`,
`features=["onig"]`), the model SHA-256 is
`5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`,
and the model source revision is `Qwen/Qwen3.5-4B` at
`1eef1f4e0bc57dec8f814d1e4c714c8e0065d261`.
