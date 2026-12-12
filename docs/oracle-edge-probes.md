# Qwen3.5-4B oracle edge probes

## Scope, artifacts, and notation

These are measured results, not regex-derived expectations. The oracle is
`tokenizers = "=0.23.1"` with `default-features = false` and
`features = ["onig"]`, loaded with `Tokenizer::from_file` from
`models/qwen35-4b/tokenizer.json`.

| Pin | Value |
|---|---|
| Oracle | `hf-tokenizers/tokenizers 0.23.1` |
| Model SHA-256 | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |
| Model source / revision | `Qwen/Qwen3.5-4B` / `1eef1f4e0bc57dec8f814d1e4c714c8e0065d261` |
| Encode flag | `add_special_tokens=false` except where explicitly stated |
| Decode flag | `skip_special_tokens=false` except where explicitly stated |
| Regeneration | `cd oracle/fixtures-rs && cargo run --release --locked -- --edge-probes` |

`oracle/fixtures-rs/edge_probes.json` is the complete evidence record for all
**114 probes**: input text and hex, ids, decoded text and hex, token strings,
final offsets, interpretations, and direct pre-tokenizer spans where exposed.
`tests/fixtures/golden-edges/` contains **297 JSONL vectors** in five categories
plus category manifests and a digest-bearing root manifest. The separate
248,044-entry vocabulary sweep is documented in
`docs/models/qwen-reachability.md`.

In the tables below:

- `token[start:end]` is a final token string and its half-open **original
  UTF-8 byte offsets**.
- `PRE token[start:end]` is a direct result of applying the configured
  `Normalizer` and `Sequence(Split, ByteLevel)` to `PreTokenizedString`.
  The displayed string is the post-ByteLevel glyph text; offsets remain in
  the original input's byte coordinates. These spans, not id equality, settle
  pre-tokenizer equivalence.
- Inputs use Python-style escapes for controls and non-ASCII code points.
  `Ġ` is U+0120 (the byte-level representation of ASCII space), not a space.
- `hex×N` in a decoded-bytes cell means that the two-digit byte `hex` is
  repeated N times. `(6162)×N` repeats that two-byte sequence N times. The
  unabbreviated hex is always in `edge_probes.json` and the JSONL fixtures.
- Empty decode-only `offsets` are an API limitation, not missing measurement:
  `Tokenizer::decode` returns a `String` and exposes no offsets. Decode token
  strings are recovered from the pinned base/added vocabularies.

The `--edge-probes` mode does not read or rewrite the pre-existing
`tests/fixtures/golden/` tree. Running the crate with no arguments retains the
original generator behavior.

## 1. Unicode general categories and Unicode-version boundaries

The review's eleven `a<cp>b` probes are all present. The supplementary
trailing-space probes in §2 are necessary to make whitespace membership
observable: a single non-letter between `a` and `b` can also be the optional
prefix in the letter alternative, whether or not it is `\s`.

| Probe | Input | Ids | Decoded hex | Final token strings with offsets | Direct pre-tokenizer spans |
|---|---|---:|---|---|---|
| `nbsp` | `a\u00A0b` | `[64,3966,65]` | `61c2a062` | `a[0:1]`, `Âł[1:3]`, `b[3:4]` | `a[0:1]`, `Âłb[1:4]` |
| `next_line` | `a\u0085b` | `[64,126,227,65]` | `61c28562` | `a[0:1]`, `Â[1:3]`, `ħ[1:3]`, `b[3:4]` | `a[0:1]`, `Âħb[1:4]` |
| `line_separator` | `a\u2028b` | `[64,373,101,65]` | `61e280a862` | `a[0:1]`, `âĢ[1:4]`, `¨[1:4]`, `b[4:5]` | `a[0:1]`, `âĢ¨b[1:5]` |
| `paragraph_separator` | `a\u2029b` | `[64,373,102,65]` | `61e280a962` | `a[0:1]`, `âĢ[1:4]`, `©[1:4]`, `b[4:5]` | `a[0:1]`, `âĢ©b[1:5]` |
| `zero_width_space` | `a\u200Bb` | `[64,15231,65]` | `61e2808b62` | `a[0:1]`, `âĢĭ[1:4]`, `b[4:5]` | `a[0:1]`, `âĢĭb[1:5]` |
| `bom` | `a\uFEFFb` | `[64,3121,65]` | `61efbbbf62` | `a[0:1]`, `ï»¿[1:4]`, `b[4:5]` | `a[0:1]`, `ï»¿b[1:5]` |
| `file_separator` | `a\u001Cb` | `[64,216,65]` | `611c62` | `a[0:1]`, `Ĝ[1:2]`, `b[2:3]` | `a[0:1]`, `Ĝb[1:3]` |
| `roman_numeral_nl` | `a\u2167b` | `[64,68086,100,65]` | `61e285a762` | `a[0:1]`, `âħ[1:4]`, `§[1:4]`, `b[4:5]` | `a[0:1]`, `âħ§[1:4]`, `b[4:5]` |
| `superscript_no` | `a\u00B2b` | `[64,28495,65]` | `61c2b262` | `a[0:1]`, `Â²[1:3]`, `b[3:4]` | `a[0:1]`, `Â²[1:3]`, `b[3:4]` |
| `combining_overlay` | `a\u0338b` | `[64,136,116,65]` | `61ccb862` | `a[0:1]`, `Ì[1:3]`, `¸[1:3]`, `b[3:4]` | `aÌ¸b[0:4]` |
| `supplementary_cjk` | `a\U00020000b` | `[64,172,61084,222,65]` | `61f0a0808062` | `a[0:1]`, `ð[1:5]`, `łĢ[1:5]`, `Ģ[1:5]`, `b[5:6]` | `aðłĢĢb[0:6]` |
| `unicode16_letter_control` | `a\u1C88b` | `[64,157,110,230,65]` | `61e1b28862` | `a[0:1]`, `á[1:4]`, `²[1:4]`, `Ī[1:4]`, `b[4:5]` | `aá²Īb[0:5]` |
| `unicode16_cyrillic_tje_control` | `a\u1C89b` | `[64,157,110,231,65]` | `61e1b28962` | `a[0:1]`, `á[1:4]`, `²[1:4]`, `ī[1:4]`, `b[4:5]` | `aá²īb[0:5]` |
| `unicode16_kirat_sign_control` | `a\U00016D40b` | `[64,172,244,113,222,65]` | `61f096b58062` | `a[0:1]`, `ð[1:5]`, `ĸ[1:5]`, `µ[1:5]`, `Ģ[1:5]`, `b[5:6]` | `aðĸµĢb[0:6]` |
| `unicode17_arabic_noon` | `a\u088Fb` | `[64,156,95,237,65]` | `61e0a28f62` | `a[0:1]`, `à[1:4]`, `¢[1:4]`, `ı[1:4]`, `b[4:5]` | `a[0:1]`, `à¢ıb[1:5]` |
| `unicode17_combining_double_caron` | `a\u1ACFb` | `[64,157,104,237,65]` | `61e1ab8f62` | `a[0:1]`, `á[1:4]`, `«[1:4]`, `ı[1:4]`, `b[4:5]` | `a[0:1]`, `á«ıb[1:5]` |
| `unicode17_pharyngeal` | `a\uA7CEb` | `[64,166,253,236,65]` | `61ea9f8e62` | `a[0:1]`, `ê[1:4]`, `Ł[1:4]`, `İ[1:4]`, `b[4:5]` | `a[0:1]`, `êŁİb[1:5]` |
| `unicode17_sidetic_letter` | `a\U00010940b` | `[64,172,238,98,222,65]` | `61f090a58062` | `a[0:1]`, `ð[1:5]`, `Ĳ[1:5]`, `¥[1:5]`, `Ģ[1:5]`, `b[5:6]` | `a[0:1]`, `ðĲ¥Ģb[1:6]` |

Answers:

- U+2167 (`Nl`) and U+00B2 (`No`) each form a one-scalar numeric split, so
  `\p{N}` is not decimal-digit-only. U+0338 joins the letter/mark run and the
  supplementary CJK letter joins it too.
- The four Unicode-17 additions tested (U+088F, U+1ACF, U+A7CE, U+10940)
  are **not** treated as Letter/Mark by this oracle. They split from the
  preceding `a`, whereas the Unicode-16 controls U+1C88, U+1C89, and U+16D40
  remain in one run. Official UnicodeData 16.0.0/17.0.0 was checked to avoid
  mislabelling U+1C89 or U+16D40 as new in 17.
- Scanner category data therefore cannot be replaced by the Unicode-17 NFC
  tables. This is an observed span difference even when final ids happen to
  resemble a different segmentation.

## 2. Exact whitespace membership and backtracking

### 2.1 Discriminating `\s` membership probes

Each input is the candidate followed by one ASCII space. A single PRE span
means both are trailing whitespace; two spans mean the candidate is not in the
regex whitespace class.

| Probe | Input | Ids | Decoded hex | Direct PRE spans | Verdict |
|---|---|---:|---|---|---|
| `membership_nbsp_trailing` | `\u00A0 ` | `[3966,220]` | `c2a020` | `ÂłĠ[0:3]` | NBSP is `\s` |
| `membership_next_line_trailing` | `\u0085 ` | `[126,227,220]` | `c28520` | `ÂħĠ[0:3]` | U+0085 is `\s` |
| `membership_line_separator_trailing` | `\u2028 ` | `[373,101,220]` | `e280a820` | `âĢ¨Ġ[0:4]` | U+2028 is `\s` |
| `membership_paragraph_separator_trailing` | `\u2029 ` | `[373,102,220]` | `e280a920` | `âĢ©Ġ[0:4]` | U+2029 is `\s` |
| `membership_zero_width_space_trailing` | `\u200B ` | `[15231,220]` | `e2808b20` | `âĢĭ[0:3]`, `Ġ[3:4]` | U+200B is not `\s` |
| `membership_bom_trailing` | `\uFEFF ` | `[3121,220]` | `efbbbf20` | `ï»¿[0:3]`, `Ġ[3:4]` | U+FEFF is not `\s` |
| `membership_file_separator_trailing` | `\u001C ` | `[216,220]` | `1c20` | `Ĝ[0:1]`, `Ġ[1:2]` | U+001C is not `\s` |

In particular, Python `str.isspace()` accepts U+001C but this oracle does not;
Python `isspace()` is not a valid scanner implementation.

### 2.2 Whitespace runs, newlines, and scalar boundaries

| Probe | Input | Ids | Decoded hex | Final token strings with offsets | Direct PRE spans |
|---|---|---:|---|---|---|
| `whitespace_tab_nbsp` | `a\t\u00A0b` | `[64,197,3966,65]` | `6109c2a062` | `a[0:1]`, `ĉ[1:2]`, `Âł[2:4]`, `b[4:5]` | `a[0:1]`, `ĉ[1:2]`, `Âłb[2:5]` |
| `whitespace_two_spaces_digit` | `a  1` | `[64,220,220,16]` | `61202031` | `a[0:1]`, `Ġ[1:2]`, `Ġ[2:3]`, `1[3:4]` | same four spans |
| `whitespace_mixed_newline` | `a \r\t\n  b` | `[64,220,201,1517,220,292]` | `61200d090a202062` | `a[0:1]`, `Ġ[1:2]`, `č[2:3]`, `ĉĊ[3:5]`, `Ġ[5:6]`, `Ġb[6:8]` | `a[0:1]`, `ĠčĉĊ[1:5]`, `Ġ[5:6]`, `Ġb[6:8]` |
| `whitespace_crlf_crlf_trailing` | `a\r\n\r\n   ` | `[64,845,262]` | `610d0a0d0a202020` | `a[0:1]`, `čĊčĊ[1:5]`, `ĠĠĠ[5:8]` | same three spans |
| `whitespace_space_newline_space` | ` \n ` | `[695,220]` | `200a20` | `ĠĊ[0:2]`, `Ġ[2:3]` | same two spans |
| `whitespace_run_minus_last_scalar` | `a  \u00A0b` | `[64,256,3966,65]` | `612020c2a062` | `a[0:1]`, `ĠĠ[1:3]`, `Âł[3:5]`, `b[5:6]` | `a[0:1]`, `ĠĠ[1:3]`, `Âłb[3:6]` |
| `whitespace_run_minus_last_nel` | `a  \u0085b` | `[64,256,126,227,65]` | `612020c28562` | `a[0:1]`, `ĠĠ[1:3]`, `Â[3:5]`, `ħ[3:5]`, `b[5:6]` | `a[0:1]`, `ĠĠ[1:3]`, `Âħb[3:6]` |
| `whitespace_ascii_reference` | `a   b` | `[64,256,292]` | `6120202062` | `a[0:1]`, `ĠĠ[1:3]`, `Ġb[3:5]` | same three spans |
| `whitespace_empty` | empty | `[]` | empty | none | none |
| `a   <|im_end|>b` | see §5 | `[64,262,248046,65]` | `612020203c7c696d5f656e647c3e62` | `a[0:1]`, `ĠĠĠ[1:4]`, `<|im_end|>[4:14]`, `b[14:15]` | left gap `a[0:1]`, `ĠĠĠ[1:4]`; right gap `b[14:15]` |

The mixed-newline result consumes ` SPACE CR TAB LF` as one split and leaves
both following spaces: one standalone and one attached to `b`. The two-space
NBSP/NEL cases leave the complete two-byte scalar attached to `b`; they do not
leave one UTF-8 byte. `a  1` also shows why trailing-whitespace lookahead
cannot simply consume the entire run before a number.

## 3. Contractions and case folding

| Probe | Input | Ids | Decoded hex | Final token strings with offsets | Direct PRE spans | Answer |
|---|---|---:|---|---|---|---|
| `contraction_long_s` | `'\u017Fa` | `[6,129,123,64]` | `27c5bf61` | `'[0:1]`, `Å[1:3]`, `¿[1:3]`, `a[3:4]` | `'Å¿[0:3]`, `a[3:4]` | Long s does **not** satisfy `'s` |
| `contraction_re_remainder` | `'REmainder` | `[90902,3689,1071]` | `2752456d61696e646572` | `'RE[0:3]`, `main[3:7]`, `der[7:10]` | `'RE[0:3]`, `mainder[3:10]` | Case-insensitive `'re`; no word-boundary requirement |
| `contraction_ve_remainder` | `'VeX` | `[6,41197,55]` | `27566558` | `'[0:1]`, `Ve[1:3]`, `X[3:4]` | `'Ve[0:3]`, `X[3:4]` | Case-insensitive `'ve`; final ids alone would hide this span |
| `contraction_after_exclamation` | `!'s` | `[30351,82]` | `212773` | `!'[0:2]`, `s[2:3]` | same | Greedy punctuation consumes the apostrophe |
| `contraction_curly_apostrophe` | `\u2019st` | `[515,267]` | `e280997374` | `âĢģ[0:3]`, `st[3:5]` | `âĢģst[0:5]` | U+2019 is not ASCII `'`; it is an optional non-letter prefix |
| `contraction_modifier_apostrophe` | `\u02BCst` | `[134,120,267]` | `cabc7374` | `Ê[0:2]`, `¼[0:2]`, `st[2:4]` | `Ê¼st[0:4]` | U+02BC is a modifier letter and joins `st` |
| `contraction_ascii_control` | `'s` | `[579]` | `2773` | `'s[0:2]` | `'s[0:2]` | ASCII contraction control |

The case-insensitive group handles ASCII case variants, but the long-s probe
rules out assuming full Unicode case folding for every literal letter.

**CORRECTION (fresh direct span measurement):** The `contraction_long_s`
Answer cell above is wrong; its Direct PRE spans are right. U+017F **does**
satisfy the case-insensitive `'s` alternative in the pinned Oniguruma oracle.
The two spans are therefore A1 `'ſ` followed by the remaining letter run, not
evidence that A1 failed. A failed A1 would have produced one A2 span `'ſa`.

The fresh measurement used
`cd oracle/fixtures-rs && cargo run --release --locked --bin contraction_spans`.
That binary loads each pinned tokenizer with tokenizers 0.23.1/onig, applies
its configured normalizer and pre-tokenizer to `PreTokenizedString`, and reads
`get_splits(OffsetReferential::Original, OffsetType::Byte)`. Qwen's SHA-256 was
printed as `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`.
The measured Qwen original-byte spans were:

| Input | Direct original-input spans |
|---|---|
| `'\u017Fa` | `'ſ[0:3]`, `a[3:4]` |
| `'\u017Fs` | `'ſ[0:3]`, `s[3:4]` |
| `'\u017Ft` | `'ſ[0:3]`, `t[3:4]` |
| `'\u017Fre` | `'ſ[0:3]`, `re[3:5]` |
| `'\u017Fve` | `'ſ[0:3]`, `ve[3:5]` |
| `'\u017Fm` | `'ſ[0:3]`, `m[3:4]` |
| `'\u017Fll` | `'ſ[0:3]`, `ll[3:5]` |
| `'\u017Fd` | `'ſ[0:3]`, `d[3:4]` |
| `'sa` | `'s[0:2]`, `a[2:3]` |
| `'s` | `'s[0:2]` |
| `'sta` | `'s[0:2]`, `ta[2:4]` |
| `'SA` | `'S[0:2]`, `A[2:3]` |

Llama 3 produced the same long-s and ASCII-case spans. GPT-2 and DeepSeek both
produced `'[0:1]` plus `ſa[1:4]` for `'ſa`: GPT-2 is case-sensitive, while
DeepSeek has no contraction alternative. Qwen and Llama kept `'ẞa` and `'ßa`
as one A2 span, so the scanner correction pins only the measured U+017F fold
and does not assume general Unicode full case folding.

## 4. BPE minimum-rank, overlap, zero, and size edges

All repetitive probes below have one PRE span covering `[0:n]`, and decode
returns exactly the input bytes. Token strings are shown in compressed but
exact form: `a⁸` means eight `a` characters, and `×k` repeats the preceding
token description at the explicitly listed offsets. The complete unabridged
strings and offsets are in the JSON evidence.

### 4.1 Repeated `a`

| Probe / bytes | Ids | Decoded bytes | Final token strings and offsets |
|---|---:|---|---|
| `repeat_a_15` / 15 | `[67089,27528,31564]` | `61×15` | `aaaaaaaa[0:8]`, `aaaa[8:12]`, `aaa[12:15]` |
| `repeat_a_16` / 16 | `[67089,67089]` | `61×16` | `aaaaaaaa[0:8]`, `aaaaaaaa[8:16]` |
| `repeat_a_17` / 17 | `[67089,67089,64]` | `61×17` | previous two, then `a[16:17]` |
| `repeat_a_31` / 31 | `[67089,67089,67089,27528,31564]` | `61×31` | 8-byte tokens `[0:8],[8:16],[16:24]`; `aaaa[24:28]`; `aaa[28:31]` |
| `repeat_a_32` / 32 | `[67089,67089,67089,67089]` | `61×32` | four 8-byte tokens at `[0:8],[8:16],[16:24],[24:32]` |
| `repeat_a_33` / 33 | `[67089,67089,67089,67089,64]` | `61×33` | previous four, then `a[32:33]` |
| `repeat_a_63` / 63 | `[67089,67089,67089,67089,67089,67089,67089,27528,31564]` | `61×63` | seven 8-byte tokens through `[48:56]`; `aaaa[56:60]`; `aaa[60:63]` |
| `repeat_a_64` / 64 | `[67089,67089,67089,67089,67089,67089,67089,67089]` | `61×64` | eight 8-byte tokens through `[56:64]` |
| `repeat_a_65` / 65 | `[67089,67089,67089,67089,67089,67089,67089,67089,64]` | `61×65` | previous eight, then `a[64:65]` |

### 4.2 Repeated `!` (including a different remainder merge)

| Probe / bytes | Ids | Decoded bytes | Final token strings and offsets |
|---|---:|---|---|
| `repeat_!_15` / 15 | `[48962,16582,11726]` | `21×15` | `!!!!!!!![0:8]`, `!!!![8:12]`, `!!![12:15]` |
| `repeat_!_16` / 16 | `[48962,48962]` | `21×16` | two 8-byte tokens `[0:8],[8:16]` |
| `repeat_!_17` / 17 | `[48962,16582,67437]` | `21×17` | 8-byte `[0:8]`, 4-byte `[8:12]`, `!!!!![12:17]` |
| `repeat_!_31` / 31 | `[48962,48962,48962,16582,11726]` | `21×31` | three 8-byte tokens through `[16:24]`; 4-byte `[24:28]`; 3-byte `[28:31]` |
| `repeat_!_32` / 32 | `[48962,48962,48962,48962]` | `21×32` | four 8-byte tokens through `[24:32]` |
| `repeat_!_33` / 33 | `[48962,48962,48962,16582,67437]` | `21×33` | three 8-byte tokens through `[16:24]`; `!!!![24:28]`; `!!!!![28:33]` |
| `repeat_!_63` / 63 | `[48962,48962,48962,48962,48962,48962,48962,16582,11726]` | `21×63` | seven 8-byte tokens through `[48:56]`; `!!!![56:60]`; `!!![60:63]` |
| `repeat_!_64` / 64 | `[48962,48962,48962,48962,48962,48962,48962,48962]` | `21×64` | eight 8-byte tokens through `[56:64]` |
| `repeat_!_65` / 65 | `[48962,48962,48962,48962,48962,48962,48962,16582,67437]` | `21×65` | seven 8-byte tokens through `[48:56]`; `!!!![56:60]`; `!!!!![60:65]` |

### 4.3 Repeated `ab`

Every complete pair becomes id 365 (`ab`); an odd trailing `a` is absorbed as
id 11663 (`aba`), not emitted separately.

| Probe / bytes | Ids | Decoded bytes | Final token strings and offsets |
|---|---:|---|---|
| `repeat_ab_15` | `[365,365,365,365,365,365,11663]` | `(6162)×6 + 616261` | six `ab` tokens `[0:2]` through `[10:12]`, then `aba[12:15]` |
| `repeat_ab_16` | eight × `[365]` | `(6162)×8` | eight `ab` tokens ending `[14:16]` |
| `repeat_ab_17` | seven × `[365]`, then `[11663]` | `(6162)×7 + 616261` | seven `ab` tokens through `[12:14]`, then `aba[14:17]` |
| `repeat_ab_31` | fourteen × `[365]`, then `[11663]` | `(6162)×14 + 616261` | fourteen `ab` tokens through `[26:28]`, then `aba[28:31]` |
| `repeat_ab_32` | sixteen × `[365]` | `(6162)×16` | sixteen `ab` tokens through `[30:32]` |
| `repeat_ab_33` | fifteen × `[365]`, then `[11663]` | `(6162)×15 + 616261` | fifteen `ab` tokens through `[28:30]`, then `aba[30:33]` |
| `repeat_ab_63` | thirty × `[365]`, then `[11663]` | `(6162)×30 + 616261` | thirty `ab` tokens through `[58:60]`, then `aba[60:63]` |
| `repeat_ab_64` | thirty-two × `[365]` | `(6162)×32` | thirty-two `ab` tokens through `[62:64]` |
| `repeat_ab_65` | thirty-one × `[365]`, then `[11663]` | `(6162)×31 + 616261` | thirty-one `ab` tokens through `[60:62]`, then `aba[62:65]` |

### 4.4 Rank-zero and sentinel probes

| Probe | Input | Ids | Decoded hex | Final token strings with offsets | PRE |
|---|---|---:|---|---|---|
| `bpe_rank_zero_two_spaces` | two spaces | `[256]` | `2020` | `ĠĠ[0:2]` | `ĠĠ[0:2]` |
| `bpe_rank_one_four_spaces` | four spaces | `[257]` | `20202020` | `ĠĠĠĠ[0:4]` | `ĠĠĠĠ[0:4]` |
| `id_zero_exclamation` | `!` | `[0]` | `21` | `![0:1]` | `![0:1]` |
| `raw_nul` | `\0` | `[188]` | `00` | `Ā[0:1]` | `Ā[0:1]` |
| `raw_nul_pair` | `\0\0` | `[188,188]` | `0000` | `Ā[0:1]`, `Ā[1:2]` | `ĀĀ[0:2]` |
| `raw_nul_around_id_zero` | `\0!\0` | `[188,0,188]` | `002100` | `Ā[0:1]`, `![1:2]`, `Ā[2:3]` | `Ā!Ā[0:3]` |

Rank zero is a real merge (`Ġ + Ġ`), id zero is a real token, raw byte zero is
valid and distinct from id zero, and none can be used as an empty sentinel.

## 5. NFC correctness and added-token gap boundaries

### 5.1 Normalization audit rows

| Probe | Input → measured NFC | Ids | Decoded hex | Final token strings with offsets |
|---|---|---:|---|---|
| `nfc_hangul_lv` | `U+1100 U+1161` → `U+AC00` | `[19360]` | `eab080` | `ê°Ģ[0:3]` |
| `nfc_hangul_lvt` | `U+1100 U+1161 U+11A8` → `U+AC01` | `[149252]` | `eab081` | `ê°ģ[0:3]` |
| `nfc_bengali_class_zero` | `U+09C7 U+09BE` → `U+09CB` | `[148885]` | `e0a78b` | `à§ĭ[0:3]` |
| `nfc_successive_composition` | `A U+030A U+0301` → `U+01FA` | `[131,118]` | `c7ba` | `Ç[0:1]`, `º[0:1]` |
| `nfc_equal_ccc_blocking` | `A U+0305 U+0301` unchanged | `[32,136,227,52033]` | `41cc85cc81` | `A[0:1]`, `Ì[1:3]`, `ħ[1:3]`, `Ìģ[3:5]` |
| `nfc_full_composition_exclusion` | `U+0958` → `U+0915 U+093C` | `[62516,150502]` | `e0a495e0a4bc` | `à¤ķ[0:3]`, `à¤¼[0:3]` |
| `nfc_exclusion_output_expansion` | `U+0344` → `U+0308 U+0301` | `[136,230,52033]` | `cc88cc81` | `Ì[0:2]`, `Ī[0:2]`, `Ìģ[0:2]` |
| `nfc_initial_nonstarter_order` | `U+0301 U+0323 x` → `U+0323 U+0301 x` | `[136,96,52033,87]` | `cca3cc8178` | `Ì[0:2]`, `£[0:2]`, `Ìģ[2:4]`, `x[4:5]` |
| `nfc_cgj_blocking` | `e U+034F U+0301` unchanged | `[68,137,237,52033]` | `65cd8fcc81` | `e[0:1]`, `Í[1:3]`, `ı[1:3]`, `Ìģ[3:5]` |
| `nfc_hangul_lv_plus_t` | `U+AC00 U+11A8` → `U+AC01` | `[149252]` | `eab081` | `ê°ģ[0:3]` |
| `nfc_recursive_angstrom` | `U+212B` → `U+00C5` | `[169111]` | `c385` | `Ãħ[0:3]` |
| `nfc_equal_ccc_stability` | `x U+0305 U+0301` unchanged | `[87,136,227,52033]` | `78cc85cc81` | `x[0:1]`, `Ì[1:3]`, `ħ[1:3]`, `Ìģ[3:5]` |
| `nfc_64_marks_no_cap_no_cgj` | `e + 32×(U+0315 U+0300)` → `U+00E8 + 31×U+0300 + 32×U+0315` | `[4311] + 31×[93213] + 32×[136,243]` | `c3a8`, then `cc80×31`, then `cc95×32` | `Ã¨[0:1]`; 31 `ÌĢ` tokens at `[3:5]` through `[63:65]`; 32 `Ì`,`ķ` pairs at `[65:67]` through `[127:129]` |

U+0344 expands from two input bytes to four output bytes. The 64-mark case has
129 input bytes and 128 decoded bytes, contains no CGJ (`cd8f`), and exercises
stable sorting well beyond 30 marks. No length-shrink assumption, combining
run cap, or synthetic CGJ is compatible with these results.

### 5.2 Added-token gaps

Each ordinary gap below was independently sent through the oracle normalizer
and pre-tokenizer. Every projected added span was checked against the final
encoding id and offsets.

| Probe | Input | Ids | Decoded hex | Final tokens with offsets / direct gap spans |
|---|---|---:|---|---|
| `gap_acute_after_added` | `e<|im_end|>\u0301` | `[68,248046,52033]` | `653c7c696d5f656e647c3ecc81` | `e[0:1]`, `<|im_end|>[1:11]`, `Ìģ[11:13]`; right NFC remains U+0301 |
| `gap_compose_before_added` | `e\u0301<|im_end|>` | `[933,248046]` | `c3a93c7c696d5f656e647c3e` | `é[0:1]`, `<|im_end|>[3:13]`; left NFC is U+00E9 |
| `gap_reorder_initial_marks` | `<|im_end|>\u0301\u0323x` | `[248046,136,96,52033,87]` | `3c7c696d5f656e647c3ecca3cc8178` | added `[0:10]`; right NFC `U+0323 U+0301 x`; final `Ì[10:12]`, `£[10:12]`, `Ìģ[12:14]`, `x[14:15]` |
| `gap_hangul_no_cross` | `U+1100<|im_end|>U+1161` | `[157,226,222,248046,157,227,94]` | `e184803c7c696d5f656e647c3ee185a1` | added `[3:13]`; left and right Jamo remain independent |
| `gap_overlay_after_added` | `<|im_end|>\u0338` | `[248046,136,116]` | `3c7c696d5f656e647c3eccb8` | added `[0:10]`, `Ì[10:12]`, `¸[10:12]`; no composition with literal `>` |
| `gap_adjacent_added_empty_gap` | `<|im_end|><|im_end|>` | `[248046,248046]` | `3c7c696d5f656e647c3e3c7c696d5f656e647c3e` | added `[0:10]`, added `[10:20]`; empty gap emits nothing |
| `gap_end_trailing_spaces` | `a   <|im_end|>b` | `[64,262,248046,65]` | `612020203c7c696d5f656e647c3e62` | `a[0:1]`, `ĠĠĠ[1:4]`, added `[4:14]`, `b[14:15]`; left PRE has trailing `ĠĠĠ` split |
| `ordinary_overlay_composes` | `>\u0338` | `[169721]` | `e289af` | `âī¯[0:1]`; NFC is U+226F, proving the gap control is real |
| `ordinary_spaces_before_angle` | `a   <b` | `[64,256,361,65]` | `612020203c62` | `a[0:1]`, `ĠĠ[1:3]`, `Ġ<[3:5]`, `b[5:6]`; contrast with end-of-gap spaces |

End-of-gap therefore behaves as end-of-input, normalization state is reset at
every added token, and added-token bytes are never normalized with adjacent
ordinary text.

## 6. Decode: lossy UTF-8, invalid ids, and special-token controls

All rows construct raw bytes from base-vocabulary ids before calling decode.
Unknown ids have no raw chunk. Decode offsets are unavailable (`null` in the
JSON evidence).

| Probe | Raw bytes | Ids | Token strings | Skip specials | Decoded text | Decoded hex |
|---|---|---|---|---|---|---|
| `decode_euro_across_multibyte_tokens` | `e282ac` | `[158,7257]` | `â`, `Ĥ¬` | false | `€` | `e282ac` |
| `decode_truncated_e2_82_one_token` | `e282` | `[15428]` | `âĤ` | false | `�` | `efbfbd` |
| `decode_truncated_e2_82_two_tokens` | `e282` | `[158,224]` | `â`, `Ĥ` | false | `�` | `efbfbd` |
| `decode_malformed_e2_28_a1` | `e228a1` | `[158,7,94]` | `â`, `(`, `¡` | false | `�(�` | `efbfbd28efbfbd` |
| `decode_lone_continuation` | `80` | `[222]` | `Ģ` | false | `�` | `efbfbd` |
| `decode_unterminated_c3` | `c3` | `[127]` | `Ã` | false | `�` | `efbfbd` |
| `decode_overlong_c0_af` | `c0af` | `[124,107]` | `À`, `¯` | false | `��` | `efbfbdefbfbd` |
| `decode_truncated_emoji` | `f09f92` | `[172,253,240]` | `ð`, `Ł`, `Ĵ` | false | `�` | `efbfbd` |
| `decode_surrogate_ed_a0_80` | `eda080` | `[169,254,222]` | `í`, `ł`, `Ģ` | false | `���` | `efbfbdefbfbdefbfbd` |
| `decode_above_unicode_f4_90_80_80` | `f4908080` | `[176,238,222,222]` | `ô`, `Ĳ`, `Ģ`, `Ģ` | false | `����` | `efbfbdefbfbdefbfbdefbfbd` |
| `decode_last_base_248043` | `e38182e3828ae381bee38199e3818b` | `[248043]` | `ãģĤãĤĬãģ¾ãģĻãģĭ` | false | `ありますか` | input raw bytes |
| `decode_first_added_248044` | `<|endoftext|>` bytes | `[248044]` | `<|endoftext|>` | false | `<|endoftext|>` | `3c7c656e646f746578747c3e` |
| `decode_last_added_248069` | `</think>` bytes | `[248069]` | `</think>` | false | `</think>` | `3c2f7468696e6b3e` |
| `decode_first_invalid_248070` | unknown | `[248070]` | `null` | false | empty | empty |
| `decode_uint32_max` | unknown | `[4294967295]` | `null` | false | empty | empty |
| `decode_invalid_late_in_long_sequence` | 31×`61`, unknown, `62` | 31×`[64]`, then `[4294967295,65]` | 31×`a`, `null`, `b` | false | 31×`a` + `b` | `61×31 + 62` |
| `decode_special_pair_retained` | `<|endoftext|>a<|im_start|>` | `[248044,64,248045]` | literal, `a`, literal | false | `<|endoftext|>a<|im_start|>` | `3c7c656e646f746578747c3e613c7c696d5f73746172747c3e` |
| `decode_special_pair_skipped` | same ids | `[248044,64,248045]` | same | **true** | `a` | `61` |

The oracle concatenates token bytes before lossy UTF-8 conversion. Truncated
`E2 82` yields one replacement whether split into one or two tokens; malformed
`E2 28 A1` yields `U+FFFD ( U+FFFD`. Invalid ids are silently omitted, even
late in a sequence, matching the already-documented divergence from zztok's
fail-closed ABI. Encode `add_special_tokens` and decode `skip_special_tokens`
are independent controls.

## 7. Fixture inventory and API limits

| Category | Records | Contents |
|---|---:|---|
| `scanner` | 41 | Character classes, Unicode-version cases, membership, contractions, whitespace |
| `bpe_selection` | 33 | 27 repetitive-size vectors plus rank/id/raw-zero cases |
| `normalization` | 13 | Review counterexamples and NFC audit constraints |
| `normalization_gaps` | 9 | Seven added-gap cases plus two ordinary-text controls |
| `vocab_reachability` | 201 | The complete direct-BPE unreachable set, not a sample |
| **Total** | **297** | Exact four-field JSONL (`input_hex`, `ids`, `decoded_hex`, `note`) |

The 18 decode-only probes are in `edge_probes.json` rather than forced into
encode-shaped golden lines. Arbitrary id sequences do not necessarily result
from encoding their decoded text, and decode exposes no offsets; assigning an
`input_hex` to them would be misleading. Invalid UTF-8 **encode** inputs are
likewise unrepresentable through the oracle's Rust `&str` API; the invalid byte
streams above are decode-only constructions. No oracle claim is made for an
invalid-UTF-8 encode call.

The root manifest records oracle version, model digest, model revision,
regeneration command, category counts, reachability counts, and SHA-256 for
each JSONL/manifest and all three full-sweep/probe artifacts.
