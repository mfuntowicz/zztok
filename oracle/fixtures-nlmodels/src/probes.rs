use crate::{hex_encode, write_pretty_json, ModelData, ModelSpec, AnyResult};
use serde_json::{json, Map, Value};
use std::path::Path;
use tokenizers::{NormalizedString, Normalizer, Tokenizer};

fn decode_outcome(tokenizer: &Tokenizer, ids: &[u32], skip_special_tokens: bool) -> Value {
    match tokenizer.decode(ids, skip_special_tokens) {
        Ok(text) => json!({
            "ok": true,
            "text": text,
            "hex": hex_encode(text.as_bytes()),
            "error": null,
        }),
        Err(error) => json!({
            "ok": false,
            "text": null,
            "hex": null,
            "error": error.to_string(),
        }),
    }
}

fn encode_probe(
    tokenizer: &Tokenizer,
    name: &str,
    input: &str,
    add_special_tokens: bool,
    interpretation: &str,
) -> AnyResult<Value> {
    let encoding = tokenizer.encode(input, add_special_tokens).map_err(|error| {
        crate::data_error(format!("encode probe {name:?} failed: {error}"))
    })?;
    let ids = encoding.get_ids();
    Ok(json!({
        "kind": "encode",
        "name": name,
        "input": input,
        "input_hex": hex_encode(input.as_bytes()),
        "add_special_tokens": add_special_tokens,
        "ids": ids,
        "token_strings": encoding.get_tokens(),
        "offsets": encoding.get_offsets(),
        "type_ids": encoding.get_type_ids(),
        "decode_skip_special_false": decode_outcome(tokenizer, ids, false),
        "decode_skip_special_true": decode_outcome(tokenizer, ids, true),
        "interpretation": interpretation,
    }))
}

fn encode_pair_probe(
    tokenizer: &Tokenizer,
    name: &str,
    first: &str,
    second: &str,
    add_special_tokens: bool,
    interpretation: &str,
) -> AnyResult<Value> {
    let encoding = tokenizer
        .encode((first, second), add_special_tokens)
        .map_err(|error| crate::data_error(format!("pair encode probe {name:?} failed: {error}")))?;
    let ids = encoding.get_ids();
    Ok(json!({
        "kind": "encode_pair",
        "name": name,
        "input": [first, second],
        "input_hex": [hex_encode(first.as_bytes()), hex_encode(second.as_bytes())],
        "add_special_tokens": add_special_tokens,
        "ids": ids,
        "token_strings": encoding.get_tokens(),
        "offsets": encoding.get_offsets(),
        "type_ids": encoding.get_type_ids(),
        "decode_skip_special_false": decode_outcome(tokenizer, ids, false),
        "decode_skip_special_true": decode_outcome(tokenizer, ids, true),
        "interpretation": interpretation,
    }))
}

fn decode_probe(
    tokenizer: &Tokenizer,
    name: &str,
    ids: &[u32],
    interpretation: &str,
) -> Value {
    json!({
        "kind": "decode",
        "name": name,
        "input": null,
        "input_hex": null,
        "add_special_tokens": null,
        "ids": ids,
        "token_strings": null,
        "offsets": null,
        "type_ids": null,
        "decode_skip_special_false": decode_outcome(tokenizer, ids, false),
        "decode_skip_special_true": decode_outcome(tokenizer, ids, true),
        "interpretation": interpretation,
    })
}

fn bert_probes(tokenizer: &Tokenizer, model: &ModelData) -> AnyResult<Vec<Value>> {
    let mut probes = Vec::new();
    let mut add = |name: &str,
                   input: &str,
                   special: bool,
                   interpretation: &str|
     -> AnyResult<()> {
        probes.push(encode_probe(tokenizer, name, input, special, interpretation)?);
        Ok(())
    };

    for (name, input, note) in [
        ("empty", "", "Baseline empty input without template insertion."),
        ("ascii_hello", "hello", "Single lowercase ASCII word."),
        ("ascii_Hello_WORLD", "Hello WORLD", "Uppercase input exercises BertNormalizer case folding."),
        ("ascii_hello_world", "hello world", "Lowercase comparison for the preceding mixed-case input."),
        ("standard_sentence", "The quick brown fox jumps over the lazy dog.", "Ordinary sentence with terminal punctuation."),
        ("punctuation_only", "!!!?.,;:", "BertPreTokenizer isolates punctuation runs into individual units."),
        ("punctuation_adjacent", "hello,world!can't", "Punctuation and apostrophe boundaries inside ASCII text."),
        ("digits", "0123456789 1,234.56 -42", "Digit runs and numeric punctuation."),
        ("whitespace_only", " \t\r\n  ", "ASCII whitespace handling through clean_text and BertPreTokenizer."),
        ("leading_trailing_space", "  hello world  ", "Leading, separating, and trailing spaces."),
        ("precomposed_accent", "caf\u{00e9} r\u{00e9}sum\u{00e9}", "Precomposed Latin accents with lowercase=true and strip_accents=null."),
        ("decomposed_accent", "cafe\u{0301} re\u{0301}sume\u{0301}", "Combining-acute comparison for accent stripping."),
        ("uppercase_accent", "CAF\u{00c9} \u{00c9}COLE", "Case folding precedes accent removal."),
        ("accent_minimal_e", "\u{00e9}", "Single precomposed e-acute."),
        ("accent_minimal_decomposed", "e\u{0301}", "Single decomposed e-acute."),
        ("latin_ligature", "o\u{0153}uf \u{00df} Stra\u{00df}e", "Non-combining Latin letters are not assumed to be accent-stripped."),
        ("cyrillic", "Привет мир", "Cyrillic case folding and OOV behavior."),
        ("cjk", "中文", "handle_chinese_chars=true surrounds Chinese characters with boundaries."),
        ("cjk_mixed", "abc中文xyz", "Chinese characters embedded in an ASCII word."),
        ("cjk_spaced", "中 文", "Explicitly spaced Chinese comparison."),
        ("japanese", "日本語のテキスト", "Japanese characters and script boundaries."),
        ("korean", "한국어 텍스트", "Hangul handling and vocabulary coverage."),
        ("control_nul", "a\0b", "clean_text=true removes C0 controls other than whitespace."),
        ("control_run", "a\u{0001}\u{0007}\u{000b}\u{000c}\u{001b}\u{007f}b", "Control and DEL handling, including VT and FF."),
        ("replacement_char", "a\u{fffd}b", "U+FFFD handling by BertNormalizer clean_text."),
        ("segmentable_rare_ascii", "qzxwvukj", "A rare ASCII word can still segment completely; OOV requires a missing greedy WordPiece path."),
        ("unknown_emoji", "hello🤖world", "A word containing an unknown emoji exercises all-or-nothing WordPiece failure."),
        ("single_emoji", "🤖", "Single non-vocabulary character."),
        ("unk_literal", "[UNK]", "Exact special added-token spelling."),
        ("cls_literal", "[CLS]", "Exact CLS added-token spelling without template insertion."),
        ("sep_literal", "[SEP]", "Exact SEP added-token spelling without template insertion."),
        ("pad_literal", "[PAD]", "Exact PAD added-token spelling."),
        ("mask_literal", "[MASK]", "Exact MASK added-token spelling."),
        ("special_embedded", "x[CLS]y[SEP]z", "Added tokens are extracted between letters without whitespace."),
        ("special_adjacent", "[CLS][SEP][MASK]", "Adjacent special added tokens."),
        ("special_partial", "[CL", "Strict special-token prefix remains ordinary text."),
        ("special_missing_close", "[CLS", "Missing closing bracket prevents special-token extraction."),
        ("special_lowercase", "[cls]", "Case mismatch is normalized as ordinary text rather than matched as CLS."),
        ("normalization_across_added_right", "e[CLS]\u{0301}", "Combining mark after an added token must not compose with text before it."),
        ("normalization_across_added_left", "\u{0301}[CLS]e", "Ordinary gaps on opposite sides of an added token normalize independently."),
        ("literal_continuation", "##ing", "Continuation prefix in raw input is ordinary punctuation plus letters, not a forced continuation id."),
        ("tab_boundary", "hello\tworld", "Tab is preserved as whitespace rather than removed as a generic control."),
        ("nbsp_boundary", "hello\u{00a0}world", "No-break space whitespace behavior."),
        ("ideographic_space", "hello\u{3000}world", "Ideographic-space behavior."),
    ] {
        add(name, input, false, note)?;
    }

    for length in [1usize, 2, 10, 99, 100, 101, 128, 256] {
        add(
            &format!("word_length_{length}"),
            &"a".repeat(length),
            false,
            "WordPiece max_input_chars_per_word boundary probe; lengths above 100 must overflow to one [UNK].",
        )?;
    }
    for length in [99usize, 100, 101] {
        add(
            &format!("emoji_word_length_{length}"),
            &"🤖".repeat(length),
            false,
            "Character-count rather than UTF-8-byte-count probe for max_input_chars_per_word.",
        )?;
    }

    for (name, input) in [
        ("template_hello_false", "hello"),
        ("template_hello_true", "hello"),
        ("template_empty_false", ""),
        ("template_empty_true", ""),
        ("template_existing_cls_sep_true", "[CLS]hello[SEP]"),
    ] {
        let special = name.ends_with("true");
        add(
            name,
            input,
            special,
            "TemplateProcessing single=[CLS],A,[SEP] applies only when add_special_tokens=true.",
        )?;
    }
    for special in [false, true] {
        probes.push(encode_pair_probe(
            tokenizer,
            if special { "template_pair_true" } else { "template_pair_false" },
            "hello",
            "world",
            special,
            "Pair template [CLS],A,[SEP],B,[SEP] and its sequence type ids.",
        )?);
    }

    let hello_world = tokenizer
        .encode("hello world", false)
        .map_err(|error| crate::data_error(format!("decode setup failed: {error}")))?;
    let hello_ids = hello_world.get_ids().to_vec();
    probes.push(decode_probe(
        tokenizer,
        "decode_hello_world_ids",
        &hello_ids,
        "Known ordinary ids exercise WordPiece decoding and continuation joining.",
    ));
    let mut with_special = vec![model.token_id("[CLS]")?];
    with_special.extend_from_slice(&hello_ids);
    with_special.push(model.token_id("[SEP]")?);
    probes.push(decode_probe(
        tokenizer,
        "decode_hello_world_with_cls_sep",
        &with_special,
        "skip_special_tokens=false includes literal CLS/SEP; true removes them.",
    ));
    for (name, ids, note) in [
        ("decode_special_inventory", vec![0, 100, 101, 102, 103], "Every special added id in vocabulary order."),
        ("decode_continuation_only", vec![model.token_id("##s")?], "A continuation token at string start retains ## because only non-first tokens strip the prefix."),
        ("decode_continuation_join", vec![model.token_id("play")?, model.token_id("##ing")?], "A ## token joins the preceding token without a space."),
        ("decode_cleanup_punctuation", vec![model.token_id("hello")?, model.token_id(",")?, model.token_id("world")?, model.token_id("!")?], "cleanup=true adjusts spaces around punctuation during decoding."),
        ("decode_invalid_id", vec![30_522], "First id outside the dense vocabulary."),
        ("decode_invalid_id_embedded", vec![100, 30_522, 101], "Unknown-id behavior between valid special ids."),
    ] {
        probes.push(decode_probe(tokenizer, name, &ids, note));
    }
    Ok(probes)
}

fn t5_probes(tokenizer: &Tokenizer, model: &ModelData) -> AnyResult<Vec<Value>> {
    let mut probes = Vec::new();
    let mut add = |name: &str,
                   input: &str,
                   special: bool,
                   interpretation: &str|
     -> AnyResult<()> {
        probes.push(encode_probe(tokenizer, name, input, special, interpretation)?);
        Ok(())
    };
    for (name, input, note) in [
        ("empty", "", "Baseline empty input without template insertion."),
        ("ascii_hello", "hello", "Single ASCII word and automatic Metaspace prefix."),
        ("ascii_hello_world", "hello world", "WhitespaceSplit followed by Metaspace prefixes each word."),
        ("ascii_Hello_WORLD", "Hello WORLD", "Precompiled normalization preserves ASCII case."),
        ("standard_sentence", "The quick brown fox jumps over the lazy dog.", "Ordinary multiword Unigram segmentation."),
        ("compound_unbelievable", "unbelievable", "Unigram Viterbi segmentation of a compound-like word."),
        ("compound_tokenization", "tokenization", "Unigram Viterbi segmentation compared with whole-word and subword candidates."),
        ("compound_internationalization", "internationalization", "Long compound segmentation."),
        ("single_char_a", "a", "Single known character."),
        ("single_char_X", "X", "Single uppercase known character."),
        ("single_char_dot", ".", "Single punctuation character with automatic ▁ prefix."),
        ("punctuation_only", "!!!?.,;:", "Punctuation run under WhitespaceSplit and Unigram."),
        ("digits", "0123456789 1,234.56 -42", "Digit and numeric punctuation segmentation."),
        ("whitespace_only", " \t\r\n  ", "Whitespace-only input should produce no ordinary pretokens."),
        ("leading_space", " hello", "Leading whitespace comparison with bare hello."),
        ("trailing_space", "hello ", "Trailing whitespace comparison with bare hello."),
        ("multiple_spaces", "hello   world", "WhitespaceSplit collapses separator runs by omitting them."),
        ("mixed_whitespace", " \t hello \r\n world \t", "Mixed whitespace separators."),
        ("nbsp_boundary", "hello\u{00a0}world", "Precompiled normalization and NBSP handling."),
        ("ideographic_space", "hello\u{3000}world", "Precompiled normalization and ideographic-space handling."),
        ("literal_metaspace", "\u{2581}", "Literal U+2581 input, distinct from an ASCII space."),
        ("literal_metaspace_hello", "\u{2581}hello", "Literal U+2581 before a word."),
        ("embedded_metaspace", "hello\u{2581}world", "Literal U+2581 inside a non-whitespace pretoken."),
        ("double_metaspace", "\u{2581}\u{2581}hello", "Repeated literal U+2581 characters."),
        ("precomposed_accent", "caf\u{00e9} r\u{00e9}sum\u{00e9}", "Precompiled chars-map behavior on precomposed Latin."),
        ("decomposed_accent", "cafe\u{0301} re\u{0301}sume\u{0301}", "Precompiled chars-map behavior on decomposed Latin."),
        ("latin_ligature", "o\u{0153}uf \u{fb01}nance", "Compatibility normalization probe for ligatures."),
        ("fullwidth_ascii", "ＡＢＣ １２３", "Compatibility normalization of fullwidth ASCII."),
        ("cyrillic", "Привет мир", "Precompiled normalization preserves Cyrillic letters and case."),
        ("cjk", "中文", "CJK Unigram segmentation without WhitespaceSplit word spaces."),
        ("japanese", "日本語のテキスト", "Japanese segmentation."),
        ("korean", "한국어 텍스트", "Hangul segmentation."),
        ("unknown_emoji", "hello🤖world", "Unknown character inside an otherwise known word."),
        ("single_emoji", "🤖", "Single unknown character maps through unk_id=2."),
        ("unknown_run", "🤖😀🚀", "Consecutive unknown characters reveal unk emission/fusion behavior."),
        ("unknown_mixed", "a🤖b😀c", "Known pieces around consecutive unknown positions."),
        ("unk_literal", "<unk>", "Exact unk added-token spelling is recognized literally."),
        ("eos_literal", "</s>", "Exact EOS added-token spelling without template insertion."),
        ("pad_literal", "<pad>", "Exact PAD added-token spelling."),
        ("extra_id_0_literal", "<extra_id_0>", "Highest-numbered special id 32099."),
        ("extra_id_99_literal", "<extra_id_99>", "First extra special id 32000."),
        ("special_embedded", "x</s>y<extra_id_0>z", "Special added tokens are extracted between letters."),
        ("special_adjacent", "<pad></s><unk><extra_id_0>", "Adjacent added tokens."),
        ("special_partial", "<extra_id_", "Strict added-token prefix remains ordinary text."),
        ("special_missing_close", "<extra_id_0", "Missing closing delimiter prevents extraction."),
        ("special_case_variant", "</S>", "Added-token matching is case-sensitive."),
        ("normalization_across_added_right", "Ａ</s>\u{0301}", "Precompiled normalization is independent on gaps around an added token."),
        ("no_prefix_decode_setup", "hello\u{2581}world", "Literal ▁ exercises decode replacement separately from ASCII whitespace."),
    ] {
        add(name, input, false, note)?;
    }

    for (name, input) in [
        ("template_hello_false", "hello"),
        ("template_hello_true", "hello"),
        ("template_empty_false", ""),
        ("template_empty_true", ""),
        ("template_existing_eos_true", "hello</s>"),
    ] {
        let special = name.ends_with("true");
        add(
            name,
            input,
            special,
            "TemplateProcessing single=A,</s> applies only when add_special_tokens=true.",
        )?;
    }
    for special in [false, true] {
        probes.push(encode_pair_probe(
            tokenizer,
            if special { "template_pair_true" } else { "template_pair_false" },
            "hello",
            "world",
            special,
            "Pair template A,</s>,B,</s>; both sequence type ids are zero in this fixture.",
        )?);
    }

    let hello_world = tokenizer
        .encode("hello world", false)
        .map_err(|error| crate::data_error(format!("decode setup failed: {error}")))?;
    let hello_ids = hello_world.get_ids().to_vec();
    probes.push(decode_probe(
        tokenizer,
        "decode_hello_world_ids",
        &hello_ids,
        "Known ordinary ids establish Metaspace ▁ to ASCII-space decoding.",
    ));
    let mut with_eos = hello_ids.clone();
    with_eos.push(model.token_id("</s>")?);
    probes.push(decode_probe(
        tokenizer,
        "decode_hello_world_with_eos",
        &with_eos,
        "skip_special_tokens=false includes literal </s>; true removes it.",
    ));
    for (name, tokens, note) in [
        ("decode_prefixed_words", vec!["▁hello", "▁world"], "Each ▁ becomes a space and the initial decoder space is removed."),
        ("decode_unprefixed_first", vec!["world", "▁world"], "No ▁ at the start means no leading space to remove."),
        ("decode_unprefixed_second", vec!["▁hello", "world"], "Only token-embedded ▁ characters introduce spaces."),
        ("decode_explicit_markers", vec!["▁", "world", "▁", "world"], "Standalone ▁ ids demonstrate the same replacement rule."),
        ("decode_double_prefix", vec!["▁", "▁hello"], "Only one initial replacement space is stripped by Metaspace decoding."),
    ] {
        let ids = tokens
            .into_iter()
            .map(|token| model.token_id(token))
            .collect::<AnyResult<Vec<_>>>()?;
        probes.push(decode_probe(tokenizer, name, &ids, note));
    }
    for (name, ids, note) in [
        ("decode_special_inventory", vec![0, 1, 2, 32_000, 32_099], "Representative PAD/EOS/UNK and extra special ids."),
        ("decode_all_special_range", (0..3).chain(32_000..32_100).collect(), "Every special id decodes literally when skip_special_tokens=false and is removed when true."),
        ("decode_invalid_id", vec![32_100], "First id outside the dense vocabulary."),
        ("decode_invalid_id_embedded", vec![1, 32_100, 2], "Unknown-id behavior between valid special ids."),
    ] {
        probes.push(decode_probe(tokenizer, name, &ids, note));
    }
    Ok(probes)
}

fn normalize_probe(
    tokenizer: &Tokenizer,
    name: &str,
    input: &str,
    interpretation: &str,
) -> AnyResult<Value> {
    let normalizer = tokenizer
        .get_normalizer()
        .ok_or_else(|| crate::data_error("fixture has no normalizer"))?;
    let mut normalized = NormalizedString::from(input);
    normalizer
        .normalize(&mut normalized)
        .map_err(|error| crate::data_error(format!("normalize probe {name:?} failed: {error}")))?;
    Ok(json!({
        "kind": "normalize",
        "name": name,
        "input": input,
        "input_hex": hex_encode(input.as_bytes()),
        "add_special_tokens": null,
        "ids": null,
        "token_strings": null,
        "offsets": null,
        "type_ids": null,
        "normalized": normalized.get(),
        "normalized_hex": hex_encode(normalized.get().as_bytes()),
        "interpretation": interpretation,
    }))
}

fn normalization_probes(tokenizer: &Tokenizer, spec: &ModelSpec) -> AnyResult<Vec<Value>> {
    let cases: &[(&str, &str, &str)] = match spec.name {
        "bert-base-uncased" => &[
            ("normalize_ascii_case", "Hello WORLD", "BertNormalizer lowercase=true folds ASCII case."),
            ("normalize_precomposed_accent", "CAFÉ ÉCOLE", "strip_accents=null inherits lowercase=true, so accents are removed after NFD."),
            ("normalize_decomposed_accent", "cafe\u{0301} re\u{0301}sume\u{0301}", "Combining marks are removed by accent stripping."),
            ("normalize_chinese", "abc中文xyz", "handle_chinese_chars=true inserts spaces around each CJK-range ideograph."),
            ("normalize_controls", "a\0b\u{0001}\u{000b}c\u{fffd}d", "clean_text removes NUL, non-TAB/LF/CR controls, and U+FFFD before whitespace canonicalization."),
            ("normalize_unicode_whitespace", "a\u{00a0}b\u{3000}c", "Unicode whitespace becomes ASCII space under clean_text."),
        ],
        "t5-base" => &[
            ("normalize_ascii_case", "Hello WORLD", "Precompiled normalization preserves ASCII letters and case."),
            ("normalize_precomposed_accent", "CAFÉ ÉCOLE", "Precompiled normalization preserves case and precomposed Latin accents."),
            ("normalize_decomposed_accent", "cafe\u{0301} re\u{0301}sume\u{0301}", "Precompiled chars-map composes decomposed Latin accents."),
            ("normalize_fullwidth", "ＡＢＣ １２３", "Precompiled chars-map compatibility-folds fullwidth ASCII."),
            ("normalize_ligature", "oœuf ﬁnance", "Precompiled chars-map folds the fi ligature but need not fold every Latin letter."),
            ("normalize_cyrillic", "Привет мир", "Precompiled chars-map preserves Cyrillic case and letters."),
            ("normalize_literal_metaspace", "hello▁world", "Precompiled chars-map rewrites literal U+2581 to an ASCII space before WhitespaceSplit."),
            ("normalize_only_metaspace", "▁▁", "Literal U+2581 markers become whitespace, explaining their disappearance at encode time."),
            ("normalize_unicode_whitespace", "a\u{00a0}b\u{3000}c", "Precompiled chars-map rewrites Unicode separator characters to ASCII spaces."),
        ],
        _ => return Err(crate::data_error(format!("no normalizer probes for {}", spec.name)).into()),
    };
    cases
        .iter()
        .map(|(name, input, interpretation)| normalize_probe(tokenizer, name, input, interpretation))
        .collect()
}

pub(crate) fn generate(
    tokenizer: &Tokenizer,
    model: &ModelData,
    spec: &ModelSpec,
) -> AnyResult<Vec<Value>> {
    let mut probes = normalization_probes(tokenizer, spec)?;
    match spec.name {
        "bert-base-uncased" => probes.extend(bert_probes(tokenizer, model)?),
        "t5-base" => probes.extend(t5_probes(tokenizer, model)?),
        _ => return Err(crate::data_error(format!("no probes for {}", spec.name)).into()),
    }
    Ok(probes)
}

pub(crate) fn write_sets(root: &Path, sets: &[(&ModelSpec, Vec<Value>)]) -> AnyResult<()> {
    let mut models = Map::new();
    for (spec, probes) in sets {
        models.insert(
            spec.name.to_owned(),
            json!({
                "family": spec.family,
                "model_path": crate::model_relative_path(spec),
                "model_sha256": spec.sha256,
                "vocab_len": spec.vocab_len,
                "added_len": spec.added_len,
                "probe_count": probes.len(),
                "probes": probes,
            }),
        );
    }
    let document = json!({
        "oracle": crate::ORACLE_NAME,
        "oracle_dependency": "tokenizers =0.23.1, default-features=false, features=[\"onig\"]",
        "dataset": crate::DATASET_NAME,
        "dataset_revision": crate::DATASET_REVISION,
        "generated_utc": crate::GENERATED_UTC,
        "command": crate::COMMAND,
        "models": models,
    });
    write_pretty_json(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("probes.json"),
        &document,
    )?;
    let _ = root;
    Ok(())
}
