use crate::{hex_encode, AnyResult, ModelData};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use tokenizers::{
    NormalizedString, Normalizer, OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer,
    Tokenizer,
};

fn decode_outcome(tokenizer: &Tokenizer, ids: &[u32]) -> Value {
    match tokenizer.decode(ids, false) {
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
    name: String,
    input: &str,
    add_special_tokens: bool,
    interpretation: impl Into<String>,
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
        "decode": decode_outcome(tokenizer, ids),
        "interpretation": interpretation.into(),
    }))
}

fn decode_probe(
    tokenizer: &Tokenizer,
    name: String,
    ids: &[u32],
    interpretation: impl Into<String>,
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
        "decode": decode_outcome(tokenizer, ids),
        "interpretation": interpretation.into(),
    })
}

fn pretokenize_probe(
    tokenizer: &Tokenizer,
    name: String,
    input: &str,
    interpretation: impl Into<String>,
) -> AnyResult<Value> {
    let pre_tokenizer = tokenizer
        .get_pre_tokenizer()
        .ok_or_else(|| crate::data_error(format!("probe {name} has no pre-tokenizer")))?;
    let mut pretokenized = PreTokenizedString::from(input);
    pre_tokenizer
        .pre_tokenize(&mut pretokenized)
        .map_err(|error| crate::data_error(format!("pre-tokenize probe {name:?} failed: {error}")))?;
    let splits: Vec<Value> = pretokenized
        .get_splits(OffsetReferential::Original, OffsetType::Byte)
        .into_iter()
        .map(|(text, offsets, _)| {
            json!({"text": text, "text_hex": hex_encode(text.as_bytes()), "offsets": offsets})
        })
        .collect();
    Ok(json!({
        "kind": "pre_tokenize",
        "name": name,
        "input": input,
        "input_hex": hex_encode(input.as_bytes()),
        "splits": splits,
        "interpretation": interpretation.into(),
    }))
}

fn normalizer_probe(
    tokenizer: &Tokenizer,
    name: String,
    input: &str,
    interpretation: impl Into<String>,
) -> AnyResult<Value> {
    let normalizer = tokenizer
        .get_normalizer()
        .ok_or_else(|| crate::data_error(format!("probe {name} has no normalizer")))?;
    let mut normalized = NormalizedString::from(input);
    normalizer
        .normalize(&mut normalized)
        .map_err(|error| crate::data_error(format!("normalizer probe {name:?} failed: {error}")))?;
    Ok(json!({
        "kind": "normalize",
        "name": name,
        "input": input,
        "input_hex": hex_encode(input.as_bytes()),
        "output": normalized.get(),
        "output_hex": hex_encode(normalized.get().as_bytes()),
        "identity": normalized.get() == input,
        "interpretation": interpretation.into(),
    }))
}

pub(crate) fn generate(tokenizer: &Tokenizer, model: &ModelData) -> AnyResult<Value> {
    let name = model.spec.name;
    let mut probes = Vec::new();
    let mut add = |probe_name: &str,
                   input: &str,
                   add_special_tokens: bool,
                   interpretation: &str|
     -> AnyResult<()> {
        probes.push(encode_probe(
            tokenizer,
            format!("{name}/{probe_name}"),
            input,
            add_special_tokens,
            interpretation,
        )?);
        Ok(())
    };

    for &(probe_name, input, interpretation) in &[
        ("empty", "", "Empty input baseline."),
        ("single_ascii_word", "hello", "Single ordinary ASCII word."),
        ("whitespace_runs", "a   b\tc\r\nd  ", "Spaces, tab, CRLF, and trailing spaces must all survive."),
        ("contraction", "don't stop 'Re 'LL", "ASCII contractions and case variants."),
        ("digit_groups", "1234567890", "Digit grouping exposes the effective pre-tokenization grammar."),
        ("punctuation_runs", "hello!!!...??? world", "Adjacent punctuation and an internal space."),
        ("cjk", "中文字 ひらがな カタカナ", "Chinese, hiragana, and katakana."),
        ("mixed_scripts", "English 中文 العربية हिन्दी 한국어", "Mixed-script sentence."),
        ("nfd_e_acute", "e\u{0301}", "Decomposed e plus acute distinguishes an identity normalizer from NFC."),
        ("nfc_e_acute", "\u{00e9}", "Precomposed e-acute comparison."),
        ("combining_inside_word", "a\u{0301}\u{0302}b", "Combining marks expose the letter/mark classes in the grammar."),
        ("mixed_sentence", "hello world, 123! don't stop", "Combined grammar probe with final token offsets."),
    ] {
        add(probe_name, input, false, interpretation)?;
    }
    add(
        "auto_specials_plain_false",
        "hello",
        false,
        "Baseline without template insertion.",
    )?;
    add(
        "auto_specials_plain_true",
        "hello",
        true,
        "Direct delta against auto_specials_plain_false exposes post-processor special-token insertion.",
    )?;
    add(
        "auto_specials_empty_true",
        "",
        true,
        "Tests whether a template inserts tokens even for an empty sequence.",
    )?;

    let mut selected_added = BTreeSet::new();
    if let Some(first) = model.added.first() {
        selected_added.insert(first.id);
    }
    if model.added.len() > 1 {
        selected_added.insert(model.added[1].id);
    }
    if let Some(last) = model.added.last() {
        selected_added.insert(last.id);
    }
    if name == "llama-3" {
        selected_added.insert(128002);
    }
    if name == "deepseek-v4" {
        selected_added.insert(128000);
        if let Some(token) = model.added.iter().find(|token| !token.special) {
            selected_added.insert(token.id);
        }
        if let Some(token) = model.added.iter().find(|token| token.normalized) {
            selected_added.insert(token.id);
        }
    }
    for id in selected_added {
        let token = model
            .added_by_id(id)
            .ok_or_else(|| crate::data_error(format!("{name}: selected added id {id} is absent")))?;
        add(
            &format!("added_{id}_alone"),
            &token.content,
            false,
            "Exact added-token spelling alone.",
        )?;
        add(
            &format!("added_{id}_embedded"),
            &format!("x{}y", token.content),
            false,
            "Added-token extraction between ASCII letters without delimiters.",
        )?;
        add(
            &format!("added_{id}_adjacent"),
            &token.content.repeat(2),
            false,
            "Two adjacent exact occurrences produce two added ids.",
        )?;
        let last = token.content.char_indices().last().expect("added tokens are nonempty");
        add(
            &format!("added_{id}_partial"),
            &token.content[..last.0],
            false,
            "Strict prefix with the final character removed remains ordinary text.",
        )?;
        add(
            &format!("added_{id}_case_variant"),
            &token.content.to_uppercase(),
            false,
            "ASCII-uppercased spelling tests case-sensitive extraction.",
        )?;
    }
    if name == "llama-3" {
        add(
            "literal_bos_false",
            "<|begin_of_text|>hello",
            false,
            "A literal BOS spelling is recognized from input even when post-processing specials are disabled.",
        )?;
        add(
            "literal_bos_true",
            "<|begin_of_text|>hello",
            true,
            "Compare with literal_bos_false to see whether TemplateProcessing adds another BOS.",
        )?;
    }

    let ordinary_pre_probes: &[(&str, &str, &str)] = match name {
        "gpt2" => &[
            ("pre_mixed_sentence", "hello world, 123! don't stop", "Direct pre-tokenizer output settles whether absent Split means pass-through; the serialized ByteLevel default use_regex=true is observable here."),
            ("pre_digit_run", "1234567890", "ByteLevel's built-in \\p{N}+ alternative is not bounded to three digits."),
            ("pre_uppercase_contraction", "DON'T 'RE", "ByteLevel's built-in contraction alternatives have no case-insensitive group."),
        ],
        "llama-3" => &[
            ("pre_digit_run", "1234567890", "The explicit first Split isolates \\p{N}{1,3} groups before ByteLevel with use_regex=false."),
            ("pre_contraction_case", "don't don'T", "At the apostrophe, the case-insensitive first alternative accepts both 't and 'T before punctuation alternatives."),
            ("pre_letter_mark", "a\u{0301}\u{0302}b", "The explicit Split's letter alternative excludes marks."),
            ("pre_whitespace", "a   b\r\nc", "Explicit Split boundaries before ByteLevel conversion."),
        ],
        "deepseek-v4" => &[
            ("pre_digit_run", "1234567890", "The first of three sequential Split stages isolates 1-to-3 digit groups."),
            ("pre_contraction_case", "don't 'Re", "There is no contraction alternative; the third Split handles the apostrophe through its punctuation alternative."),
            ("pre_all_split_stages", "中文abcひらがな123カタカナ!hello", "Direct output exposes composition of digit, CJK, and general splits followed by ByteLevel."),
            ("pre_cjk_boundaries", "\u{4dff}\u{4e00}\u{9fa5}\u{9fa6}\u{303f}\u{3040}\u{309f}\u{30a0}\u{30ff}\u{3100}", "Characters immediately outside and inside the second Split's ranges."),
            ("pre_punct_ascii_word", "!hello ?World !é", "The third Split's first alternative consumes one listed ASCII punctuation mark followed by ASCII letters only."),
            ("pre_letter_mark", "a\u{0301}\u{0302}b", "The third Split includes both letters and marks."),
        ],
        _ => &[],
    };
    for &(probe_name, input, interpretation) in ordinary_pre_probes {
        probes.push(pretokenize_probe(
            tokenizer,
            format!("{name}/{probe_name}"),
            input,
            interpretation,
        )?);
    }
    if name == "deepseek-v4" {
        probes.push(normalizer_probe(
            tokenizer,
            "deepseek-v4/normalizer_nfd_identity".to_owned(),
            "e\u{0301}\u{00e9}\u{1100}\u{1161}",
            "The configured empty normalizer Sequence must return every spelling byte-for-byte unchanged.",
        )?);
        probes.push(normalizer_probe(
            tokenizer,
            "deepseek-v4/normalizer_controls_identity".to_owned(),
            "a\0\r\n\u{0301}\u{200d}",
            "The empty Sequence also leaves NUL, controls, combining marks, and ZWJ unchanged.",
        )?);
    }

    let first_added = model.added.first().expect("each fixture has added tokens");
    let last_added = model.added.last().expect("each fixture has added tokens");
    probes.push(decode_probe(
        tokenizer,
        format!("{name}/decode_first_added"),
        &[first_added.id],
        "Added id decodes literally with skip_special_tokens=false.",
    ));
    probes.push(decode_probe(
        tokenizer,
        format!("{name}/decode_last_added"),
        &[last_added.id],
        "Last added id decodes literally with skip_special_tokens=false.",
    ));
    let invalid = model.max_valid_id + 1;
    probes.push(decode_probe(
        tokenizer,
        format!("{name}/decode_first_invalid"),
        &[invalid],
        "First id beyond the dense union of vocabulary and added ids.",
    ));
    probes.push(decode_probe(
        tokenizer,
        format!("{name}/decode_invalid_amid_valid"),
        &[first_added.id, invalid, last_added.id],
        "Tests whether the oracle rejects, replaces, or omits an invalid id between valid ids.",
    ));
    let id_80 = model.byte_to_id[0x80];
    let id_c3 = model.byte_to_id[0xc3];
    let id_a9 = model.byte_to_id[0xa9];
    probes.push(decode_probe(
        tokenizer,
        format!("{name}/decode_lone_continuation_80"),
        &[id_80],
        "Raw byte 0x80 probes lossy UTF-8 conversion.",
    ));
    probes.push(decode_probe(
        tokenizer,
        format!("{name}/decode_unterminated_lead_c3"),
        &[id_c3],
        "Raw byte 0xc3 probes lossy UTF-8 conversion.",
    ));
    probes.push(decode_probe(
        tokenizer,
        format!("{name}/decode_utf8_across_ids"),
        &[id_c3, id_a9],
        "Bytes from adjacent ids are concatenated before UTF-8 validation.",
    ));
    if name == "deepseek-v4" {
        probes.push(decode_probe(
            tokenizer,
            "deepseek-v4/decode_base_vocab_3".to_owned(),
            &[3],
            "Id 3 is ordinary vocabulary immediately above the three overlapping added/vocab ids.",
        ));
        probes.push(decode_probe(
            tokenizer,
            "deepseek-v4/decode_overlap_0".to_owned(),
            &[0],
            "Id 0 is both vocabulary and an added token with identical content.",
        ));
    }

    let added_ids = model.added.iter().map(|token| token.id);
    let overlap: Vec<u32> = model
        .added
        .iter()
        .filter(|token| (token.id as usize) < model.vocab.len())
        .map(|token| token.id)
        .collect();
    let overlap_details: Vec<Value> = overlap
        .iter()
        .map(|&id| {
            let added = model.added_by_id(id).expect("overlap came from added list");
            json!({
                "id": id,
                "vocab_string": model.vocab[id as usize],
                "added_content": added.content,
                "contents_identical": model.vocab[id as usize] == added.content,
            })
        })
        .collect();
    let union_ids = (0..model.vocab.len() as u32).chain(added_ids);
    let inventory = json!({
        "vocab_entries": model.spec.vocab_len,
        "vocab_id_ranges": ModelData::id_ranges(0..model.vocab.len() as u32),
        "merge_entries": model.spec.merge_len,
        "added_entries": model.added.len(),
        "added_id_ranges": ModelData::id_ranges(model.added.iter().map(|token| token.id)),
        "union_id_ranges": ModelData::id_ranges(union_ids),
        "max_valid_id": model.max_valid_id,
        "special_added_count": model.added.iter().filter(|token| token.special).count(),
        "non_special_added_count": model.added.iter().filter(|token| !token.special).count(),
        "normalized_true_count": model.added.iter().filter(|token| token.normalized).count(),
        "normalized_false_count": model.added.iter().filter(|token| !token.normalized).count(),
        "lstrip_true_count": model.added.iter().filter(|token| token.lstrip).count(),
        "rstrip_true_count": model.added.iter().filter(|token| token.rstrip).count(),
        "single_word_true_count": model.added.iter().filter(|token| token.single_word).count(),
        "vocab_added_overlap": overlap_details,
        "byte_fallback": model.byte_fallback,
        "unk_token": model.unk_token,
        "fuse_unk": model.fuse_unk,
        "ignore_merges": model.ignore_merges,
        "all_256_byte_symbols_present": true,
    });
    Ok(json!({
        "name": name,
        "model_sha256": model.spec.sha256,
        "pipeline": model.pipeline,
        "inventory": inventory,
        "probe_count": probes.len(),
        "probes": probes,
    }))
}
