use crate::{hex_encode, AddedToken, AnyResult, ModelData};
use serde_json::{json, Value};
use std::fs;
use std::path::Path;
use tokenizers::Tokenizer;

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
        "decode": decode_outcome(tokenizer, ids),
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
        "decode": decode_outcome(tokenizer, ids),
        "interpretation": interpretation,
    })
}

pub(crate) fn generate(tokenizer: &Tokenizer, model: &ModelData, path: &Path) -> AnyResult<()> {
    let mut probes = Vec::new();
    let mut add = |name: &str,
                   input: &str,
                   add_special_tokens: bool,
                   interpretation: &str|
     -> AnyResult<()> {
        probes.push(encode_probe(
            tokenizer,
            name,
            input,
            add_special_tokens,
            interpretation,
        )?);
        Ok(())
    };

    add(
        "special_tokens_surround_text",
        "<|im_start|>hello<|im_end|>",
        false,
        "Special added tokens are isolated and emitted literally around ordinary text.",
    )?;
    add(
        "non_special_alone",
        "<tool_call>",
        false,
        "A non-special added token is recognized even without delimiters around it.",
    )?;
    add(
        "non_special_embedded",
        "x<tool_call>y",
        false,
        "Non-special added-token extraction also occurs inside raw ordinary text.",
    )?;
    add(
        "think_embedded",
        "before <think>reasoning</think> after",
        false,
        "Both think tokens are isolated although special=false in tokenizer.json.",
    )?;
    add(
        "adjacent_tool_pair",
        "<tool_call></tool_call>",
        false,
        "Adjacent added tokens produce adjacent single ids with no synthetic separator.",
    )?;
    add(
        "partial_im_start",
        "<|im_star",
        false,
        "A strict prefix of an added token remains ordinary text.",
    )?;
    add(
        "partial_with_suffix",
        "<|im_start|extra",
        false,
        "A missing closing delimiter prevents a match of the longer spelling.",
    )?;
    add(
        "uppercase_special",
        "<|IM_START|>",
        false,
        "Added-token matching is case-sensitive.",
    )?;
    add(
        "mixed_case_non_special",
        "<Tool_Call>",
        false,
        "Case variants of non-special added tokens are not extracted.",
    )?;
    add(
        "split_boundary_attempt",
        "<|endoftext|> < |im_start|>",
        false,
        "Only the exact first token matches; whitespace inside the second spelling defeats matching.",
    )?;
    add(
        "overlap_attempt",
        "<|im_start|<|im_start|>",
        false,
        "The incomplete first occurrence is scanned as text and the complete later occurrence matches.",
    )?;
    add(
        "adjacent_repeated_special",
        "<|im_start|><|im_start|>",
        false,
        "Repeated adjacent occurrences each produce their own id.",
    )?;
    add(
        "nfc_before_added",
        "e\u{0301}<|im_end|>",
        false,
        "NFC composes the ordinary segment before the added token.",
    )?;
    add(
        "nfc_across_added_right",
        "e<|im_end|>\u{0301}",
        false,
        "A combining mark after an added token does not compose with a letter before it.",
    )?;
    add(
        "nfc_across_added_left",
        "\u{0301}<|im_end|>e",
        false,
        "Ordinary segments on opposite sides of an added token are normalized independently.",
    )?;
    add(
        "nfc_precomposed",
        "\u{00e9}",
        false,
        "Precomposed e-acute is the NFC reference spelling.",
    )?;
    add(
        "nfc_decomposed",
        "e\u{0301}",
        false,
        "Decomposed e plus acute normalizes to the same ids as precomposed e-acute.",
    )?;
    add("empty", "", false, "Empty input produces an empty id sequence.")?;
    add(
        "whitespace_only",
        " \t\r\n  ",
        false,
        "Whitespace alone still follows Split and ByteLevel; it is not treated as empty.",
    )?;
    add(
        "only_added_token",
        "<|vision_pad|>",
        false,
        "An input consisting solely of an added token produces exactly its id.",
    )?;
    add(
        "auto_specials_plain_false",
        "hello",
        false,
        "Baseline for testing post-processor insertion.",
    )?;
    add(
        "auto_specials_plain_true",
        "hello",
        true,
        "ByteLevel post-processing inserts no BOS/EOS or other automatic ids.",
    )?;
    add(
        "auto_specials_added_true",
        "<|im_start|>hello<|im_end|>",
        true,
        "add_special_tokens=true does not add anything beyond tokens already present in raw text.",
    )?;
    add(
        "contraction_ascii",
        "don't 'Re",
        false,
        "ASCII apostrophe contractions use the case-insensitive contraction alternative.",
    )?;
    add(
        "contraction_modifier_apostrophe",
        "don\u{02bc}t \u{02bc}Re",
        false,
        "U+02BC is not an ASCII apostrophe and does not enter the literal contraction alternative.",
    )?;
    add(
        "boundary_space_letter",
        " a",
        false,
        "A single ASCII space prefixes a following letter run in one split.",
    )?;
    add(
        "boundary_space_punctuation",
        " !",
        false,
        "A single ASCII space prefixes a following punctuation run in one split.",
    )?;
    add(
        "boundary_two_spaces_letter",
        "  a",
        false,
        "With two spaces, whitespace splitting leaves only the final space attached to the letter run.",
    )?;
    add(
        "boundary_multiple_spaces_between_words",
        "a   b",
        false,
        "A multi-space run is split so that at most one space joins the next word.",
    )?;
    add(
        "boundary_trailing_spaces",
        "a   ",
        false,
        "Trailing whitespace is retained and ByteLevel encodes every space.",
    )?;
    add(
        "boundary_crlf",
        "a\r\nb",
        false,
        "CRLF is consumed by the newline alternative rather than treated as two unrelated spaces.",
    )?;
    add(
        "boundary_tab_letter",
        "\tword",
        false,
        "A tab can be the optional non-letter prefix of a letter run; only literal space is special in punctuation splitting.",
    )?;

    let added_248058 = model.added_by_id(248058).ok_or_else(|| {
        crate::data_error("added id 248058 is absent from the pinned tokenizer")
    })?;
    probes.push(decode_probe(
        tokenizer,
        "decode_added_248058",
        &[248058],
        "Decoding with skip_special_tokens=false emits the exact added-token content.",
    ));
    probes.push(decode_probe(
        tokenizer,
        "decode_special_248044",
        &[248044],
        "A special added id is included literally when skip_special_tokens=false.",
    ));
    probes.push(decode_probe(
        tokenizer,
        "decode_last_valid_added_248069",
        &[248069],
        "The last added id is valid and decodes literally.",
    ));
    probes.push(decode_probe(
        tokenizer,
        "decode_invalid_248070",
        &[248070],
        "Probe the first id beyond the model's valid range.",
    ));
    probes.push(decode_probe(
        tokenizer,
        "decode_invalid_250000",
        &[250000],
        "Probe a clearly out-of-range id for error versus omission/replacement behavior.",
    ));
    probes.push(decode_probe(
        tokenizer,
        "decode_invalid_amid_valid",
        &[248044, 250000, 248045],
        "Probe whether an invalid id between two valid special ids is rejected or omitted.",
    ));

    let id_80 = model.byte_to_id[0x80];
    let id_c3 = model.byte_to_id[0xc3];
    let id_a9 = model.byte_to_id[0xa9];
    probes.push(decode_probe(
        tokenizer,
        "decode_invalid_utf8_byte_80",
        &[id_80],
        "A single continuation byte tests the String-returning decoder's invalid UTF-8 policy.",
    ));
    probes.push(decode_probe(
        tokenizer,
        "decode_invalid_utf8_lead_c3",
        &[id_c3],
        "An unterminated UTF-8 lead byte tests replacement behavior.",
    ));
    probes.push(decode_probe(
        tokenizer,
        "decode_utf8_across_ids",
        &[id_c3, id_a9],
        "Adjacent token bytes are concatenated before UTF-8 validation, so split code points decode correctly.",
    ));

    let special_content: Vec<&AddedToken> = model
        .added
        .iter()
        .filter(|token| token.special)
        .take(2)
        .collect();
    if special_content.len() == 2 {
        probes.push(decode_probe(
            tokenizer,
            "decode_multiple_specials",
            &[special_content[0].id, special_content[1].id],
            "Multiple special ids decode to adjacent literal token spellings without separators.",
        ));
    }

    let document = json!({
        "oracle": crate::ORACLE_NAME,
        "model_sha256": crate::MODEL_SHA256,
        "decode_skip_special_tokens": false,
        "notes": [
            "All encode probes use the pinned tokenizer.json directly through Tokenizer::from_file.",
            "Invalid UTF-8 encode inputs are not representable because the oracle accepts Rust &str.",
            format!("Added id 248058 is {} (special={}).", added_248058.content, added_248058.special),
        ],
        "probes": probes,
    });
    fs::write(path, serde_json::to_vec_pretty(&document)?)?;
    println!("wrote {} semantics probes to {}", document["probes"].as_array().map_or(0, Vec::len), path.display());
    Ok(())
}
