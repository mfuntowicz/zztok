use crate::{hex_encode, vocab_token_bytes, AnyResult, ModelData, ADDED_TOKEN_COUNT};
use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use tokenizers::{
    Model, NormalizedString, Normalizer, OffsetReferential, OffsetType, PreTokenizedString,
    PreTokenizer, Tokenizer,
};

const MODEL_SOURCE: &str = "Qwen/Qwen3.5-4B";
const DATASET_REVISION: &str = crate::MODEL_SNAPSHOT;
const COMMAND: &str = "cd oracle/fixtures-rs && cargo run --release --locked -- --edge-probes";
const MERGE_RULES: usize = 247_587;

#[derive(Clone, Copy, Debug, Default, Serialize)]
struct Counts {
    records: u64,
    empty_inputs: u64,
    tokens: u64,
    input_bytes: u64,
    decoded_bytes: u64,
}

struct CategoryWriter<'a> {
    name: &'a str,
    directory: &'a Path,
    generated_utc: &'a str,
    writer: BufWriter<File>,
    counts: Counts,
    notes: Vec<String>,
}

impl<'a> CategoryWriter<'a> {
    fn new(
        directory: &'a Path,
        name: &'a str,
        generated_utc: &'a str,
        notes: &[&str],
    ) -> AnyResult<Self> {
        fs::create_dir_all(directory)?;
        Ok(Self {
            name,
            directory,
            generated_utc,
            writer: BufWriter::new(File::create(directory.join(format!("{name}.jsonl")))?),
            counts: Counts::default(),
            notes: notes.iter().map(|note| (*note).to_owned()).collect(),
        })
    }

    fn write_fields(
        &mut self,
        input_hex: &str,
        ids: &[u32],
        decoded_hex: &str,
        note: String,
    ) -> AnyResult<()> {
        let record = json!({
            "input_hex": input_hex,
            "ids": ids,
            "decoded_hex": decoded_hex,
            "note": note,
        });
        serde_json::to_writer(&mut self.writer, &record)?;
        self.writer.write_all(b"\n")?;
        self.counts.records += 1;
        self.counts.tokens += ids.len() as u64;
        self.counts.input_bytes += input_hex.len() as u64 / 2;
        self.counts.decoded_bytes += decoded_hex.len() as u64 / 2;
        if input_hex.is_empty() {
            self.counts.empty_inputs += 1;
        }
        Ok(())
    }

    fn write_encode_probe(&mut self, probe: &Value) -> AnyResult<()> {
        let input_hex = probe["input_hex"]
            .as_str()
            .ok_or_else(|| crate::data_error("encode probe lacks input_hex"))?;
        let decoded_hex = probe["decode"]["hex"]
            .as_str()
            .ok_or_else(|| crate::data_error("encode probe lacks decoded bytes"))?;
        let ids: Vec<u32> = serde_json::from_value(probe["ids"].clone())?;
        let name = probe["name"].as_str().unwrap_or("unnamed");
        self.write_fields(input_hex, &ids, decoded_hex, format!("probe={name}"))
    }

    fn finish(mut self) -> AnyResult<(String, Counts)> {
        self.writer.flush()?;
        let manifest = json!({
            "oracle": crate::ORACLE_NAME,
            "model_sha256": crate::MODEL_SHA256,
            "dataset": MODEL_SOURCE,
            "dataset_revision": DATASET_REVISION,
            "command": COMMAND,
            "generated_utc": self.generated_utc,
            "counts": self.counts,
            "notes": self.notes,
        });
        write_pretty_json(
            &self.directory.join(format!("{}.manifest.json", self.name)),
            &manifest,
        )?;
        println!(
            "golden-edges/{}: records={} tokens={}",
            self.name, self.counts.records, self.counts.tokens
        );
        Ok((self.name.to_owned(), self.counts))
    }
}

fn write_pretty_json(path: &Path, value: &Value) -> AnyResult<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    serde_json::to_writer_pretty(&mut writer, value)?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}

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

fn encoding_value(
    tokenizer: &Tokenizer,
    input: &str,
    add_special_tokens: bool,
) -> AnyResult<Value> {
    let encoding = tokenizer.encode(input, add_special_tokens).map_err(|error| {
        crate::data_error(format!("edge encode of {input:?} failed: {error}"))
    })?;
    let ids = encoding.get_ids();
    Ok(json!({
        "ids": ids,
        "decode": decode_outcome(tokenizer, ids, false),
        "token_strings": encoding.get_tokens(),
        "offsets": encoding.get_offsets(),
    }))
}

fn pretokenize_slice(tokenizer: &Tokenizer, input: &str, base: usize) -> AnyResult<Value> {
    let mut normalized = NormalizedString::from(input);
    if let Some(normalizer) = tokenizer.get_normalizer() {
        normalizer.normalize(&mut normalized).map_err(|error| {
            crate::data_error(format!("normalizer probe of {input:?} failed: {error}"))
        })?;
    }
    let normalized_text = normalized.get().to_owned();
    let mut pretokenized = PreTokenizedString::from(normalized);
    let pre_tokenizer = tokenizer
        .get_pre_tokenizer()
        .ok_or_else(|| crate::data_error("qwen35-4b has no pre-tokenizer"))?;
    pre_tokenizer
        .pre_tokenize(&mut pretokenized)
        .map_err(|error| crate::data_error(format!("pre-tokenizer probe of {input:?} failed: {error}")))?;

    let original = pretokenized.get_splits(OffsetReferential::Original, OffsetType::Byte);
    let normalized_offsets =
        pretokenized.get_splits(OffsetReferential::Normalized, OffsetType::Byte);
    let splits: Vec<Value> = original
        .into_iter()
        .enumerate()
        .map(|(index, (text, offsets, _))| {
            json!({
                "byte_level_text": text,
                "byte_level_text_hex": hex_encode(text.as_bytes()),
                "original_offsets": [base + offsets.0, base + offsets.1],
                "normalized_offsets_in_gap": normalized_offsets[index].1,
            })
        })
        .collect();
    Ok(json!({
        "normalized": normalized_text,
        "normalized_hex": hex_encode(normalized_text.as_bytes()),
        "splits": splits,
    }))
}

fn scanner_probe(
    tokenizer: &Tokenizer,
    category: &str,
    name: &str,
    input: &str,
    interpretation: &str,
) -> AnyResult<Value> {
    let encoded = encoding_value(tokenizer, input, false)?;
    let pre_tokenization = pretokenize_slice(tokenizer, input, 0)?;
    Ok(json!({
        "kind": "encode_and_pre_tokenize",
        "category": category,
        "name": name,
        "input": input,
        "input_hex": hex_encode(input.as_bytes()),
        "add_special_tokens": false,
        "ids": encoded["ids"],
        "decode": encoded["decode"],
        "token_strings": encoded["token_strings"],
        "offsets": encoded["offsets"],
        "pre_tokenization": pre_tokenization,
        "interpretation": interpretation,
    }))
}

#[derive(Debug)]
struct RawSegment<'a> {
    start: usize,
    end: usize,
    added: Option<&'a crate::AddedToken>,
}

fn raw_segments<'a>(input: &str, model: &'a ModelData) -> Vec<RawSegment<'a>> {
    let mut segments = Vec::new();
    let mut cursor = 0;
    while cursor < input.len() {
        let mut next: Option<(usize, &crate::AddedToken)> = None;
        for token in &model.added {
            if let Some(relative) = input[cursor..].find(&token.content) {
                let start = cursor + relative;
                let replace = match next {
                    None => true,
                    Some((best_start, best)) => {
                        start < best_start
                            || (start == best_start && token.content.len() > best.content.len())
                    }
                };
                if replace {
                    next = Some((start, token));
                }
            }
        }
        let Some((start, token)) = next else {
            segments.push(RawSegment {
                start: cursor,
                end: input.len(),
                added: None,
            });
            break;
        };
        if cursor < start {
            segments.push(RawSegment {
                start: cursor,
                end: start,
                added: None,
            });
        }
        let end = start + token.content.len();
        segments.push(RawSegment {
            start,
            end,
            added: Some(token),
        });
        cursor = end;
    }
    if input.is_empty() {
        segments.push(RawSegment {
            start: 0,
            end: 0,
            added: None,
        });
    }
    segments
}

fn gap_probe(
    tokenizer: &Tokenizer,
    model: &ModelData,
    name: &str,
    input: &str,
    interpretation: &str,
) -> AnyResult<Value> {
    let encoded = encoding_value(tokenizer, input, false)?;
    let encoding_ids: Vec<u32> = serde_json::from_value(encoded["ids"].clone())?;
    let encoding_offsets: Vec<(usize, usize)> = serde_json::from_value(encoded["offsets"].clone())?;
    let mut segments = Vec::new();
    for segment in raw_segments(input, model) {
        if let Some(token) = segment.added {
            let matched = encoding_ids
                .iter()
                .zip(&encoding_offsets)
                .any(|(id, offsets)| {
                    *id == token.id && *offsets == (segment.start, segment.end)
                });
            if !matched {
                return Err(crate::data_error(format!(
                    "gap probe {name:?}: added id {} was not observed at ({}, {})",
                    token.id, segment.start, segment.end
                ))
                .into());
            }
            segments.push(json!({
                "kind": "added",
                "id": token.id,
                "text": token.content,
                "original_offsets": [segment.start, segment.end],
            }));
        } else {
            let gap = &input[segment.start..segment.end];
            let mut projected = pretokenize_slice(tokenizer, gap, segment.start)?;
            projected["kind"] = json!("ordinary_gap");
            projected["input"] = json!(gap);
            projected["input_hex"] = json!(hex_encode(gap.as_bytes()));
            projected["original_offsets"] = json!([segment.start, segment.end]);
            segments.push(projected);
        }
    }
    Ok(json!({
        "kind": "encode_and_gap_pre_tokenize",
        "category": "normalization_gaps",
        "name": name,
        "input": input,
        "input_hex": hex_encode(input.as_bytes()),
        "add_special_tokens": false,
        "ids": encoded["ids"],
        "decode": encoded["decode"],
        "token_strings": encoded["token_strings"],
        "offsets": encoded["offsets"],
        "gap_projection_method": "The pinned added-token spellings partition the raw input. Each ordinary gap is independently passed through the oracle Normalizer and Sequence(Split, ByteLevel); the final encoding offsets verify every projected added-token span.",
        "segments": segments,
        "interpretation": interpretation,
    }))
}

fn raw_chunk_id(model: &ModelData, bytes: &[u8]) -> AnyResult<u32> {
    let glyph: String = bytes.iter().map(|byte| crate::byte_to_char(*byte)).collect();
    model
        .vocab
        .iter()
        .position(|token| token == &glyph)
        .map(|id| id as u32)
        .ok_or_else(|| {
            crate::data_error(format!(
                "no base vocabulary entry for raw byte chunk {}",
                hex_encode(bytes)
            ))
            .into()
        })
}

fn decode_probe(
    tokenizer: &Tokenizer,
    model: &ModelData,
    name: &str,
    ids: &[u32],
    skip_special_tokens: bool,
    interpretation: &str,
) -> Value {
    let token_strings: Vec<Option<String>> = ids
        .iter()
        .map(|id| {
            if let Some(added) = model.added_by_id(*id) {
                Some(added.content.clone())
            } else {
                model.vocab.get(*id as usize).cloned()
            }
        })
        .collect();
    let raw_chunks: Vec<Option<String>> = ids
        .iter()
        .map(|id| {
            if let Some(added) = model.added_by_id(*id) {
                Some(hex_encode(added.content.as_bytes()))
            } else {
                model
                    .vocab
                    .get(*id as usize)
                    .and_then(|token| vocab_token_bytes(token))
                    .map(|bytes| hex_encode(&bytes))
            }
        })
        .collect();
    let raw_hex = if raw_chunks.iter().all(Option::is_some) {
        Some(raw_chunks.iter().flatten().cloned().collect::<String>())
    } else {
        None
    };
    json!({
        "kind": "decode",
        "category": "decode_lossy",
        "name": name,
        "input": null,
        "input_hex": null,
        "ids": ids,
        "token_strings": token_strings,
        "offsets": null,
        "raw_vocab_bytes_hex_per_id": raw_chunks,
        "raw_vocab_bytes_hex": raw_hex,
        "skip_special_tokens": skip_special_tokens,
        "decode": decode_outcome(tokenizer, ids, skip_special_tokens),
        "interpretation": interpretation,
        "offset_note": "Tokenizer::decode returns a String and exposes no token offsets; token strings are recovered from the pinned base/added vocabularies.",
    })
}

fn repeated_bytes(pattern: &str, byte_len: usize) -> String {
    pattern
        .as_bytes()
        .iter()
        .cycle()
        .take(byte_len)
        .map(|byte| char::from(*byte))
        .collect()
}

fn file_sha256(path: &Path) -> AnyResult<String> {
    Ok(hex_encode(&Sha256::digest(fs::read(path)?)))
}

fn tree_size(directory: &Path) -> AnyResult<u64> {
    let mut size = 0;
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        if entry.file_type()?.is_file() {
            size += entry.metadata()?.len();
        }
    }
    Ok(size)
}

#[allow(clippy::too_many_lines)]
pub(crate) fn generate(
    root: &Path,
    tokenizer: &Tokenizer,
    model: &ModelData,
    timestamp: &str,
) -> AnyResult<()> {
    if model.added.len() != ADDED_TOKEN_COUNT {
        return Err(crate::data_error("unexpected added-token count").into());
    }
    let golden_directory = root.join("tests/fixtures/golden-edges");
    fs::create_dir_all(&golden_directory)?;
    let mut probes = Vec::new();
    let mut scanner = CategoryWriter::new(
        &golden_directory,
        "scanner",
        timestamp,
        &[
            "Every vector is end-to-end Tokenizer::encode with add_special_tokens=false. edge_probes.json additionally records Normalizer + Sequence(Split, ByteLevel) spans with original byte offsets.",
            "The pre-tokenizer spans are direct oracle API results, not boundaries inferred from final ids.",
        ],
    )?;
    let mut bpe = CategoryWriter::new(
        &golden_directory,
        "bpe_selection",
        timestamp,
        &[
            "Repetitive inputs have exact byte lengths immediately below, at, and above 16, 32, and 64.",
            "These are end-to-end vectors; final ids, token strings, and byte offsets are all in edge_probes.json.",
        ],
    )?;
    let mut normalization = CategoryWriter::new(
        &golden_directory,
        "normalization",
        timestamp,
        &[
            "Every vector is end-to-end Tokenizer::encode with add_special_tokens=false. Normalized text and direct pre-tokenizer spans are in edge_probes.json.",
            "The long combining-mark case contains 64 marks (32 ordered pairs), exceeding a 30-mark cap without inserting CGJ.",
        ],
    )?;
    let mut gaps = CategoryWriter::new(
        &golden_directory,
        "normalization_gaps",
        timestamp,
        &[
            "Each ordinary gap is independently normalized and pre-tokenized through the oracle API; edge_probes.json records every gap segment and original offset.",
            "Gap projections are driven by the pinned added-token spellings and checked against final encoding ids and offsets.",
        ],
    )?;

    let add_scanner = |category: &str,
                           name: &str,
                           input: &str,
                           interpretation: &str,
                           probes: &mut Vec<Value>,
                           writer: &mut CategoryWriter|
     -> AnyResult<()> {
        let probe = scanner_probe(tokenizer, category, name, input, interpretation)?;
        writer.write_encode_probe(&probe)?;
        probes.push(probe);
        Ok(())
    };

    let character_probes = [
        ("nbsp", "a\u{00a0}b", "NBSP is Unicode White_Space and is not a letter prefix in the same way as an ordinary ASCII letter boundary."),
        ("next_line", "a\u{0085}b", "NEXT LINE U+0085 must be recognized by Oniguruma whitespace matching."),
        ("line_separator", "a\u{2028}b", "LINE SEPARATOR is whitespace but is not literal CR or LF."),
        ("paragraph_separator", "a\u{2029}b", "PARAGRAPH SEPARATOR is whitespace but is not literal CR or LF."),
        ("zero_width_space", "a\u{200b}b", "ZERO WIDTH SPACE is not White_Space."),
        ("bom", "a\u{feff}b", "BOM/ZWNBSP is not White_Space."),
        ("file_separator", "a\u{001c}b", "FILE SEPARATOR distinguishes Python isspace from Oniguruma whitespace."),
        ("roman_numeral_nl", "a\u{2167}b", "Roman numeral VIII has general category Nl and must match one-number alternative."),
        ("superscript_no", "a\u{00b2}b", "Superscript two has general category No and must match one-number alternative."),
        ("combining_overlay", "a\u{0338}b", "Combining overlay is a mark and joins the letter/mark run when NFC leaves it there."),
        ("supplementary_cjk", "a\u{20000}b", "A supplementary-plane CJK letter exercises scalar rather than byte classification."),
        ("unicode16_letter_control", "a\u{1c88}b", "U+1C88 is a Unicode 16 letter control for the new-scalar probes."),
        ("unicode16_cyrillic_tje_control", "a\u{1c89}b", "U+1C89 is already a letter in Unicode 16; it is a control, not a Unicode 17 addition."),
        ("unicode16_kirat_sign_control", "a\u{16d40}b", "U+16D40 is already a modifier letter in Unicode 16 and controls for supplementary-plane classification."),
        ("unicode17_arabic_noon", "a\u{088f}b", "U+088F ARABIC LETTER NOON WITH RING ABOVE was assigned as Lo in Unicode 17 and is absent from Unicode 16."),
        ("unicode17_combining_double_caron", "a\u{1acf}b", "U+1ACF COMBINING DOUBLE CARON was assigned as Mn/CCC=230 in Unicode 17 and is absent from Unicode 16."),
        ("unicode17_pharyngeal", "a\u{a7ce}b", "U+A7CE was assigned as Lu in Unicode 17 and is absent from Unicode 16, testing the scanner's independent Unicode version."),
        ("unicode17_sidetic_letter", "a\u{10940}b", "U+10940 SIDETIC LETTER N01 was assigned as Lo in Unicode 17 and tests a supplementary-plane new letter."),
    ];
    for (name, input, interpretation) in character_probes {
        add_scanner("scanner", name, input, interpretation, &mut probes, &mut scanner)?;
    }

    let contraction_probes = [
        ("contraction_long_s", "'\u{017f}a", "Tests whether Unicode simple case folding lets long s satisfy the case-insensitive literal 's alternative."),
        ("contraction_re_remainder", "'REmainder", "The case-insensitive 're prefix may match without a word boundary, leaving mainder as another split."),
        ("contraction_ve_remainder", "'VeX", "The case-insensitive 've prefix may match before the final capital X."),
        ("contraction_after_exclamation", "!'s", "Earlier greedy punctuation matching can consume the apostrophe before the contraction alternative gets a chance."),
        ("contraction_curly_apostrophe", "\u{2019}st", "U+2019 is punctuation, not the ASCII contraction delimiter."),
        ("contraction_modifier_apostrophe", "\u{02bc}st", "U+02BC is a modifier letter, not the ASCII contraction delimiter or whitespace."),
        ("contraction_ascii_control", "'s", "ASCII contraction control for the case-folding probes."),
    ];
    for (name, input, interpretation) in contraction_probes {
        add_scanner("scanner", name, input, interpretation, &mut probes, &mut scanner)?;
    }

    let whitespace_probes = [
        ("whitespace_tab_nbsp", "a\t\u{00a0}b", "Mixed tab and NBSP before b exposes optional-prefix and whitespace-run decisions."),
        ("whitespace_two_spaces_digit", "a  1", "A digit has no optional-space prefix alternative; trailing-whitespace lookahead cannot consume the whole run."),
        ("whitespace_mixed_newline", "a \r\t\n  b", "The newline alternative may consume through the last eligible newline while leaving following whitespace."),
        ("whitespace_crlf_crlf_trailing", "a\r\n\r\n   ", "Two CRLF pairs and trailing spaces exercise newline greediness and final-whitespace lookahead."),
        ("whitespace_space_newline_space", " \n ", "Leading and trailing single spaces surround one newline."),
        ("whitespace_run_minus_last_scalar", "a  \u{00a0}b", "The run-minus-last decision must leave one whole NBSP scalar, not one UTF-8 byte."),
        ("whitespace_run_minus_last_nel", "a  \u{0085}b", "A two-byte NEXT LINE scalar is another scalar-boundary test for run-minus-last behavior."),
        ("whitespace_ascii_reference", "a   b", "ASCII reference for multi-space splitting before an ordinary letter."),
        ("whitespace_empty", "", "Empty scanner input produces no splits and no ids."),
    ];
    for (name, input, interpretation) in whitespace_probes {
        add_scanner("scanner", name, input, interpretation, &mut probes, &mut scanner)?;
    }
    let whitespace_membership_probes = [
        ("membership_nbsp_trailing", "\u{00a0} ", "NBSP followed by ASCII space distinguishes a single trailing-whitespace split from two non-whitespace/space splits."),
        ("membership_next_line_trailing", "\u{0085} ", "NEXT LINE followed by space directly tests membership in the regex whitespace class."),
        ("membership_line_separator_trailing", "\u{2028} ", "LINE SEPARATOR followed by space directly tests whitespace-class membership without relying on ids."),
        ("membership_paragraph_separator_trailing", "\u{2029} ", "PARAGRAPH SEPARATOR followed by space directly tests whitespace-class membership."),
        ("membership_zero_width_space_trailing", "\u{200b} ", "ZERO WIDTH SPACE followed by space must split separately if it is not regex whitespace."),
        ("membership_bom_trailing", "\u{feff} ", "BOM/ZWNBSP followed by space must split separately if it is not regex whitespace."),
        ("membership_file_separator_trailing", "\u{001c} ", "FILE SEPARATOR followed by space distinguishes Python isspace from the oracle regex class."),
    ];
    for (name, input, interpretation) in whitespace_membership_probes {
        add_scanner("scanner", name, input, interpretation, &mut probes, &mut scanner)?;
    }

    for pattern in ["a", "!", "ab"] {
        for power in [16usize, 32, 64] {
            for byte_len in [power - 1, power, power + 1] {
                let name = format!("repeat_{}_{}", pattern, byte_len);
                let input = repeated_bytes(pattern, byte_len);
                let interpretation = format!(
                    "Exact {byte_len}-byte repetitive input tests minimum-rank selection, overlap, and leftmost tie behavior around power-of-two sizes."
                );
                add_scanner("bpe_selection", &name, &input, &interpretation, &mut probes, &mut bpe)?;
            }
        }
    }
    for (name, input, interpretation) in [
        ("bpe_rank_zero_two_spaces", "  ", "The model's rank-zero merge is Ġ + Ġ; two ASCII spaces become its merged token."),
        ("bpe_rank_one_four_spaces", "    ", "Four spaces exercise the next overlapping repeated-space merge."),
        ("id_zero_exclamation", "!", "Vocabulary id zero is a valid emitted id and must not be treated as an empty sentinel."),
        ("raw_nul", "\0", "Raw byte zero is valid UTF-8 input and has a byte-symbol id unrelated to numeric id zero."),
        ("raw_nul_pair", "\0\0", "Adjacent raw NUL bytes test zero-byte handling through BPE."),
        ("raw_nul_around_id_zero", "\0!\0", "NUL and id-zero exclamation coexist without sentinel collisions."),
    ] {
        add_scanner("bpe_selection", name, input, interpretation, &mut probes, &mut bpe)?;
    }

    let normalization_probes = [
        ("nfc_hangul_lv", "\u{1100}\u{1161}", "Neither Jamo has a decomposition and both have CCC zero, but NFC must compose them to U+AC00."),
        ("nfc_hangul_lvt", "\u{1100}\u{1161}\u{11a8}", "Algorithmic Hangul L+V+T composition must produce U+AC01."),
        ("nfc_bengali_class_zero", "\u{09c7}\u{09be}", "Bengali U+09C7 U+09BE is a class-zero composition to U+09CB."),
        ("nfc_successive_composition", "A\u{030a}\u{0301}", "A + ring + acute must compose all the way to U+01FA; the first success must not block the next."),
        ("nfc_equal_ccc_blocking", "A\u{0305}\u{0301}", "Equal-CCC marks preserve order and the overlay blocks A+acute composition."),
        ("nfc_full_composition_exclusion", "\u{0958}", "U+0958 is a full composition exclusion and normalizes to U+0915 U+093C."),
        ("nfc_exclusion_output_expansion", "\u{0344}", "U+0344 expands from two UTF-8 bytes to U+0308 U+0301 (four bytes)."),
        ("nfc_initial_nonstarter_order", "\u{0301}\u{0323}x", "Initial nonstarters are canonically ordered to U+0323 U+0301 before x."),
        ("nfc_cgj_blocking", "e\u{034f}\u{0301}", "CGJ has CCC zero and blocks e+acute composition without being removed."),
        ("nfc_hangul_lv_plus_t", "\u{ac00}\u{11a8}", "Algorithmic Hangul LV+T composition produces U+AC01."),
        ("nfc_recursive_angstrom", "\u{212b}", "ANGSTROM SIGN recursively canonically decomposes and recomposes to U+00C5."),
        ("nfc_equal_ccc_stability", "x\u{0305}\u{0301}", "Equal combining classes must retain source order stably."),
    ];
    for (name, input, interpretation) in normalization_probes {
        add_scanner("normalization", name, input, interpretation, &mut probes, &mut normalization)?;
    }
    let long_marks = format!("e{}", "\u{0315}\u{0300}".repeat(32));
    add_scanner(
        "normalization",
        "nfc_64_marks_no_cap_no_cgj",
        &long_marks,
        "Thirty-two U+0315/U+0300 pairs exercise stable canonical ordering beyond 30 marks; no CGJ may be inserted.",
        &mut probes,
        &mut normalization,
    )?;

    let gap_inputs = [
        ("gap_acute_after_added", "e<|im_end|>\u{0301}", "The final acute must not compose with e across the added token."),
        ("gap_compose_before_added", "e\u{0301}<|im_end|>", "The ordinary left gap composes to e-acute before the added token."),
        ("gap_reorder_initial_marks", "<|im_end|>\u{0301}\u{0323}x", "A fresh right gap orders its initial nonstarters without involving the added token."),
        ("gap_hangul_no_cross", "\u{1100}<|im_end|>\u{1161}", "L and V Jamo on opposite sides of an added token must not compose."),
        ("gap_overlay_after_added", "<|im_end|>\u{0338}", "The literal final > of the added token must not compose with the following overlay."),
        ("gap_adjacent_added_empty_gap", "<|im_end|><|im_end|>", "Adjacent added tokens have an empty ordinary gap that emits nothing."),
        ("gap_end_trailing_spaces", "a   <|im_end|>b", "End-of-gap is end-of-input for splitting: all three spaces before the added token are trailing whitespace."),
    ];
    for (name, input, interpretation) in gap_inputs {
        let probe = gap_probe(tokenizer, model, name, input, interpretation)?;
        gaps.write_encode_probe(&probe)?;
        probes.push(probe);
    }
    for (name, input, interpretation) in [
        ("ordinary_overlay_composes", ">\u{0338}", "Ordinary > plus overlay composes to NOT-GREATER-THAN U+226F, providing the control for the added-token overlay gap."),
        ("ordinary_spaces_before_angle", "a   <b", "This ordinary-text control contrasts raw angle-bracket splitting with end-of-added-gap trailing whitespace."),
    ] {
        let probe = gap_probe(tokenizer, model, name, input, interpretation)?;
        gaps.write_encode_probe(&probe)?;
        probes.push(probe);
    }

    let euro_split = [raw_chunk_id(model, &[0xe2])?, raw_chunk_id(model, &[0x82, 0xac])?];
    let truncated_one = [raw_chunk_id(model, &[0xe2, 0x82])?];
    let truncated_two = [raw_chunk_id(model, &[0xe2])?, raw_chunk_id(model, &[0x82])?];
    let malformed = [
        raw_chunk_id(model, &[0xe2])?,
        raw_chunk_id(model, &[0x28])?,
        raw_chunk_id(model, &[0xa1])?,
    ];
    let mut decode_probes = vec![
        decode_probe(tokenizer, model, "decode_euro_across_multibyte_tokens", &euro_split, false, "Raw token bytes E2 then 82 AC concatenate before lossy UTF-8 conversion and decode to EURO SIGN."),
        decode_probe(tokenizer, model, "decode_truncated_e2_82_one_token", &truncated_one, false, "A single token containing truncated E2 82 produces exactly one U+FFFD."),
        decode_probe(tokenizer, model, "decode_truncated_e2_82_two_tokens", &truncated_two, false, "The same truncated E2 82 byte stream split into two tokens also produces exactly one U+FFFD."),
        decode_probe(tokenizer, model, "decode_malformed_e2_28_a1", &malformed, false, "E2 28 A1 must produce replacement, left parenthesis, replacement in that order."),
    ];
    for (name, bytes, interpretation) in [
        ("decode_lone_continuation", &[0x80][..], "One continuation byte becomes one replacement."),
        ("decode_unterminated_c3", &[0xc3][..], "One unterminated lead byte becomes one replacement."),
        ("decode_overlong_c0_af", &[0xc0, 0xaf][..], "Overlong C0 AF pins the replacement count for two invalid bytes."),
        ("decode_truncated_emoji", &[0xf0, 0x9f, 0x92][..], "Three bytes of a four-byte emoji sequence pin truncation replacement behavior."),
        ("decode_surrogate_ed_a0_80", &[0xed, 0xa0, 0x80][..], "A UTF-8-encoded surrogate is invalid and pins maximal-subpart replacement behavior."),
        ("decode_above_unicode_f4_90_80_80", &[0xf4, 0x90, 0x80, 0x80][..], "A scalar above U+10FFFF is invalid and pins replacement behavior."),
    ] {
        let ids: Vec<u32> = bytes
            .iter()
            .map(|byte| model.byte_to_id[*byte as usize])
            .collect();
        decode_probes.push(decode_probe(tokenizer, model, name, &ids, false, interpretation));
    }
    for (name, ids, interpretation) in [
        ("decode_last_base_248043", &[248_043][..], "Last valid base-vocabulary id."),
        ("decode_first_added_248044", &[248_044][..], "First added id is valid and decodes literally when specials are retained."),
        ("decode_last_added_248069", &[248_069][..], "Last valid added id."),
        ("decode_first_invalid_248070", &[248_070][..], "First invalid id is silently omitted by the oracle."),
        ("decode_uint32_max", &[u32::MAX][..], "UINT32_MAX is an invalid id and is silently omitted by the oracle."),
    ] {
        decode_probes.push(decode_probe(tokenizer, model, name, ids, false, interpretation));
    }
    let mut late_invalid = vec![64; 31];
    late_invalid.push(u32::MAX);
    late_invalid.push(65);
    decode_probes.push(decode_probe(
        tokenizer,
        model,
        "decode_invalid_late_in_long_sequence",
        &late_invalid,
        false,
        "An invalid id late in an otherwise valid sequence is omitted without discarding neighboring output.",
    ));
    let special_pair = [248_044, 64, 248_045];
    decode_probes.push(decode_probe(
        tokenizer,
        model,
        "decode_special_pair_retained",
        &special_pair,
        false,
        "skip_special_tokens=false retains literal special-token contents; this control is independent of encode add_special_tokens.",
    ));
    decode_probes.push(decode_probe(
        tokenizer,
        model,
        "decode_special_pair_skipped",
        &special_pair,
        true,
        "skip_special_tokens=true removes special added ids while retaining ordinary text; non-special added tokens are governed separately.",
    ));
    probes.extend(decode_probes);

    let probe_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("edge_probes.json");
    let probe_document = json!({
        "oracle": crate::ORACLE_NAME,
        "model_sha256": crate::MODEL_SHA256,
        "dataset": MODEL_SOURCE,
        "dataset_revision": DATASET_REVISION,
        "command": COMMAND,
        "generated_utc": timestamp,
        "encode_add_special_tokens": false,
        "decode_skip_special_tokens_default": false,
        "probe_count": probes.len(),
        "notes": [
            "All encode probes call Tokenizer::from_file(model).encode(input, false).",
            "Direct scanner probes apply the configured Normalizer and Sequence(Split, ByteLevel) to PreTokenizedString and record original byte offsets.",
            "Decode-only probes have input=null because arbitrary id sequences do not necessarily arise by encoding their decoded text; offsets=null because decode exposes none.",
            "Invalid UTF-8 encode inputs are not representable through Rust &str; raw invalid byte streams are constructed from base-vocabulary ids for decode probes only.",
        ],
        "probes": probes,
    });
    write_pretty_json(&probe_path, &probe_document)?;
    println!("wrote {} edge probes to {}", probe_document["probe_count"], probe_path.display());

    let scanner_result = scanner.finish()?;
    let bpe_result = bpe.finish()?;
    let normalization_result = normalization.finish()?;
    let gaps_result = gaps.finish()?;

    let reachability = run_reachability(
        tokenizer,
        model,
        timestamp,
        &golden_directory,
    )?;

    let mut counts = BTreeMap::new();
    let mut files = BTreeMap::new();
    let mut artifact_hashes = BTreeMap::new();
    for (name, category_counts) in [
        scanner_result,
        bpe_result,
        normalization_result,
        gaps_result,
        reachability.category,
    ] {
        counts.insert(name.clone(), category_counts);
        let jsonl = format!("{name}.jsonl");
        let manifest = format!("{name}.manifest.json");
        files.insert(name.clone(), json!(jsonl));
        artifact_hashes.insert(jsonl.clone(), file_sha256(&golden_directory.join(jsonl))?);
        artifact_hashes.insert(
            manifest.clone(),
            file_sha256(&golden_directory.join(manifest))?,
        );
    }
    artifact_hashes.insert(
        "oracle/fixtures-rs/edge_probes.json".to_owned(),
        file_sha256(&probe_path)?,
    );
    artifact_hashes.insert(
        "oracle/fixtures-rs/reachability.jsonl".to_owned(),
        file_sha256(&Path::new(env!("CARGO_MANIFEST_DIR")).join("reachability.jsonl"))?,
    );
    artifact_hashes.insert(
        "oracle/fixtures-rs/reachability-summary.json".to_owned(),
        file_sha256(&Path::new(env!("CARGO_MANIFEST_DIR")).join("reachability-summary.json"))?,
    );

    let root_manifest_path = golden_directory.join("manifest.json");
    let mut root_manifest = json!({
        "oracle": crate::ORACLE_NAME,
        "tokenizers_dependency": "=0.23.1, default-features=false, features=[\"onig\"]",
        "model_sha256": crate::MODEL_SHA256,
        "dataset": MODEL_SOURCE,
        "dataset_revision": DATASET_REVISION,
        "command": COMMAND,
        "generated_utc": timestamp,
        "probe_count": probe_document["probe_count"],
        "counts": counts,
        "files": files,
        "reachability": reachability.summary["counts"],
        "reachability_primary_definition": "Singleton reachability means the oracle BPE Model::tokenize of the stored byte-level glyph string returns exactly that vocabulary id. The separate full Tokenizer::encode pipeline count is also reported to avoid conflating model-level and end-to-end behavior.",
        "artifact_sha256": artifact_hashes,
        "tree_bytes": 0,
        "notes": [
            "Golden JSONL records contain exactly input_hex, ids, decoded_hex, and note.",
            "The vocab_reachability category contains every direct-BPE unreachable id, not a sample; all 248044 direct and full-pipeline results are in oracle/fixtures-rs/reachability.jsonl.",
            "The pre-existing tests/fixtures/golden tree is neither read nor modified by --edge-probes.",
        ],
    });
    let mut size = 0;
    for _ in 0..4 {
        root_manifest["tree_bytes"] = json!(size);
        write_pretty_json(&root_manifest_path, &root_manifest)?;
        let actual = tree_size(&golden_directory)?;
        if actual == size {
            break;
        }
        size = actual;
    }
    if tree_size(&golden_directory)? != size {
        return Err(crate::data_error("golden-edges tree size did not converge").into());
    }
    println!("golden-edges tree_bytes={size}");
    println!("reachability={}", reachability.summary["counts"]);
    Ok(())
}

struct ReachabilityResult {
    category: (String, Counts),
    summary: Value,
}

fn run_reachability(
    tokenizer: &Tokenizer,
    model: &ModelData,
    timestamp: &str,
    golden_directory: &Path,
) -> AnyResult<ReachabilityResult> {
    let crate_directory = Path::new(env!("CARGO_MANIFEST_DIR"));
    let full_path = crate_directory.join("reachability.jsonl");
    let mut full_writer = BufWriter::new(File::create(&full_path)?);
    let mut golden = CategoryWriter::new(
        golden_directory,
        "vocab_reachability",
        timestamp,
        &[
            "Each record is the complete direct-BPE unreachable set: BPE Model::tokenize(stored byte-level glyph text) did not return exactly that entry's own id.",
            "ids and decoded_hex in this category describe the direct BPE result, not end-to-end Tokenizer::encode. input_hex is the stored glyph string's UTF-8.",
            "All 248044 direct-BPE and full-pipeline records, including token strings and offsets, are in oracle/fixtures-rs/reachability.jsonl.",
        ],
    )?;

    let mut direct_unreachable = Vec::new();
    let mut full_unreachable_count = 0usize;
    let mut both_unreachable_count = 0usize;
    let mut full_only_unreachable_count = 0usize;
    let mut direct_only_unreachable_count = 0usize;
    let mut full_non_singleton = 0usize;
    let mut full_singleton_wrong = 0usize;
    let mut direct_non_singleton = 0usize;
    let mut direct_singleton_wrong = 0usize;
    let mut notable = Vec::new();

    for (id, glyph) in model.vocab.iter().enumerate() {
        let id = id as u32;
        let direct_tokens = tokenizer.get_model().tokenize(glyph).map_err(|error| {
            crate::data_error(format!("direct BPE sweep failed at id {id}: {error}"))
        })?;
        let direct_ids: Vec<u32> = direct_tokens.iter().map(|token| token.id).collect();
        let direct_token_strings: Vec<&str> = direct_tokens
            .iter()
            .map(|token| token.value.as_str())
            .collect();
        let direct_offsets: Vec<(usize, usize)> =
            direct_tokens.iter().map(|token| token.offsets).collect();
        let direct_decode = tokenizer.decode(&direct_ids, false).map_err(|error| {
            crate::data_error(format!("direct BPE decode failed at id {id}: {error}"))
        })?;
        let direct_singleton = direct_ids.as_slice() == [id];
        if direct_ids.len() != 1 {
            direct_non_singleton += 1;
        } else if !direct_singleton {
            direct_singleton_wrong += 1;
        }

        let full_encoding = tokenizer.encode(glyph.as_str(), false).map_err(|error| {
            crate::data_error(format!("full-pipeline sweep failed at id {id}: {error}"))
        })?;
        let full_ids = full_encoding.get_ids();
        let full_decode = tokenizer.decode(full_ids, false).map_err(|error| {
            crate::data_error(format!("full-pipeline decode failed at id {id}: {error}"))
        })?;
        let full_singleton = full_ids == [id];
        if full_ids.len() != 1 {
            full_non_singleton += 1;
        } else if !full_singleton {
            full_singleton_wrong += 1;
        }

        if !direct_singleton {
            direct_unreachable.push(id);
        }
        if !full_singleton {
            full_unreachable_count += 1;
        }
        match (direct_singleton, full_singleton) {
            (false, false) => both_unreachable_count += 1,
            (true, false) => full_only_unreachable_count += 1,
            (false, true) => direct_only_unreachable_count += 1,
            (true, true) => {}
        }

        let raw_bytes = vocab_token_bytes(glyph).ok_or_else(|| {
            crate::data_error(format!("base vocabulary id {id} has non-ByteLevel glyphs"))
        })?;
        let record = json!({
            "id": id,
            "input": glyph,
            "input_hex": hex_encode(glyph.as_bytes()),
            "raw_vocab_hex": hex_encode(&raw_bytes),
            "ids": direct_ids,
            "decoded_hex": hex_encode(direct_decode.as_bytes()),
            "token_strings": direct_token_strings,
            "offsets": direct_offsets,
            "direct_bpe_singleton_own_id": direct_singleton,
            "full_encode": {
                "ids": full_ids,
                "decoded_hex": hex_encode(full_decode.as_bytes()),
                "token_strings": full_encoding.get_tokens(),
                "offsets": full_encoding.get_offsets(),
                "singleton_own_id": full_singleton,
                "add_special_tokens": false,
            },
        });
        serde_json::to_writer(&mut full_writer, &record)?;
        full_writer.write_all(b"\n")?;

        if !direct_singleton {
            golden.write_fields(
                record["input_hex"].as_str().expect("input hex is a string"),
                &direct_ids,
                record["decoded_hex"].as_str().expect("decoded hex is a string"),
                format!(
                    "direct_bpe_glyph id={id} direct_singleton=false full_pipeline_singleton={full_singleton} raw_vocab_hex={}",
                    record["raw_vocab_hex"].as_str().expect("raw hex is a string")
                ),
            )?;
        }
        if notable.len() < 16 && (!direct_singleton || id < 4) {
            notable.push(record);
        }
        if (id as usize + 1) % 25_000 == 0 {
            full_writer.flush()?;
            println!("reachability scanned={}/{}", id + 1, crate::VOCAB_LEN);
        }
    }
    full_writer.flush()?;

    if direct_unreachable.len() < 201 {
        return Err(crate::data_error(format!(
            "direct BPE unreachable count {} contradicts the arithmetic minimum 201",
            direct_unreachable.len()
        ))
        .into());
    }
    let category = golden.finish()?;
    let counts = json!({
        "base_ids": crate::VOCAB_LEN,
        "direct_bpe_singleton_reachable": crate::VOCAB_LEN - direct_unreachable.len(),
        "direct_bpe_unreachable": direct_unreachable.len(),
        "direct_bpe_non_singleton": direct_non_singleton,
        "direct_bpe_singleton_wrong_id": direct_singleton_wrong,
        "full_pipeline_singleton_reachable": crate::VOCAB_LEN - full_unreachable_count,
        "full_pipeline_unreachable": full_unreachable_count,
        "full_pipeline_non_singleton": full_non_singleton,
        "full_pipeline_singleton_wrong_id": full_singleton_wrong,
        "both_unreachable": both_unreachable_count,
        "full_pipeline_only_unreachable": full_only_unreachable_count,
        "direct_bpe_only_unreachable": direct_only_unreachable_count,
    });
    let summary = json!({
        "oracle": crate::ORACLE_NAME,
        "model_sha256": crate::MODEL_SHA256,
        "dataset": MODEL_SOURCE,
        "dataset_revision": DATASET_REVISION,
        "command": COMMAND,
        "generated_utc": timestamp,
        "definitions": {
            "direct_bpe": "tokenizer.get_model().tokenize(stored_glyph), bypassing NFC, added-token extraction, Split, and ByteLevel pre-processing; this is the reviewer's canonical byte-initialized BPE reachability test.",
            "full_pipeline": "tokenizer.encode(stored_glyph, false), including NFC, Split, and ByteLevel; non-ASCII glyph text is itself UTF-8 ByteLevel-transformed, so this supplementary count is intentionally different.",
            "singleton_reachable": "The result is exactly one token and its id equals the source vocabulary id.",
        },
        "arithmetic_bound": {
            "base_vocabulary": crate::VOCAB_LEN,
            "initial_byte_symbols": 256,
            "merge_rules": MERGE_RULES,
            "maximum_reachable": crate::VOCAB_LEN - 201,
            "minimum_unreachable": 201,
            "formula": "248044 - 256 - 247587 = 201",
        },
        "counts": counts,
        "direct_bpe_unreachable_ids": direct_unreachable,
        "notable_examples": notable,
        "all_results_file": "oracle/fixtures-rs/reachability.jsonl",
    });
    let summary_path = crate_directory.join("reachability-summary.json");
    write_pretty_json(&summary_path, &summary)?;
    println!("wrote full reachability sweep to {}", full_path.display());
    println!("wrote reachability summary to {}", summary_path.display());
    Ok(ReachabilityResult { category, summary })
}
