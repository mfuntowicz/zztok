use crate::{hex_encode, vocab_token_bytes, AnyResult, ModelData};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use tokenizers::Tokenizer;

const INVALID_UTF8_NOTE: &str =
    "Invalid UTF-8 cannot cross the oracle's Rust &str encode API; no invalid UTF-8 encode vector is claimed.";

#[derive(Clone, Copy, Debug, Default, Serialize)]
struct Counts {
    records: u64,
    empty_inputs: u64,
    tokens: u64,
    input_bytes: u64,
    decoded_bytes: u64,
}

struct GoldenWriter<'a> {
    name: &'a str,
    directory: &'a Path,
    model: &'a ModelData,
    generated_utc: &'a str,
    writer: BufWriter<File>,
    counts: Counts,
    notes: Vec<String>,
}

impl<'a> GoldenWriter<'a> {
    fn new(
        directory: &'a Path,
        name: &'a str,
        model: &'a ModelData,
        generated_utc: &'a str,
        notes: &[&str],
    ) -> AnyResult<Self> {
        let path = directory.join(format!("{name}.jsonl"));
        Ok(Self {
            name,
            directory,
            model,
            generated_utc,
            writer: BufWriter::new(File::create(path)?),
            counts: Counts::default(),
            notes: notes.iter().map(|note| (*note).to_owned()).collect(),
        })
    }

    fn note(&mut self, note: impl Into<String>) {
        self.notes.push(note.into());
    }

    fn write(
        &mut self,
        tokenizer: &Tokenizer,
        input: &str,
        note: impl Into<String>,
    ) -> AnyResult<()> {
        self.write_inner(tokenizer, input, note.into(), None)
    }

    fn write_added_alone(
        &mut self,
        tokenizer: &Tokenizer,
        input: &str,
        note: impl Into<String>,
        expected_id: u32,
    ) -> AnyResult<()> {
        self.write_inner(tokenizer, input, note.into(), Some(expected_id))
    }

    fn write_inner(
        &mut self,
        tokenizer: &Tokenizer,
        input: &str,
        note: String,
        expected_added_id: Option<u32>,
    ) -> AnyResult<()> {
        let encoding = tokenizer.encode(input, false).map_err(|error| {
            crate::data_error(format!(
                "{} {} fixture {note:?} failed to encode: {error}",
                self.model.spec.name, self.name
            ))
        })?;
        let ids = encoding.get_ids();
        if !input.is_empty() && ids.is_empty() {
            return Err(crate::data_error(format!(
                "{} {} fixture {note:?} has non-empty input but no ids",
                self.model.spec.name, self.name
            ))
            .into());
        }
        if let Some(expected) = expected_added_id {
            if ids != [expected] {
                return Err(crate::data_error(format!(
                    "{} added token {expected} did not encode alone: ids={ids:?}",
                    self.model.spec.name
                ))
                .into());
            }
        }
        let decoded = tokenizer.decode(ids, false).map_err(|error| {
            crate::data_error(format!(
                "{} {} fixture {note:?} failed to decode: {error}",
                self.model.spec.name, self.name
            ))
        })?;
        let record = json!({
            "input_hex": hex_encode(input.as_bytes()),
            "ids": ids,
            "decoded_hex": hex_encode(decoded.as_bytes()),
            "note": note,
        });
        serde_json::to_writer(&mut self.writer, &record)?;
        self.writer.write_all(b"\n")?;

        self.counts.records += 1;
        self.counts.tokens += ids.len() as u64;
        self.counts.input_bytes += input.len() as u64;
        self.counts.decoded_bytes += decoded.len() as u64;
        if input.is_empty() {
            self.counts.empty_inputs += 1;
        }
        Ok(())
    }

    fn finish(mut self) -> AnyResult<(String, Counts)> {
        self.writer.flush()?;
        let manifest = json!({
            "oracle": crate::ORACLE_NAME,
            "model": self.model.spec.name,
            "model_sha256": self.model.spec.sha256,
            "dataset": crate::DATASET_NAME,
            "dataset_revision": crate::DATASET_REVISION,
            "generation_command": crate::GENERATION_COMMAND,
            "encode_add_special_tokens": false,
            "decode_skip_special_tokens": false,
            "generated_utc": self.generated_utc,
            "counts": self.counts,
            "notes": self.notes,
        });
        write_pretty_json(
            &self.directory.join(format!("{}.manifest.json", self.name)),
            &manifest,
        )?;
        println!(
            "{} {}: records={} tokens={} input_bytes={} decoded_bytes={}",
            self.model.spec.name,
            self.name,
            self.counts.records,
            self.counts.tokens,
            self.counts.input_bytes,
            self.counts.decoded_bytes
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

fn latin1_input(first: u8, second: Option<u8>) -> String {
    let mut input = String::new();
    input.push(char::from(first));
    if let Some(second) = second {
        input.push(char::from(second));
    }
    input
}

fn core_grammar(
    directory: &Path,
    tokenizer: &Tokenizer,
    model: &ModelData,
    timestamp: &str,
) -> AnyResult<(String, Counts)> {
    let mut out = GoldenWriter::new(
        directory,
        "core_grammar",
        model,
        timestamp,
        &[
            INVALID_UTF8_NOTE,
            "For byte values 0x80..0xff, the encode fixtures use U+0080..U+00FF and record their actual UTF-8 input bytes; they are not invalid one-byte inputs.",
            "The byte-pair sample is a 32 by 32 grid with each coordinate stepping by 8, covering 1024 (1/64) of the 65536 ordered pairs.",
            "All inputs use add_special_tokens=false and decoded_hex is decode(ids, false).",
        ],
    )?;
    out.write(tokenizer, "", "empty input")?;
    for byte in 0u16..=255 {
        let byte = byte as u8;
        let kind = if byte < 0x80 {
            "single-byte UTF-8"
        } else {
            "Latin-1 code point substitute; actual input is multi-byte UTF-8"
        };
        out.write(
            tokenizer,
            &latin1_input(byte, None),
            format!("byte={byte:02x}; {kind}"),
        )?;
    }
    for first in (0u16..=255).step_by(8) {
        for second in (0u16..=255).step_by(8) {
            out.write(
                tokenizer,
                &latin1_input(first as u8, Some(second as u8)),
                format!("byte-pair grid first={first:02x} second={second:02x}"),
            )?;
        }
    }

    let cases = &[
        ("hello world, 123! don't stop", "decisive mixed grammar sentence"),
        ("don't", "ASCII contraction don't"),
        ("'93", "leading apostrophe before digits"),
        ("DON'T", "uppercase contraction"),
        ("'cause", "leading apostrophe contraction"),
        ("doN'T 'RE 'LL 've", "mixed-case contraction variants"),
        ("don\u{02bc}t \u{02bc}Re", "modifier-letter apostrophe contrast"),
        ("1,234.56", "punctuation adjacent to digits"),
        ("3.14159 2,718 7!", "decimal comma and terminal punctuation"),
        ("1234567890", "ten-digit grouping probe"),
        ("0123456789012345678901234567890123456789012345678901234567890123", "64-digit run"),
        ("!@#$%^&*()", "ASCII punctuation run"),
        ("a!!!...???b", "punctuation runs between letters"),
        ("a\rb", "embedded carriage return"),
        ("a\nb", "embedded line feed"),
        ("a\r\nb", "embedded CRLF"),
        ("a\tb", "embedded tab"),
        (" leading", "one leading space"),
        ("  leading", "two leading spaces"),
        ("trailing ", "one trailing space"),
        ("trailing  ", "two trailing spaces"),
        (" word", "space before a letter"),
        (" !", "space before punctuation"),
        ("a   b", "multiple spaces between words"),
        ("a   ", "multiple trailing spaces"),
        ("a\n\nb", "blank line"),
        ("a\r\n\r\nb", "CRLF blank line"),
        ("\u{00a0}", "U+00A0 no-break space alone"),
        ("a\u{00a0}b", "U+00A0 between letters"),
        ("\u{1680}", "U+1680 ogham space mark"),
        ("\u{2000}\u{2001}\u{2002}", "Unicode en and em spaces"),
        ("\u{2028}", "U+2028 line separator alone"),
        ("a\u{2028}b", "U+2028 between letters"),
        ("\u{2029}", "U+2029 paragraph separator alone"),
        ("a\u{2029}b", "U+2029 between letters"),
        ("\u{3000}", "U+3000 ideographic space alone"),
        ("a\u{3000}b", "U+3000 between letters"),
        ("a\0b", "NUL between letters"),
        ("\u{0001}\u{0007}\u{000b}\u{000c}\u{001b}\u{007f}", "control-character run"),
        ("a\u{0001}b\u{007f}c", "embedded control characters"),
        ("\r\n\t ", "whitespace-only mixture"),
        ("中文字", "Chinese no-space run"),
        ("ひらがな", "Japanese hiragana run"),
        ("カタカナ", "Japanese katakana run"),
        ("English 中文 العربية हिन्दी 한국어", "mixed scripts"),
        ("e\u{0301}", "decomposed e plus combining acute"),
        ("\u{00e9}", "precomposed e-acute"),
        ("a\u{0301}b", "combining mark inside letter run"),
        ("\u{0301}a", "leading combining mark"),
        ("👩\u{200d}💻", "emoji ZWJ sequence"),
    ];
    for &(input, note) in cases {
        out.write(tokenizer, input, note)?;
    }

    match model.spec.name {
        "gpt2" => {
            for &(input, note) in &[
                ("'S 'T 'RE 'VE 'M 'LL 'D", "case-sensitive ByteLevel contraction alternatives"),
                ("12345678901234567890", "unbounded ByteLevel digit alternative"),
                ("hello_world", "underscore within punctuation grammar"),
                ("a\u{0301}\u{0302}b", "marks follow ByteLevel rather than Split grammar"),
            ] {
                out.write(tokenizer, input, note)?;
            }
        }
        "llama-3" => {
            for &(input, note) in &[
                ("1 12 123 1234 12345 123456 1234567", "digit groups from length one through seven"),
                ("١٢٣٤٥٦٧٨٩٠", "Arabic-Indic digit grouping"),
                ("１２３４５６７", "fullwidth digit grouping"),
                ("a\u{0301}\u{0302}b", "llama Split letters exclude marks"),
                ("'S 'RE 'LL", "case-insensitive explicit Split contractions"),
            ] {
                out.write(tokenizer, input, note)?;
            }
        }
        "deepseek-v4" => {
            for &(input, note) in &[
                ("1 12 123 1234 12345 123456 1234567", "first Split digit grouping"),
                ("!hello ?World @abc123", "third Split ASCII punctuation plus ASCII letters"),
                ("!é ?中文", "punctuation plus non-ASCII letters uses a later alternative"),
                ("\u{4dff}\u{4e00}\u{9fa5}\u{9fa6}\u{9fff}", "Han boundaries immediately inside and outside U+4E00..U+9FA5"),
                ("\u{303f}\u{3040}\u{309f}\u{30a0}\u{30ff}\u{3100}", "kana boundaries immediately inside and outside the second Split ranges"),
                ("中文abcひらがな123カタカナ", "all three Split stages in one input"),
                ("a\u{0301}\u{0302}b", "third Split includes marks in its letter alternative"),
            ] {
                out.write(tokenizer, input, note)?;
            }
        }
        _ => return Err(crate::data_error("unknown BPE model").into()),
    }
    out.write(tokenizer, &"9".repeat(256), "256-digit run")?;
    out.finish()
}

fn added_tokens(
    directory: &Path,
    tokenizer: &Tokenizer,
    model: &ModelData,
    timestamp: &str,
) -> AnyResult<(String, Counts)> {
    let mut out = GoldenWriter::new(
        directory,
        "added_tokens",
        model,
        timestamp,
        &[
            INVALID_UTF8_NOTE,
            "Every added token appears alone and is checked to produce exactly its declared id.",
            "The 200 deterministic extra samples cycle through embedded, adjacent, partial, case-variant, and repeated contexts.",
        ],
    )?;
    for token in &model.added {
        out.write_added_alone(
            tokenizer,
            &token.content,
            format!(
                "alone id={} special={} normalized={} content={}",
                token.id, token.special, token.normalized, token.content
            ),
            token.id,
        )?;
    }
    for index in 0..200usize {
        let token = &model.added[(index * 1_009 + index / model.added.len()) % model.added.len()];
        let next = &model.added[(index * 37 + 1) % model.added.len()];
        match index % 5 {
            0 => out.write(
                tokenizer,
                &format!("x{}y", token.content),
                format!("embedded sample={} id={}", index, token.id),
            )?,
            1 => out.write(
                tokenizer,
                &format!("{}{}", token.content, next.content),
                format!("adjacent sample={} left={} right={}", index, token.id, next.id),
            )?,
            2 => {
                let last = token.content.char_indices().last().expect("added tokens are nonempty");
                out.write(
                    tokenizer,
                    &token.content[..last.0],
                    format!("partial sample={} source_id={}", index, token.id),
                )?;
            }
            3 => out.write(
                tokenizer,
                &token.content.to_uppercase(),
                format!("case-variant sample={} source_id={}", index, token.id),
            )?,
            4 => out.write(
                tokenizer,
                &format!("before {0}{0} after", token.content),
                format!("repeated embedded sample={} id={}", index, token.id),
            )?,
            _ => unreachable!(),
        }
    }
    out.finish()
}

fn pathological(
    directory: &Path,
    tokenizer: &Tokenizer,
    model: &ModelData,
    timestamp: &str,
) -> AnyResult<(String, Counts)> {
    let mut out = GoldenWriter::new(directory, "pathological", model, timestamp, &[INVALID_UTF8_NOTE])?;
    out.write(tokenizer, &"a".repeat(256), "256 times lowercase a")?;
    out.write(tokenizer, &" ".repeat(256), "256 ASCII spaces")?;
    out.write(tokenizer, &"ab".repeat(256), "alternating ab merge conflicts")?;
    out.write(tokenizer, &"abc".repeat(170), "alternating abc merge conflicts")?;
    out.write(tokenizer, &"'s've'll".repeat(64), "adjacent conflicting contractions")?;

    const BASE64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let base64: String = (0..4096)
        .map(|index| BASE64[(index * 37 + index / 64) % 64] as char)
        .collect();
    out.write(tokenizer, &base64, "4096-character deterministic base64 blob")?;

    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut random_hex = String::with_capacity(4096);
    for _ in 0..4096 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        random_hex.push(char::from(b"0123456789abcdef"[(state & 15) as usize]));
    }
    out.write(tokenizer, &random_hex, "4096-character deterministic random hex")?;

    for &url in &[
        "https://huggingface.co/hf-internal-testing/tokenizers-test-data/resolve/d6602dc1b50ec5ebf37c4ba0787d5e166c538222/gpt2/tokenizer.json",
        "http://localhost:8080/a/b/c?x=1&y=2&redirect=https%3A%2F%2Fexample.com%2Fa%20b",
        "https://example.com/👩\u{200d}💻/中文?query=caf%C3%A9",
    ] {
        out.write(tokenizer, url, "URL punctuation and escapes")?;
    }

    let depth = 64;
    let mut nested_json = String::new();
    for index in 0..depth {
        nested_json.push_str(&format!("{{\"level{index}\":"));
    }
    nested_json.push_str("{\"value\":[1,2,3,null,true,false]}");
    for _ in 0..depth {
        nested_json.push('}');
    }
    out.write(tokenizer, &nested_json, "64-level nested JSON")?;
    out.write(
        tokenizer,
        "const f=(x)=>{let a=[];for(let i=0;i<x;i++){a.push({i,s:`v${i}`,ok:i%2===0});}return a.filter(v=>v.ok).map(v=>v.s).join(',')};\nconsole.log(f(128));",
        "minified JavaScript with template strings",
    )?;
    out.write(tokenizer, &"x".repeat(512), "512-character identifier")?;
    out.write(
        tokenizer,
        &"中文日本語한국어tokenizer字节没有空格。".repeat(24),
        "no-space CJK paragraph",
    )?;
    out.write(
        tokenizer,
        " \t\r\n\n  \u{00a0}\u{2028}\u{2029}\u{3000}\t",
        "whitespace-only Unicode document",
    )?;
    out.finish()
}

#[derive(Clone)]
struct VocabCandidate {
    id: u32,
    text: String,
    class: usize,
}

fn length_class(length: usize) -> usize {
    match length {
        1 => 0,
        2 => 1,
        3..=4 => 2,
        5..=8 => 3,
        9..=16 => 4,
        17..=64 => 5,
        _ => 6,
    }
}

fn evenly_sample(
    candidates: &[VocabCandidate],
    count: usize,
    selected_ids: &mut HashSet<u32>,
    selected: &mut Vec<VocabCandidate>,
) {
    let count = count.min(candidates.len());
    for position in 0..count {
        let index = if count == 1 {
            candidates.len() / 2
        } else {
            position * (candidates.len() - 1) / (count - 1)
        };
        let candidate = &candidates[index];
        if selected_ids.insert(candidate.id) {
            selected.push(candidate.clone());
        }
    }
}

fn vocab_sample(
    directory: &Path,
    tokenizer: &Tokenizer,
    model: &ModelData,
    timestamp: &str,
) -> AnyResult<(String, Counts)> {
    let mut out = GoldenWriter::new(
        directory,
        "vocab_sample",
        model,
        timestamp,
        &[
            INVALID_UTF8_NOTE,
            "Exactly 300 vocabulary entries are selected deterministically; each appears alone and in a sentence, yielding 600 records.",
            "Entries are eligible when their ByteLevel inverse, or the decoder's whole-token literal fallback, is valid UTF-8; other entries cannot be re-encoded through the oracle.",
            "Sampling is id-stratified within seven decoded-byte-length classes; shortfalls are filled from unsampled entries in other classes.",
        ],
    )?;
    let mut groups: Vec<Vec<VocabCandidate>> = vec![Vec::new(); 7];
    for (id, token) in model.vocab.iter().enumerate() {
        let bytes = vocab_token_bytes(token).unwrap_or_else(|| token.as_bytes().to_vec());
        if let Ok(text) = std::str::from_utf8(&bytes) {
            if !text.is_empty() {
                let class = length_class(bytes.len());
                groups[class].push(VocabCandidate {
                    id: id as u32,
                    text: text.to_owned(),
                    class,
                });
            }
        }
    }

    let mut selected = Vec::with_capacity(300);
    let mut selected_ids = HashSet::with_capacity(300);
    for (class, group) in groups.iter().enumerate() {
        let quota = 300 / 7 + usize::from(class < 300 % 7);
        evenly_sample(group, quota, &mut selected_ids, &mut selected);
    }
    if selected.len() < 300 {
        let remaining: Vec<VocabCandidate> = groups
            .iter()
            .flatten()
            .filter(|candidate| !selected_ids.contains(&candidate.id))
            .cloned()
            .collect();
        let needed = 300 - selected.len();
        evenly_sample(&remaining, needed, &mut selected_ids, &mut selected);
    }
    if selected.len() != 300 {
        return Err(crate::data_error(format!(
            "{}: expected 300 eligible vocabulary entries, selected {}",
            model.spec.name,
            selected.len()
        ))
        .into());
    }

    let class_names = ["1", "2", "3-4", "5-8", "9-16", "17-64", "65+"];
    let mut class_counts = [0usize; 7];
    for candidate in &selected {
        class_counts[candidate.class] += 1;
    }
    for class in 0..7 {
        out.note(format!(
            "Selected {} entries in decoded-byte-length class {}.",
            class_counts[class], class_names[class]
        ));
    }
    for candidate in selected {
        out.write(
            tokenizer,
            &candidate.text,
            format!(
                "vocab_id={} byte_len={} class={} context=alone",
                candidate.id,
                candidate.text.len(),
                class_names[candidate.class]
            ),
        )?;
        out.write(
            tokenizer,
            &format!("Prefix {} suffix", candidate.text),
            format!(
                "vocab_id={} byte_len={} class={} context=sentence",
                candidate.id,
                candidate.text.len(),
                class_names[candidate.class]
            ),
        )?;
    }
    out.finish()
}

fn corpus_sample(
    root: &Path,
    directory: &Path,
    tokenizer: &Tokenizer,
    model: &ModelData,
    timestamp: &str,
) -> AnyResult<(String, Counts)> {
    let mut out = GoldenWriter::new(
        directory,
        "corpus_sample",
        model,
        timestamp,
        &[
            INVALID_UTF8_NOTE,
            "Exactly 20 records per corpus are deterministically partitioned from a valid UTF-8 prefix of at most 65536 bytes, for 40 records total.",
            "Chunk starts and ends are byte offsets; ends are rounded upward to UTF-8 character boundaries.",
        ],
    )?;
    for &name in &["english", "chinese"] {
        let text = fs::read_to_string(root.join(format!("fixtures/{name}.txt")))?;
        let mut prefix_end = 65_536.min(text.len());
        while !text.is_char_boundary(prefix_end) {
            prefix_end -= 1;
        }
        let prefix = &text[..prefix_end];
        if prefix.len() < 20 {
            return Err(crate::data_error(format!("corpus {name} has an empty prefix")).into());
        }
        let chunk_bytes = prefix.len().div_ceil(20);
        let mut start = 0usize;
        for chunk_index in 0..20usize {
            let mut end = if chunk_index == 19 {
                prefix.len()
            } else {
                (start + chunk_bytes).min(prefix.len())
            };
            while end < prefix.len() && !prefix.is_char_boundary(end) {
                end += 1;
            }
            if start >= end {
                return Err(crate::data_error(format!(
                    "corpus {name} chunk {chunk_index} is empty"
                ))
                .into());
            }
            out.write(
                tokenizer,
                &prefix[start..end],
                format!("corpus={name} prefix_bytes={} chunk={chunk_index} start={start} end={end}", prefix.len()),
            )?;
            start = end;
        }
    }
    out.finish()
}

fn golden_tree_size(directory: &Path) -> AnyResult<u64> {
    let mut total = 0;
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        if entry.file_type()?.is_file() {
            total += entry.metadata()?.len();
        }
    }
    Ok(total)
}

pub(crate) fn generate(
    root: &Path,
    tokenizer: &Tokenizer,
    model: &ModelData,
    timestamp: &str,
) -> AnyResult<()> {
    let directory = root.join(format!("tests/fixtures/golden-{}", model.spec.name));
    fs::create_dir_all(&directory)?;
    let mut counts = BTreeMap::new();
    for result in [
        core_grammar(&directory, tokenizer, model, timestamp),
        added_tokens(&directory, tokenizer, model, timestamp),
        pathological(&directory, tokenizer, model, timestamp),
        vocab_sample(&directory, tokenizer, model, timestamp),
        corpus_sample(root, &directory, tokenizer, model, timestamp),
    ] {
        let (name, category_counts) = result?;
        counts.insert(name, category_counts);
    }
    let root_manifest_path = directory.join("manifest.json");
    let mut root_manifest = json!({
        "oracle": crate::ORACLE_NAME,
        "oracle_dependency": "tokenizers = { version = \"=0.23.1\", default-features = false, features = [\"onig\"] }",
        "model": model.spec.name,
        "model_source": format!("vendor/tokbench/data/models/{}/tokenizer.json", model.spec.name),
        "model_sha256": model.spec.sha256,
        "vocab_entries": model.spec.vocab_len,
        "merge_entries": model.spec.merge_len,
        "added_tokens": model.spec.added_len,
        "dataset": crate::DATASET_NAME,
        "dataset_revision": crate::DATASET_REVISION,
        "generation_command": crate::GENERATION_COMMAND,
        "encode_add_special_tokens": false,
        "decode_skip_special_tokens": false,
        "generated_utc": timestamp,
        "counts": counts,
        "files": {
            "core_grammar": "core_grammar.jsonl",
            "added_tokens": "added_tokens.jsonl",
            "pathological": "pathological.jsonl",
            "vocab_sample": "vocab_sample.jsonl",
            "corpus_sample": "corpus_sample.jsonl"
        },
        "tree_bytes": 0,
        "notes": [INVALID_UTF8_NOTE],
    });
    let mut tree_bytes = 0;
    for _ in 0..4 {
        root_manifest["tree_bytes"] = json!(tree_bytes);
        write_pretty_json(&root_manifest_path, &root_manifest)?;
        let actual_bytes = golden_tree_size(&directory)?;
        if actual_bytes == tree_bytes {
            break;
        }
        tree_bytes = actual_bytes;
    }
    if golden_tree_size(&directory)? != tree_bytes {
        return Err(crate::data_error("golden tree size did not converge").into());
    }
    println!("{} golden_tree_bytes={tree_bytes}", model.spec.name);
    Ok(())
}
