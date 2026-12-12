use crate::{hex_encode, write_pretty_json, AnyResult, ModelData, ModelSpec};
use serde::Serialize;
use serde_json::json;
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use tokenizers::Tokenizer;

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
    spec: &'a ModelSpec,
    writer: BufWriter<File>,
    counts: Counts,
    notes: Vec<String>,
}

impl<'a> GoldenWriter<'a> {
    fn new(
        directory: &'a Path,
        name: &'a str,
        spec: &'a ModelSpec,
        notes: &[&str],
    ) -> AnyResult<Self> {
        Ok(Self {
            name,
            directory,
            spec,
            writer: BufWriter::new(File::create(directory.join(format!("{name}.jsonl")))?),
            counts: Counts::default(),
            notes: notes.iter().map(|note| (*note).to_owned()).collect(),
        })
    }

    fn note(&mut self, note: impl Into<String>) {
        self.notes.push(note.into());
    }

    fn write(&mut self, tokenizer: &Tokenizer, input: &str, note: impl Into<String>) -> AnyResult<()> {
        let note = note.into();
        let encoding = tokenizer.encode(input, false).map_err(|error| {
            crate::data_error(format!("{} fixture {note:?} failed to encode: {error}", self.name))
        })?;
        let ids = encoding.get_ids();
        let decoded = tokenizer.decode(ids, false).map_err(|error| {
            crate::data_error(format!("{} fixture {note:?} failed to decode: {error}", self.name))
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
            "oracle_dependency": "tokenizers =0.23.1, default-features=false, features=[\"onig\"]",
            "model": self.spec.name,
            "model_sha256": self.spec.sha256,
            "dataset": crate::DATASET_NAME,
            "dataset_revision": crate::DATASET_REVISION,
            "command": crate::COMMAND,
            "generated_utc": crate::GENERATED_UTC,
            "counts": self.counts,
            "notes": self.notes,
        });
        write_pretty_json(
            &self.directory.join(format!("{}.manifest.json", self.name)),
            &manifest,
        )?;
        println!(
            "{} {}: records={} tokens={} input_bytes={} decoded_bytes={}",
            self.spec.name,
            self.name,
            self.counts.records,
            self.counts.tokens,
            self.counts.input_bytes,
            self.counts.decoded_bytes
        );
        Ok((self.name.to_owned(), self.counts))
    }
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
    spec: &ModelSpec,
) -> AnyResult<(String, Counts)> {
    let mut out = GoldenWriter::new(
        directory,
        "core_grammar",
        spec,
        &[
            crate::INVALID_UTF8_NOTE,
            "All 256 U+0000..U+00FF single-code-point inputs are included. U+0080..U+00FF are valid multi-byte UTF-8 substitutes, not invalid one-byte inputs.",
            "The 32 by 32 U+0000/U+0008/.../U+00F8 pair grid adds 1024 ordered-pair boundary cases.",
            "Encoding uses add_special_tokens=false; decoded_hex uses decode(ids, skip_special_tokens=false).",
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
            format!("code_point=U+{byte:04X}; {kind}"),
        )?;
    }
    for first in (0u16..=255).step_by(8) {
        for second in (0u16..=255).step_by(8) {
            out.write(
                tokenizer,
                &latin1_input(first as u8, Some(second as u8)),
                format!("code-point pair first=U+{first:04X} second=U+{second:04X}"),
            )?;
        }
    }
    let shared = &[
        ("don't", "ASCII apostrophe inside a word"),
        ("DON'T", "uppercase ASCII apostrophe inside a word"),
        ("1,234.56", "punctuation adjacent to digits"),
        ("3.14159 2,718 7!", "decimal comma and terminal punctuation"),
        ("a\rb", "embedded carriage return"),
        ("a\nb", "embedded line feed"),
        ("a\r\nb", "embedded CRLF"),
        ("a\tb", "embedded tab"),
        (" leading", "one leading space"),
        ("  leading", "two leading spaces"),
        ("trailing ", "one trailing space"),
        ("trailing  ", "two trailing spaces"),
        (" word", "space before a word"),
        (" !", "space before punctuation"),
        ("a   b", "three spaces between words"),
        ("a   ", "three trailing spaces"),
        ("a\n\nb", "blank line"),
        ("a\r\n\r\nb", "CRLF blank line"),
        ("\u{00a0}", "U+00A0 no-break space alone"),
        ("a\u{00a0}b", "U+00A0 between letters"),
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
        ("\u{00e9}", "precomposed e-acute"),
        ("e\u{0301}", "decomposed e-acute"),
        ("caf\u{00e9}", "precomposed cafe"),
        ("cafe\u{0301}", "decomposed cafe"),
        ("r\u{00e9}sum\u{00e9}", "precomposed resume"),
        ("re\u{0301}sume\u{0301}", "decomposed resume"),
        ("\u{00c5}ngstr\u{00f6}m", "precomposed Angstrom word"),
        ("A\u{030a}ngstro\u{0308}m", "decomposed Angstrom word"),
        ("中文 tokenizer 字节", "Chinese mixed with ASCII"),
        ("日本語のテキスト、ひらがなとカタカナ。", "Japanese scripts and punctuation"),
        ("한국어 텍스트와 토크나이저", "Korean sentence"),
        ("Привет, мир!", "Cyrillic sentence"),
        ("English 中文 العربية हिन्दी 한국어", "mixed scripts"),
        ("👩\u{200d}💻", "emoji ZWJ woman technologist"),
        ("👨\u{200d}👩\u{200d}👧\u{200d}👦", "emoji ZWJ family"),
        ("🇫🇷🇯🇵🇧🇷", "regional-indicator flags"),
        ("1\u{fe0f}\u{20e3} 2\u{fe0f}\u{20e3}", "keycap sequences"),
    ];
    for &(input, note) in shared {
        out.write(tokenizer, input, note)?;
    }
    match spec.name {
        "bert-base-uncased" => {
            for length in [1usize, 2, 10, 99, 100, 101, 128, 256] {
                out.write(
                    tokenizer,
                    &"a".repeat(length),
                    format!("WordPiece word length={length}; max_input_chars_per_word=100"),
                )?;
            }
            for &(input, note) in &[
                ("Hello WORLD", "case-fold comparison mixed case"),
                ("hello world", "case-fold comparison lowercase"),
                ("[CLS]hello[SEP]", "literal template tokens without automatic template"),
                ("[cls]", "case-mismatched special spelling"),
                ("[UN", "partial special spelling"),
                ("abc中文xyz", "Chinese characters inside ASCII word"),
                ("hello🤖world", "unknown emoji inside word"),
            ] {
                out.write(tokenizer, input, note)?;
            }
        }
        "t5-base" => {
            for &(input, note) in &[
                ("hello", "single word automatic ▁ prefix"),
                (" hello", "leading ASCII space"),
                ("hello ", "trailing ASCII space"),
                ("hello   world", "multiple ASCII spaces"),
                ("\u{2581}", "literal U+2581 alone"),
                ("\u{2581}hello", "literal U+2581 before word"),
                ("hello\u{2581}world", "literal U+2581 embedded"),
                ("\u{2581}\u{2581}hello", "two literal U+2581 before word"),
                ("unbelievable", "Unigram compound segmentation"),
                ("tokenization", "Unigram compound segmentation"),
                ("internationalization", "Unigram compound segmentation"),
                ("hello🤖world", "unknown character inside word"),
                ("🤖😀🚀", "consecutive unknown characters"),
                ("</s>hello<extra_id_0>", "literal special tokens without automatic EOS"),
                ("<extra_id_", "partial special spelling"),
                ("ＡＢＣ １２３", "fullwidth ASCII normalization"),
                ("\u{fb01}nance", "Latin ligature normalization"),
            ] {
                out.write(tokenizer, input, note)?;
            }
        }
        _ => unreachable!(),
    }
    out.write(tokenizer, &"9".repeat(256), "256-digit run")?;
    out.finish()
}

fn added_tokens(
    directory: &Path,
    tokenizer: &Tokenizer,
    model: &ModelData,
    spec: &ModelSpec,
) -> AnyResult<(String, Counts)> {
    let mut out = GoldenWriter::new(
        directory,
        "added_tokens",
        spec,
        &[
            crate::INVALID_UTF8_NOTE,
            "Every added token appears alone, embedded with and without spaces, repeated, interleaved, uppercased, and with both prefix and suffix truncations.",
            "Every ordered adjacent pair of added tokens is included, including self-pairs.",
            "All added ids alias entries inside the dense base vocabulary; they are not an external id range for these two fixtures.",
        ],
    )?;
    for token in &model.added {
        for (input, context) in [
            (token.content.clone(), "alone"),
            (format!("before {} after", token.content), "embedded_sentence"),
            (format!("x{}y", token.content), "embedded_no_spaces"),
            (format!("prefix{}", token.content), "literal_prefix"),
            (format!("{}suffix", token.content), "literal_suffix"),
            (token.content.repeat(3), "three_repeats"),
            (format!("x{}y{}z", token.content, token.content), "interleaved"),
            (token.content.to_uppercase(), "uppercase_variant"),
        ] {
            out.write(
                tokenizer,
                &input,
                format!(
                    "context={context} id={} special={} content={}",
                    token.id, token.special, token.content
                ),
            )?;
        }
        if let Some(last) = token.content.char_indices().last() {
            out.write(
                tokenizer,
                &token.content[..last.0],
                format!("context=partial_remove_last id={}", token.id),
            )?;
        }
        if let Some(first) = token.content.char_indices().nth(1) {
            out.write(
                tokenizer,
                &token.content[first.0..],
                format!("context=partial_remove_first id={}", token.id),
            )?;
        }
        let midpoint = token.content.len() / 2;
        if token.content.is_char_boundary(midpoint) && midpoint > 0 {
            out.write(
                tokenizer,
                &token.content[..midpoint],
                format!("context=partial_half id={}", token.id),
            )?;
        }
    }
    for left in &model.added {
        for right in &model.added {
            out.write(
                tokenizer,
                &format!("{}{}", left.content, right.content),
                format!("adjacent_pair left={} right={}", left.id, right.id),
            )?;
        }
    }
    out.finish()
}

fn pathological(
    directory: &Path,
    tokenizer: &Tokenizer,
    spec: &ModelSpec,
) -> AnyResult<(String, Counts)> {
    let mut out = GoldenWriter::new(directory, "pathological", spec, &[crate::INVALID_UTF8_NOTE])?;
    for (input, note) in [
        ("a".repeat(256), "256 times lowercase a"),
        ("a".repeat(99), "99 times lowercase a"),
        ("a".repeat(100), "100 times lowercase a"),
        ("a".repeat(101), "101 times lowercase a"),
        (" ".repeat(256), "256 ASCII spaces"),
        ("\t\r\n ".repeat(64), "repeated ASCII whitespace"),
        ("ab".repeat(256), "alternating ab run"),
        ("abc".repeat(170), "alternating abc run"),
        ("!".repeat(1024), "1024-character punctuation run"),
        ("0123456789".repeat(102), "1020-digit run"),
        ("中文日本語한국어".repeat(96), "no-space CJK and Hangul run"),
        ("🤖".repeat(101), "101 unknown emoji characters"),
        ("\u{2581}".repeat(256), "256 literal Metaspace replacement characters"),
        (" \t\r\n\n  \u{00a0}\u{2028}\u{2029}\u{3000}\t".to_owned(), "whitespace-only Unicode document"),
        ("https://example.com/a/b/c?x=1&y=2&redirect=https%3A%2F%2Fexample.com%2Fa%20b".to_owned(), "URL punctuation and escapes"),
        ("https://example.com/👩\u{200d}💻/中文?query=caf%C3%A9".to_owned(), "Unicode URL"),
        ("{\"level0\":{\"level1\":{\"value\":[1,2,3,null,true,false]}}}".to_owned(), "nested JSON punctuation"),
        ("const f=(x)=>{let a=[];for(let i=0;i<x;i++){a.push({i,s:`v${i}`,ok:i%2===0});}return a.filter(v=>v.ok).map(v=>v.s).join(',')};".to_owned(), "minified JavaScript"),
    ] {
        out.write(tokenizer, &input, note)?;
    }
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
    spec: &ModelSpec,
) -> AnyResult<(String, Counts)> {
    let mut out = GoldenWriter::new(
        directory,
        "vocab_sample",
        spec,
        &[
            crate::INVALID_UTF8_NOTE,
            "Exactly 300 vocabulary entries are selected deterministically by id within seven UTF-8-byte-length classes; each is encoded alone and in a sentence (600 records).",
            "A stored vocabulary string is an input probe, not a promise that encoding it returns its own id: BERT ## continuations and T5 ▁/special strings interact with the full pipeline.",
            "Shortfalls in a length class are filled from unsampled entries in other classes.",
        ],
    )?;
    let mut groups: Vec<Vec<VocabCandidate>> = vec![Vec::new(); 7];
    for (id, token) in model.vocab.iter().enumerate() {
        if !token.is_empty() {
            groups[length_class(token.len())].push(VocabCandidate {
                id: id as u32,
                text: token.clone(),
                class: length_class(token.len()),
            });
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
            "expected 300 vocabulary entries, selected {}",
            selected.len()
        ))
        .into());
    }
    selected.sort_by_key(|candidate| candidate.id);
    let class_names = ["1", "2", "3-4", "5-8", "9-16", "17-64", "65+"];
    let mut class_counts = [0usize; 7];
    for candidate in &selected {
        class_counts[candidate.class] += 1;
    }
    for class in 0..7 {
        out.note(format!(
            "Selected {} entries in UTF-8-byte-length class {}.",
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

fn corpus_revision(root: &Path) -> AnyResult<String> {
    let manifest = fs::read_to_string(root.join("fixtures/MANIFEST.sha256"))?;
    let first_line = manifest
        .lines()
        .next()
        .ok_or_else(|| crate::data_error("fixtures/MANIFEST.sha256 is empty"))?;
    let revision = first_line
        .strip_prefix("CORPORA_REVISION ")
        .ok_or_else(|| crate::data_error("corpus manifest lacks CORPORA_REVISION"))?;
    if revision.len() != 40 || !revision.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(crate::data_error("corpus revision is not a 40-digit git sha").into());
    }
    Ok(revision.to_owned())
}

fn corpus_sample(
    root: &Path,
    directory: &Path,
    tokenizer: &Tokenizer,
    spec: &ModelSpec,
) -> AnyResult<(String, Counts)> {
    let revision = corpus_revision(root)?;
    let revision_note = format!("Corpora pinned at huggingface/tokbench-corpora revision {revision}.");
    let mut out = GoldenWriter::new(
        directory,
        "corpus_sample",
        spec,
        &[
            crate::INVALID_UTF8_NOTE,
            "Exactly 20 records are sampled from each of fixtures/english.txt and fixtures/chinese.txt (40 total).",
            "Each record is a valid UTF-8 window of at most 4096 bytes. Twenty window starts are evenly spaced from byte 0 through len-4096; starts round down and ends round up to UTF-8 boundaries.",
            &revision_note,
        ],
    )?;
    for name in ["english", "chinese"] {
        let text = fs::read_to_string(root.join(format!("fixtures/{name}.txt")))?;
        const WINDOW: usize = 4096;
        if text.len() <= WINDOW {
            return Err(crate::data_error(format!("corpus {name} is too short to sample")).into());
        }
        for index in 0..20usize {
            let mut start = index * (text.len() - WINDOW) / 19;
            while !text.is_char_boundary(start) {
                start -= 1;
            }
            let mut end = (start + WINDOW).min(text.len());
            while end < text.len() && !text.is_char_boundary(end) {
                end += 1;
            }
            out.write(
                tokenizer,
                &text[start..end],
                format!("corpus={name} revision={revision} sample={index} start={start} end={end}"),
            )?;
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
    spec: &ModelSpec,
) -> AnyResult<()> {
    let directory = root.join(format!("tests/fixtures/golden-{}", spec.name));
    fs::create_dir_all(&directory)?;
    let mut counts = BTreeMap::new();
    for result in [
        core_grammar(&directory, tokenizer, spec),
        added_tokens(&directory, tokenizer, model, spec),
        pathological(&directory, tokenizer, spec),
        vocab_sample(&directory, tokenizer, model, spec),
        corpus_sample(root, &directory, tokenizer, spec),
    ] {
        let (name, category_counts) = result?;
        counts.insert(name, category_counts);
    }
    let root_manifest_path = directory.join("manifest.json");
    let mut root_manifest = json!({
        "oracle": crate::ORACLE_NAME,
        "oracle_dependency": "tokenizers =0.23.1, default-features=false, features=[\"onig\"]",
        "model": spec.name,
        "model_family": spec.family,
        "model_path": crate::model_relative_path(spec),
        "model_sha256": spec.sha256,
        "dataset": crate::DATASET_NAME,
        "dataset_revision": crate::DATASET_REVISION,
        "command": crate::COMMAND,
        "generated_utc": crate::GENERATED_UTC,
        "counts": counts,
        "files": {
            "core_grammar": "core_grammar.jsonl",
            "added_tokens": "added_tokens.jsonl",
            "pathological": "pathological.jsonl",
            "vocab_sample": "vocab_sample.jsonl",
            "corpus_sample": "corpus_sample.jsonl"
        },
        "tree_bytes": 0,
        "notes": [crate::INVALID_UTF8_NOTE],
    });
    for _ in 0..4 {
        root_manifest["tree_bytes"] = json!(golden_tree_size(&directory)?);
        write_pretty_json(&root_manifest_path, &root_manifest)?;
    }
    let actual = golden_tree_size(&directory)?;
    if root_manifest["tree_bytes"].as_u64() != Some(actual) {
        root_manifest["tree_bytes"] = json!(actual);
        write_pretty_json(&root_manifest_path, &root_manifest)?;
    }
    println!("{} golden_tree_bytes={}", spec.name, golden_tree_size(&directory)?);
    Ok(())
}
