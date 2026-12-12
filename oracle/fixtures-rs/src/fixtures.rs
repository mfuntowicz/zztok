use crate::{hex_encode, vocab_token_bytes, AnyResult, ModelData};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use tokenizers::Tokenizer;

const CORPORA: &[&str] = &[
    "amharic",
    "arabic",
    "bengali",
    "chinese",
    "english",
    "georgian",
    "greek",
    "hebrew",
    "hindi",
    "japanese",
    "korean",
    "russian",
    "tamil",
    "thai",
    "agentic-swe",
    "math-latex",
    "added-special-dense",
    "added-special-sparse",
    "added-normalized-dense",
    "added-normalized-sparse",
    "chat-llama3",
    "chat-chatml",
    "chat-mistral",
    "chat-deepseek",
];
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
    generated_utc: &'a str,
    writer: BufWriter<File>,
    counts: Counts,
    notes: Vec<String>,
}

impl<'a> GoldenWriter<'a> {
    fn new(
        directory: &'a Path,
        name: &'a str,
        generated_utc: &'a str,
        notes: &[&str],
    ) -> AnyResult<Self> {
        let path = directory.join(format!("{name}.jsonl"));
        Ok(Self {
            name,
            directory,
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
        let note = note.into();
        let encoding = tokenizer.encode(input, false).map_err(|error| {
            crate::data_error(format!(
                "{} fixture {note:?} failed to encode: {error}",
                self.name
            ))
        })?;
        let ids = encoding.get_ids();
        if !input.is_empty() && ids.is_empty() {
            return Err(crate::data_error(format!(
                "{} fixture {note:?} has non-empty input but no ids",
                self.name
            ))
            .into());
        }
        let decoded = tokenizer.decode(ids, false).map_err(|error| {
            crate::data_error(format!(
                "{} fixture {note:?} failed to decode: {error}",
                self.name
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
            "model_sha256": crate::MODEL_SHA256,
            "generated_utc": self.generated_utc,
            "counts": self.counts,
            "notes": self.notes,
        });
        write_pretty_json(
            &self.directory.join(format!("{}.manifest.json", self.name)),
            &manifest,
        )?;
        println!(
            "{}: records={} tokens={} input_bytes={} decoded_bytes={}",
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

fn core_grammar(directory: &Path, tokenizer: &Tokenizer, timestamp: &str) -> AnyResult<(String, Counts)> {
    let mut out = GoldenWriter::new(
        directory,
        "core_grammar",
        timestamp,
        &[
            INVALID_UTF8_NOTE,
            "For byte values 0x80..0xff, the encode fixtures use U+0080..U+00FF and record their actual UTF-8 input bytes; they are not invalid one-byte inputs.",
            "The byte-pair sample is a 32 by 32 grid with each coordinate stepping by 8, covering 1024 (1/64) of the 65536 ordered pairs.",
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
        ("don't", "ASCII contraction don't"),
        ("'93", "leading apostrophe before digits"),
        ("DON'T", "uppercase contraction"),
        ("'cause", "leading apostrophe contraction"),
        ("doN'T 'RE 'LL 've", "mixed-case contraction variants"),
        ("1,234.56", "punctuation adjacent to digits"),
        ("3.14159 2,718 7!", "decimal comma and terminal punctuation"),
        ("0123456789012345678901234567890123456789012345678901234567890123", "64-digit run"),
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
    ];
    for &(input, note) in cases {
        out.write(tokenizer, input, note)?;
    }
    out.write(tokenizer, &"9".repeat(256), "256-digit run")?;
    out.finish()
}

fn unicode(directory: &Path, tokenizer: &Tokenizer, timestamp: &str) -> AnyResult<(String, Counts)> {
    let mut out = GoldenWriter::new(directory, "unicode", timestamp, &[INVALID_UTF8_NOTE])?;
    let cases = &[
        ("\u{00e9}", "NFC precomposed e-acute"),
        ("e\u{0301}", "NFD e plus combining acute"),
        ("caf\u{00e9}", "NFC precomposed cafe"),
        ("cafe\u{0301}", "NFD cafe"),
        ("r\u{00e9}sum\u{00e9}", "NFC resume with precomposed accents"),
        ("re\u{0301}sume\u{0301}", "NFD resume with combining accents"),
        ("\u{00c5}ngstr\u{00f6}m", "NFC Angstrom word"),
        ("A\u{030a}ngstro\u{0308}m", "NFD Angstrom word"),
        ("a\u{0315}\u{0300}", "combining marks requiring canonical reordering"),
        ("a\u{0300}\u{0315}", "canonically ordered counterpart"),
        ("q\u{0307}\u{0323}", "above and below marks in reverse canonical order"),
        ("q\u{0323}\u{0307}", "above and below marks in canonical order"),
        ("\u{1e0b}\u{0323}", "precomposed dot above plus dot below"),
        ("d\u{0323}\u{0307}", "decomposed composition sequence"),
        ("\u{0344}", "composition exclusion Greek dialytika tonos"),
        ("\u{0f73}", "composition exclusion Tibetan vowel sign ii"),
        ("\u{1100}\u{1161}", "Hangul L plus V jamo"),
        ("\u{ac00}", "precomposed Hangul syllable GA"),
        ("\u{1100}\u{1161}\u{11a8}", "Hangul L V T jamo"),
        ("\u{ac01}", "precomposed Hangul syllable GAG"),
        ("\u{1112}\u{1161}\u{11ab}\u{110c}\u{1165}\u{11bc}", "decomposed Hangul word"),
        ("\u{d55c}\u{ae00}", "precomposed Hangul word"),
        ("中文 tokenizer 字节", "Chinese mixed with ASCII"),
        ("日本語のテキスト、ひらがなとカタカナ。", "Japanese scripts and punctuation"),
        ("한국어 텍스트와 토큰화", "Korean sentence"),
        ("العَرَبِيَّةُ نَصٌّ مُشَكَّلٌ", "Arabic with combining harakat"),
        ("اَلْعَرَبِيَّة 123", "Arabic with marks and digits"),
        ("देवनागरी में पाठ", "Devanagari text"),
        ("क\u{093c} \u{0958}", "Devanagari nukta decomposition pair"),
        ("ภาษาไทยไม่มีการเว้นวรรค", "Thai without spaces"),
        ("English 中文 العربية हिन्दी 한국어", "mixed scripts"),
        ("👩‍💻", "emoji ZWJ woman technologist"),
        ("👨‍👩‍👧‍👦", "emoji ZWJ family"),
        ("🏳️‍🌈", "emoji ZWJ rainbow flag with variation selector"),
        ("🇫🇷🇯🇵🇧🇷", "regional-indicator flags"),
        ("✈︎ ✈️", "text and emoji variation selectors"),
        ("❤︎ ❤️", "heart text and emoji variation selectors"),
        ("1️⃣ 2️⃣", "keycap sequences"),
        ("e\u{0301}👩‍💻中文<|im_end|>", "NFC emoji CJK and added-token mixture"),
    ];
    for &(input, note) in cases {
        out.write(tokenizer, input, note)?;
    }
    out.finish()
}

fn added_tokens(
    directory: &Path,
    tokenizer: &Tokenizer,
    model: &ModelData,
    timestamp: &str,
) -> AnyResult<(String, Counts)> {
    let mut out = GoldenWriter::new(directory, "added_tokens", timestamp, &[INVALID_UTF8_NOTE])?;
    for token in &model.added {
        out.write(
            tokenizer,
            &token.content,
            format!("alone id={} special={} content={}", token.id, token.special, token.content),
        )?;
        out.write(
            tokenizer,
            &format!("before {} after", token.content),
            format!("embedded sentence id={} content={}", token.id, token.content),
        )?;
    }
    for left in &model.added {
        for right in &model.added {
            out.write(
                tokenizer,
                &format!("{}{}", left.content, right.content),
                format!("adjacent pair left={} right={}", left.id, right.id),
            )?;
        }
    }
    for token in &model.added {
        out.write(
            tokenizer,
            &token.content.repeat(3),
            format!("three repeats id={}", token.id),
        )?;
        out.write(
            tokenizer,
            &format!("prefix{}", token.content),
            format!("literal prefix id={}", token.id),
        )?;
        out.write(
            tokenizer,
            &format!("{}suffix", token.content),
            format!("literal suffix id={}", token.id),
        )?;
        out.write(
            tokenizer,
            &format!("x{}y{}z", token.content, token.content),
            format!("interleaved ordinary text id={}", token.id),
        )?;
        out.write(
            tokenizer,
            &token.content.to_uppercase(),
            format!("uppercase variant must remain ordinary id={}", token.id),
        )?;
        if let Some(last) = token.content.char_indices().last() {
            out.write(
                tokenizer,
                &token.content[..last.0],
                format!("partial token with final character removed id={}", token.id),
            )?;
        }
    }
    let partials = &[
        "<|im_star",
        "<|im_start|extra",
        "<tool_cal",
        "</tool_call",
        "<think",
        "<|fim_prefix|",
        "<TOOL_CALL>",
        "<Think>",
    ];
    for &input in partials {
        out.write(tokenizer, input, format!("partial or case variant {input}"))?;
    }
    let think_cases = &[
        "<think></think>",
        "<think>short reasoning</think>",
        "before <think>reasoning\nthen answer</think> after",
        "<think>e\u{0301}</think>",
        "<think><tool_call>x</tool_call></think>",
    ];
    for &input in think_cases {
        out.write(tokenizer, input, "think tokens wrapping content")?;
    }
    out.finish()
}

fn pathological(directory: &Path, tokenizer: &Tokenizer, timestamp: &str) -> AnyResult<(String, Counts)> {
    let mut out = GoldenWriter::new(directory, "pathological", timestamp, &[INVALID_UTF8_NOTE])?;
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

    let urls = &[
        "https://huggingface.co/Qwen/Qwen3.5-4B?revision=1eef1f4e0bc57dec8f814d1e4c714c8e0065d261#tokenizer.json",
        "http://localhost:8080/a/b/c?x=1&y=2&redirect=https%3A%2F%2Fexample.com%2Fa%20b",
        "https://example.com/👩‍💻/中文?query=caf%C3%A9",
    ];
    for &url in urls {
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

    let minified_js = "const f=(x)=>{let a=[];for(let i=0;i<x;i++){a.push({i,s:`v${i}`,ok:i%2===0});}return a.filter(v=>v.ok).map(v=>v.s).join(',')};\nconsole.log(f(128));";
    out.write(tokenizer, minified_js, "minified JavaScript with template strings")?;
    out.write(tokenizer, &"x".repeat(512), "512-character identifier")?;
    out.write(
        tokenizer,
        &"中文日本語한국어 tokenizer 字节没有空格。".replace(' ', "").repeat(24),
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
        timestamp,
        &[
            INVALID_UTF8_NOTE,
            "Only vocabulary entries whose inverse-ByteLevel bytes are valid UTF-8 can be re-encoded through the oracle; invalid entries are ineligible.",
            "Sampling is deterministic and id-stratified within seven decoded-byte-length classes; shortfalls in a class are filled from unsampled entries in other classes.",
        ],
    )?;
    let mut groups: Vec<Vec<VocabCandidate>> = vec![Vec::new(); 7];
    for (id, token) in model.vocab.iter().enumerate() {
        let bytes = vocab_token_bytes(token).ok_or_else(|| {
            crate::data_error(format!("vocabulary id {id} contains a non-ByteLevel symbol"))
        })?;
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

    let mut selected = Vec::with_capacity(2000);
    let mut selected_ids = HashSet::with_capacity(2000);
    for (class, group) in groups.iter().enumerate() {
        let quota = 2000 / 7 + usize::from(class < 2000 % 7);
        evenly_sample(group, quota, &mut selected_ids, &mut selected);
    }
    if selected.len() < 2000 {
        let remaining: Vec<VocabCandidate> = groups
            .iter()
            .flatten()
            .filter(|candidate| !selected_ids.contains(&candidate.id))
            .cloned()
            .collect();
        let needed = 2000 - selected.len();
        evenly_sample(&remaining, needed, &mut selected_ids, &mut selected);
    }
    if selected.len() != 2000 {
        return Err(crate::data_error(format!(
            "expected 2000 eligible vocabulary entries, selected {}",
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

fn corpus_revision(root: &Path) -> AnyResult<String> {
    let manifest = fs::read_to_string(root.join("fixtures/MANIFEST.sha256"))?;
    let first_line = manifest
        .lines()
        .next()
        .ok_or_else(|| crate::data_error("fixtures/MANIFEST.sha256 is empty"))?;
    let revision = first_line
        .strip_prefix("CORPORA_REVISION ")
        .ok_or_else(|| crate::data_error("corpus manifest lacks CORPUS_REVISION"))?;
    if revision.len() != 40 || !revision.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(crate::data_error("corpus revision is not a 40-digit git sha").into());
    }
    Ok(revision.to_owned())
}

fn corpus_sample(
    root: &Path,
    directory: &Path,
    tokenizer: &Tokenizer,
    timestamp: &str,
) -> AnyResult<(String, Counts)> {
    let revision = corpus_revision(root)?;
    let revision_note = format!("Corpora pinned at huggingface/tokbench-corpora revision {revision}.");
    let mut out = GoldenWriter::new(
        directory,
        "corpus_sample",
        timestamp,
        &[
            INVALID_UTF8_NOTE,
            "Each input is a valid UTF-8 prefix of at most 65536 bytes, split exactly like tokbench core::chunk with chunk_bytes=10240 and UTF-8 ends rounded upward to a character boundary.",
            &revision_note,
        ],
    )?;
    for &name in CORPORA {
        let text = fs::read_to_string(root.join(format!("fixtures/{name}.txt")))?;
        let mut prefix_end = 65_536.min(text.len());
        while !text.is_char_boundary(prefix_end) {
            prefix_end -= 1;
        }
        let prefix = &text[..prefix_end];
        if prefix.is_empty() {
            return Err(crate::data_error(format!("corpus {name} has an empty prefix")).into());
        }
        let mut start = 0;
        let mut chunk_index = 0;
        while start < prefix.len() {
            let mut end = (start + 10_240).min(prefix.len());
            while end < prefix.len() && !prefix.is_char_boundary(end) {
                end += 1;
            }
            out.write(
                tokenizer,
                &prefix[start..end],
                format!(
                    "corpus={name} revision={revision} chunk={chunk_index} start={start} end={end}"
                ),
            )?;
            start = end;
            chunk_index += 1;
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
    let directory = root.join("tests/fixtures/golden");
    fs::create_dir_all(&directory)?;
    let mut counts = BTreeMap::new();
    for result in [
        core_grammar(&directory, tokenizer, timestamp),
        unicode(&directory, tokenizer, timestamp),
        added_tokens(&directory, tokenizer, model, timestamp),
        pathological(&directory, tokenizer, timestamp),
        vocab_sample(&directory, tokenizer, model, timestamp),
        corpus_sample(root, &directory, tokenizer, timestamp),
    ] {
        let (name, category_counts) = result?;
        counts.insert(name, category_counts);
    }
    let root_manifest_path = directory.join("manifest.json");
    let mut root_manifest = json!({
        "oracle": crate::ORACLE_NAME,
        "model_sha256": crate::MODEL_SHA256,
        "generated_utc": timestamp,
        "counts": counts,
        "files": {
            "core_grammar": "core_grammar.jsonl",
            "unicode": "unicode.jsonl",
            "added_tokens": "added_tokens.jsonl",
            "pathological": "pathological.jsonl",
            "vocab_sample": "vocab_sample.jsonl",
            "corpus_sample": "corpus_sample.jsonl"
        },
        "tree_bytes": 0,
        "notes": [INVALID_UTF8_NOTE],
    });
    // The root manifest contributes to its own size. Three passes cover the
    // transition from the zero placeholder to a multi-digit decimal size.
    let mut tree_bytes = 0;
    for _ in 0..3 {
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
    if tree_bytes > 10_000_000 {
        return Err(crate::data_error(format!(
            "golden tree is {tree_bytes} bytes, exceeding the 10 MB budget"
        ))
        .into());
    }
    println!("golden_tree_bytes={tree_bytes}");
    Ok(())
}
