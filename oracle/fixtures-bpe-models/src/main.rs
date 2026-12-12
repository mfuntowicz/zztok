mod fixtures;
mod probes;

use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use tokenizers::Tokenizer;

pub(crate) const ORACLE_NAME: &str = "hf-tokenizers/tokenizers 0.23.1";
pub(crate) const DATASET_NAME: &str = "hf-internal-testing/tokenizers-test-data";
pub(crate) const DATASET_REVISION: &str = "d6602dc1b50ec5ebf37c4ba0787d5e166c538222";
pub(crate) const GENERATION_COMMAND: &str =
    "cd oracle/fixtures-bpe-models && cargo run --release --locked";
pub(crate) type AnyResult<T> = Result<T, Box<dyn Error>>;

#[derive(Clone, Copy, Debug)]
pub(crate) struct ModelSpec {
    pub name: &'static str,
    pub sha256: &'static str,
    pub vocab_len: usize,
    pub merge_len: usize,
    pub added_len: usize,
}

pub(crate) const MODELS: &[ModelSpec] = &[
    ModelSpec {
        name: "gpt2",
        sha256: "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
        vocab_len: 50_257,
        merge_len: 50_000,
        added_len: 1,
    },
    ModelSpec {
        name: "llama-3",
        sha256: "76e48799b099d43365bd24ccd8ecc5aedac831718da780552f03b0a6eb4412aa",
        vocab_len: 128_000,
        merge_len: 280_147,
        added_len: 256,
    },
    ModelSpec {
        name: "deepseek-v4",
        sha256: "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf",
        vocab_len: 128_000,
        merge_len: 127_741,
        added_len: 1_283,
    },
];

#[derive(Debug, Deserialize)]
struct TokenizerJson {
    added_tokens: Vec<AddedTokenJson>,
    model: BpeJson,
    normalizer: Value,
    pre_tokenizer: Value,
    post_processor: Value,
    decoder: Value,
}

#[derive(Debug, Deserialize)]
struct BpeJson {
    vocab: HashMap<String, u32>,
    byte_fallback: Option<bool>,
    unk_token: Option<String>,
    fuse_unk: Option<bool>,
    ignore_merges: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct AddedTokenJson {
    id: u32,
    content: String,
    special: bool,
    normalized: bool,
    lstrip: bool,
    rstrip: bool,
    single_word: bool,
}

#[derive(Debug)]
pub(crate) struct AddedToken {
    pub id: u32,
    pub content: String,
    pub special: bool,
    pub normalized: bool,
    pub lstrip: bool,
    pub rstrip: bool,
    pub single_word: bool,
}

#[derive(Debug)]
pub(crate) struct ModelData {
    pub spec: ModelSpec,
    pub vocab: Vec<String>,
    pub added: Vec<AddedToken>,
    pub byte_to_id: [u32; 256],
    pub max_valid_id: u32,
    pub pipeline: Value,
    pub byte_fallback: Option<bool>,
    pub unk_token: Option<String>,
    pub fuse_unk: Option<bool>,
    pub ignore_merges: Option<bool>,
}

impl ModelData {
    fn load(spec: ModelSpec, json: &[u8]) -> AnyResult<Self> {
        let parsed: TokenizerJson = serde_json::from_slice(json)?;
        if parsed.model.vocab.len() != spec.vocab_len {
            return Err(data_error(format!(
                "{}: expected {} vocabulary entries, found {}",
                spec.name,
                spec.vocab_len,
                parsed.model.vocab.len()
            ))
            .into());
        }
        if parsed.added_tokens.len() != spec.added_len {
            return Err(data_error(format!(
                "{}: expected {} added tokens, found {}",
                spec.name,
                spec.added_len,
                parsed.added_tokens.len()
            ))
            .into());
        }

        let mut vocab = vec![String::new(); spec.vocab_len];
        for (token, id) in &parsed.model.vocab {
            let index = *id as usize;
            if index >= spec.vocab_len {
                return Err(data_error(format!(
                    "{}: vocabulary id {id} is out of range",
                    spec.name
                ))
                .into());
            }
            if !vocab[index].is_empty() {
                return Err(data_error(format!(
                    "{}: duplicate vocabulary id {id}",
                    spec.name
                ))
                .into());
            }
            vocab[index] = token.clone();
        }
        if let Some((id, _)) = vocab.iter().enumerate().find(|(_, token)| token.is_empty()) {
            return Err(data_error(format!(
                "{}: missing or empty vocabulary entry {id}",
                spec.name
            ))
            .into());
        }

        let mut byte_to_id = [u32::MAX; 256];
        for byte in 0u16..=255 {
            let symbol = byte_to_char(byte as u8).to_string();
            let id = parsed.model.vocab.get(&symbol).copied().ok_or_else(|| {
                data_error(format!("{}: missing byte symbol for 0x{byte:02x}", spec.name))
            })?;
            byte_to_id[byte as usize] = id;
        }

        let mut added: Vec<AddedToken> = parsed
            .added_tokens
            .into_iter()
            .map(|token| AddedToken {
                id: token.id,
                content: token.content,
                special: token.special,
                normalized: token.normalized,
                lstrip: token.lstrip,
                rstrip: token.rstrip,
                single_word: token.single_word,
            })
            .collect();
        added.sort_by_key(|token| token.id);
        for pair in added.windows(2) {
            if pair[0].id == pair[1].id {
                return Err(data_error(format!(
                    "{}: duplicate added-token id {}",
                    spec.name, pair[0].id
                ))
                .into());
            }
        }
        let max_valid_id = added
            .iter()
            .map(|token| token.id)
            .max()
            .unwrap_or(0)
            .max(spec.vocab_len as u32 - 1);
        let pipeline = json!({
            "normalizer": parsed.normalizer,
            "pre_tokenizer": parsed.pre_tokenizer,
            "post_processor": parsed.post_processor,
            "decoder": parsed.decoder,
        });

        Ok(Self {
            spec,
            vocab,
            added,
            byte_to_id,
            max_valid_id,
            pipeline,
            byte_fallback: parsed.model.byte_fallback,
            unk_token: parsed.model.unk_token,
            fuse_unk: parsed.model.fuse_unk,
            ignore_merges: parsed.model.ignore_merges,
        })
    }

    pub fn added_by_id(&self, id: u32) -> Option<&AddedToken> {
        self.added.iter().find(|token| token.id == id)
    }

    pub fn id_ranges(ids: impl Iterator<Item = u32>) -> Vec<Value> {
        let mut ids: Vec<u32> = ids.collect();
        ids.sort_unstable();
        ids.dedup();
        let mut ranges = Vec::new();
        let mut start = 0usize;
        while start < ids.len() {
            let mut end = start + 1;
            while end < ids.len() && ids[end] == ids[end - 1] + 1 {
                end += 1;
            }
            ranges.push(json!({
                "first": ids[start],
                "last": ids[end - 1],
                "count": end - start,
            }));
            start = end;
        }
        ranges
    }
}

pub(crate) fn data_error(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

pub(crate) fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

fn is_direct_byte(byte: u8) -> bool {
    (33..=126).contains(&byte) || (161..=172).contains(&byte) || (174..=255).contains(&byte)
}

pub(crate) fn byte_to_char(byte: u8) -> char {
    if is_direct_byte(byte) {
        return char::from(byte);
    }
    let code_point = match byte {
        0..=32 => 256 + u32::from(byte),
        127..=160 => 289 + u32::from(byte - 127),
        173 => 323,
        _ => unreachable!("the GPT-2 byte map has no other remapped bytes"),
    };
    char::from_u32(code_point).expect("GPT-2 byte symbols are valid Unicode")
}

fn char_to_byte(symbol: char) -> Option<u8> {
    let code_point = symbol as u32;
    if code_point <= 255 && is_direct_byte(code_point as u8) {
        return Some(code_point as u8);
    }
    match code_point {
        256..=288 => Some((code_point - 256) as u8),
        289..=322 => Some((127 + code_point - 289) as u8),
        323 => Some(173),
        _ => None,
    }
}

pub(crate) fn vocab_token_bytes(token: &str) -> Option<Vec<u8>> {
    let mut bytes = Vec::with_capacity(token.len());
    for symbol in token.chars() {
        bytes.push(char_to_byte(symbol)?);
    }
    Some(bytes)
}

pub(crate) fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root must resolve")
}

pub(crate) fn generated_utc() -> AnyResult<String> {
    let seconds = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs() as i64;
    let days = seconds.div_euclid(86_400);
    let second_of_day = seconds.rem_euclid(86_400);
    let shifted = days + 719_468;
    let era = if shifted >= 0 {
        shifted
    } else {
        shifted - 146_096
    } / 146_097;
    let day_of_era = shifted - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let mut year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_prime + 2) / 5 + 1;
    let month = month_prime + if month_prime < 10 { 3 } else { -9 };
    if month <= 2 {
        year += 1;
    }
    let hour = second_of_day / 3_600;
    let minute = (second_of_day % 3_600) / 60;
    let second = second_of_day % 60;
    Ok(format!(
        "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z"
    ))
}

fn write_sha256_file(root: &Path, model_paths: &[PathBuf]) -> AnyResult<()> {
    let mut paths = model_paths.to_vec();
    paths.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("probes.json"));
    for spec in MODELS {
        let directory = root.join(format!("tests/fixtures/golden-{}", spec.name));
        let mut category_paths = Vec::new();
        for entry in fs::read_dir(directory)? {
            let entry = entry?;
            if entry.file_type()?.is_file() {
                category_paths.push(entry.path());
            }
        }
        category_paths.sort();
        paths.extend(category_paths);
    }
    paths.sort();

    let mut output = String::new();
    for path in paths {
        let bytes = fs::read(&path)?;
        let relative = path.strip_prefix(root).map_err(|_| {
            data_error(format!("digest path {} is outside the repository", path.display()))
        })?;
        output.push_str(&hex_encode(&Sha256::digest(&bytes)));
        output.push_str("  ");
        output.push_str(&relative.to_string_lossy());
        output.push('\n');
    }
    fs::write(root.join("docs/models/bpe-family.sha256"), output)?;
    Ok(())
}

fn main() -> AnyResult<()> {
    let root = repo_root();
    let timestamp = generated_utc()?;
    let mut probe_models = Vec::new();
    let mut model_paths = Vec::new();

    for &spec in MODELS {
        let relative = format!("vendor/tokbench/data/models/{}/tokenizer.json", spec.name);
        let model_path = root.join(&relative);
        let json = fs::read(&model_path)?;
        let actual_sha256 = hex_encode(&Sha256::digest(&json));
        if actual_sha256 != spec.sha256 {
            return Err(data_error(format!(
                "{}: model SHA-256 mismatch: expected {}, got {actual_sha256}",
                spec.name, spec.sha256
            ))
            .into());
        }
        let tokenizer = Tokenizer::from_file(&model_path)
            .map_err(|error| data_error(format!("{}: cannot load tokenizer: {error}", spec.name)))?;
        let model = ModelData::load(spec, &json)?;
        probe_models.push(probes::generate(&tokenizer, &model)?);
        fixtures::generate(&root, &tokenizer, &model, &timestamp)?;
        model_paths.push(model_path);
        println!("{}: model_sha256={actual_sha256}", spec.name);
    }

    let probe_document = json!({
        "oracle": ORACLE_NAME,
        "oracle_dependency": "tokenizers = { version = \"=0.23.1\", default-features = false, features = [\"onig\"] }",
        "dataset": DATASET_NAME,
        "dataset_revision": DATASET_REVISION,
        "generation_command": GENERATION_COMMAND,
        "decode_skip_special_tokens": false,
        "models": probe_models,
    });
    let probe_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("probes.json");
    fs::write(&probe_path, serde_json::to_vec_pretty(&probe_document)?)?;
    write_sha256_file(&root, &model_paths)?;
    println!("probes={}", probe_path.display());
    Ok(())
}
