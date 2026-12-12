mod fixtures;
mod probes;

use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::error::Error;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

pub(crate) const ORACLE_NAME: &str = "hf-tokenizers/tokenizers 0.23.1";
pub(crate) const DATASET_NAME: &str = "hf-internal-testing/tokenizers-test-data";
pub(crate) const DATASET_REVISION: &str = "d6602dc1b50ec5ebf37c4ba0787d5e166c538222";
pub(crate) const GENERATED_UTC: &str = "2026-12-12T00:00:00Z";
pub(crate) const COMMAND: &str =
    "cd oracle/fixtures-nlmodels && cargo run --release --locked";
pub(crate) const INVALID_UTF8_NOTE: &str =
    "Invalid UTF-8 cannot cross the oracle's Rust &str encode API; no invalid UTF-8 encode vector is claimed.";

pub(crate) type AnyResult<T> = Result<T, Box<dyn Error>>;

#[derive(Clone, Copy)]
pub(crate) struct ModelSpec {
    pub name: &'static str,
    pub sha256: &'static str,
    pub vocab_len: usize,
    pub added_len: usize,
    pub family: &'static str,
}

pub(crate) const MODELS: &[ModelSpec] = &[
    ModelSpec {
        name: "bert-base-uncased",
        sha256: "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98",
        vocab_len: 30_522,
        added_len: 5,
        family: "WordPiece",
    },
    ModelSpec {
        name: "t5-base",
        sha256: "d2acde0d8d71dd30a711834b07781b9c89feaac33fd332f60507699282740066",
        vocab_len: 32_100,
        added_len: 103,
        family: "Unigram",
    },
];

#[derive(Debug, Deserialize)]
pub(crate) struct AddedToken {
    pub id: u32,
    pub content: String,
    pub special: bool,
    pub single_word: bool,
    pub lstrip: bool,
    pub rstrip: bool,
    pub normalized: bool,
}

#[derive(Debug)]
pub(crate) struct ModelData {
    pub vocab: Vec<String>,
    pub added: Vec<AddedToken>,
}

impl ModelData {
    fn load(json: &Value, spec: &ModelSpec) -> AnyResult<Self> {
        let model = json
            .get("model")
            .ok_or_else(|| data_error("tokenizer.json lacks model"))?;
        let vocab_json = model
            .get("vocab")
            .ok_or_else(|| data_error("tokenizer.json lacks model.vocab"))?;
        let mut vocab = vec![String::new(); spec.vocab_len];
        match vocab_json {
            Value::Object(entries) => {
                if entries.len() != spec.vocab_len {
                    return Err(data_error(format!(
                        "{}: expected {} vocabulary entries, found {}",
                        spec.name,
                        spec.vocab_len,
                        entries.len()
                    ))
                    .into());
                }
                for (token, id) in entries {
                    let id = id
                        .as_u64()
                        .ok_or_else(|| data_error("BERT vocabulary id is not an integer"))?;
                    let index = usize::try_from(id)?;
                    if index >= vocab.len() {
                        return Err(data_error(format!("vocabulary id {id} is out of range")).into());
                    }
                    if !vocab[index].is_empty() {
                        return Err(data_error(format!("duplicate vocabulary id {id}")).into());
                    }
                    vocab[index] = token.clone();
                }
            }
            Value::Array(entries) => {
                if entries.len() != spec.vocab_len {
                    return Err(data_error(format!(
                        "{}: expected {} vocabulary entries, found {}",
                        spec.name,
                        spec.vocab_len,
                        entries.len()
                    ))
                    .into());
                }
                for (index, entry) in entries.iter().enumerate() {
                    let pair = entry
                        .as_array()
                        .ok_or_else(|| data_error("Unigram vocabulary entry is not an array"))?;
                    if pair.len() != 2 || !pair[0].is_string() || !pair[1].is_number() {
                        return Err(data_error(format!(
                            "Unigram vocabulary entry {index} is not [string, score]"
                        ))
                        .into());
                    }
                    vocab[index] = pair[0].as_str().expect("checked string").to_owned();
                }
            }
            _ => return Err(data_error("model.vocab is neither an object nor an array").into()),
        }
        if let Some((id, _)) = vocab.iter().enumerate().find(|(_, token)| token.is_empty()) {
            return Err(data_error(format!("missing or empty vocabulary entry {id}")).into());
        }

        let mut added: Vec<AddedToken> = serde_json::from_value(
            json.get("added_tokens")
                .cloned()
                .ok_or_else(|| data_error("tokenizer.json lacks added_tokens"))?,
        )?;
        if added.len() != spec.added_len {
            return Err(data_error(format!(
                "{}: expected {} added tokens, found {}",
                spec.name,
                spec.added_len,
                added.len()
            ))
            .into());
        }
        added.sort_by_key(|token| token.id);
        for token in &added {
            if !token.special
                || token.single_word
                || token.lstrip
                || token.rstrip
                || token.normalized
            {
                return Err(data_error(format!(
                    "unexpected added-token flags for {} id {}",
                    token.content, token.id
                ))
                .into());
            }
            if token.id as usize >= vocab.len() {
                return Err(data_error(format!(
                    "added id {} lies outside the dense base vocabulary",
                    token.id
                ))
                .into());
            }
            if vocab[token.id as usize] != token.content {
                return Err(data_error(format!(
                    "added id {} content differs from the vocabulary entry",
                    token.id
                ))
                .into());
            }
        }
        Ok(Self { vocab, added })
    }

    pub fn token_id(&self, token: &str) -> AnyResult<u32> {
        self.vocab
            .iter()
            .position(|candidate| candidate == token)
            .map(|id| id as u32)
            .ok_or_else(|| data_error(format!("required vocabulary token {token:?} is absent")).into())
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

pub(crate) fn model_relative_path(spec: &ModelSpec) -> String {
    format!("vendor/tokbench/data/models/{}/tokenizer.json", spec.name)
}

pub(crate) fn write_pretty_json(path: &Path, value: &Value) -> AnyResult<()> {
    let mut writer = io::BufWriter::new(fs::File::create(path)?);
    serde_json::to_writer_pretty(&mut writer, value)?;
    io::Write::write_all(&mut writer, b"\n")?;
    io::Write::flush(&mut writer)?;
    Ok(())
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root must resolve")
}

fn write_sha256_manifest(root: &Path) -> AnyResult<()> {
    let mut paths = vec![
        "oracle/fixtures-nlmodels/probes.json".to_owned(),
    ];
    for spec in MODELS {
        paths.push(model_relative_path(spec));
        let directory = root.join(format!("tests/fixtures/golden-{}", spec.name));
        let mut files = Vec::new();
        for entry in fs::read_dir(directory)? {
            let entry = entry?;
            if entry.file_type()?.is_file() {
                files.push(entry.path());
            }
        }
        files.sort();
        for path in files {
            paths.push(path.strip_prefix(root)?.to_string_lossy().replace('\\', "/"));
        }
    }
    paths.sort();
    let mut output = String::new();
    for relative in paths {
        let digest = Sha256::digest(fs::read(root.join(&relative))?);
        output.push_str(&format!("{}  {}\n", hex_encode(&digest), relative));
    }
    fs::write(root.join("docs/models/nl-family.sha256"), output)?;
    Ok(())
}

fn main() -> AnyResult<()> {
    let root = repo_root();
    let mut probe_sets = Vec::new();
    for spec in MODELS {
        let model_path = root.join(model_relative_path(spec));
        let json_bytes = fs::read(&model_path)?;
        let actual_sha256 = hex_encode(&Sha256::digest(&json_bytes));
        if actual_sha256 != spec.sha256 {
            return Err(data_error(format!(
                "{} SHA-256 mismatch: expected {}, got {actual_sha256}",
                spec.name, spec.sha256
            ))
            .into());
        }
        let json: Value = serde_json::from_slice(&json_bytes)?;
        let model = ModelData::load(&json, spec)?;
        let tokenizer = Tokenizer::from_file(&model_path)
            .map_err(|error| data_error(format!("{}: cannot load tokenizer: {error}", spec.name)))?;
        let probes = probes::generate(&tokenizer, &model, spec)?;
        fixtures::generate(&root, &tokenizer, &model, spec)?;
        probe_sets.push((spec, probes));
        println!("model={} sha256={actual_sha256}", spec.name);
    }
    probes::write_sets(&root, &probe_sets)?;
    write_sha256_manifest(&root)?;
    Ok(())
}
