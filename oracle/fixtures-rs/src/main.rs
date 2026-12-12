mod edge_probes;
mod fixtures;
mod probes;

use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use tokenizers::Tokenizer;

pub(crate) const MODEL_SHA256: &str =
    "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42";
pub(crate) const ORACLE_NAME: &str = "hf-tokenizers/tokenizers 0.23.1";
pub(crate) const VOCAB_LEN: usize = 248_044;
pub(crate) const ADDED_TOKEN_COUNT: usize = 26;
pub(crate) const MODEL_SNAPSHOT: &str = "1eef1f4e0bc57dec8f814d1e4c714c8e0065d261";

pub(crate) type AnyResult<T> = Result<T, Box<dyn Error>>;

#[derive(Debug, Deserialize)]
struct TokenizerJson {
    added_tokens: Vec<AddedTokenJson>,
    model: BpeJson,
}

#[derive(Debug, Deserialize)]
struct BpeJson {
    vocab: HashMap<String, u32>,
}

#[derive(Debug, Deserialize)]
struct AddedTokenJson {
    id: u32,
    content: String,
    special: bool,
}

#[derive(Debug)]
pub(crate) struct AddedToken {
    pub id: u32,
    pub content: String,
    pub special: bool,
}

#[derive(Debug)]
pub(crate) struct ModelData {
    pub vocab: Vec<String>,
    pub added: Vec<AddedToken>,
    pub byte_to_id: [u32; 256],
}

impl ModelData {
    fn load(json: &[u8]) -> AnyResult<Self> {
        let parsed: TokenizerJson = serde_json::from_slice(json)?;
        if parsed.model.vocab.len() != VOCAB_LEN {
            return Err(data_error(format!(
                "expected {VOCAB_LEN} vocabulary entries, found {}",
                parsed.model.vocab.len()
            ))
            .into());
        }
        if parsed.added_tokens.len() != ADDED_TOKEN_COUNT {
            return Err(data_error(format!(
                "expected {ADDED_TOKEN_COUNT} added tokens, found {}",
                parsed.added_tokens.len()
            ))
            .into());
        }

        let mut vocab = vec![String::new(); VOCAB_LEN];
        for (token, id) in &parsed.model.vocab {
            let index = *id as usize;
            if index >= VOCAB_LEN {
                return Err(data_error(format!("vocabulary id {id} is out of range")).into());
            }
            if !vocab[index].is_empty() {
                return Err(data_error(format!("duplicate vocabulary id {id}")).into());
            }
            vocab[index] = token.clone();
        }
        if let Some((id, _)) = vocab.iter().enumerate().find(|(_, token)| token.is_empty()) {
            return Err(data_error(format!("missing or empty vocabulary entry {id}")).into());
        }

        let mut byte_to_id = [u32::MAX; 256];
        for byte in 0u16..=255 {
            let symbol = byte_to_char(byte as u8).to_string();
            let id = parsed
                .model
                .vocab
                .get(&symbol)
                .copied()
                .ok_or_else(|| data_error(format!("missing byte symbol for 0x{byte:02x}")))?;
            byte_to_id[byte as usize] = id;
        }

        let mut added: Vec<AddedToken> = parsed
            .added_tokens
            .into_iter()
            .map(|token| AddedToken {
                id: token.id,
                content: token.content,
                special: token.special,
            })
            .collect();
        added.sort_by_key(|token| token.id);
        for (offset, token) in added.iter().enumerate() {
            let expected = VOCAB_LEN as u32 + offset as u32;
            if token.id != expected {
                return Err(data_error(format!(
                    "added token id {} does not equal expected {expected}",
                    token.id
                ))
                .into());
            }
        }

        Ok(Self {
            vocab,
            added,
            byte_to_id,
        })
    }

    pub fn added_by_id(&self, id: u32) -> Option<&AddedToken> {
        self.added.iter().find(|token| token.id == id)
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

pub(crate) fn byte_to_char(byte: u8) -> char {
    let direct = (33..=126).contains(&byte)
        || (161..=172).contains(&byte)
        || (174..=255).contains(&byte);
    if direct {
        return char::from(byte);
    }
    let missing_before = (0..byte).filter(|candidate| {
        !((33..=126).contains(candidate)
            || (161..=172).contains(candidate)
            || (174..=255).contains(candidate))
    });
    let index = missing_before.count() as u32;
    char::from_u32(256 + index).expect("GPT-2 byte symbols are valid Unicode")
}

pub(crate) fn vocab_token_bytes(token: &str) -> Option<Vec<u8>> {
    let mut bytes = Vec::with_capacity(token.len());
    for symbol in token.chars() {
        let mut found = None;
        for byte in 0u16..=255 {
            if byte_to_char(byte as u8) == symbol {
                found = Some(byte as u8);
                break;
            }
        }
        bytes.push(found?);
    }
    Some(bytes)
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root must resolve")
}

fn generated_utc() -> AnyResult<String> {
    let seconds = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs() as i64;
    let days = seconds.div_euclid(86_400);
    let second_of_day = seconds.rem_euclid(86_400);

    // Howard Hinnant's civil-from-days conversion, with the Unix epoch offset.
    let shifted = days + 719_468;
    let era = if shifted >= 0 {
        shifted
    } else {
        shifted - 146_096
    } / 146_097;
    let day_of_era = shifted - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096)
            / 365;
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

fn main() -> AnyResult<()> {
    let root = repo_root();
    let model_path = root.join("models/qwen35-4b/tokenizer.json");
    let json = fs::read(&model_path)?;
    let actual_sha256 = hex_encode(&Sha256::digest(&json));
    if actual_sha256 != MODEL_SHA256 {
        return Err(data_error(format!(
            "model SHA-256 mismatch: expected {MODEL_SHA256}, got {actual_sha256}"
        ))
        .into());
    }

    let tokenizer = Tokenizer::from_file(&model_path)
        .map_err(|error| data_error(format!("cannot load tokenizer: {error}")))?;
    let model = ModelData::load(&json)?;
    let timestamp = generated_utc()?;

    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match arguments.as_slice() {
        [] => {
            let probe_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("probes.json");
            probes::generate(&tokenizer, &model, &probe_path)?;
            fixtures::generate(&root, &tokenizer, &model, &timestamp)?;
            println!("model_sha256={actual_sha256}");
            println!("probes={}", probe_path.display());
        }
        [flag] if flag == "--edge-probes" => {
            edge_probes::generate(&root, &tokenizer, &model, &timestamp)?;
            println!("model_sha256={actual_sha256}");
        }
        _ => {
            return Err(data_error(
                "usage: cargo run --release --locked [-- --edge-probes]",
            )
            .into());
        }
    }
    Ok(())
}
