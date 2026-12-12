use sha2::{Digest, Sha256};
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use tokenizers::{
    NormalizedString, Normalizer, OffsetReferential, OffsetType, PreTokenizedString,
    PreTokenizer, Tokenizer,
};

type AnyResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root must resolve")
}

fn print_spans(model: &str, tokenizer: &Tokenizer, input: &str) -> AnyResult<()> {
    let mut normalized = NormalizedString::from(input);
    if let Some(normalizer) = tokenizer.get_normalizer() {
        normalizer.normalize(&mut normalized)?;
    }
    let mut pretokenized = PreTokenizedString::from(normalized);
    tokenizer
        .get_pre_tokenizer()
        .expect("every probed model has a pre-tokenizer")
        .pre_tokenize(&mut pretokenized)?;

    let splits = pretokenized.get_splits(OffsetReferential::Original, OffsetType::Byte);
    print!("{model}\t{input:?}\t");
    for (index, (_, (start, end), _)) in splits.into_iter().enumerate() {
        if index > 0 {
            print!(" | ");
        }
        print!("{:?}[{start}:{end}]", &input[start..end]);
    }
    println!();
    Ok(())
}

fn main() -> AnyResult<()> {
    let root = repo_root();
    let models = [
        ("qwen", "models/qwen35-4b/tokenizer.json"),
        ("gpt2", "vendor/tokbench/data/models/gpt2/tokenizer.json"),
        ("llama3", "vendor/tokbench/data/models/llama-3/tokenizer.json"),
        (
            "deepseek",
            "vendor/tokbench/data/models/deepseek-v4/tokenizer.json",
        ),
    ];
    let inputs = [
        "'\u{017f}a", "'\u{017f}s", "'\u{017f}t", "'\u{017f}re",
        "'\u{017f}ve", "'\u{017f}m", "'\u{017f}ll", "'\u{017f}d",
        "'sa", "'s", "'sta", "'SA", "'\u{1e9e}a", "'\u{00df}a",
    ];

    for (model, relative_path) in models {
        let path = root.join(relative_path);
        let source = fs::read(&path)?;
        println!("MODEL\t{model}\tsha256={:x}", Sha256::digest(&source));
        let tokenizer = Tokenizer::from_file(&path)?;
        for input in inputs {
            print_spans(model, &tokenizer, input)?;
        }
    }
    Ok(())
}
