/// Scanner grammars are independent of model-level pipeline fingerprint names.
/// Integration maps each accepted model fingerprint to one of these variants.
pub const Grammar = enum {
    qwen,
    gpt2,
    llama3,
    deepseek_v4,
};

pub const qwen_regex =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|" ++
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|" ++
    "\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|" ++
    "\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

/// ByteLevel omits use_regex in GPT-2's JSON, so tokenizers 0.23.1 applies
/// this built-in pattern even though the model has no explicit Split node.
/// Contractions are case-sensitive. Newlines are ordinary whitespace; the last
/// alternative handles runs that cannot give back a scalar, including at EOF.
pub const gpt2_regex =
    "'s|'t|'re|'ve|'m|'ll|'d|" ++
    " ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|" ++
    "\\s+(?!\\S)|\\s+";

/// Unlike Qwen, Llama letters exclude marks and its punctuation class includes
/// them. The serialized regex and docs/models/llama-3.md are authoritative.
pub const llama3_regex =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|" ++
    "[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}|" ++
    " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|" ++
    "\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

pub const deepseek_digit_regex = "\\p{N}{1,3}";
pub const deepseek_cjk_regex = "[一-龥぀-ゟ゠-ヿ]+";

/// DeepSeek's stored third pattern contains literal CR and LF bytes. Ordinary
/// Zig string escapes construct those bytes here; the other regex escapes stay
/// backslash-letter pairs. Concatenation avoids multiline-string escape rules.
pub const deepseek_general_regex =
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|" ++
    "[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+|" ++
    " ?[\\p{P}\\p{S}]+[\r\n]*|" ++
    "\\s*[\r\n]+|\\s+(?!\\S)|\\s+";
