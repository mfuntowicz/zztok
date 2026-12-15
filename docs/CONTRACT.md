# zztok internal contract (frozen)

This document is the integration contract between the parallel tracks. It is
frozen before dispatch; changes require orchestrator approval. Everything
here is normative: signatures, layouts, semantics, error taxonomy, style.

Authoritative references:
- C ABI: `include/zztok.h` (v2) — frozen.
- Model fixture: `models/qwen35-4b/tokenizer.json`,
  SHA-256 `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`.
- tokbench: `vendor/tokbench` @ `76d9f254678d52fb7bd8765b7a3af9eb4b91699e`.
- Assignment brief: the implementation-prompt markdown (milestones M0–M3).

## 1. Zig version and style

Zig **0.17.1** (`~/.zig/latest/zig`). 0.17-specific API rules (from the
project skills; violating these will not compile):

- `@backingInt(e)` / `@fromBackingInt(i)` replace `@intFromEnum`/`@enumFromInt`.
- Array repetition: `@splat(value)`, never `[1]T{v} ** n`.
- `@bitCast` is forbidden on `extern struct`/`extern union`; use `@ptrCast`.
- `std.heap.SafeAllocator` replaces `DebugAllocator`; tests deinit and assert
  zero leaks.
- `ArrayList`: `list.last()` returns `?T`; `list.last().?`; `list.lastPtr()`.
- Formatted allocation: `allocator.print(...)` / `arena.print(...)`, not
  `std.fmt.allocPrint`.
- `std.bit_set.Integer` (not `IntegerBitSet`); `.empty` / `.full` decls.
- `@import("builtin").target.cpu/.os/.abi` (not top-level fields).
- Build: `b.root` (not `b.build_root`); `run.addPassthruArgs()`; prefer
  `b.findProgramLazy`; `b.pathList(&.{...})` for fmt steps.
- `errdefer` cannot capture the error; refactor to helper + `catch |err|`.
- `void{}` is `{}`; `i0` is `u0`.

TigerStyle rules (mandatory):

- Explicit control flow; split compound conditions into nested ifs; state
  invariants positively (`if (index < length)`).
- Assertions detect programmer errors; pair them across paths;
  `comptime assert` relationships between constants.
- Loops and queues have fixed upper bounds; fail fast.
- Handle every error; never `_`-discard a `!` result.
- Explicitly sized integers (`u32`, `u64`) on data structures; `usize` only
  for lengths/indices where natural.
- Names: `camelCase` funcs, `PascalCase` types, `lower_with_underscores`
  vars; units/qualifiers in names (`cache_capacity_bytes_max`); same
  character count for related names (`source_offset`/`target_offset`).
- Functions small; `if`s up, `for`s down; hot loops extracted as standalone
  fns with primitive args (no `self`).
- Comments: full sentences, say why. Tests: description of goal + method.
- 4-space indent, ≤100 columns, `zig fmt` at integration (orchestrator runs
  it once per phase; subagents edit only).
- Zero dependencies beyond the Zig toolchain. Tooling as `tools/*.zig`.
- **Module-path rule (bit three times — frozen here):** with a compilation
  rooted at `src/root.zig` (module path = the `src/` tree), every Zig SOURCE
  import must resolve inside `src/`. `tests/` files may be entry points of
  their own runs (temp-root recipe) and may load fixtures via runtime file
  I/O from anywhere, but they must never be imported from `src/`, and
  `src/` files must never be imported from `tests/` without the repo-root
  temp-root launcher. Tools under `tools/` run via a repo-root launcher file
  (module path = repo root, so `../src/...` and `tools/...` both resolve).

## 2. Module layout and interfaces (frozen signatures)

```
src/root.zig        public API surface (wired by orchestrator at integration)
src/main.zig        CLI (T5)
src/compiler/json.zig      streaming tokenizer.json reader (T3)
src/compiler/compile.zig   parsed model -> Model (T3)
src/compiler/image.zig     image serialize/deserialize + validation (T3)
src/model/model.zig       Model struct (frozen below; T3 owns construction)
src/model/index.zig       runtime indexes: pair rank, bytes->id, bitmap (T3)
src/model/image.zig       (see compiler/image.zig above; single home:
                          src/model/image.zig — T3)
src/unicode/nfc.zig       NFD/NFC algorithms (T2)
src/unicode/nfc_tables.zig GENERATED (T2 via tools/gen_unicode.zig)
src/unicode/cat_tables.zig GENERATED (T2)
src/encode/scanner.zig    split-grammar scanner (T4)
src/encode/added.zig      added-token matcher (T4)
src/encode/bpe.zig        scalar BPE kernel (T4)
src/encode/encode.zig     orchestration (T4)
src/model/worker.zig      Worker + cache + scratch (T4)
src/decode/decode.zig     ids -> bytes (T5)
src/abi.zig               C ABI exports (T5)
src/simd/ascii.zig        NEON classifier (M2, later)
```

### 2.1 Model (src/model/model.zig) — immutable, thread-shareable

```zig
pub const Merge = extern struct {
    left_id: u32,  // vocab id of the left piece
    right_id: u32, // vocab id of the right piece
    result_id: u32, // vocab id of the merged piece (concat in vocab: verified)
};

pub const AddedToken = struct {
    id: u32,             // external id (>= vocab_len for this fixture)
    content: []const u8, // raw UTF-8 content, as in tokenizer.json
    special: bool,
    // normalized/lstrip/rstrip/single_word are all false in the pinned
    // fixture; the compiler REJECTS any other value (fail closed).
};

pub const Grammar = enum { gpt2_split_byte_level };
// The compiler accepts ONLY the pinned fixture's pipeline:
//   normalizer NFC, pre_tokenizer Sequence[Split(verbatim regex), ByteLevel
//   (add_prefix_space=false, trim_offsets=false, use_regex=false)],
//   model BPE byte-level with the 256 byte symbols present, byte_fallback
//   false, post_processor/decoder ByteLevel with the same flags,
//   all added tokens normalized=false+lstrip/rstrip/single_word=false.
// Anything else: error.UnsupportedPipeline. Never guess, never approximate.

pub const Model = struct {
    // --- cold data (owned slices; immutable after construction) ---
    vocab_strings: []const u8,   // packed pool of every vocab entry's bytes
    vocab_offsets: []const u32,  // len = vocab_len + 1; offsets into pool
    vocab_len: u32,
    merges: []const Merge,       // rank order: index == rank
    merge_len: u32,
    byte_to_id: [256]u32,        // byte value -> base token id
    added: []const AddedToken,   // sorted by content length DESC, then bytes
    added_len: u32,
    max_piece_len: u32,          // longest vocab entry in bytes
    grammar: Grammar,
    unicode_version: [4]u8,      // e.g. "15.1" — tables version used

    // --- runtime indexes (built once by index.zig; immutable) ---
    pair_rank: *const PairRank,   // (left_id, right_id) -> rank or none
    bytes_to_id: *const BytesToId, // piece bytes -> vocab id (exact)
    dense_pair_rank: *const DensePairRank, // 256*256 u32, first-round pairs
    boundary_bitmap: *const BoundaryBitmap, // 65536 bits

    pub fn vocabString(self: *const Model, id: u32) []const u8; // asserted id < vocab_len+added handling per §5
    // ... accessors as needed; construction via compiler.compile / image.load
};
```

`vocab_len` for the fixture = 248044; added ids 248044..248069 live OUTSIDE
`vocab_offsets` (added tokens are matched by content, decoded via `added`).
`vocabString(id)` covers `id < vocab_len`; decode of added ids uses the
`added` table; ids >= 248070 are invalid.

### 2.2 Indexes (src/model/index.zig)

```zig
pub const PairRank = struct {
    // Open-addressing hash: key = (left_id << 32) | right_id (u64),
    // value = rank (u32, index into merges) + sentinel NONE = 0xFFFFFFFF.
    // Load factor <= 0.5 at construction. Deterministic build order:
    // iterate merges in rank order, insert. Lookup O(1), exact (full key).
    pub fn build(allocator: std.mem.Allocator, merges: []const Merge) !*PairRank;
    pub fn rank(self: *const PairRank, left_id: u32, right_id: u32) u32; // NONE if absent
    pub fn deinit(self: *PairRank) void;
};

pub const BytesToId = struct {
    // Hash from piece bytes -> vocab id. Covers ALL vocab entries.
    // Exact membership: compare full bytes on hit (length + memcmp);
    // a fingerprint alone never proves membership.
    pub fn build(allocator: std.mem.Allocator, model_data: ...) !*BytesToId;
    pub fn get(self: *const BytesToId, bytes: []const u8) ?u32;
    pub fn deinit(self: *BytesToId) void;
};

pub const DensePairRank = struct {
    // [256*256]u32 rank for pairs of SINGLE-BYTE pieces:
    // dense_pair_rank[a*256 + b] = rank of merge (byte_to_id[a], byte_to_id[b])
    // or NONE. 256 KiB. Built from merges where left and right are both
    // single-byte vocab entries (verify: exactly 256*256 possible pairs,
    // the rest NONE).
    ranks: [256 * 256]u32, // allocated; never on stack
};

pub const BoundaryBitmap = struct {
    // 65536 bits = 8 KiB. bit (last_byte_of_left << 8 | first_byte_of_right)
    // set iff SOME merge exists whose left piece ends with that byte and
    // whose right piece starts with that byte. A CLEAR bit proves the
    // current adjacent pair cannot merge (necessary condition). A set bit
    // proves nothing.
    words: [8192]u8,
    pub fn mayMerge(self: *const BoundaryBitmap, last_byte: u8, first_byte: u8) bool;
};
```

Construction order at compile: parse JSON → build vocab/merges/added →
validate (merge result_id must exist in vocab and equal concat bytes; every
byte symbol present; ids dense 0..vocab_len-1; added ids >= vocab_len and
distinct) → build indexes → return Model. All validation failures are hard
errors with the offending item named.

### 2.3 Worker (src/model/worker.zig)

```zig
pub const Backend = enum { auto, scalar, neon }; // neon errors until M2 lands
pub const WorkerOptions = struct {
    cache_bytes: usize = 8 * 1024 * 1024, // pre-token cache bytes (64 B/entry); 0 = no cache alloc
    backend: Backend = .auto,
};

pub const EncodeError = error{
    OutOfMemory,
    SpaceLeft,      // out slice too small; use encodeSliceOutcome
    InvalidUtf8,
    Unsupported,
};

pub const Worker = struct {
    model: *const Model,
    // scratch: normalized text buffer, piece buffer, ids scratch,
    // cache: ?PieceCache (direct-mapped, exact-verify, deterministic
    // eviction; capacity 0 => null, zero allocation).

    pub fn init(model: *const Model, options: WorkerOptions) !Worker; // out-ptr init
    pub fn deinit(self: *Worker) void;
    pub fn reset(self: *Worker) void; // clear cache + transient state

    // Zero-allocation steady state: writes min(n, out.len) ids; reports the
    // full count via outcome. Never truncates silently.
    pub const SliceOutcome = union(enum) {
        ok: usize,          // ids written == out.len consumed fully? no:
                           // ok: n ids written, n <= out.len
        space_left: usize,  // required total capacity
    };
    pub fn encodeSlice(self: *Worker, text: []const u8, out: []u32) !SliceOutcome;

    // Allocating convenience (distinct API; allowed to allocate):
    pub fn encodeAppend(self: *Worker, text: []const u8, out: *std.ArrayList(u32)) !void;

    // Exact count-only API (runs the full pipeline semantics, no id writes):
    pub fn count(self: *Worker, text: []const u8) !usize;

    // Decode: ids -> bytes. Reference semantics: special tokens included.
    // Invalid id => error.InvalidId (fail closed, no partial output).
    pub fn decodeSlice(self: *Worker, ids: []const u32, out: []u8) !SliceOutcome2; // analogous
};
```

Threading: `Model` shared read-only; one `Worker` per thread; no locks, no
globals, no hidden pools on the encode path.

### 2.4 Unicode (src/unicode/)

```zig
// nfc.zig — UAX #15 canonical decomposition + composition.
pub fn nfd(allocator: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u8)) !void;
pub fn nfc(allocator: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u8)) !void;
pub fn isNfcQuickCheck(text: []const u8) bool; // conservative: true => already NFC
// Quick-check must be SOUND: if it returns true, NFC(text) == text.
// False negatives are fine (fall through to full path).

// cat_tables.zig (GENERATED) — range tables over code points:
pub fn isLetter(cp: u21) bool;    // \p{L}
pub fn isMark(cp: u21) bool;      // \p{M}
pub fn isNumber(cp: u21) bool;    // \p{N}
pub fn isWhiteSpace(cp: u21) bool; // White_Space property (\s in Rust regex unicode)
// Implementation: sorted range arrays + binary search, or bitmap for the
// BMP + sparse ranges for supplementary. Generated by tools/gen_unicode.zig.
```

NFC correctness gates (tests, T2 + integration):
- Vectors from Python `unicodedata.normalize('NFC'/'NFD', ...)` over:
  precomposed pairs, NFD inputs, combining sequences split across the 16-byte
  SIMD boundary (logical boundary only in scalar path), Hangul jamo sequences,
  reorder cases (combining class ordering), composition-exclusion cases,
  ASCII identity, empty input, multi-byte boundary cuts.
- Cross-check the full tokbench corpora text through oracle NFC vs ours
  (integration phase; recorded in DEV_BOOK).
- Unicode version: pinned to the version used by the `unicode-normalization`
  crate version resolved in `vendor/tokbench/Cargo.lock` (T2 reads the lock
  file, maps crate version → Unicode version via the crate's docs, downloads
  that exact UCD release, records URLs + SHA-256 in tools/gen_unicode.zig
  header and docs/qwen35.md).

### 2.5 Scanner (src/encode/scanner.zig)

Implements the pinned grammar EXACTLY (alternation priority as written):

```
(?i:'s|'t|'re|'ve|'m|'ll|'d)
 | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
 | \p{N}
 | ? ... see below
```

Verbatim regex from the fixture (do not retype from memory — read
tokenizer.json):

`(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`

Semantics (Rust `regex` crate, unicode mode, leftmost-first alternation,
`Isolated` behavior = each match is an independent split; no invert):

1. At each position, try alternatives IN ORDER; first match wins; advance
   past the match end. The scan must consume the entire input (every byte
   position is matched by some alternative — prove it in tests over the
   corpus; if a position matches nothing, that is a hard error, not a skip).
2. Alternative details:
   - A1 `(?i:'s|'t|'re|'ve|'m|'ll|'d)`: case-insensitive literal group; the
     `'` may be U+0027 only? — NO: probe the oracle whether the regex crate
     treats `(?i:...)` with Unicode case folding (e.g. U+02BC modifier letter
     apostrophe). Default hypothesis: ASCII `'` + ASCII letters, case-folded
     (so `'S`, `'Re` match). Oracle probe decides.
   - A2 `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+`: optional single char that is
     NOT \r, \n, letter, or number; then ONE OR MORE letters or marks.
     Greedy; the optional prefix is greedy (consumes if possible).
   - A3 `\p{N}`: exactly ONE number character (Nd/Nl/No) per match.
   - A4 ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`: optional single ASCII space
     (U+0020 — the regex uses a literal space, not `\s`), then one or more
     chars that are NOT whitespace/letter/mark/number, then zero or more
     \r\n. Greedy throughout.
   - A5 `\s*[\r\n]+`: zero or more whitespace, then one or more \r or \n
     (each \r and \n individually; `\s` includes \r\n). Greedy.
   - A6 `\s+(?!\S)`: one or more whitespace NOT followed by a non-whitespace
     char (i.e. trailing whitespace at end of input). Lookahead is zero-width.
   - A7 `\s+`: remaining whitespace runs.
3. `\s` = Unicode White_Space property (cat_tables). `\p{L}\p{M}\p{N}` =
   cat_tables. Code points, not bytes: the scanner walks UTF-8 decoded code
   points; matches are byte ranges into the input.
4. Scanner API:

```zig
pub const Split = struct { start: u32, end: u32 }; // byte range, half-open
pub fn split(allocator: std.mem.Allocator, text: []const u8,
              out: *std.ArrayList(Split)) !void; // all splits, in order, covering input
```

Performance note (M2, not now): scalar decode-first; NEON ASCII fast path
later must produce IDENTICAL splits — differential test scalar vs SIMD on
the full corpora.

### 2.6 Added-token matcher (src/encode/added.zig)

Hypothesis H1 (oracle probes settle it; `docs/oracle-semantics.md` is
authoritative): ALL 26 added tokens are matched against the RAW text before
normalization, left-to-right, longest-first among tokens matching at the
same position, non-overlapping; on a match the token is emitted as a single
id and scanning resumes after it; `special` affects only bookkeeping
(tokbench never auto-inserts). Content matched literally (byte compare),
`normalized=false` so no normalization applies to matched content.

Probe list for T1 (each against hf-tokenizers 0.23.1 via Tokenizer::from_file
on the pinned JSON, add_special_tokens=false):
- `<|im_start|>hello<|im_end|>`
- `<tool_call>` non-special alone and embedded: `x<tool_call>y`
- `<think>` embedded in text; adjacent `<tool_call></tool_call>`
- partial/typo variants: `<|im_star`, `<|im_start|extra`
- case variants where letters differ (should NOT match — literals)
- added token spanning what would be a split boundary: `<|endoftext|> < |im_start|>`
- overlap attempts: `<|im_start|<|im_start|>`
- NFC interaction: `e\u0301<|im_end|>` (does NFC apply to the non-added part?)
- `\u00e9` precomposed vs decomposed equivalence in ids
- empty string; whitespace-only; text that is only an added token
- add_special_tokens=true vs false delta (BOS/EOS auto-insert? probe config)
- decode(ids, false) with special ids present: exact output bytes
- decode with an added-token id (248058) present
- invalid id (250000) behavior: error vs replacement (probe; we fail closed)
- invalid UTF-8: not reachable via Rust &str; document as N/A for oracle,
  our API rejects with InvalidUtf8.

### 2.7 BPE kernel (src/encode/bpe.zig)

Exact algorithm per pre-token (byte slice `bytes`):

```
pieces: doubly linked list of (start, len) ranges into `bytes`,
        each carrying its current vocab id.
init:   one piece per byte, id = byte_to_id[b].
        (Equivalent to HF's initial split; pieces are maximal-merge seeds.)
loop:
  find the adjacent pair (p, q) with minimum merge rank:
    - candidate filter: boundary_bitmap.mayMerge(last_byte(p), first_byte(q))
      (clear => skip without rank lookup)
    - if both pieces are single bytes: rank = dense_pair_rank lookup
    - else: look up (id(p), id(q)) in pair_rank hash
  if minimum rank == NONE: stop.
  merge p, q into one piece (start=p.start, len=p.len+q.len),
  id = merges[rank].result_id.
  (Ties: ranks are unique per pair content; equal ranks cannot occur for
  distinct pairs. Repeated equal-rank adjacent pairs resolve left-to-right
  by iteration order — document in code.)
emit ids in piece order.
```

Invariant: ranks index `merges` directly; `merges[rank].result_id` is the
merged piece's vocab id (compiler verified concat equality). Complexity:
O(k·m) worst case per pre-token (k bytes, m merges) — fine for k ≤ ~64;
long-piece strategy (safe cuts, heap) is M3, with the scalar kernel as the
bounded fallback. Scratch growth bound: O(k) per pre-token, reused across
pre-tokens (worker scratch).

Piece cache (worker): key = pre-token bytes (hash), value = final id list
(copy into cache arena; bounded capacity, direct-mapped with exact byte
compare on hit, deterministic replace policy: newest wins). Cache hit ⇒
skip BPE for that pre-token. `cache_bytes = 0` ⇒ no cache structure at
all (the `-no-cache` ablation must show less heap). `cache_bytes` is the
cache size in bytes; one entry is `cache_entry_bytes` = 64 B (one cache
line, comptime-asserted) and the value must be a multiple of 64.

### 2.8 Decode (src/decode/decode.zig)

RESOLVED (integration): the vocab pool stores ALREADY-INVERTED raw token
bytes — the compiler inverts byte-level-unicode strings to bytes at compile
time. Decode appends `vocabString(id)` directly; `byte_inverse` remains a
Model field for CLI/introspection only. This keeps BytesToId hash keys
(raw piece bytes) consistent with the pool on the encode side. The sketch
below shows the logical steps; the byte-inverse conversion happens at
compile time, not decode time.

```
for id in ids:
  if id < vocab_len: string = vocabString(id)
  else if id is an added id: content = added.content (raw UTF-8)
  else: error.InvalidId
  map each byte-level-unicode char back to its byte (inverse of
  byte_to_unicode; compiler stores inverse table [256+] or computes via
  the stored byte_to_id strings — decode must handle ALL chars that appear
  in vocab strings; the inverse map is total over the chars used).
concatenate bytes; output is valid UTF-8 by construction of the fixture
(probe: oracle decode output for adversarial id sequences — partial
multi-byte sequences ACROSS token boundaries are legal and must concatenate
correctly; test spans of 1..3 ids).
```

Special tokens are INCLUDED (skip=false, reference policy). No UTF-8
replacement insertion unless the oracle does it for some input class (probe:
decode of ids whose bytes form invalid UTF-8 — e.g. id of byte 0x80 alone —
what does tokenizers produce? Record; match it or fail closed per oracle).

### 2.9 Image format (src/model/image.zig) — compiled model image v1

Little-endian, pointer-free, deterministic (no timestamps; compiler version
is a constant). Layout:

```
offset  size  field
0       8     magic: "ZZTOKIMG" + 0x00
8       4     schema_version u32 = 1
12      4     compiler_version u32 (major<<16 | minor<<8 | patch)
16      4     flags u32 (bit0 = portable image)
20      4     cpu_required u32 (0 = portable; nonzero = feature mask, reject
              on mismatch before dispatch)
24      32    src_sha256: SHA-256 of the source tokenizer.json bytes
56      4     section_count u32 (= 6)
60      4     reserved u32 = 0
64      64    header_checksum: CRC-32C over bytes [0, 64)
68..    --    (header totals 128 bytes; pad to 128)
128     N     section table: 6 x 24 bytes:
              { kind u32, reserved u32, offset u64, length u64 }
              kinds: 1=META 2=VOCAB_STRINGS 3=VOCAB_OFFSETS 4=MERGES
                     5=BYTE_TO_ID 6=ADDED
              offsets 16-byte aligned; sections ascending; last section end
              == file length (no trailing slack).
```

Section payloads:
- META: `unicode_version: [4]u8`, `grammar: u32`, `vocab_len: u32`,
  `merge_len: u32`, `added_len: u32`, `max_piece_len: u32`, `reserved: u32`
  (28 bytes, padded to 32).
- VOCAB_STRINGS: pool bytes (concatenation of all vocab entries in id order).
- VOCAB_OFFSETS: (vocab_len + 1) x u32.
- MERGES: merge_len x 12 bytes (left_id, right_id, result_id u32 LE).
- BYTE_TO_ID: 256 x u32.
- ADDED: `added_len x 20 bytes { id u32, content_off u32 (into ADDED payload
  after the table), content_len u32, flags u32 (bit0 special) }` followed by
  the concatenated content bytes.

Validation on load (all hard errors, named): magic, schema, checksum,
section bounds/alignment/ordering, offsets within sections, count/length
consistency (vocab_offsets len == vocab_len+1, monotone, within pool),
merge ids < vocab_len, byte_to_id values are single-byte vocab entries and
form a permutation over the 256 byte symbols, added ids >= vocab_len and
distinct, grammar recognized. Loading from a byte buffer and from a read-only
mapping must produce identical results (test). Repeated compilation of the
same input gives identical bytes (test).

### 2.10 CLI (src/main.zig)

```
zztok inspect   <tokenizer.json>            # dump manifest facts (JSON)
zztok compile   <tokenizer.json> [-o out]   # emit image v1 (default stdout? no: -o required or ./model.zztokimg)
zztok encode    <tokenizer.json|image> [--input f|-] [--json]   # ids
zztok decode    <tokenizer.json|image> [--ids f|-] [--json]     # bytes (hex/json)
zztok verify    <tokenizer.json> [--corpus f]  # self-check: encode->decode roundtrip + golden compare
```

Machine-readable output (`--json`) everywhere; files or stdin (`-`);
backend/cache options exposed (`--backend scalar|neon`, `--cache-bytes N`)
for testing per the brief.

## 3. Error taxonomy (Zig side)

```zig
pub const CompileError = error{
    InvalidJson, UnsupportedPipeline, UnsupportedGrammar,
    DuplicateEntry, OutOfMemory, InvalidVocab, InvalidMerges, InvalidAdded,
};
pub const LoadError = error{ BadImage, UnsupportedImage, OutOfMemory, ... };
```

C ABI maps: InvalidJson/InvalidVocab/... → ZZ_ERR_BAD_IMAGE or
ZZ_ERR_UNSUPPORTED_MODEL (model construction); OutOfMemory → ZZ_ERR_NOMEM;
SpaceLeft → ZZ_ERR_SPACE_LEFT; InvalidUtf8 → ZZ_ERR_INVALID_ARG;
InvalidId → ZZ_ERR_INVALID_ID. Fail closed everywhere: on error, output
buffers are untouched (out_len/required_* set; ids/bytes not partially
written).

## 4. Test requirements per track (gates, run by orchestrator)

- T2 unicode: vector tests (§2.4) + `zig test` green standalone.
- T3 compiler: fixture compile → all counts match jq-verified facts
  (vocab 248044, merges 247587, added 26, byte symbols complete); image
  round-trip identical; determinism; corrupt-image rejection cases;
  index lookups spot-checked against jq-extracted ground truth.
- T4 encode: scalar kernel unit tests on toy merge lists (exhaustive small
  alphabets, ordering traps like the brief's `abc` with `b+c` before `a+b`);
  scanner coverage tests (every corpus byte position consumed); differential
  vs golden fixtures once T1 lands (integration).
- T5 decode/ABI/CLI: decode round-trip vs fixtures; ABI smoke via C test
  program (`tests/c_smoke.c` compiled with the project C compiler); CLI
  golden comparisons; zero-alloc steady-state assertion with an instrumented
  allocator (counting allocator wrapper; encodeSlice/decodeSlice must show 0
  allocations after warmup with sufficient capacity).
- T1 oracle: fixtures committed under `tests/fixtures/golden/*.jsonl`
  (compact, redistributable: input bytes, settings, expected ids, expected
  decoded bytes, oracle version, source digest); semantics report
  `docs/oracle-semantics.md`; corpora fetched under `fixtures/` with pinned
  revision + SHA-256 manifest (`fixtures/MANIFEST.sha256`).
- T6 adapter: Rust crate compiles against the frozen header (cargo check is
  the orchestrator's gate, not the agent's); apply script produces a buildable
  patched tokbench worktree (orchestrator runs end-to-end).

## 6. Multi-model scope (user rescope, 2026-12-12)

zztok must support EVERY model in tokbench's matrix: qwen35-4b (primary),
gpt2, llama-3, deepseek-v4, bert-base-uncased, t5-base.

Fixtures: `vendor/tokbench/data/models/<name>/tokenizer.json`, fetched from
`hf-internal-testing/tokenizers-test-data` @
`d6602dc1b50ec5ebf37c4ba0787d5e166c538222` (per-file SHA-256 recorded in
`docs/models/<name>.md`).

### Family dispatch

- **bpe_byte_level** — qwen35-4b, gpt2, llama-3, deepseek-v4. Shares the
  T3/T4 core (vocab pool, merge indexes, BPE kernel, ByteLevel decode);
  per-model grammar + normalizer + added-token config selected at compile
  time by pipeline fingerprint.
- **wordpiece** — bert-base-uncased. New `src/wordpiece/` module
  (BertNormalizer, BertPreTokenizer, WordPiece greedy longest-match with
  `##` continuation, WordPiece decode, TemplateProcessing under no-specials).
- **unigram_sentencepiece** — t5-base. New `src/unigram/` +
  `src/sentencepiece/` modules (Precompiled chars-map normalizer,
  WhitespaceSplit + Metaspace pretokenizers, Unigram Viterbi decode-side
  semantics per oracle, TemplateProcessing, Metaspace decoder).

### Grammar registry (replaces the single-Grammar enum)

The compiler matches the pipeline config against a registry of known
fingerprints; anything unknown stays `UnsupportedPipeline` (fail closed).
Registry entries:

| fingerprint id | model | pipeline |
|---|---|---|
| `gpt2_split_byte_level` | qwen35-4b | NFC + Split(GPT-2/Qwen grammar) + ByteLevel |
| `gpt2_plain_byte_level` | gpt2 | ByteLevel-only pretokenizer (no Split!) — true behavior per oracle probes |
| `llama3_split_byte_level` | llama-3 | no normalizer + Split(`\p{N}{1,3}` digit-group grammar) + ByteLevel; postproc Sequence[ByteLevel(add_prefix_space=true, use_regex=true), TemplateProcessing] |
| `deepseek_v4_triple_split` | deepseek-v4 | empty normalizer Sequence + Split×3 sequential + ByteLevel; 1283 added tokens (id-space quirk per docs) |
| `bert_wordpiece` | bert-base-uncased | BertNormalizer + BertPreTokenizer + WordPiece + TemplateProcessing |
| `t5_unigram_sentencepiece` | t5-base | Precompiled chars-map + WhitespaceSplit + Metaspace + Unigram + TemplateProcessing + Metaspace decoder |

Authoritative per-model semantics: `docs/models/<name>.md` (inspection
tracks) + golden fixtures under `tests/fixtures/golden-<name>/`. The
differential gate is per-model identical to qwen35-4b's: every id equal to
the hf-tokenizers 0.23.1 oracle.

tokbench policy applies uniformly to all models: encode
`add_special_tokens=false` (TemplateProcessing inserts nothing), decode
`skip_special_tokens=false`.

## 7. Multi-model dispatch wiring (design, frozen for the integration track)

Goal: one C ABI, one CLI, six models. The optimization tracks own
src/model/worker.zig, src/encode/bpe.zig, src/model/index.zig until they
land; the wiring track must NOT need them — dispatch lives in NEW files plus
the compiler/encode/decode/CLI/root files it owns.

```
src/engine.zig (NEW — wiring track owns)
  pub const Kind = enum { bpe_byte_level, wordpiece, unigram_sentencepiece };
  pub const Engine = union(Kind) {
      bpe: struct { model: *bpe Model, worker: *Worker },   // existing path
      wordpiece: *wordpiece_root.Model,
      unigram: *unigram_root.Model,
  };
  pub fn compile(allocator, json_bytes) !Engine   // family detection + dispatch
  pub fn destroy(engine) void
  pub fn encode(engine, text, out_ids ArrayList) !void    // family dispatch
  pub fn decode(engine, ids, out_bytes ArrayList) !void
  pub fn count(engine, text) !usize               // BPE family; others = ids length after encode (no count-only shortcut yet — documented)
```

- **Family detection** (compile.zig/engine.zig): inspect the parsed pipeline —
  normalizer type + pre_tokenizer component types + model keys:
  - `model.merges` present + ByteLevel/Sequence pretokenizer → bpe_byte_level
    (grammar fingerprint selects qwen/gpt2/llama3/deepseek_v4; normalizer
    variant: NFC | none | empty-Sequence-identity).
  - `model.max_input_chars_per_word` + BertNormalizer/BertPreTokenizer →
    wordpiece (delegate: wordpiece/root.zig compileFromJson).
  - `model.unk_id` + Precompiled/WhitespaceSplit/Metaspace → unigram
    (delegate: unigram/root.zig compileFromJson).
  - Anything else → UnsupportedPipeline (fail closed, unchanged).
- **BPE model config extensions** (compile.zig + model.zig, additive):
  `grammar` enum gains gpt2_plain_byte_level (built-in case-SENSITIVE
  contractions, unbounded number runs), llama3_split_byte_level (digit
  grouping 1-3, no marks in A4 class), deepseek_v4_triple_split (three
  sequential stages, Isolated gap retention); `normalizer` field
  {nfc, none, identity}; added-token handling must support: gpt2's added id
  50256 OVERLAPPING the identical vocab entry, deepseek's alias added ids
  0..2 plus 128000..129279 (docs/models/*.md id-space sections are
  authoritative).
- **encode.zig orchestration**: normalizer mode switch (nfc per-gap / none /
  identity); grammar passed to scanner.splitWithGrammar; everything else
  (added-token scan, interleave) unchanged.
- **abi.zig**: the opaque worker handle wraps engine.zig's Engine (families
  other than bpe get a worker-less path; cache/backend options are BPE-only —
  non-BPE families ignore cache_bytes with a documented no-op, backend
  neon stays ZZ_ERR_INVALID_ARG until M2 lands).
- **CLI**: inspect/encode/decode/verify work for every family; `compile`
  (image) stays BPE-family-only until an image format exists for the others
  (documented limitation, not a stub).
- **Differential gates**: every model's golden tree (tests/fixtures/golden*/
  *) wired as root tests; tokbench matrix runs per model after wiring.

## 5. Integration rules

- Subagents EDIT ONLY: no builds, no tests, no formatters, no cargo/zig
  invocations. The orchestrator runs gates once per phase across the union.
- Each track owns exactly its listed paths; never edit another track's files
  (root.zig wiring and build.zig are orchestrator-owned until integration).
- Report deviations from this contract in the task output; do not silently
  reinterpret.
- Golden fixtures and corpora are data, not code: T1 owns them; T4/T5 consume
  by path.
- M1/M2 (model inspection tracks) own docs/models/*, oracle/fixtures-bpe-models/,
  oracle/fixtures-nlmodels/, and tests/fixtures/golden-<name>/ trees.