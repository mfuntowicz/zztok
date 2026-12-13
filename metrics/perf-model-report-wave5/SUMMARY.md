# Six-model performance summary

All runs use ReleaseFast, scalar engine defaults, fixed corpus bytes, nine measured iterations (or the count recorded in each per-model JSON), two warmups, and separate diagnostic passes. English is the primary comparison; Chinese isolates CJK behavior.

## Primary: English

| Model | Family | MB/s | Load ms | IPC | Cache miss % | Branch miss % | Backend stall % | Frontend stall % | L1D refill/byte | Piece-cache hit % | Top 3 sampled self-time functions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen35-4b | bpe_byte_level | 80.79 | 172.78 | 2.013 | 1.58 | 3.42 | 48.86 | 6.75 | 0.91383 | 44.69% | encode.bpe.lookupHashRank__func_206 (25.3%)<br>encode.encode.encodePreTokenImpl__func_1030 (20.2%)<br>encode.scanner.asciiRunEnd__func_1072 (7.0%) |
| gpt2 | bpe_byte_level | 112.47 | 35.78 | 2.481 | 2.37 | 5.15 | 30.54 | 7.79 | 0.51714 | 40.68% | encode.encode.encodePreTokenImpl__func_1030 (24.3%)<br>encode.bpe.lookupHashRank__func_206 (13.7%)<br>encode.scanner.asciiRunEnd__func_1072 (11.1%) |
| llama-3 | bpe_byte_level | 85.96 | 102.84 | 1.932 | 1.67 | 3.26 | 48.43 | 6.08 | 0.88122 | 28.91% | encode.bpe.lookupHashRank__func_206 (26.4%)<br>encode.encode.encodeRanges__func_1025 (20.3%)<br>encode.scanner.asciiRunEnd__func_1072 (9.4%) |
| deepseek-v4 | bpe_byte_level | 84.67 | 80.17 | 2.599 | 1.59 | 3.01 | 41.31 | 7.88 | 0.86481 | 29.59% | encode.scanner.splitWithGrammarOptions (20.6%)<br>encode.encode.encodePreTokenImpl__func_1030 (19.1%)<br>encode.bpe.lookupHashRank__func_206 (11.9%) |
| bert-base-uncased | wordpiece | 24.04 | 17.17 | 5.056 | 0.38 | 0.69 | 26.67 | 3.94 | 0.74455 | — (family) | wordpiece.wordpiece.encodeGap (57.8%)<br>wordpiece.nfd.appendDecomposed (21.1%)<br>wordpiece.utf8.append (6.2%) |
| t5-base | unigram_sentencepiece | 9.06 | 28.31 | 1.924 | 1.06 | 1.87 | 53.54 | 5.36 | 3.63727 | — (family) | unigram.unigram.encodeGap (93.5%)<br>unicode.utf8Decode (2.9%)<br>unicode.utf8ValidateSlice (1.6%) |

## Secondary: Chinese

| Model | Family | MB/s | Load ms | IPC | Cache miss % | Branch miss % | Backend stall % | Frontend stall % | L1D refill/byte | Piece-cache hit % | Top 3 sampled self-time functions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen35-4b | bpe_byte_level | 15.94 | 170.39 | 2.419 | 1.10 | 3.74 | 31.44 | 10.90 | 2.92625 | 16.50% | encode.bpe.lookupHashRank__func_206 (31.2%)<br>encode.bpe.encodeReserved (30.7%)<br>encode.encode.encodePreTokenImpl__func_1030 (9.3%) |
| gpt2 | bpe_byte_level | 52.66 | 25.19 | 3.121 | 0.46 | 3.04 | 31.01 | 9.29 | 0.38446 | 37.30% | encode.bpe.encodeReserved (43.0%)<br>encode.scanner.letterRunEnd (15.2%)<br>encode.encode.encodePreTokenImpl__func_1030 (11.2%) |
| llama-3 | bpe_byte_level | 21.73 | 124.05 | 1.740 | 1.46 | 5.00 | 34.01 | 10.59 | 3.19212 | 7.58% | encode.bpe.lookupHashRank__func_206 (49.1%)<br>encode.bpe.runHeap__func_193 (25.8%)<br>encode.encode.encodeRanges__func_1025 (7.8%) |
| deepseek-v4 | bpe_byte_level | 21.71 | 84.86 | 2.453 | 1.31 | 4.40 | 22.63 | 12.33 | 2.86879 | 6.55% | encode.bpe.encodeReserved (36.0%)<br>encode.bpe.lookupHashRank__func_206 (29.8%)<br>encode.encode.encodePreTokenImpl__func_1030 (7.6%) |
| bert-base-uncased | wordpiece | 19.28 | 15.92 | 4.851 | 0.37 | 0.51 | 32.46 | 3.10 | 0.93258 | — (family) | wordpiece.wordpiece.encodeGap (52.5%)<br>wordpiece.nfd.appendDecomposed (17.5%)<br>unicode.utf8Decode (8.2%) |
| t5-base | unigram_sentencepiece | 44.91 | 40.62 | 4.381 | 0.43 | 0.68 | 38.04 | 3.64 | 0.37671 | — (family) | unigram.unigram.encodeGap (79.3%)<br>unicode.utf8ValidateSlice (11.2%)<br>unicode.utf8Decode (4.4%) |

## Cross-model findings

- **Where time goes:** each per-model report ranks coarse engine stages (BPE only) and the top 15 sampled self-time functions. The summary's top-three column identifies the process-wide hotspots, which can also include model loading because perf wraps the full process.
- **Piece-cache correctness:** every BPE diagnostic run records lookups, hits, insertions, replacements, length buckets, and hash reuse. Active hits and hash reuse demonstrate that the cache path is exercised; replacement rates expose direct-mapped pressure. WordPiece and Unigram correctly report `no piece cache (family)`.
- **Cold-cache scope:** `engine.reset` clears the piece cache before every throughput iteration and diagnostic pass. Hit percentages therefore measure reuse inside one corpus, not artificial cross-iteration hits.
- **Bottlenecks:** interpret IPC together with L1D refill, branch-miss, and backend/frontend stall rates. Low IPC with high backend stalls/refills points to data access; high branch misses point to unpredictable control flow. Fine stage timings include heavy per-piece clock overhead and are relative clues only.

### English bottleneck readout

- **qwen35-4b:** `pre_tokens` 65.6%, then `scanner` 25.7%; hottest self symbol `encode.bpe.lookupHashRank__func_206` at 25.3%. IPC 2.01, backend stalls 48.9%.
- **gpt2:** `pre_tokens` 61.5%, then `scanner` 31.0%; hottest self symbol `encode.encode.encodePreTokenImpl__func_1030` at 24.3%. IPC 2.48, backend stalls 30.5%.
- **llama-3:** `pre_tokens` 71.7%, then `scanner` 22.0%; hottest self symbol `encode.bpe.lookupHashRank__func_206` at 26.4%. IPC 1.93, backend stalls 48.4%.
- **deepseek-v4:** `pre_tokens` 58.4%, then `scanner` 31.6%; hottest self symbol `encode.scanner.splitWithGrammarOptions` at 20.6%. IPC 2.60, backend stalls 41.3%.
- **bert-base-uncased:** no BPE stage profiler; hottest self symbol `wordpiece.wordpiece.encodeGap` at 57.8%. IPC 5.06, backend stalls 26.7%.
- **t5-base:** no BPE stage profiler; hottest self symbol `unigram.unigram.encodeGap` at 93.5%. IPC 1.92, backend stalls 53.5%.

### Piece-cache readout

Across all BPE passes, hash lending was reused on 100% of insertions in every BPE pass. This validates the get-to-put hash-reuse path; nonzero hits validate id reuse. Lookup volume and replacements are reported per pass below.

- **English:** hit rates 28.91–44.69%; lookups 60,232–77,113; replacements/insertions 90.26–90.73%. High replacement rates identify slot pressure.
- **Chinese:** hit rates 6.55–37.30%; lookups 171,928–282,096; replacements/insertions 89.90–92.84%. High replacement rates identify slot pressure.

## Perf caveats

- Host: `Linux-6.18.58.1-microsoft-standard-WSL2-aarch64-with-glibc2.44`; perf data were collected under WSL2 with `perf_event_paranoid=2`. Kernel symbols are restricted; sampling used `cycles:u`.
- Frame pointers and debug symbols were enabled. Any `[unknown]` frames triggered a DWARF `dwarf,512` retry; each report records whether that fallback ran and retains FP reports.
- ARM PMU events can be multiplexed. Counts are perf-scaled when runtime-enabled is below 100%; the raw CSV and per-event runtime percentages are evidence for judging counter quality.
- Process-wide counters include model read/compile and warmup, whereas MB/s and engine stage timings cover encode only. This distinction matters most for small/fast-loading models.
- `qwen35-4b/english` still contains `[unknown]` frames after the unwind fallback; inspect its raw report before interpreting stack edges.
- `qwen35-4b/chinese` still contains `[unknown]` frames after the unwind fallback; inspect its raw report before interpreting stack edges.
- `gpt2/english` still contains `[unknown]` frames after the unwind fallback; inspect its raw report before interpreting stack edges.
- `gpt2/chinese` still contains `[unknown]` frames after the unwind fallback; inspect its raw report before interpreting stack edges.
- `llama-3/english` still contains `[unknown]` frames after the unwind fallback; inspect its raw report before interpreting stack edges.
- `llama-3/chinese` still contains `[unknown]` frames after the unwind fallback; inspect its raw report before interpreting stack edges.
- `deepseek-v4/english` still contains `[unknown]` frames after the unwind fallback; inspect its raw report before interpreting stack edges.
- `bert-base-uncased/english` still contains `[unknown]` frames after the unwind fallback; inspect its raw report before interpreting stack edges.
- `bert-base-uncased/chinese` still contains `[unknown]` frames after the unwind fallback; inspect its raw report before interpreting stack edges.
- `t5-base/english` still contains `[unknown]` frames after the unwind fallback; inspect its raw report before interpreting stack edges.
- `t5-base/chinese` still contains `[unknown]` frames after the unwind fallback; inspect its raw report before interpreting stack edges.
