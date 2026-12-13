# Six-model performance summary

All runs use ReleaseFast, scalar engine defaults, fixed corpus bytes, nine measured iterations (or the count recorded in each per-model JSON), two warmups, and separate diagnostic passes. English is the primary comparison; Chinese isolates CJK behavior.

## Primary: English

| Model | Family | MB/s | Load ms | IPC | Cache miss % | Branch miss % | Backend stall % | Frontend stall % | L1D refill/byte | Piece-cache hit % | Top 3 sampled self-time functions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen35-4b | bpe_byte_level | 83.35 | 194.60 | 2.003 | 1.69 | 3.23 | 49.01 | 7.23 | 0.88463 | 44.69% | encode.encode.encodePreTokenImpl__func_973 (20.6%)<br>encode.bpe.lookupHashRank__func_150 (19.6%)<br>encode.scanner.qwenLetterRunEndFast__func_79 (8.5%) |
| gpt2 | bpe_byte_level | 89.50 | 34.14 | 3.635 | 1.34 | 1.87 | 34.11 | 6.87 | 0.69741 | 40.68% | encode.scanner.letterRunEnd (29.6%)<br>encode.encode.encodePreTokenImpl__func_973 (19.1%)<br>encode.bpe.lookupHashRank__func_150 (7.9%) |
| llama-3 | bpe_byte_level | 56.21 | 103.72 | 3.119 | 1.28 | 1.35 | 49.42 | 3.83 | 0.87049 | 28.91% | encode.scanner.letterRunEnd (33.6%)<br>encode.bpe.lookupHashRank__func_150 (17.5%)<br>encode.encode.encodeRanges__func_227 (14.6%) |
| deepseek-v4 | bpe_byte_level | 39.17 | 97.07 | 3.951 | 0.74 | 1.02 | 32.17 | 5.08 | 0.84989 | 29.59% | encode.scanner.letterRunEnd (29.4%)<br>encode.scanner.numberRunEnd (26.1%)<br>encode.encode.encodePreTokenImpl__func_973 (9.0%) |
| bert-base-uncased | wordpiece | 19.87 | 11.36 | 5.422 | 0.24 | 0.59 | 24.34 | 3.20 | 0.75571 | — (family) | wordpiece.wordpiece.encodeGap (47.2%)<br>wordpiece.nfd.appendDecomposed (17.4%)<br>mem.eql__func_50 (12.2%) |
| t5-base | unigram_sentencepiece | 7.61 | 25.85 | 1.587 | 3.51 | 1.81 | 61.23 | 4.60 | 12.78069 | — (family) | unigram.unigram.encodeGap (95.0%)<br>unicode.utf8Decode (2.4%)<br>unicode.utf8ValidateSlice (1.2%) |

## Secondary: Chinese

| Model | Family | MB/s | Load ms | IPC | Cache miss % | Branch miss % | Backend stall % | Frontend stall % | L1D refill/byte | Piece-cache hit % | Top 3 sampled self-time functions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen35-4b | bpe_byte_level | 17.64 | 173.33 | 2.477 | 1.12 | 3.88 | 28.59 | 11.03 | 2.94564 | 16.50% | encode.bpe.lookupHashRank__func_150 (30.6%)<br>encode.bpe.encodeReserved (30.5%)<br>encode.encode.encodePreTokenImpl__func_973 (8.5%) |
| gpt2 | bpe_byte_level | 56.03 | 32.30 | 3.251 | 0.49 | 3.22 | 26.73 | 8.59 | 0.35194 | 37.30% | encode.bpe.encodeReserved (41.6%)<br>encode.scanner.letterRunEnd (13.5%)<br>encode.encode.encodePreTokenImpl__func_973 (10.3%) |
| llama-3 | bpe_byte_level | 21.12 | 119.27 | 1.883 | 1.40 | 4.90 | 34.99 | 10.67 | 3.24667 | 7.58% | encode.bpe.lookupHashRank__func_150 (50.3%)<br>encode.bpe.runHeap__func_137 (24.3%)<br>encode.encode.encodeRanges__func_227 (7.6%) |
| deepseek-v4 | bpe_byte_level | 20.48 | 88.25 | 2.483 | 1.38 | 3.96 | 24.31 | 12.18 | 3.28417 | 6.55% | encode.bpe.encodeReserved (35.2%)<br>encode.bpe.lookupHashRank__func_150 (28.9%)<br>encode.encode.encodePreTokenImpl__func_973 (6.7%) |
| bert-base-uncased | wordpiece | 16.47 | 8.58 | 5.257 | 0.27 | 0.42 | 27.81 | 3.27 | 0.91193 | — (family) | wordpiece.wordpiece.encodeGap (45.0%)<br>wordpiece.nfd.appendDecomposed (14.3%)<br>mem.eql__func_50 (10.9%) |
| t5-base | unigram_sentencepiece | 42.85 | 35.48 | 4.211 | 0.81 | 0.70 | 39.36 | 3.51 | 0.72268 | — (family) | unigram.unigram.encodeGap (80.0%)<br>unicode.utf8ValidateSlice (10.2%)<br>unicode.utf8Decode (4.8%) |

## Cross-model findings

- **Where time goes:** each per-model report ranks coarse engine stages (BPE only) and the top 15 sampled self-time functions. The summary's top-three column identifies the process-wide hotspots, which can also include model loading because perf wraps the full process.
- **Piece-cache correctness:** every BPE diagnostic run records lookups, hits, insertions, replacements, length buckets, and hash reuse. Active hits and hash reuse demonstrate that the cache path is exercised; replacement rates expose direct-mapped pressure. WordPiece and Unigram correctly report `no piece cache (family)`.
- **Cold-cache scope:** `engine.reset` clears the piece cache before every throughput iteration and diagnostic pass. Hit percentages therefore measure reuse inside one corpus, not artificial cross-iteration hits.
- **Bottlenecks:** interpret IPC together with L1D refill, branch-miss, and backend/frontend stall rates. Low IPC with high backend stalls/refills points to data access; high branch misses point to unpredictable control flow. Fine stage timings include heavy per-piece clock overhead and are relative clues only.

### English bottleneck readout

- **qwen35-4b:** `pre_tokens` 68.9%, then `scanner` 23.6%; hottest self symbol `encode.encode.encodePreTokenImpl__func_973` at 20.6%. IPC 2.00, backend stalls 49.0%.
- **gpt2:** `pre_tokens` 47.9%, then `scanner` 46.7%; hottest self symbol `encode.scanner.letterRunEnd` at 29.6%. IPC 3.63, backend stalls 34.1%.
- **llama-3:** `pre_tokens` 50.8%, then `scanner` 45.0%; hottest self symbol `encode.scanner.letterRunEnd` at 33.6%. IPC 3.12, backend stalls 49.4%.
- **deepseek-v4:** `scanner` 67.2%, then `pre_tokens` 28.6%; hottest self symbol `encode.scanner.letterRunEnd` at 29.4%. IPC 3.95, backend stalls 32.2%.
- **bert-base-uncased:** no BPE stage profiler; hottest self symbol `wordpiece.wordpiece.encodeGap` at 47.2%. IPC 5.42, backend stalls 24.3%.
- **t5-base:** no BPE stage profiler; hottest self symbol `unigram.unigram.encodeGap` at 95.0%. IPC 1.59, backend stalls 61.2%.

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
- `deepseek-v4/chinese` still contains `[unknown]` frames after the unwind fallback; inspect its raw report before interpreting stack edges.
- `bert-base-uncased/english` still contains `[unknown]` frames after the unwind fallback; inspect its raw report before interpreting stack edges.
- `bert-base-uncased/chinese` still contains `[unknown]` frames after the unwind fallback; inspect its raw report before interpreting stack edges.
- `t5-base/english` still contains `[unknown]` frames after the unwind fallback; inspect its raw report before interpreting stack edges.
- `t5-base/chinese` still contains `[unknown]` frames after the unwind fallback; inspect its raw report before interpreting stack edges.
