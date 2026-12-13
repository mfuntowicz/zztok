# qwen35-4b — english performance

## Scope and method

- Engine family: `bpe_byte_level`; vocabulary 248,044; merge entries 247,587.
- Corpus: `fixtures/english.txt` (5,247,644 bytes); 9 measured iterations after 2 warmups.
- Every measured encode calls `engine.reset`, so scratch capacity is retained but the piece cache starts cold. Repeats within the corpus can hit; previous iterations cannot.
- Throughput and engine stages are encode-only. Perf counters/samples cover model read, compile, warmup, and all measured encodes because perf wraps the whole process.
- Perf runs have all cache/BPE statistics disabled. Diagnostics are separate processes and never contribute to the throughput above.
- Sampling unwind: DWARF dwarf,512 fallback after [unknown] frames; FP reports retained as *.fp.txt.

## Throughput and load

| Metric | Value |
|---|---:|
| Median throughput | **80.791 MB/s** |
| Range | 72.842–84.941 MB/s |
| Median encode | 64.954 ms |
| IDs per iteration | 1,182,251 |
| Total encoded bytes / ids | 47,228,796 / 10,640,259 |
| Model load (read + compile) | 172.781 ms |
| Model read | 6.226 ms |
| Model compile | 166.554 ms |

## Hardware counters and bottleneck

| Metric | Value | Formula |
|---|---:|---|
| IPC | 2.013 | instructions / cpu_cycles |
| Cache-miss rate | 1.583% | cache-misses / cache-references |
| Branch-miss rate | 3.415% | branch-misses / br_pred |
| Backend stalls | 48.861% of cycles | stall_backend / cpu_cycles |
| Frontend stalls | 6.754% of cycles | stall_frontend / cpu_cycles |
| L1D refills per input byte | 0.913830 | l1d_cache_refill / encoded corpus bytes |

The dominant coarse engine stage is `pre_tokens` at 65.56% of its instrumented pass. The hottest sampled self-time symbol is `encode.bpe.lookupHashRank__func_206` (25.27%).

<details><summary>Raw counter values and perf multiplexing</summary>

| Event | Count | Runtime enabled |
|---|---:|---:|
| `cpu_cycles` | 3417733636 | 58.0% |
| `instructions` | 6878367511 | 58.0% |
| `l1d_cache` | 2525162872 | 58.0% |
| `l1d_cache_refill` | 43159085 | 58.0% |
| `stall_backend` | 1669946149 | 58.0% |
| `stall_frontend` | 230845550 | 58.0% |
| `br_mis_pred` | 47115922 | 58.0% |
| `br_pred` | 1385835243 | 49.0% |
| `cycles` | 3424781869 | 58.0% |
| `cache-references` | 2554230757 | 58.0% |
| `cache-misses` | 40421799 | 58.0% |
| `branch-misses` | 47329630 | 57.0% |

</details>

## Piece cache

The counters below are from one separate cold-cache diagnostic pass, not a timed iteration.

| Metric | Value |
|---|---:|
| Hit rate | 44.69% |
| Lookups / bytes | 77,113 / 533,685 |
| Hits / bytes / emitted ids | 34,463 / 174,041 / 73,634 |
| Insertions / bytes | 42,042 / 347,750 |
| Replacements | 37,947 (90.26% of insertions) |
| Hash reuses | 42,042 (100.00% of insertions) |
| Miss-path BPE bytes (lookup - hit bytes) | 359,644 |

Length histogram buckets are lookup counts for 1–2, 3–4, 5–8, 9–16, and 17+ bytes. Keys above 16 bytes bypass this cache.

| Pretoken bytes | Lookups | Share |
|---|---:|---:|
| 1–2 | 15,126 | 19.62% |
| 3–4 | 6,891 | 8.94% |
| 5–8 | 28,759 | 37.29% |
| 9–16 | 25,729 | 33.37% |
| 17+ | 608 | 0.79% |

**Cache use:** 34,463 hits confirm that cached ids are reused. Hash lending was reused on 100.00% of insertions. Replacements affected 90.26% of insertions; a high value indicates direct-mapped slot pressure, not a disabled cache.

## BPE counters

| Counter | Value |
|---|---:|
| `pre_token_count` | 42,650 |
| `input_byte_count` | 359,644 |
| `pre_token_length_max` | 60 |
| `merge_iteration_count` | 261,185 |
| `pair_candidate_count` | 1,414,174 |
| `bitmap_rejected_count` | 4,303 |
| `operand_filter_rejected_count` | 0 |
| `dense_hit_count` | 309,933 |
| `dense_miss_count` | 5,210 |
| `hash_hit_count` | 251,275 |
| `hash_miss_count` | 126,171 |
| `hash_hit_probe_count` | 270,536 |
| `hash_miss_probe_count` | 290,234 |
| `heap_push_count` | 19,771 |
| `heap_pop_count` | 19,771 |
| `heap_stale_pop_count` | 10,148 |

Derived: 6.12 merge iterations per BPE pretoken; 5.41 pair candidates per merge iteration; 33.43% hash-pair misses.

## Engine stage attribution

### Coarse pass

One representative cold-cache pass with cache/BPE counters enabled. These instrumented wall times are not the uninstrumented throughput samples.

| Stage | ms | % of instrumented total | Calls | ns/call |
|---|---:|---:|---:|---:|
| `validation` | 4.454 | 6.39% | 1 | 4453899.0 |
| `added_scan` | 0.282 | 0.40% | 1 | 281600.0 |
| `nfc_verdict` | 1.189 | 1.71% | 1 | 1189399.0 |
| `nfc_normalize` | 0.000 | 0.00% | 0 | 0.0 |
| `scanner` | 17.881 | 25.66% | 1 | 17880897.0 |
| `pre_tokens` | 45.687 | 65.56% | 1 | 45687492.0 |
| `output_copy` | 0.190 | 0.27% | 1 | 189500.0 |
| glue + clocks / residual | 0.004 | 0.01% | — | — |
| **total** | **69.687** | **100.00%** | — | — |

### Fine pre-token pass

Fine mode inserts per-piece clock calls and substantially inflates total time. Use it for relative cache/BPE/emission clues, not absolute production time.

| Stage | ms | % of instrumented total | Calls | ns/call |
|---|---:|---:|---:|---:|
| `cache_lookup` | 14.410 | 3.20% | 77,113 | 186.9 |
| `bpe` | 37.004 | 8.21% | 42,650 | 867.6 |
| `cache_insert` | 6.246 | 1.39% | 42,650 | 146.4 |
| `id_emit` | 158.126 | 35.07% | 1,044,621 | 151.4 |
| glue + clocks / residual | 235.078 | 52.14% | — | — |
| **total** | **450.865** | **100.00%** | — | — |

## Top 15 sampled self-time functions

User-only `cycles:u`, 999 Hz, no-children report. Percentages are samples attributed to the function itself, not its callees.

| Self time | Function |
|---:|---|
| 25.27% | `encode.bpe.lookupHashRank__func_206` |
| 20.25% | `encode.encode.encodePreTokenImpl__func_1030` |
| 7.03% | `encode.scanner.asciiRunEnd__func_1072` |
| 6.42% | `mem.eql__func_50` |
| 5.98% | `encode.scanner.splitWithGrammarOptions` |
| 5.87% | `encode.bpe.incrementalFlatCore__func_291` |
| 4.56% | `perf_model_report.encodeOnce` |
| 3.93% | `json.Scanner.next` |
| 2.31% | `model.worker.PieceCache.get` |
| 1.97% | `encode.bpe.incrementalFlatCore__func_186` |
| 1.66% | `compiler.json.decodeByteLevel` |
| 1.39% | `encode.encode.encodeRanges__func_1029` |
| 1.38% | `encode.scanner.appendRange` |
| 1.27% | `encode.scanner.letterRunEnd` |
| 1.26% | `encode.scanner.qwenPunctuationEndFast__func_1094` |

## Evidence files and caveats

- [Uninstrumented perf-stat JSON](qwen35-4b.english.stat.json); [separate diagnostics JSON](qwen35-4b.english.diagnostics.json).
- [perf stat CSV](qwen35-4b.english.perf_stat.csv); [self report](qwen35-4b.english.report.self.txt); [children report](qwen35-4b.english.report.children.txt).
- Events: `cpu_cycles,instructions,l1d_cache,l1d_cache_refill,stall_backend,stall_frontend,br_mis_pred,br_pred,cycles,cache-references,cache-misses,branch-misses`.
- If runtime-enabled is below 100%, perf multiplexed the ARM PMU and scaled the count. Ratios remain useful but have additional sampling variance; raw values are retained above.
- ARM stall events are implementation-specific PMU signals, not a complete time breakdown; frontend and backend shares need not sum to 100%. WSL2 perf_event_paranoid=2 restricts kernel visibility, so sampling is explicitly user-only.
