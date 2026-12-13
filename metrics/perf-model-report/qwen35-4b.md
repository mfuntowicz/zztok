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
| Median throughput | **83.350 MB/s** |
| Range | 67.526–89.019 MB/s |
| Median encode | 62.960 ms |
| IDs per iteration | 1,182,251 |
| Total encoded bytes / ids | 47,228,796 / 10,640,259 |
| Model load (read + compile) | 194.596 ms |
| Model read | 26.688 ms |
| Model compile | 167.908 ms |

## Hardware counters and bottleneck

| Metric | Value | Formula |
|---|---:|---|
| IPC | 2.003 | instructions / cpu_cycles |
| Cache-miss rate | 1.688% | cache-misses / cache-references |
| Branch-miss rate | 3.233% | branch-misses / br_pred |
| Backend stalls | 49.007% of cycles | stall_backend / cpu_cycles |
| Frontend stalls | 7.232% of cycles | stall_frontend / cpu_cycles |
| L1D refills per input byte | 0.884627 | l1d_cache_refill / encoded corpus bytes |

The dominant coarse engine stage is `pre_tokens` at 68.92% of its instrumented pass. The hottest sampled self-time symbol is `encode.encode.encodePreTokenImpl__func_973` (20.58%).

<details><summary>Raw counter values and perf multiplexing</summary>

| Event | Count | Runtime enabled |
|---|---:|---:|
| `cpu_cycles` | 3368624533 | 58.0% |
| `instructions` | 6746354005 | 58.0% |
| `l1d_cache` | 2543374940 | 58.0% |
| `l1d_cache_refill` | 41779853 | 58.0% |
| `stall_backend` | 1650849031 | 58.0% |
| `stall_frontend` | 243613641 | 58.0% |
| `br_mis_pred` | 47912342 | 58.0% |
| `br_pred` | 1455472563 | 49.0% |
| `cycles` | 3396678260 | 57.0% |
| `cache-references` | 2541025124 | 57.0% |
| `cache-misses` | 42898261 | 57.0% |
| `branch-misses` | 47060623 | 57.0% |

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
| `validation` | 3.215 | 5.33% | 1 | 3215002.0 |
| `added_scan` | 0.164 | 0.27% | 1 | 164400.0 |
| `nfc_verdict` | 0.993 | 1.65% | 1 | 993301.0 |
| `nfc_normalize` | 0.000 | 0.00% | 0 | 0.0 |
| `scanner` | 14.206 | 23.56% | 1 | 14206410.0 |
| `pre_tokens` | 41.557 | 68.92% | 1 | 41557431.0 |
| `output_copy` | 0.156 | 0.26% | 1 | 155700.0 |
| glue + clocks / residual | 0.004 | 0.01% | — | — |
| **total** | **60.296** | **100.00%** | — | — |

### Fine pre-token pass

Fine mode inserts per-piece clock calls and substantially inflates total time. Use it for relative cache/BPE/emission clues, not absolute production time.

| Stage | ms | % of instrumented total | Calls | ns/call |
|---|---:|---:|---:|---:|
| `cache_lookup` | 13.940 | 3.11% | 77,113 | 180.8 |
| `bpe` | 36.081 | 8.05% | 42,650 | 846.0 |
| `cache_insert` | 5.914 | 1.32% | 42,650 | 138.7 |
| `id_emit` | 149.645 | 33.39% | 1,044,621 | 143.3 |
| glue + clocks / residual | 242.587 | 54.13% | — | — |
| **total** | **448.167** | **100.00%** | — | — |

## Top 15 sampled self-time functions

User-only `cycles:u`, 999 Hz, no-children report. Percentages are samples attributed to the function itself, not its callees.

| Self time | Function |
|---:|---|
| 20.58% | `encode.encode.encodePreTokenImpl__func_973` |
| 19.63% | `encode.bpe.lookupHashRank__func_150` |
| 8.48% | `encode.scanner.qwenLetterRunEndFast__func_79` |
| 8.07% | `encode.bpe.incrementalFlatCore__func_235` |
| 7.34% | `mem.eql__func_50` |
| 6.23% | `encode.scanner.splitWithGrammarOptions` |
| 4.85% | `perf_model_report.encodeOnce` |
| 3.61% | `json.Scanner.next` |
| 2.56% | `model.worker.PieceCache.get` |
| 2.14% | `encode.bpe.incrementalFlatCore__func_130` |
| 1.48% | `encode.scanner.letterRunEnd` |
| 1.48% | `encode.scanner.appendRange` |
| 1.43% | `heap.SmpAllocator.free` |
| 1.25% | `compiler.json.decodeByteLevel` |
| 0.98% | `encode.encode.encodeRanges__func_972` |

## Evidence files and caveats

- [Uninstrumented perf-stat JSON](qwen35-4b.english.stat.json); [separate diagnostics JSON](qwen35-4b.english.diagnostics.json).
- [perf stat CSV](qwen35-4b.english.perf_stat.csv); [self report](qwen35-4b.english.report.self.txt); [children report](qwen35-4b.english.report.children.txt).
- Events: `cpu_cycles,instructions,l1d_cache,l1d_cache_refill,stall_backend,stall_frontend,br_mis_pred,br_pred,cycles,cache-references,cache-misses,branch-misses`.
- If runtime-enabled is below 100%, perf multiplexed the ARM PMU and scaled the count. Ratios remain useful but have additional sampling variance; raw values are retained above.
- ARM stall events are implementation-specific PMU signals, not a complete time breakdown; frontend and backend shares need not sum to 100%. WSL2 perf_event_paranoid=2 restricts kernel visibility, so sampling is explicitly user-only.
