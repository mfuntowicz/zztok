# llama-3 — english performance

## Scope and method

- Engine family: `bpe_byte_level`; vocabulary 128,000; merge entries 280,147.
- Corpus: `fixtures/english.txt` (5,247,644 bytes); 9 measured iterations after 2 warmups.
- Every measured encode calls `engine.reset`, so scratch capacity is retained but the piece cache starts cold. Repeats within the corpus can hit; previous iterations cannot.
- Throughput and engine stages are encode-only. Perf counters/samples cover model read, compile, warmup, and all measured encodes because perf wraps the whole process.
- Perf runs have all cache/BPE statistics disabled. Diagnostics are separate processes and never contribute to the throughput above.
- Sampling unwind: DWARF dwarf,512 fallback after [unknown] frames; FP reports retained as *.fp.txt.

## Throughput and load

| Metric | Value |
|---|---:|
| Median throughput | **85.962 MB/s** |
| Range | 82.931–89.919 MB/s |
| Median encode | 61.046 ms |
| IDs per iteration | 1,140,014 |
| Total encoded bytes / ids | 47,228,796 / 10,260,126 |
| Model load (read + compile) | 102.838 ms |
| Model read | 5.873 ms |
| Model compile | 96.965 ms |

## Hardware counters and bottleneck

| Metric | Value | Formula |
|---|---:|---|
| IPC | 1.932 | instructions / cpu_cycles |
| Cache-miss rate | 1.667% | cache-misses / cache-references |
| Branch-miss rate | 3.264% | branch-misses / br_pred |
| Backend stalls | 48.430% of cycles | stall_backend / cpu_cycles |
| Frontend stalls | 6.078% of cycles | stall_frontend / cpu_cycles |
| L1D refills per input byte | 0.881223 | l1d_cache_refill / encoded corpus bytes |

The dominant coarse engine stage is `pre_tokens` at 71.75% of its instrumented pass. The hottest sampled self-time symbol is `encode.bpe.lookupHashRank__func_206` (26.36%).

<details><summary>Raw counter values and perf multiplexing</summary>

| Event | Count | Runtime enabled |
|---|---:|---:|
| `cpu_cycles` | 3076359008 | 57.0% |
| `instructions` | 5941987807 | 57.0% |
| `l1d_cache` | 2381016703 | 58.0% |
| `l1d_cache_refill` | 41619121 | 58.0% |
| `stall_backend` | 1489888386 | 59.0% |
| `stall_frontend` | 186995498 | 59.0% |
| `br_mis_pred` | 39432739 | 59.0% |
| `br_pred` | 1254607302 | 50.0% |
| `cycles` | 3073852483 | 58.0% |
| `cache-references` | 2506910734 | 58.0% |
| `cache-misses` | 41783148 | 57.0% |
| `branch-misses` | 40945594 | 57.0% |

</details>

## Piece cache

The counters below are from one separate cold-cache diagnostic pass, not a timed iteration.

| Metric | Value |
|---|---:|
| Hit rate | 28.91% |
| Lookups / bytes | 60,232 / 499,852 |
| Hits / bytes / emitted ids | 17,416 / 137,848 / 40,042 |
| Insertions / bytes | 42,263 / 351,074 |
| Replacements | 38,168 (90.31% of insertions) |
| Hash reuses | 42,263 (100.00% of insertions) |
| Miss-path BPE bytes (lookup - hit bytes) | 362,004 |

Length histogram buckets are lookup counts for 1–2, 3–4, 5–8, 9–16, and 17+ bytes. Keys above 16 bytes bypass this cache.

| Pretoken bytes | Lookups | Share |
|---|---:|---:|
| 1–2 | 91 | 0.15% |
| 3–4 | 4,679 | 7.77% |
| 5–8 | 28,971 | 48.10% |
| 9–16 | 25,939 | 43.07% |
| 17+ | 552 | 0.92% |

**Cache use:** 17,416 hits confirm that cached ids are reused. Hash lending was reused on 100.00% of insertions. Replacements affected 90.31% of insertions; a high value indicates direct-mapped slot pressure, not a disabled cache.

## BPE counters

| Counter | Value |
|---|---:|
| `pre_token_count` | 42,816 |
| `input_byte_count` | 362,004 |
| `pre_token_length_max` | 60 |
| `merge_iteration_count` | 261,746 |
| `pair_candidate_count` | 1,425,669 |
| `bitmap_rejected_count` | 3,007 |
| `operand_filter_rejected_count` | 0 |
| `dense_hit_count` | 312,690 |
| `dense_miss_count` | 5,332 |
| `hash_hit_count` | 242,521 |
| `hash_miss_count` | 136,700 |
| `hash_hit_probe_count` | 257,268 |
| `hash_miss_probe_count` | 194,180 |
| `heap_push_count` | 17,459 |
| `heap_pop_count` | 17,459 |
| `heap_stale_pop_count` | 8,843 |

Derived: 6.11 merge iterations per BPE pretoken; 5.45 pair candidates per merge iteration; 36.05% hash-pair misses.

## Engine stage attribution

### Coarse pass

One representative cold-cache pass with cache/BPE counters enabled. These instrumented wall times are not the uninstrumented throughput samples.

| Stage | ms | % of instrumented total | Calls | ns/call |
|---|---:|---:|---:|---:|
| `validation` | 3.384 | 5.39% | 1 | 3384300.0 |
| `added_scan` | 0.364 | 0.58% | 1 | 364500.0 |
| `nfc_verdict` | 0.000 | 0.00% | 0 | 0.0 |
| `nfc_normalize` | 0.000 | 0.00% | 0 | 0.0 |
| `scanner` | 13.802 | 21.99% | 1 | 13801900.0 |
| `pre_tokens` | 45.031 | 71.75% | 1 | 45030799.0 |
| `output_copy` | 0.175 | 0.28% | 1 | 175499.0 |
| glue + clocks / residual | 0.006 | 0.01% | — | — |
| **total** | **62.763** | **100.00%** | — | — |

### Fine pre-token pass

Fine mode inserts per-piece clock calls and substantially inflates total time. Use it for relative cache/BPE/emission clues, not absolute production time.

| Stage | ms | % of instrumented total | Calls | ns/call |
|---|---:|---:|---:|---:|
| `cache_lookup` | 10.584 | 8.79% | 60,232 | 175.7 |
| `bpe` | 35.158 | 29.19% | 42,816 | 821.2 |
| `cache_insert` | 5.954 | 4.94% | 42,816 | 139.1 |
| `id_emit` | 2.559 | 2.12% | 17,416 | 146.9 |
| glue + clocks / residual | 66.209 | 54.96% | — | — |
| **total** | **120.464** | **100.00%** | — | — |

## Top 15 sampled self-time functions

User-only `cycles:u`, 999 Hz, no-children report. Percentages are samples attributed to the function itself, not its callees.

| Self time | Function |
|---:|---|
| 26.36% | `encode.bpe.lookupHashRank__func_206` |
| 20.30% | `encode.encode.encodeRanges__func_1025` |
| 9.44% | `encode.scanner.asciiRunEnd__func_1072` |
| 9.36% | `mem.eql__func_50` |
| 6.24% | `encode.scanner.splitWithGrammarOptions` |
| 5.57% | `encode.bpe.incrementalFlatCore__func_186` |
| 4.82% | `perf_model_report.encodeOnce` |
| 3.10% | `json.Scanner.next` |
| 1.81% | `encode.scanner.letterRunEnd` |
| 1.59% | `compiler.json.decodeByteLevel` |
| 1.42% | `model.worker.PieceCache.get` |
| 1.06% | `heap.SmpAllocator.free` |
| 0.91% | `array_list.Aligned(u32,null).append` |
| 0.89% | `encode.scanner.appendRange` |
| 0.87% | `compiler_rt.memcpy.memcpyFast` |

## Evidence files and caveats

- [Uninstrumented perf-stat JSON](llama-3.english.stat.json); [separate diagnostics JSON](llama-3.english.diagnostics.json).
- [perf stat CSV](llama-3.english.perf_stat.csv); [self report](llama-3.english.report.self.txt); [children report](llama-3.english.report.children.txt).
- Events: `cpu_cycles,instructions,l1d_cache,l1d_cache_refill,stall_backend,stall_frontend,br_mis_pred,br_pred,cycles,cache-references,cache-misses,branch-misses`.
- If runtime-enabled is below 100%, perf multiplexed the ARM PMU and scaled the count. Ratios remain useful but have additional sampling variance; raw values are retained above.
- ARM stall events are implementation-specific PMU signals, not a complete time breakdown; frontend and backend shares need not sum to 100%. WSL2 perf_event_paranoid=2 restricts kernel visibility, so sampling is explicitly user-only.
