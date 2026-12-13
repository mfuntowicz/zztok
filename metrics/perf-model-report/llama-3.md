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
| Median throughput | **56.205 MB/s** |
| Range | 50.449–59.012 MB/s |
| Median encode | 93.365 ms |
| IDs per iteration | 1,140,014 |
| Total encoded bytes / ids | 47,228,796 / 10,260,126 |
| Model load (read + compile) | 103.716 ms |
| Model read | 6.657 ms |
| Model compile | 97.058 ms |

## Hardware counters and bottleneck

| Metric | Value | Formula |
|---|---:|---|
| IPC | 3.119 | instructions / cpu_cycles |
| Cache-miss rate | 1.278% | cache-misses / cache-references |
| Branch-miss rate | 1.349% | branch-misses / br_pred |
| Backend stalls | 49.421% of cycles | stall_backend / cpu_cycles |
| Frontend stalls | 3.834% of cycles | stall_frontend / cpu_cycles |
| L1D refills per input byte | 0.870494 | l1d_cache_refill / encoded corpus bytes |

The dominant coarse engine stage is `pre_tokens` at 50.85% of its instrumented pass. The hottest sampled self-time symbol is `encode.scanner.letterRunEnd` (33.58%).

<details><summary>Raw counter values and perf multiplexing</summary>

| Event | Count | Runtime enabled |
|---|---:|---:|
| `cpu_cycles` | 4414819386 | 58.0% |
| `instructions` | 13768796627 | 58.0% |
| `l1d_cache` | 3293202879 | 58.0% |
| `l1d_cache_refill` | 41112379 | 58.0% |
| `stall_backend` | 2181848538 | 58.0% |
| `stall_frontend` | 169268395 | 58.0% |
| `br_mis_pred` | 34530725 | 58.0% |
| `br_pred` | 2724244205 | 49.0% |
| `cycles` | 4330011258 | 58.0% |
| `cache-references` | 3308055313 | 58.0% |
| `cache-misses` | 42272413 | 58.0% |
| `branch-misses` | 36745043 | 58.0% |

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
| `validation` | 3.291 | 3.58% | 1 | 3291300.0 |
| `added_scan` | 0.249 | 0.27% | 1 | 249100.0 |
| `nfc_verdict` | 0.000 | 0.00% | 0 | 0.0 |
| `nfc_normalize` | 0.000 | 0.00% | 0 | 0.0 |
| `scanner` | 41.284 | 44.96% | 1 | 41284093.0 |
| `pre_tokens` | 46.688 | 50.85% | 1 | 46687693.0 |
| `output_copy` | 0.304 | 0.33% | 1 | 303799.0 |
| glue + clocks / residual | 0.005 | 0.01% | — | — |
| **total** | **91.821** | **100.00%** | — | — |

### Fine pre-token pass

Fine mode inserts per-piece clock calls and substantially inflates total time. Use it for relative cache/BPE/emission clues, not absolute production time.

| Stage | ms | % of instrumented total | Calls | ns/call |
|---|---:|---:|---:|---:|
| `cache_lookup` | 10.205 | 7.20% | 60,232 | 169.4 |
| `bpe` | 30.297 | 21.38% | 42,816 | 707.6 |
| `cache_insert` | 5.821 | 4.11% | 42,816 | 136.0 |
| `id_emit` | 2.731 | 1.93% | 17,416 | 156.8 |
| glue + clocks / residual | 92.644 | 65.38% | — | — |
| **total** | **141.698** | **100.00%** | — | — |

## Top 15 sampled self-time functions

User-only `cycles:u`, 999 Hz, no-children report. Percentages are samples attributed to the function itself, not its callees.

| Self time | Function |
|---:|---|
| 33.58% | `encode.scanner.letterRunEnd` |
| 17.54% | `encode.bpe.lookupHashRank__func_150` |
| 14.61% | `encode.encode.encodeRanges__func_227` |
| 5.86% | `mem.eql__func_50` |
| 5.63% | `encode.bpe.incrementalFlatCore__func_130` |
| 3.70% | `perf_model_report.encodeOnce` |
| 2.34% | `encode.scanner.contractionEnd` |
| 2.17% | `encode.scanner.isPunctuationTarget` |
| 1.56% | `json.Scanner.next` |
| 1.56% | `encode.scanner.numberRunEnd` |
| 1.48% | `model.worker.PieceCache.get` |
| 1.24% | `encode.scanner.punctuationEnd` |
| 1.04% | `compiler.json.decodeByteLevel` |
| 0.91% | `array_list.Aligned(u32,null).append` |
| 0.80% | `encode.scanner.appendRange` |

## Evidence files and caveats

- [Uninstrumented perf-stat JSON](llama-3.english.stat.json); [separate diagnostics JSON](llama-3.english.diagnostics.json).
- [perf stat CSV](llama-3.english.perf_stat.csv); [self report](llama-3.english.report.self.txt); [children report](llama-3.english.report.children.txt).
- Events: `cpu_cycles,instructions,l1d_cache,l1d_cache_refill,stall_backend,stall_frontend,br_mis_pred,br_pred,cycles,cache-references,cache-misses,branch-misses`.
- If runtime-enabled is below 100%, perf multiplexed the ARM PMU and scaled the count. Ratios remain useful but have additional sampling variance; raw values are retained above.
- ARM stall events are implementation-specific PMU signals, not a complete time breakdown; frontend and backend shares need not sum to 100%. WSL2 perf_event_paranoid=2 restricts kernel visibility, so sampling is explicitly user-only.
