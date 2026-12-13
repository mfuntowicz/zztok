# llama-3 — chinese performance

## Scope and method

- Engine family: `bpe_byte_level`; vocabulary 128,000; merge entries 280,147.
- Corpus: `fixtures/chinese.txt` (5,245,713 bytes); 9 measured iterations after 2 warmups.
- Every measured encode calls `engine.reset`, so scratch capacity is retained but the piece cache starts cold. Repeats within the corpus can hit; previous iterations cannot.
- Throughput and engine stages are encode-only. Perf counters/samples cover model read, compile, warmup, and all measured encodes because perf wraps the whole process.
- Perf runs have all cache/BPE statistics disabled. Diagnostics are separate processes and never contribute to the throughput above.
- Sampling unwind: DWARF dwarf,512 fallback after [unknown] frames; FP reports retained as *.fp.txt.

## Throughput and load

| Metric | Value |
|---|---:|
| Median throughput | **21.729 MB/s** |
| Range | 17.693–22.429 MB/s |
| Median encode | 241.418 ms |
| IDs per iteration | 1,614,922 |
| Total encoded bytes / ids | 47,211,417 / 14,534,298 |
| Model load (read + compile) | 124.046 ms |
| Model read | 7.830 ms |
| Model compile | 116.216 ms |

## Hardware counters and bottleneck

| Metric | Value | Formula |
|---|---:|---|
| IPC | 1.740 | instructions / cpu_cycles |
| Cache-miss rate | 1.464% | cache-misses / cache-references |
| Branch-miss rate | 5.001% | branch-misses / br_pred |
| Backend stalls | 34.010% of cycles | stall_backend / cpu_cycles |
| Frontend stalls | 10.593% of cycles | stall_frontend / cpu_cycles |
| L1D refills per input byte | 3.192121 | l1d_cache_refill / encoded corpus bytes |

The dominant coarse engine stage is `pre_tokens` at 90.72% of its instrumented pass. The hottest sampled self-time symbol is `encode.bpe.lookupHashRank__func_206` (49.13%).

<details><summary>Raw counter values and perf multiplexing</summary>

| Event | Count | Runtime enabled |
|---|---:|---:|
| `cpu_cycles` | 10888928502 | 58.0% |
| `instructions` | 18943706036 | 58.0% |
| `l1d_cache` | 10384119644 | 57.0% |
| `l1d_cache_refill` | 150704560 | 58.0% |
| `stall_backend` | 3703322953 | 58.0% |
| `stall_frontend` | 1153518334 | 58.0% |
| `br_mis_pred` | 241458005 | 58.0% |
| `br_pred` | 5049802015 | 50.0% |
| `cycles` | 10851561002 | 58.0% |
| `cache-references` | 10114143571 | 58.0% |
| `cache-misses` | 148109113 | 58.0% |
| `branch-misses` | 252562174 | 58.0% |

</details>

## Piece cache

The counters below are from one separate cold-cache diagnostic pass, not a timed iteration.

| Metric | Value |
|---|---:|
| Hit rate | 7.58% |
| Lookups / bytes | 188,497 / 4,942,813 |
| Hits / bytes / emitted ids | 14,281 / 114,471 / 38,387 |
| Insertions / bytes | 57,201 / 608,121 |
| Replacements | 53,105 (92.84% of insertions) |
| Hash reuses | 57,201 (100.00% of insertions) |
| Miss-path BPE bytes (lookup - hit bytes) | 4,828,342 |

Length histogram buckets are lookup counts for 1–2, 3–4, 5–8, 9–16, and 17+ bytes. Keys above 16 bytes bypass this cache.

| Pretoken bytes | Lookups | Share |
|---|---:|---:|
| 1–2 | 113 | 0.06% |
| 3–4 | 5,629 | 2.99% |
| 5–8 | 17,048 | 9.04% |
| 9–16 | 48,737 | 25.86% |
| 17+ | 116,970 | 62.05% |

**Cache use:** 14,281 hits confirm that cached ids are reused. Hash lending was reused on 100.00% of insertions. Replacements affected 92.84% of insertions; a high value indicates direct-mapped slot pressure, not a disabled cache.

## BPE counters

| Counter | Value |
|---|---:|
| `pre_token_count` | 174,216 |
| `input_byte_count` | 4,828,342 |
| `pre_token_length_max` | 741 |
| `merge_iteration_count` | 3,368,447 |
| `pair_candidate_count` | 6,097,058 |
| `bitmap_rejected_count` | 352,151 |
| `operand_filter_rejected_count` | 0 |
| `dense_hit_count` | 1,707,390 |
| `dense_miss_count` | 2,836,393 |
| `hash_hit_count` | 1,804,335 |
| `hash_miss_count` | 4,147,876 |
| `hash_hit_probe_count` | 2,158,716 |
| `hash_miss_probe_count` | 5,914,295 |
| `heap_push_count` | 3,071,213 |
| `heap_pop_count` | 3,071,213 |
| `heap_stale_pop_count` | 109,067 |

Derived: 19.33 merge iterations per BPE pretoken; 1.81 pair candidates per merge iteration; 69.69% hash-pair misses.

## Engine stage attribution

### Coarse pass

One representative cold-cache pass with cache/BPE counters enabled. These instrumented wall times are not the uninstrumented throughput samples.

| Stage | ms | % of instrumented total | Calls | ns/call |
|---|---:|---:|---:|---:|
| `validation` | 3.640 | 1.31% | 1 | 3640100.0 |
| `added_scan` | 0.409 | 0.15% | 1 | 409100.0 |
| `nfc_verdict` | 0.000 | 0.00% | 0 | 0.0 |
| `nfc_normalize` | 0.000 | 0.00% | 0 | 0.0 |
| `scanner` | 21.480 | 7.72% | 1 | 21480001.0 |
| `pre_tokens` | 252.366 | 90.72% | 1 | 252365715.0 |
| `output_copy` | 0.280 | 0.10% | 1 | 279700.0 |
| glue + clocks / residual | 0.004 | 0.00% | — | — |
| **total** | **278.178** | **100.00%** | — | — |

### Fine pre-token pass

Fine mode inserts per-piece clock calls and substantially inflates total time. Use it for relative cache/BPE/emission clues, not absolute production time.

| Stage | ms | % of instrumented total | Calls | ns/call |
|---|---:|---:|---:|---:|
| `cache_lookup` | 31.991 | 7.29% | 188,497 | 169.7 |
| `bpe` | 248.438 | 56.62% | 174,216 | 1426.0 |
| `cache_insert` | 25.207 | 5.74% | 174,216 | 144.7 |
| `id_emit` | 2.236 | 0.51% | 14,281 | 156.6 |
| glue + clocks / residual | 130.948 | 29.84% | — | — |
| **total** | **438.819** | **100.00%** | — | — |

## Top 15 sampled self-time functions

User-only `cycles:u`, 999 Hz, no-children report. Percentages are samples attributed to the function itself, not its callees.

| Self time | Function |
|---:|---|
| 49.13% | `encode.bpe.lookupHashRank__func_206` |
| 25.79% | `encode.bpe.runHeap__func_193` |
| 7.84% | `encode.encode.encodeRanges__func_1025` |
| 6.23% | `encode.scanner.letterRunEnd` |
| 2.62% | `encode.bpe.incrementalFlatCore__func_186` |
| 1.48% | `perf_model_report.encodeOnce` |
| 0.84% | `model.worker.PieceCache.get` |
| 0.83% | `encode.scanner.isPunctuationTarget` |
| 0.76% | `mem.eql__func_50` |
| 0.70% | `json.Scanner.next` |
| 0.34% | `encode.scanner.splitWithGrammarOptions` |
| 0.26% | `heap.SmpAllocator.free` |
| 0.26% | `compiler.json.decodeByteLevel` |
| 0.21% | `compiler.json.parse` |
| 0.20% | `array_list.Aligned(u32,null).ensureUnusedCapacity` |

## Evidence files and caveats

- [Uninstrumented perf-stat JSON](llama-3.chinese.stat.json); [separate diagnostics JSON](llama-3.chinese.diagnostics.json).
- [perf stat CSV](llama-3.chinese.perf_stat.csv); [self report](llama-3.chinese.report.self.txt); [children report](llama-3.chinese.report.children.txt).
- Events: `cpu_cycles,instructions,l1d_cache,l1d_cache_refill,stall_backend,stall_frontend,br_mis_pred,br_pred,cycles,cache-references,cache-misses,branch-misses`.
- If runtime-enabled is below 100%, perf multiplexed the ARM PMU and scaled the count. Ratios remain useful but have additional sampling variance; raw values are retained above.
- ARM stall events are implementation-specific PMU signals, not a complete time breakdown; frontend and backend shares need not sum to 100%. WSL2 perf_event_paranoid=2 restricts kernel visibility, so sampling is explicitly user-only.
