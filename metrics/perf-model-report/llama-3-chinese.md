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
| Median throughput | **21.119 MB/s** |
| Range | 19.360–21.926 MB/s |
| Median encode | 248.393 ms |
| IDs per iteration | 1,614,922 |
| Total encoded bytes / ids | 47,211,417 / 14,534,298 |
| Model load (read + compile) | 119.271 ms |
| Model read | 6.098 ms |
| Model compile | 113.172 ms |

## Hardware counters and bottleneck

| Metric | Value | Formula |
|---|---:|---|
| IPC | 1.883 | instructions / cpu_cycles |
| Cache-miss rate | 1.401% | cache-misses / cache-references |
| Branch-miss rate | 4.902% | branch-misses / br_pred |
| Backend stalls | 34.986% of cycles | stall_backend / cpu_cycles |
| Frontend stalls | 10.672% of cycles | stall_frontend / cpu_cycles |
| L1D refills per input byte | 3.246667 | l1d_cache_refill / encoded corpus bytes |

The dominant coarse engine stage is `pre_tokens` at 91.09% of its instrumented pass. The hottest sampled self-time symbol is `encode.bpe.lookupHashRank__func_150` (50.32%).

<details><summary>Raw counter values and perf multiplexing</summary>

| Event | Count | Runtime enabled |
|---|---:|---:|
| `cpu_cycles` | 11075013202 | 58.0% |
| `instructions` | 20852084554 | 58.0% |
| `l1d_cache` | 10294547355 | 58.0% |
| `l1d_cache_refill` | 153279735 | 58.0% |
| `stall_backend` | 3874740704 | 58.0% |
| `stall_frontend` | 1181963631 | 58.0% |
| `br_mis_pred` | 247830517 | 58.0% |
| `br_pred` | 4959628603 | 50.0% |
| `cycles` | 11073367501 | 58.0% |
| `cache-references` | 10199881964 | 58.0% |
| `cache-misses` | 142899898 | 58.0% |
| `branch-misses` | 243125618 | 58.0% |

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
| `validation` | 3.702 | 1.15% | 1 | 3702001.0 |
| `added_scan` | 0.398 | 0.12% | 1 | 397800.0 |
| `nfc_verdict` | 0.000 | 0.00% | 0 | 0.0 |
| `nfc_normalize` | 0.000 | 0.00% | 0 | 0.0 |
| `scanner` | 24.247 | 7.54% | 1 | 24247002.0 |
| `pre_tokens` | 292.822 | 91.09% | 1 | 292822027.0 |
| `output_copy` | 0.276 | 0.09% | 1 | 276000.0 |
| glue + clocks / residual | 0.004 | 0.00% | — | — |
| **total** | **321.449** | **100.00%** | — | — |

### Fine pre-token pass

Fine mode inserts per-piece clock calls and substantially inflates total time. Use it for relative cache/BPE/emission clues, not absolute production time.

| Stage | ms | % of instrumented total | Calls | ns/call |
|---|---:|---:|---:|---:|
| `cache_lookup` | 31.631 | 6.93% | 188,497 | 167.8 |
| `bpe` | 260.126 | 56.97% | 174,216 | 1493.1 |
| `cache_insert` | 24.340 | 5.33% | 174,216 | 139.7 |
| `id_emit` | 2.208 | 0.48% | 14,281 | 154.6 |
| glue + clocks / residual | 138.321 | 30.29% | — | — |
| **total** | **456.626** | **100.00%** | — | — |

## Top 15 sampled self-time functions

User-only `cycles:u`, 999 Hz, no-children report. Percentages are samples attributed to the function itself, not its callees.

| Self time | Function |
|---:|---|
| 50.32% | `encode.bpe.lookupHashRank__func_150` |
| 24.31% | `encode.bpe.runHeap__func_137` |
| 7.60% | `encode.encode.encodeRanges__func_227` |
| 6.63% | `encode.scanner.letterRunEnd` |
| 2.38% | `encode.bpe.incrementalFlatCore__func_130` |
| 1.46% | `perf_model_report.encodeOnce` |
| 1.17% | `mem.eql__func_50` |
| 1.02% | `encode.scanner.isPunctuationTarget` |
| 0.83% | `json.Scanner.next` |
| 0.77% | `model.worker.PieceCache.get` |
| 0.54% | `encode.scanner.numberRunEnd` |
| 0.31% | `encode.scanner.contractionEnd` |
| 0.29% | `compiler.json.decodeByteLevel` |
| 0.27% | `heap.SmpAllocator.free` |
| 0.20% | `encode.added_filter.Matcher(model.model.AddedToken).scan` |

## Evidence files and caveats

- [Uninstrumented perf-stat JSON](llama-3.chinese.stat.json); [separate diagnostics JSON](llama-3.chinese.diagnostics.json).
- [perf stat CSV](llama-3.chinese.perf_stat.csv); [self report](llama-3.chinese.report.self.txt); [children report](llama-3.chinese.report.children.txt).
- Events: `cpu_cycles,instructions,l1d_cache,l1d_cache_refill,stall_backend,stall_frontend,br_mis_pred,br_pred,cycles,cache-references,cache-misses,branch-misses`.
- If runtime-enabled is below 100%, perf multiplexed the ARM PMU and scaled the count. Ratios remain useful but have additional sampling variance; raw values are retained above.
- ARM stall events are implementation-specific PMU signals, not a complete time breakdown; frontend and backend shares need not sum to 100%. WSL2 perf_event_paranoid=2 restricts kernel visibility, so sampling is explicitly user-only.
