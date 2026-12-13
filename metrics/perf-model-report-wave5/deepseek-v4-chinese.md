# deepseek-v4 — chinese performance

## Scope and method

- Engine family: `bpe_byte_level`; vocabulary 128,000; merge entries 127,741.
- Corpus: `fixtures/chinese.txt` (5,245,713 bytes); 9 measured iterations after 2 warmups.
- Every measured encode calls `engine.reset`, so scratch capacity is retained but the piece cache starts cold. Repeats within the corpus can hit; previous iterations cannot.
- Throughput and engine stages are encode-only. Perf counters/samples cover model read, compile, warmup, and all measured encodes because perf wraps the whole process.
- Perf runs have all cache/BPE statistics disabled. Diagnostics are separate processes and never contribute to the throughput above.
- Sampling unwind: DWARF dwarf,512 fallback after [unknown] frames; FP reports retained as *.fp.txt.

## Throughput and load

| Metric | Value |
|---|---:|
| Median throughput | **21.714 MB/s** |
| Range | 19.451–23.075 MB/s |
| Median encode | 241.585 ms |
| IDs per iteration | 1,220,784 |
| Total encoded bytes / ids | 47,211,417 / 10,987,056 |
| Model load (read + compile) | 84.859 ms |
| Model read | 2.085 ms |
| Model compile | 82.774 ms |

## Hardware counters and bottleneck

| Metric | Value | Formula |
|---|---:|---|
| IPC | 2.453 | instructions / cpu_cycles |
| Cache-miss rate | 1.307% | cache-misses / cache-references |
| Branch-miss rate | 4.402% | branch-misses / br_pred |
| Backend stalls | 22.631% of cycles | stall_backend / cpu_cycles |
| Frontend stalls | 12.328% of cycles | stall_frontend / cpu_cycles |
| L1D refills per input byte | 2.868785 | l1d_cache_refill / encoded corpus bytes |

The dominant coarse engine stage is `pre_tokens` at 82.90% of its instrumented pass. The hottest sampled self-time symbol is `encode.bpe.encodeReserved` (36.00%).

<details><summary>Raw counter values and perf multiplexing</summary>

| Event | Count | Runtime enabled |
|---|---:|---:|
| `cpu_cycles` | 10344704859 | 57.0% |
| `instructions` | 25377733695 | 58.0% |
| `l1d_cache` | 10444428238 | 58.0% |
| `l1d_cache_refill` | 135439412 | 58.0% |
| `stall_backend` | 2341098851 | 58.0% |
| `stall_frontend` | 1275302571 | 58.0% |
| `br_mis_pred` | 254111001 | 58.0% |
| `br_pred` | 5935023375 | 50.0% |
| `cycles` | 10362474442 | 58.0% |
| `cache-references` | 10353085838 | 58.0% |
| `cache-misses` | 135339679 | 58.0% |
| `branch-misses` | 261287030 | 58.0% |

</details>

## Piece cache

The counters below are from one separate cold-cache diagnostic pass, not a timed iteration.

| Metric | Value |
|---|---:|
| Hit rate | 6.55% |
| Lookups / bytes | 171,928 / 4,463,164 |
| Hits / bytes / emitted ids | 11,265 / 93,626 / 27,148 |
| Insertions / bytes | 50,678 / 537,438 |
| Replacements | 46,582 (91.92% of insertions) |
| Hash reuses | 50,678 (100.00% of insertions) |
| Miss-path BPE bytes (lookup - hit bytes) | 4,369,538 |

Length histogram buckets are lookup counts for 1–2, 3–4, 5–8, 9–16, and 17+ bytes. Keys above 16 bytes bypass this cache.

| Pretoken bytes | Lookups | Share |
|---|---:|---:|
| 1–2 | 209 | 0.12% |
| 3–4 | 4,462 | 2.60% |
| 5–8 | 12,596 | 7.33% |
| 9–16 | 44,683 | 25.99% |
| 17+ | 109,978 | 63.97% |

**Cache use:** 11,265 hits confirm that cached ids are reused. Hash lending was reused on 100.00% of insertions. Replacements affected 91.92% of insertions; a high value indicates direct-mapped slot pressure, not a disabled cache.

## BPE counters

| Counter | Value |
|---|---:|
| `pre_token_count` | 160,663 |
| `input_byte_count` | 4,369,538 |
| `pre_token_length_max` | 741 |
| `merge_iteration_count` | 3,456,183 |
| `pair_candidate_count` | 5,888,845 |
| `bitmap_rejected_count` | 6,916 |
| `operand_filter_rejected_count` | 0 |
| `dense_hit_count` | 1,498,956 |
| `dense_miss_count` | 2,707,107 |
| `hash_hit_count` | 2,118,654 |
| `hash_miss_count` | 4,118,918 |
| `hash_hit_probe_count` | 2,299,795 |
| `hash_miss_probe_count` | 9,895,843 |
| `heap_push_count` | 3,181,813 |
| `heap_pop_count` | 3,181,813 |
| `heap_stale_pop_count` | 128,391 |

Derived: 21.51 merge iterations per BPE pretoken; 1.70 pair candidates per merge iteration; 66.03% hash-pair misses.

## Engine stage attribution

### Coarse pass

One representative cold-cache pass with cache/BPE counters enabled. These instrumented wall times are not the uninstrumented throughput samples.

| Stage | ms | % of instrumented total | Calls | ns/call |
|---|---:|---:|---:|---:|
| `validation` | 3.607 | 1.29% | 1 | 3606700.0 |
| `added_scan` | 3.758 | 1.34% | 1 | 3757699.0 |
| `nfc_verdict` | 0.000 | 0.00% | 0 | 0.0 |
| `nfc_normalize` | 0.000 | 0.00% | 0 | 0.0 |
| `scanner` | 40.321 | 14.39% | 1 | 40320898.0 |
| `pre_tokens` | 232.332 | 82.90% | 1 | 232332285.0 |
| `output_copy` | 0.232 | 0.08% | 1 | 231800.0 |
| glue + clocks / residual | 0.004 | 0.00% | — | — |
| **total** | **280.253** | **100.00%** | — | — |

### Fine pre-token pass

Fine mode inserts per-piece clock calls and substantially inflates total time. Use it for relative cache/BPE/emission clues, not absolute production time.

| Stage | ms | % of instrumented total | Calls | ns/call |
|---|---:|---:|---:|---:|
| `cache_lookup` | 26.568 | 5.42% | 171,928 | 154.5 |
| `bpe` | 205.700 | 41.96% | 160,663 | 1280.3 |
| `cache_insert` | 22.074 | 4.50% | 160,663 | 137.4 |
| `id_emit` | 42.631 | 8.70% | 291,546 | 146.2 |
| glue + clocks / residual | 193.213 | 39.42% | — | — |
| **total** | **490.185** | **100.00%** | — | — |

## Top 15 sampled self-time functions

User-only `cycles:u`, 999 Hz, no-children report. Percentages are samples attributed to the function itself, not its callees.

| Self time | Function |
|---:|---|
| 36.00% | `encode.bpe.encodeReserved` |
| 29.78% | `encode.bpe.lookupHashRank__func_206` |
| 7.64% | `encode.encode.encodePreTokenImpl__func_1030` |
| 5.34% | `encode.scanner.numberRunEnd` |
| 4.98% | `encode.scanner.splitWithGrammarOptions` |
| 4.70% | `encode.scanner.letterRunEnd` |
| 2.84% | `encode.bpe.incrementalFlatCore__func_291` |
| 1.63% | `perf_model_report.encodeOnce` |
| 1.33% | `mem.eql__func_50` |
| 0.88% | `encode.scanner.matchDeepseekGeneral` |
| 0.86% | `encode.added_filter.Matcher(model.model.AddedToken).scan` |
| 0.66% | `model.worker.PieceCache.get` |
| 0.63% | `json.Scanner.next` |
| 0.56% | `encode.scanner.isPunctuationTarget` |
| 0.28% | `encode.scanner.punctuationEnd` |

## Evidence files and caveats

- [Uninstrumented perf-stat JSON](deepseek-v4.chinese.stat.json); [separate diagnostics JSON](deepseek-v4.chinese.diagnostics.json).
- [perf stat CSV](deepseek-v4.chinese.perf_stat.csv); [self report](deepseek-v4.chinese.report.self.txt); [children report](deepseek-v4.chinese.report.children.txt).
- Events: `cpu_cycles,instructions,l1d_cache,l1d_cache_refill,stall_backend,stall_frontend,br_mis_pred,br_pred,cycles,cache-references,cache-misses,branch-misses`.
- If runtime-enabled is below 100%, perf multiplexed the ARM PMU and scaled the count. Ratios remain useful but have additional sampling variance; raw values are retained above.
- ARM stall events are implementation-specific PMU signals, not a complete time breakdown; frontend and backend shares need not sum to 100%. WSL2 perf_event_paranoid=2 restricts kernel visibility, so sampling is explicitly user-only.
