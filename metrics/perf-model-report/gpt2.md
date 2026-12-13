# gpt2 — english performance

## Scope and method

- Engine family: `bpe_byte_level`; vocabulary 50,257; merge entries 50,000.
- Corpus: `fixtures/english.txt` (5,247,644 bytes); 9 measured iterations after 2 warmups.
- Every measured encode calls `engine.reset`, so scratch capacity is retained but the piece cache starts cold. Repeats within the corpus can hit; previous iterations cannot.
- Throughput and engine stages are encode-only. Perf counters/samples cover model read, compile, warmup, and all measured encodes because perf wraps the whole process.
- Perf runs have all cache/BPE statistics disabled. Diagnostics are separate processes and never contribute to the throughput above.
- Sampling unwind: DWARF dwarf,512 fallback after [unknown] frames; FP reports retained as *.fp.txt.

## Throughput and load

| Metric | Value |
|---|---:|
| Median throughput | **89.504 MB/s** |
| Range | 77.148–93.284 MB/s |
| Median encode | 58.630 ms |
| IDs per iteration | 1,180,841 |
| Total encoded bytes / ids | 47,228,796 / 10,627,569 |
| Model load (read + compile) | 34.145 ms |
| Model read | 1.487 ms |
| Model compile | 32.658 ms |

## Hardware counters and bottleneck

| Metric | Value | Formula |
|---|---:|---|
| IPC | 3.635 | instructions / cpu_cycles |
| Cache-miss rate | 1.342% | cache-misses / cache-references |
| Branch-miss rate | 1.872% | branch-misses / br_pred |
| Backend stalls | 34.113% of cycles | stall_backend / cpu_cycles |
| Frontend stalls | 6.868% of cycles | stall_frontend / cpu_cycles |
| L1D refills per input byte | 0.697410 | l1d_cache_refill / encoded corpus bytes |

The dominant coarse engine stage is `pre_tokens` at 47.91% of its instrumented pass. The hottest sampled self-time symbol is `encode.scanner.letterRunEnd` (29.59%).

<details><summary>Raw counter values and perf multiplexing</summary>

| Event | Count | Runtime enabled |
|---|---:|---:|
| `cpu_cycles` | 2687154757 | 58.0% |
| `instructions` | 9766862799 | 58.0% |
| `l1d_cache` | 2465945603 | 58.0% |
| `l1d_cache_refill` | 32937829 | 58.0% |
| `stall_backend` | 916666537 | 58.0% |
| `stall_frontend` | 184563179 | 58.0% |
| `br_mis_pred` | 36547907 | 58.0% |
| `br_pred` | 1947722627 | 49.0% |
| `cycles` | 2683435246 | 58.0% |
| `cache-references` | 2415541256 | 58.0% |
| `cache-misses` | 32420238 | 58.0% |
| `branch-misses` | 36466085 | 58.0% |

</details>

## Piece cache

The counters below are from one separate cold-cache diagnostic pass, not a timed iteration.

| Metric | Value |
|---|---:|
| Hit rate | 40.68% |
| Lookups / bytes | 75,571 / 558,635 |
| Hits / bytes / emitted ids | 30,739 / 187,248 / 69,255 |
| Insertions / bytes | 44,202 / 359,286 |
| Replacements | 40,106 (90.73% of insertions) |
| Hash reuses | 44,202 (100.00% of insertions) |
| Miss-path BPE bytes (lookup - hit bytes) | 371,387 |

Length histogram buckets are lookup counts for 1–2, 3–4, 5–8, 9–16, and 17+ bytes. Keys above 16 bytes bypass this cache.

| Pretoken bytes | Lookups | Share |
|---|---:|---:|
| 1–2 | 320 | 0.42% |
| 3–4 | 17,563 | 23.24% |
| 5–8 | 30,770 | 40.72% |
| 9–16 | 26,317 | 34.82% |
| 17+ | 601 | 0.80% |

**Cache use:** 30,739 hits confirm that cached ids are reused. Hash lending was reused on 100.00% of insertions. Replacements affected 90.73% of insertions; a high value indicates direct-mapped slot pressure, not a disabled cache.

## BPE counters

| Counter | Value |
|---|---:|
| `pre_token_count` | 44,832 |
| `input_byte_count` | 371,387 |
| `pre_token_length_max` | 60 |
| `merge_iteration_count` | 263,082 |
| `pair_candidate_count` | 1,432,447 |
| `bitmap_rejected_count` | 11,251 |
| `operand_filter_rejected_count` | 0 |
| `dense_hit_count` | 315,406 |
| `dense_miss_count` | 6,605 |
| `hash_hit_count` | 225,981 |
| `hash_miss_count` | 145,284 |
| `hash_hit_probe_count` | 249,456 |
| `hash_miss_probe_count` | 261,191 |
| `heap_push_count` | 16,407 |
| `heap_pop_count` | 16,407 |
| `heap_stale_pop_count` | 8,305 |

Derived: 5.87 merge iterations per BPE pretoken; 5.44 pair candidates per merge iteration; 39.13% hash-pair misses.

## Engine stage attribution

### Coarse pass

One representative cold-cache pass with cache/BPE counters enabled. These instrumented wall times are not the uninstrumented throughput samples.

| Stage | ms | % of instrumented total | Calls | ns/call |
|---|---:|---:|---:|---:|
| `validation` | 3.396 | 4.63% | 1 | 3396398.0 |
| `added_scan` | 0.248 | 0.34% | 1 | 248500.0 |
| `nfc_verdict` | 0.000 | 0.00% | 0 | 0.0 |
| `nfc_normalize` | 0.000 | 0.00% | 0 | 0.0 |
| `scanner` | 34.288 | 46.71% | 1 | 34287978.0 |
| `pre_tokens` | 35.170 | 47.91% | 1 | 35170079.0 |
| `output_copy` | 0.295 | 0.40% | 1 | 294699.0 |
| glue + clocks / residual | 0.006 | 0.01% | — | — |
| **total** | **73.404** | **100.00%** | — | — |

### Fine pre-token pass

Fine mode inserts per-piece clock calls and substantially inflates total time. Use it for relative cache/BPE/emission clues, not absolute production time.

| Stage | ms | % of instrumented total | Calls | ns/call |
|---|---:|---:|---:|---:|
| `cache_lookup` | 14.872 | 3.26% | 75,571 | 196.8 |
| `bpe` | 29.406 | 6.44% | 44,832 | 655.9 |
| `cache_insert` | 6.631 | 1.45% | 44,832 | 147.9 |
| `id_emit` | 157.431 | 34.46% | 1,034,020 | 152.3 |
| glue + clocks / residual | 248.509 | 54.40% | — | — |
| **total** | **456.851** | **100.00%** | — | — |

## Top 15 sampled self-time functions

User-only `cycles:u`, 999 Hz, no-children report. Percentages are samples attributed to the function itself, not its callees.

| Self time | Function |
|---:|---|
| 29.59% | `encode.scanner.letterRunEnd` |
| 19.11% | `encode.encode.encodePreTokenImpl__func_973` |
| 7.89% | `encode.bpe.lookupHashRank__func_150` |
| 6.66% | `encode.bpe.incrementalFlatCore__func_235` |
| 6.36% | `encode.scanner.isPunctuationTarget` |
| 5.98% | `perf_model_report.encodeOnce` |
| 4.87% | `mem.eql__func_50` |
| 3.04% | `encode.scanner.numberRunEnd` |
| 2.99% | `model.worker.PieceCache.get` |
| 2.21% | `encode.scanner.splitWithGrammarOptions` |
| 2.17% | `encode.scanner.punctuationEnd` |
| 1.60% | `encode.scanner.contractionEnd` |
| 1.49% | `encode.encode.encodeRanges__func_972` |
| 1.16% | `encode.scanner.appendRange` |
| 0.87% | `encode.scanner.whiteSpaceEnd` |

## Evidence files and caveats

- [Uninstrumented perf-stat JSON](gpt2.english.stat.json); [separate diagnostics JSON](gpt2.english.diagnostics.json).
- [perf stat CSV](gpt2.english.perf_stat.csv); [self report](gpt2.english.report.self.txt); [children report](gpt2.english.report.children.txt).
- Events: `cpu_cycles,instructions,l1d_cache,l1d_cache_refill,stall_backend,stall_frontend,br_mis_pred,br_pred,cycles,cache-references,cache-misses,branch-misses`.
- If runtime-enabled is below 100%, perf multiplexed the ARM PMU and scaled the count. Ratios remain useful but have additional sampling variance; raw values are retained above.
- ARM stall events are implementation-specific PMU signals, not a complete time breakdown; frontend and backend shares need not sum to 100%. WSL2 perf_event_paranoid=2 restricts kernel visibility, so sampling is explicitly user-only.
