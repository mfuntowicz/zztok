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
| Median throughput | **112.475 MB/s** |
| Range | 100.640–127.677 MB/s |
| Median encode | 46.656 ms |
| IDs per iteration | 1,180,841 |
| Total encoded bytes / ids | 47,228,796 / 10,627,569 |
| Model load (read + compile) | 35.780 ms |
| Model read | 1.256 ms |
| Model compile | 34.524 ms |

## Hardware counters and bottleneck

| Metric | Value | Formula |
|---|---:|---|
| IPC | 2.481 | instructions / cpu_cycles |
| Cache-miss rate | 2.368% | cache-misses / cache-references |
| Branch-miss rate | 5.150% | branch-misses / br_pred |
| Backend stalls | 30.541% of cycles | stall_backend / cpu_cycles |
| Frontend stalls | 7.791% of cycles | stall_frontend / cpu_cycles |
| L1D refills per input byte | 0.517144 | l1d_cache_refill / encoded corpus bytes |

The dominant coarse engine stage is `pre_tokens` at 61.48% of its instrumented pass. The hottest sampled self-time symbol is `encode.encode.encodePreTokenImpl__func_1030` (24.32%).

<details><summary>Raw counter values and perf multiplexing</summary>

| Event | Count | Runtime enabled |
|---|---:|---:|
| `cpu_cycles` | 2092396810 | 57.0% |
| `instructions` | 5191175965 | 57.0% |
| `l1d_cache` | 1928954926 | 57.0% |
| `l1d_cache_refill` | 24424111 | 57.0% |
| `stall_backend` | 639032332 | 58.0% |
| `stall_frontend` | 163016729 | 59.0% |
| `br_mis_pred` | 35407505 | 59.0% |
| `br_pred` | 946963874 | 51.0% |
| `cycles` | 2084829993 | 59.0% |
| `cache-references` | 1894956285 | 58.0% |
| `cache-misses` | 44869966 | 57.0% |
| `branch-misses` | 48768145 | 57.0% |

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
| `validation` | 3.210 | 6.74% | 1 | 3209600.0 |
| `added_scan` | 0.178 | 0.37% | 1 | 178400.0 |
| `nfc_verdict` | 0.000 | 0.00% | 0 | 0.0 |
| `nfc_normalize` | 0.000 | 0.00% | 0 | 0.0 |
| `scanner` | 14.760 | 30.97% | 1 | 14760299.0 |
| `pre_tokens` | 29.295 | 61.48% | 1 | 29295199.0 |
| `output_copy` | 0.205 | 0.43% | 1 | 205100.0 |
| glue + clocks / residual | 0.004 | 0.01% | — | — |
| **total** | **47.653** | **100.00%** | — | — |

### Fine pre-token pass

Fine mode inserts per-piece clock calls and substantially inflates total time. Use it for relative cache/BPE/emission clues, not absolute production time.

| Stage | ms | % of instrumented total | Calls | ns/call |
|---|---:|---:|---:|---:|
| `cache_lookup` | 15.164 | 3.49% | 75,571 | 200.7 |
| `bpe` | 29.499 | 6.80% | 44,832 | 658.0 |
| `cache_insert` | 6.510 | 1.50% | 44,832 | 145.2 |
| `id_emit` | 151.972 | 35.01% | 1,034,020 | 147.0 |
| glue + clocks / residual | 230.963 | 53.20% | — | — |
| **total** | **434.107** | **100.00%** | — | — |

## Top 15 sampled self-time functions

User-only `cycles:u`, 999 Hz, no-children report. Percentages are samples attributed to the function itself, not its callees.

| Self time | Function |
|---:|---|
| 24.32% | `encode.encode.encodePreTokenImpl__func_1030` |
| 13.71% | `encode.bpe.lookupHashRank__func_206` |
| 11.06% | `encode.scanner.asciiRunEnd__func_1072` |
| 9.25% | `encode.bpe.incrementalFlatCore__func_291` |
| 8.70% | `encode.scanner.splitWithGrammarOptions` |
| 7.59% | `mem.eql__func_50` |
| 6.55% | `perf_model_report.encodeOnce` |
| 3.70% | `model.worker.PieceCache.get` |
| 2.41% | `encode.scanner.appendRange` |
| 1.82% | `encode.scanner.isPunctuationTarget` |
| 1.60% | `encode.scanner.letterRunEnd` |
| 1.42% | `compiler_rt.memcpy.memcpyFast` |
| 1.39% | `encode.encode.encodeRanges__func_1029` |
| 1.38% | `encode.scanner.asciiRunEnd__func_1081` |
| 0.87% | `json.Scanner.next` |

## Evidence files and caveats

- [Uninstrumented perf-stat JSON](gpt2.english.stat.json); [separate diagnostics JSON](gpt2.english.diagnostics.json).
- [perf stat CSV](gpt2.english.perf_stat.csv); [self report](gpt2.english.report.self.txt); [children report](gpt2.english.report.children.txt).
- Events: `cpu_cycles,instructions,l1d_cache,l1d_cache_refill,stall_backend,stall_frontend,br_mis_pred,br_pred,cycles,cache-references,cache-misses,branch-misses`.
- If runtime-enabled is below 100%, perf multiplexed the ARM PMU and scaled the count. Ratios remain useful but have additional sampling variance; raw values are retained above.
- ARM stall events are implementation-specific PMU signals, not a complete time breakdown; frontend and backend shares need not sum to 100%. WSL2 perf_event_paranoid=2 restricts kernel visibility, so sampling is explicitly user-only.
