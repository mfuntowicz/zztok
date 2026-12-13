# gpt2 — chinese performance

## Scope and method

- Engine family: `bpe_byte_level`; vocabulary 50,257; merge entries 50,000.
- Corpus: `fixtures/chinese.txt` (5,245,713 bytes); 9 measured iterations after 2 warmups.
- Every measured encode calls `engine.reset`, so scratch capacity is retained but the piece cache starts cold. Repeats within the corpus can hit; previous iterations cannot.
- Throughput and engine stages are encode-only. Perf counters/samples cover model read, compile, warmup, and all measured encodes because perf wraps the whole process.
- Perf runs have all cache/BPE statistics disabled. Diagnostics are separate processes and never contribute to the throughput above.
- Sampling unwind: DWARF dwarf,512 fallback after [unknown] frames; FP reports retained as *.fp.txt.

## Throughput and load

| Metric | Value |
|---|---:|
| Median throughput | **52.662 MB/s** |
| Range | 49.287–54.043 MB/s |
| Median encode | 99.610 ms |
| IDs per iteration | 3,768,674 |
| Total encoded bytes / ids | 47,211,417 / 33,918,066 |
| Model load (read + compile) | 25.192 ms |
| Model read | 0.552 ms |
| Model compile | 24.640 ms |

## Hardware counters and bottleneck

| Metric | Value | Formula |
|---|---:|---|
| IPC | 3.121 | instructions / cpu_cycles |
| Cache-miss rate | 0.461% | cache-misses / cache-references |
| Branch-miss rate | 3.037% | branch-misses / br_pred |
| Backend stalls | 31.009% of cycles | stall_backend / cpu_cycles |
| Frontend stalls | 9.292% of cycles | stall_frontend / cpu_cycles |
| L1D refills per input byte | 0.384464 | l1d_cache_refill / encoded corpus bytes |

The dominant coarse engine stage is `pre_tokens` at 70.58% of its instrumented pass. The hottest sampled self-time symbol is `encode.bpe.encodeReserved` (43.01%).

<details><summary>Raw counter values and perf multiplexing</summary>

| Event | Count | Runtime enabled |
|---|---:|---:|
| `cpu_cycles` | 4213708905 | 58.0% |
| `instructions` | 13151461593 | 58.0% |
| `l1d_cache` | 4282557771 | 58.0% |
| `l1d_cache_refill` | 18151091 | 58.0% |
| `stall_backend` | 1306649279 | 58.0% |
| `stall_frontend` | 391556255 | 58.0% |
| `br_mis_pred` | 77567450 | 58.0% |
| `br_pred` | 2498185532 | 49.0% |
| `cycles` | 4269071936 | 58.0% |
| `cache-references` | 4361725715 | 57.0% |
| `cache-misses` | 20090284 | 57.0% |
| `branch-misses` | 75860009 | 57.0% |

</details>

## Piece cache

The counters below are from one separate cold-cache diagnostic pass, not a timed iteration.

| Metric | Value |
|---|---:|
| Hit rate | 37.30% |
| Lookups / bytes | 282,096 / 4,933,498 |
| Hits / bytes / emitted ids | 105,222 / 384,221 / 328,428 |
| Insertions / bytes | 40,548 / 305,218 |
| Replacements | 36,452 (89.90% of insertions) |
| Hash reuses | 40,548 (100.00% of insertions) |
| Miss-path BPE bytes (lookup - hit bytes) | 4,549,277 |

Length histogram buckets are lookup counts for 1–2, 3–4, 5–8, 9–16, and 17+ bytes. Keys above 16 bytes bypass this cache.

| Pretoken bytes | Lookups | Share |
|---|---:|---:|
| 1–2 | 235 | 0.08% |
| 3–4 | 95,751 | 33.94% |
| 5–8 | 28,873 | 10.24% |
| 9–16 | 46,454 | 16.47% |
| 17+ | 110,783 | 39.27% |

**Cache use:** 105,222 hits confirm that cached ids are reused. Hash lending was reused on 100.00% of insertions. Replacements affected 89.90% of insertions; a high value indicates direct-mapped slot pressure, not a disabled cache.

## BPE counters

| Counter | Value |
|---|---:|
| `pre_token_count` | 176,874 |
| `input_byte_count` | 4,549,277 |
| `pre_token_length_max` | 741 |
| `merge_iteration_count` | 1,270,622 |
| `pair_candidate_count` | 3,050,412 |
| `bitmap_rejected_count` | 5,015,967 |
| `operand_filter_rejected_count` | 0 |
| `dense_hit_count` | 1,111,071 |
| `dense_miss_count` | 296,580 |
| `hash_hit_count` | 214,700 |
| `hash_miss_count` | 106,742 |
| `hash_hit_probe_count` | 263,280 |
| `hash_miss_probe_count` | 193,713 |
| `heap_push_count` | 1,124,916 |
| `heap_pop_count` | 1,124,916 |
| `heap_stale_pop_count` | 29,366 |

Derived: 7.18 merge iterations per BPE pretoken; 2.40 pair candidates per merge iteration; 33.21% hash-pair misses.

## Engine stage attribution

### Coarse pass

One representative cold-cache pass with cache/BPE counters enabled. These instrumented wall times are not the uninstrumented throughput samples.

| Stage | ms | % of instrumented total | Calls | ns/call |
|---|---:|---:|---:|---:|
| `validation` | 3.718 | 3.70% | 1 | 3718199.0 |
| `added_scan` | 0.173 | 0.17% | 1 | 173100.0 |
| `nfc_verdict` | 0.000 | 0.00% | 0 | 0.0 |
| `nfc_normalize` | 0.000 | 0.00% | 0 | 0.0 |
| `scanner` | 25.022 | 24.91% | 1 | 25022396.0 |
| `pre_tokens` | 70.905 | 70.58% | 1 | 70904690.0 |
| `output_copy` | 0.642 | 0.64% | 1 | 641600.0 |
| glue + clocks / residual | 0.004 | 0.00% | — | — |
| **total** | **100.464** | **100.00%** | — | — |

### Fine pre-token pass

Fine mode inserts per-piece clock calls and substantially inflates total time. Use it for relative cache/BPE/emission clues, not absolute production time.

| Stage | ms | % of instrumented total | Calls | ns/call |
|---|---:|---:|---:|---:|
| `cache_lookup` | 39.609 | 11.37% | 282,096 | 140.4 |
| `bpe` | 82.119 | 23.57% | 176,874 | 464.3 |
| `cache_insert` | 23.022 | 6.61% | 176,874 | 130.2 |
| `id_emit` | 36.601 | 10.50% | 266,813 | 137.2 |
| glue + clocks / residual | 167.106 | 47.96% | — | — |
| **total** | **348.458** | **100.00%** | — | — |

## Top 15 sampled self-time functions

User-only `cycles:u`, 999 Hz, no-children report. Percentages are samples attributed to the function itself, not its callees.

| Self time | Function |
|---:|---|
| 43.01% | `encode.bpe.encodeReserved` |
| 15.19% | `encode.scanner.letterRunEnd` |
| 11.23% | `encode.encode.encodePreTokenImpl__func_1030` |
| 6.94% | `encode.scanner.isPunctuationTarget` |
| 4.37% | `encode.bpe.incrementalFlatCore__func_291` |
| 4.33% | `encode.bpe.lookupHashRank__func_206` |
| 4.33% | `perf_model_report.encodeOnce` |
| 1.90% | `encode.scanner.numberRunEnd` |
| 1.19% | `compiler_rt.memcpy.memcpyFast` |
| 1.10% | `model.worker.PieceCache.get` |
| 1.09% | `encode.scanner.appendRange` |
| 0.90% | `encode.scanner.punctuationEnd` |
| 0.61% | `encode.encode.encodeRanges__func_1029` |
| 0.46% | `encode.scanner.whiteSpaceEnd` |
| 0.38% | `encode.scanner.splitWithGrammarOptions` |

## Evidence files and caveats

- [Uninstrumented perf-stat JSON](gpt2.chinese.stat.json); [separate diagnostics JSON](gpt2.chinese.diagnostics.json).
- [perf stat CSV](gpt2.chinese.perf_stat.csv); [self report](gpt2.chinese.report.self.txt); [children report](gpt2.chinese.report.children.txt).
- Events: `cpu_cycles,instructions,l1d_cache,l1d_cache_refill,stall_backend,stall_frontend,br_mis_pred,br_pred,cycles,cache-references,cache-misses,branch-misses`.
- If runtime-enabled is below 100%, perf multiplexed the ARM PMU and scaled the count. Ratios remain useful but have additional sampling variance; raw values are retained above.
- ARM stall events are implementation-specific PMU signals, not a complete time breakdown; frontend and backend shares need not sum to 100%. WSL2 perf_event_paranoid=2 restricts kernel visibility, so sampling is explicitly user-only.
