# deepseek-v4 — english performance

## Scope and method

- Engine family: `bpe_byte_level`; vocabulary 128,000; merge entries 127,741.
- Corpus: `fixtures/english.txt` (5,247,644 bytes); 9 measured iterations after 2 warmups.
- Every measured encode calls `engine.reset`, so scratch capacity is retained but the piece cache starts cold. Repeats within the corpus can hit; previous iterations cannot.
- Throughput and engine stages are encode-only. Perf counters/samples cover model read, compile, warmup, and all measured encodes because perf wraps the whole process.
- Perf runs have all cache/BPE statistics disabled. Diagnostics are separate processes and never contribute to the throughput above.
- Sampling unwind: DWARF dwarf,512 fallback after [unknown] frames; FP reports retained as *.fp.txt.

## Throughput and load

| Metric | Value |
|---|---:|
| Median throughput | **39.167 MB/s** |
| Range | 35.328–41.125 MB/s |
| Median encode | 133.982 ms |
| IDs per iteration | 1,148,064 |
| Total encoded bytes / ids | 47,228,796 / 10,332,576 |
| Model load (read + compile) | 97.070 ms |
| Model read | 6.622 ms |
| Model compile | 90.448 ms |

## Hardware counters and bottleneck

| Metric | Value | Formula |
|---|---:|---|
| IPC | 3.951 | instructions / cpu_cycles |
| Cache-miss rate | 0.740% | cache-misses / cache-references |
| Branch-miss rate | 1.020% | branch-misses / br_pred |
| Backend stalls | 32.172% of cycles | stall_backend / cpu_cycles |
| Frontend stalls | 5.077% of cycles | stall_frontend / cpu_cycles |
| L1D refills per input byte | 0.849890 | l1d_cache_refill / encoded corpus bytes |

The dominant coarse engine stage is `scanner` at 67.24% of its instrumented pass. The hottest sampled self-time symbol is `encode.scanner.letterRunEnd` (29.39%).

<details><summary>Raw counter values and perf multiplexing</summary>

| Event | Count | Runtime enabled |
|---|---:|---:|
| `cpu_cycles` | 5961441236 | 57.0% |
| `instructions` | 23551904164 | 58.0% |
| `l1d_cache` | 5489287031 | 57.0% |
| `l1d_cache_refill` | 40139297 | 57.0% |
| `stall_backend` | 1917916281 | 58.0% |
| `stall_frontend` | 302643528 | 58.0% |
| `br_mis_pred` | 54243210 | 58.0% |
| `br_pred` | 5348162207 | 50.0% |
| `cycles` | 5956027532 | 58.0% |
| `cache-references` | 5496611918 | 58.0% |
| `cache-misses` | 40701180 | 58.0% |
| `branch-misses` | 54577312 | 58.0% |

</details>

## Piece cache

The counters below are from one separate cold-cache diagnostic pass, not a timed iteration.

| Metric | Value |
|---|---:|
| Hit rate | 29.59% |
| Lookups / bytes | 61,745 / 500,247 |
| Hits / bytes / emitted ids | 18,271 / 140,617 / 41,445 |
| Insertions / bytes | 42,866 / 347,755 |
| Replacements | 38,771 (90.45% of insertions) |
| Hash reuses | 42,866 (100.00% of insertions) |
| Miss-path BPE bytes (lookup - hit bytes) | 359,630 |

Length histogram buckets are lookup counts for 1–2, 3–4, 5–8, 9–16, and 17+ bytes. Keys above 16 bytes bypass this cache.

| Pretoken bytes | Lookups | Share |
|---|---:|---:|
| 1–2 | 130 | 0.21% |
| 3–4 | 5,224 | 8.46% |
| 5–8 | 31,283 | 50.66% |
| 9–16 | 24,501 | 39.68% |
| 17+ | 607 | 0.98% |

**Cache use:** 18,271 hits confirm that cached ids are reused. Hash lending was reused on 100.00% of insertions. Replacements affected 90.45% of insertions; a high value indicates direct-mapped slot pressure, not a disabled cache.

## BPE counters

| Counter | Value |
|---|---:|
| `pre_token_count` | 43,474 |
| `input_byte_count` | 359,630 |
| `pre_token_length_max` | 60 |
| `merge_iteration_count` | 258,418 |
| `pair_candidate_count` | 1,379,078 |
| `bitmap_rejected_count` | 3,973 |
| `operand_filter_rejected_count` | 0 |
| `dense_hit_count` | 311,002 |
| `dense_miss_count` | 3,672 |
| `hash_hit_count` | 238,983 |
| `hash_miss_count` | 131,772 |
| `hash_hit_probe_count` | 270,416 |
| `hash_miss_probe_count` | 312,158 |
| `heap_push_count` | 19,360 |
| `heap_pop_count` | 19,360 |
| `heap_stale_pop_count` | 9,917 |

Derived: 5.94 merge iterations per BPE pretoken; 5.34 pair candidates per merge iteration; 35.54% hash-pair misses.

## Engine stage attribution

### Coarse pass

One representative cold-cache pass with cache/BPE counters enabled. These instrumented wall times are not the uninstrumented throughput samples.

| Stage | ms | % of instrumented total | Calls | ns/call |
|---|---:|---:|---:|---:|
| `validation` | 3.483 | 2.55% | 1 | 3482901.0 |
| `added_scan` | 2.009 | 1.47% | 1 | 2008901.0 |
| `nfc_verdict` | 0.000 | 0.00% | 0 | 0.0 |
| `nfc_normalize` | 0.000 | 0.00% | 0 | 0.0 |
| `scanner` | 91.792 | 67.24% | 1 | 91792334.0 |
| `pre_tokens` | 39.074 | 28.62% | 1 | 39074015.0 |
| `output_copy` | 0.150 | 0.11% | 1 | 149900.0 |
| glue + clocks / residual | 0.004 | 0.00% | — | — |
| **total** | **136.512** | **100.00%** | — | — |

### Fine pre-token pass

Fine mode inserts per-piece clock calls and substantially inflates total time. Use it for relative cache/BPE/emission clues, not absolute production time.

| Stage | ms | % of instrumented total | Calls | ns/call |
|---|---:|---:|---:|---:|
| `cache_lookup` | 12.320 | 2.37% | 61,745 | 199.5 |
| `bpe` | 31.623 | 6.09% | 43,474 | 727.4 |
| `cache_insert` | 6.123 | 1.18% | 43,474 | 140.8 |
| `id_emit` | 152.564 | 29.36% | 1,023,678 | 149.0 |
| glue + clocks / residual | 316.925 | 61.00% | — | — |
| **total** | **519.553** | **100.00%** | — | — |

## Top 15 sampled self-time functions

User-only `cycles:u`, 999 Hz, no-children report. Percentages are samples attributed to the function itself, not its callees.

| Self time | Function |
|---:|---|
| 29.39% | `encode.scanner.letterRunEnd` |
| 26.07% | `encode.scanner.numberRunEnd` |
| 9.00% | `encode.encode.encodePreTokenImpl__func_973` |
| 6.95% | `encode.scanner.splitIsolated` |
| 6.00% | `encode.bpe.lookupHashRank__func_150` |
| 4.57% | `mem.eql__func_50` |
| 3.89% | `encode.bpe.incrementalFlatCore__func_235` |
| 2.67% | `perf_model_report.encodeOnce` |
| 1.83% | `model.worker.PieceCache.get` |
| 1.14% | `encode.added_filter.Matcher(model.model.AddedToken).scan` |
| 1.07% | `json.Scanner.next` |
| 0.85% | `encode.scanner.whiteSpaceEnd` |
| 0.76% | `encode.encode.encodeRanges__func_972` |
| 0.75% | `encode.scanner.appendRange` |
| 0.70% | `encode.scanner.punctuationEnd` |

## Evidence files and caveats

- [Uninstrumented perf-stat JSON](deepseek-v4.english.stat.json); [separate diagnostics JSON](deepseek-v4.english.diagnostics.json).
- [perf stat CSV](deepseek-v4.english.perf_stat.csv); [self report](deepseek-v4.english.report.self.txt); [children report](deepseek-v4.english.report.children.txt).
- Events: `cpu_cycles,instructions,l1d_cache,l1d_cache_refill,stall_backend,stall_frontend,br_mis_pred,br_pred,cycles,cache-references,cache-misses,branch-misses`.
- If runtime-enabled is below 100%, perf multiplexed the ARM PMU and scaled the count. Ratios remain useful but have additional sampling variance; raw values are retained above.
- ARM stall events are implementation-specific PMU signals, not a complete time breakdown; frontend and backend shares need not sum to 100%. WSL2 perf_event_paranoid=2 restricts kernel visibility, so sampling is explicitly user-only.
