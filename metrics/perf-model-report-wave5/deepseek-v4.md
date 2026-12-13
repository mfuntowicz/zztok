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
| Median throughput | **84.674 MB/s** |
| Range | 75.886–88.899 MB/s |
| Median encode | 61.974 ms |
| IDs per iteration | 1,148,064 |
| Total encoded bytes / ids | 47,228,796 / 10,332,576 |
| Model load (read + compile) | 80.173 ms |
| Model read | 4.060 ms |
| Model compile | 76.113 ms |

## Hardware counters and bottleneck

| Metric | Value | Formula |
|---|---:|---|
| IPC | 2.599 | instructions / cpu_cycles |
| Cache-miss rate | 1.592% | cache-misses / cache-references |
| Branch-miss rate | 3.005% | branch-misses / br_pred |
| Backend stalls | 41.308% of cycles | stall_backend / cpu_cycles |
| Frontend stalls | 7.878% of cycles | stall_frontend / cpu_cycles |
| L1D refills per input byte | 0.864810 | l1d_cache_refill / encoded corpus bytes |

The dominant coarse engine stage is `pre_tokens` at 58.37% of its instrumented pass. The hottest sampled self-time symbol is `encode.scanner.splitWithGrammarOptions` (20.64%).

<details><summary>Raw counter values and perf multiplexing</summary>

| Event | Count | Runtime enabled |
|---|---:|---:|
| `cpu_cycles` | 2978158951 | 57.0% |
| `instructions` | 7739954418 | 57.0% |
| `l1d_cache` | 2407208598 | 58.0% |
| `l1d_cache_refill` | 40843956 | 58.0% |
| `stall_backend` | 1230208278 | 59.0% |
| `stall_frontend` | 234628782 | 59.0% |
| `br_mis_pred` | 48415500 | 59.0% |
| `br_pred` | 1561666804 | 50.0% |
| `cycles` | 2963494319 | 58.0% |
| `cache-references` | 2481876197 | 57.0% |
| `cache-misses` | 39511242 | 57.0% |
| `branch-misses` | 46929025 | 56.0% |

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
| `validation` | 3.288 | 4.78% | 1 | 3287500.0 |
| `added_scan` | 3.239 | 4.70% | 1 | 3239099.0 |
| `nfc_verdict` | 0.000 | 0.00% | 0 | 0.0 |
| `nfc_normalize` | 0.000 | 0.00% | 0 | 0.0 |
| `scanner` | 21.754 | 31.60% | 1 | 21754399.0 |
| `pre_tokens` | 40.182 | 58.37% | 1 | 40181697.0 |
| `output_copy` | 0.377 | 0.55% | 1 | 376500.0 |
| glue + clocks / residual | 0.005 | 0.01% | — | — |
| **total** | **68.844** | **100.00%** | — | — |

### Fine pre-token pass

Fine mode inserts per-piece clock calls and substantially inflates total time. Use it for relative cache/BPE/emission clues, not absolute production time.

| Stage | ms | % of instrumented total | Calls | ns/call |
|---|---:|---:|---:|---:|
| `cache_lookup` | 11.296 | 2.68% | 61,745 | 182.9 |
| `bpe` | 28.111 | 6.66% | 43,474 | 646.6 |
| `cache_insert` | 6.233 | 1.48% | 43,474 | 143.4 |
| `id_emit` | 151.570 | 35.91% | 1,023,678 | 148.1 |
| glue + clocks / residual | 224.878 | 53.28% | — | — |
| **total** | **422.089** | **100.00%** | — | — |

## Top 15 sampled self-time functions

User-only `cycles:u`, 999 Hz, no-children report. Percentages are samples attributed to the function itself, not its callees.

| Self time | Function |
|---:|---|
| 20.64% | `encode.scanner.splitWithGrammarOptions` |
| 19.08% | `encode.encode.encodePreTokenImpl__func_1030` |
| 11.87% | `encode.bpe.lookupHashRank__func_206` |
| 10.29% | `mem.eql__func_50` |
| 7.66% | `encode.bpe.incrementalFlatCore__func_291` |
| 7.17% | `encode.scanner.asciiRunEnd__func_1072` |
| 5.44% | `perf_model_report.encodeOnce` |
| 2.57% | `encode.added_filter.Matcher(model.model.AddedToken).scan` |
| 1.98% | `model.worker.PieceCache.get` |
| 1.98% | `encode.scanner.letterRunEnd` |
| 1.85% | `json.Scanner.next` |
| 1.03% | `encode.scanner.numberRunEnd` |
| 0.95% | `encode.bpe.encodeReserved` |
| 0.81% | `encode.encode.encodeRanges__func_1029` |
| 0.72% | `compiler.json.decodeByteLevel` |

## Evidence files and caveats

- [Uninstrumented perf-stat JSON](deepseek-v4.english.stat.json); [separate diagnostics JSON](deepseek-v4.english.diagnostics.json).
- [perf stat CSV](deepseek-v4.english.perf_stat.csv); [self report](deepseek-v4.english.report.self.txt); [children report](deepseek-v4.english.report.children.txt).
- Events: `cpu_cycles,instructions,l1d_cache,l1d_cache_refill,stall_backend,stall_frontend,br_mis_pred,br_pred,cycles,cache-references,cache-misses,branch-misses`.
- If runtime-enabled is below 100%, perf multiplexed the ARM PMU and scaled the count. Ratios remain useful but have additional sampling variance; raw values are retained above.
- ARM stall events are implementation-specific PMU signals, not a complete time breakdown; frontend and backend shares need not sum to 100%. WSL2 perf_event_paranoid=2 restricts kernel visibility, so sampling is explicitly user-only.
