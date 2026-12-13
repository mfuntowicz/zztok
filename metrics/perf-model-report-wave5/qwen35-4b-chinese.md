# qwen35-4b — chinese performance

## Scope and method

- Engine family: `bpe_byte_level`; vocabulary 248,044; merge entries 247,587.
- Corpus: `fixtures/chinese.txt` (5,245,713 bytes); 9 measured iterations after 2 warmups.
- Every measured encode calls `engine.reset`, so scratch capacity is retained but the piece cache starts cold. Repeats within the corpus can hit; previous iterations cannot.
- Throughput and engine stages are encode-only. Perf counters/samples cover model read, compile, warmup, and all measured encodes because perf wraps the whole process.
- Perf runs have all cache/BPE statistics disabled. Diagnostics are separate processes and never contribute to the throughput above.
- Sampling unwind: DWARF dwarf,512 fallback after [unknown] frames; FP reports retained as *.fp.txt.

## Throughput and load

| Metric | Value |
|---|---:|
| Median throughput | **15.939 MB/s** |
| Range | 13.825–17.479 MB/s |
| Median encode | 329.105 ms |
| IDs per iteration | 1,215,702 |
| Total encoded bytes / ids | 47,211,417 / 10,941,318 |
| Model load (read + compile) | 170.393 ms |
| Model read | 5.571 ms |
| Model compile | 164.822 ms |

## Hardware counters and bottleneck

| Metric | Value | Formula |
|---|---:|---|
| IPC | 2.419 | instructions / cpu_cycles |
| Cache-miss rate | 1.103% | cache-misses / cache-references |
| Branch-miss rate | 3.737% | branch-misses / br_pred |
| Backend stalls | 31.440% of cycles | stall_backend / cpu_cycles |
| Frontend stalls | 10.896% of cycles | stall_frontend / cpu_cycles |
| L1D refills per input byte | 2.926252 | l1d_cache_refill / encoded corpus bytes |

The dominant coarse engine stage is `pre_tokens` at 77.09% of its instrumented pass. The hottest sampled self-time symbol is `encode.bpe.lookupHashRank__func_206` (31.17%).

<details><summary>Raw counter values and perf multiplexing</summary>

| Event | Count | Runtime enabled |
|---|---:|---:|
| `cpu_cycles` | 13541202109 | 59.0% |
| `instructions` | 32750517311 | 59.0% |
| `l1d_cache` | 12102721168 | 59.0% |
| `l1d_cache_refill` | 138152505 | 58.0% |
| `stall_backend` | 4257298189 | 58.0% |
| `stall_frontend` | 1475450971 | 58.0% |
| `br_mis_pred` | 305517371 | 57.0% |
| `br_pred` | 7804009479 | 49.0% |
| `cycles` | 14149844825 | 57.0% |
| `cache-references` | 12649661019 | 57.0% |
| `cache-misses` | 139479753 | 57.0% |
| `branch-misses` | 291627921 | 58.0% |

</details>

## Piece cache

The counters below are from one separate cold-cache diagnostic pass, not a timed iteration.

| Metric | Value |
|---|---:|
| Hit rate | 16.50% |
| Lookups / bytes | 206,332 / 4,990,717 |
| Hits / bytes / emitted ids | 34,040 / 183,169 / 73,493 |
| Insertions / bytes | 55,304 / 587,740 |
| Replacements | 51,208 (92.59% of insertions) |
| Hash reuses | 55,304 (100.00% of insertions) |
| Miss-path BPE bytes (lookup - hit bytes) | 4,807,548 |

Length histogram buckets are lookup counts for 1–2, 3–4, 5–8, 9–16, and 17+ bytes. Keys above 16 bytes bypass this cache.

| Pretoken bytes | Lookups | Share |
|---|---:|---:|
| 1–2 | 3,876 | 1.88% |
| 3–4 | 22,829 | 11.06% |
| 5–8 | 15,894 | 7.70% |
| 9–16 | 46,760 | 22.66% |
| 17+ | 116,973 | 56.69% |

**Cache use:** 34,040 hits confirm that cached ids are reused. Hash lending was reused on 100.00% of insertions. Replacements affected 92.59% of insertions; a high value indicates direct-mapped slot pressure, not a disabled cache.

## BPE counters

| Counter | Value |
|---|---:|
| `pre_token_count` | 172,292 |
| `input_byte_count` | 4,807,548 |
| `pre_token_length_max` | 741 |
| `merge_iteration_count` | 3,789,604 |
| `pair_candidate_count` | 6,497,419 |
| `bitmap_rejected_count` | 138,155 |
| `operand_filter_rejected_count` | 0 |
| `dense_hit_count` | 1,661,876 |
| `dense_miss_count` | 2,935,491 |
| `hash_hit_count` | 2,337,708 |
| `hash_miss_count` | 4,548,237 |
| `hash_hit_probe_count` | 2,954,275 |
| `hash_miss_probe_count` | 10,353,992 |
| `heap_push_count` | 3,537,871 |
| `heap_pop_count` | 3,537,871 |
| `heap_stale_pop_count` | 180,003 |

Derived: 22.00 merge iterations per BPE pretoken; 1.71 pair candidates per merge iteration; 66.05% hash-pair misses.

## Engine stage attribution

### Coarse pass

One representative cold-cache pass with cache/BPE counters enabled. These instrumented wall times are not the uninstrumented throughput samples.

| Stage | ms | % of instrumented total | Calls | ns/call |
|---|---:|---:|---:|---:|
| `validation` | 3.610 | 1.10% | 1 | 3609800.0 |
| `added_scan` | 0.307 | 0.09% | 1 | 307100.0 |
| `nfc_verdict` | 47.767 | 14.57% | 1 | 47767096.0 |
| `nfc_normalize` | 0.000 | 0.00% | 0 | 0.0 |
| `scanner` | 23.236 | 7.09% | 1 | 23236299.0 |
| `pre_tokens` | 252.810 | 77.09% | 1 | 252809681.0 |
| `output_copy` | 0.212 | 0.06% | 1 | 212100.0 |
| glue + clocks / residual | 0.006 | 0.00% | — | — |
| **total** | **327.949** | **100.00%** | — | — |

### Fine pre-token pass

Fine mode inserts per-piece clock calls and substantially inflates total time. Use it for relative cache/BPE/emission clues, not absolute production time.

| Stage | ms | % of instrumented total | Calls | ns/call |
|---|---:|---:|---:|---:|
| `cache_lookup` | 35.855 | 6.47% | 206,332 | 173.8 |
| `bpe` | 257.799 | 46.52% | 172,292 | 1496.3 |
| `cache_insert` | 25.337 | 4.57% | 172,292 | 147.1 |
| `id_emit` | 24.523 | 4.43% | 158,305 | 154.9 |
| glue + clocks / residual | 210.658 | 38.01% | — | — |
| **total** | **554.172** | **100.00%** | — | — |

## Top 15 sampled self-time functions

User-only `cycles:u`, 999 Hz, no-children report. Percentages are samples attributed to the function itself, not its callees.

| Self time | Function |
|---:|---|
| 31.17% | `encode.bpe.lookupHashRank__func_206` |
| 30.72% | `encode.bpe.encodeReserved` |
| 9.31% | `encode.encode.encodePreTokenImpl__func_1030` |
| 7.17% | `encode.encode.NfcIdentityState.feed` |
| 5.94% | `encode.scanner.letterRunEnd` |
| 5.16% | `encode.encode.appendIdentityDecomposition` |
| 2.18% | `encode.bpe.incrementalFlatCore__func_291` |
| 1.19% | `perf_model_report.encodeOnce` |
| 0.82% | `encode.scanner.isPunctuationTarget` |
| 0.74% | `mem.eql__func_50` |
| 0.71% | `json.Scanner.next` |
| 0.63% | `encode.encode.isNfcIdentity` |
| 0.49% | `encode.bpe.incrementalFlatCore__func_186` |
| 0.47% | `unicode.utf8Decode` |
| 0.36% | `model.worker.PieceCache.get` |

## Evidence files and caveats

- [Uninstrumented perf-stat JSON](qwen35-4b.chinese.stat.json); [separate diagnostics JSON](qwen35-4b.chinese.diagnostics.json).
- [perf stat CSV](qwen35-4b.chinese.perf_stat.csv); [self report](qwen35-4b.chinese.report.self.txt); [children report](qwen35-4b.chinese.report.children.txt).
- Events: `cpu_cycles,instructions,l1d_cache,l1d_cache_refill,stall_backend,stall_frontend,br_mis_pred,br_pred,cycles,cache-references,cache-misses,branch-misses`.
- If runtime-enabled is below 100%, perf multiplexed the ARM PMU and scaled the count. Ratios remain useful but have additional sampling variance; raw values are retained above.
- ARM stall events are implementation-specific PMU signals, not a complete time breakdown; frontend and backend shares need not sum to 100%. WSL2 perf_event_paranoid=2 restricts kernel visibility, so sampling is explicitly user-only.
