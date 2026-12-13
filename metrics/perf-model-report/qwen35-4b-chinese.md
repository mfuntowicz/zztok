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
| Median throughput | **17.640 MB/s** |
| Range | 15.993–18.415 MB/s |
| Median encode | 297.374 ms |
| IDs per iteration | 1,215,702 |
| Total encoded bytes / ids | 47,211,417 / 10,941,318 |
| Model load (read + compile) | 173.331 ms |
| Model read | 5.791 ms |
| Model compile | 167.540 ms |

## Hardware counters and bottleneck

| Metric | Value | Formula |
|---|---:|---|
| IPC | 2.477 | instructions / cpu_cycles |
| Cache-miss rate | 1.125% | cache-misses / cache-references |
| Branch-miss rate | 3.882% | branch-misses / br_pred |
| Backend stalls | 28.589% of cycles | stall_backend / cpu_cycles |
| Frontend stalls | 11.026% of cycles | stall_frontend / cpu_cycles |
| L1D refills per input byte | 2.945640 | l1d_cache_refill / encoded corpus bytes |

The dominant coarse engine stage is `pre_tokens` at 80.11% of its instrumented pass. The hottest sampled self-time symbol is `encode.bpe.lookupHashRank__func_150` (30.65%).

<details><summary>Raw counter values and perf multiplexing</summary>

| Event | Count | Runtime enabled |
|---|---:|---:|
| `cpu_cycles` | 13280215091 | 58.0% |
| `instructions` | 32890953139 | 58.0% |
| `l1d_cache` | 12142253304 | 58.0% |
| `l1d_cache_refill` | 139067815 | 58.0% |
| `stall_backend` | 3796722913 | 58.0% |
| `stall_frontend` | 1464285145 | 58.0% |
| `br_mis_pred` | 297999237 | 58.0% |
| `br_pred` | 7638004538 | 50.0% |
| `cycles` | 13434189344 | 58.0% |
| `cache-references` | 12519857159 | 58.0% |
| `cache-misses` | 140788044 | 58.0% |
| `branch-misses` | 296514682 | 58.0% |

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
| `validation` | 3.571 | 1.03% | 1 | 3570998.0 |
| `added_scan` | 0.173 | 0.05% | 1 | 173400.0 |
| `nfc_verdict` | 41.926 | 12.14% | 1 | 41925978.0 |
| `nfc_normalize` | 0.000 | 0.00% | 0 | 0.0 |
| `scanner` | 22.767 | 6.60% | 1 | 22767389.0 |
| `pre_tokens` | 276.560 | 80.11% | 1 | 276560358.0 |
| `output_copy` | 0.214 | 0.06% | 1 | 214400.0 |
| glue + clocks / residual | 0.005 | 0.00% | — | — |
| **total** | **345.218** | **100.00%** | — | — |

### Fine pre-token pass

Fine mode inserts per-piece clock calls and substantially inflates total time. Use it for relative cache/BPE/emission clues, not absolute production time.

| Stage | ms | % of instrumented total | Calls | ns/call |
|---|---:|---:|---:|---:|
| `cache_lookup` | 39.206 | 7.30% | 206,332 | 190.0 |
| `bpe` | 242.566 | 45.16% | 172,292 | 1407.9 |
| `cache_insert` | 24.615 | 4.58% | 172,292 | 142.9 |
| `id_emit` | 23.609 | 4.40% | 158,305 | 149.1 |
| glue + clocks / residual | 207.098 | 38.56% | — | — |
| **total** | **537.094** | **100.00%** | — | — |

## Top 15 sampled self-time functions

User-only `cycles:u`, 999 Hz, no-children report. Percentages are samples attributed to the function itself, not its callees.

| Self time | Function |
|---:|---|
| 30.65% | `encode.bpe.lookupHashRank__func_150` |
| 30.49% | `encode.bpe.encodeReserved` |
| 8.49% | `encode.encode.encodePreTokenImpl__func_973` |
| 8.25% | `encode.encode.NfcIdentityState.feed` |
| 6.55% | `encode.scanner.letterRunEnd` |
| 4.85% | `encode.encode.appendIdentityDecomposition` |
| 2.05% | `encode.bpe.incrementalFlatCore__func_235` |
| 1.21% | `perf_model_report.encodeOnce` |
| 0.92% | `json.Scanner.next` |
| 0.67% | `model.worker.PieceCache.get` |
| 0.66% | `encode.encode.isNfcIdentity` |
| 0.65% | `encode.bpe.incrementalFlatCore__func_130` |
| 0.65% | `encode.scanner.isPunctuationTarget` |
| 0.61% | `unicode.utf8Decode` |
| 0.51% | `mem.eql__func_50` |

## Evidence files and caveats

- [Uninstrumented perf-stat JSON](qwen35-4b.chinese.stat.json); [separate diagnostics JSON](qwen35-4b.chinese.diagnostics.json).
- [perf stat CSV](qwen35-4b.chinese.perf_stat.csv); [self report](qwen35-4b.chinese.report.self.txt); [children report](qwen35-4b.chinese.report.children.txt).
- Events: `cpu_cycles,instructions,l1d_cache,l1d_cache_refill,stall_backend,stall_frontend,br_mis_pred,br_pred,cycles,cache-references,cache-misses,branch-misses`.
- If runtime-enabled is below 100%, perf multiplexed the ARM PMU and scaled the count. Ratios remain useful but have additional sampling variance; raw values are retained above.
- ARM stall events are implementation-specific PMU signals, not a complete time breakdown; frontend and backend shares need not sum to 100%. WSL2 perf_event_paranoid=2 restricts kernel visibility, so sampling is explicitly user-only.
