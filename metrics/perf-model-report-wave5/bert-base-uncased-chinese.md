# bert-base-uncased — chinese performance

## Scope and method

- Engine family: `wordpiece`; vocabulary 30,522; merge entries 0.
- Corpus: `fixtures/chinese.txt` (5,245,713 bytes); 9 measured iterations after 2 warmups.
- Every measured encode calls `engine.reset`, so scratch capacity is retained but the piece cache starts cold. Repeats within the corpus can hit; previous iterations cannot.
- Throughput and engine stages are encode-only. Perf counters/samples cover model read, compile, warmup, and all measured encodes because perf wraps the whole process.
- Perf runs have all cache/BPE statistics disabled. Diagnostics are separate processes and never contribute to the throughput above.
- Sampling unwind: DWARF dwarf,512 fallback after [unknown] frames; FP reports retained as *.fp.txt.

## Throughput and load

| Metric | Value |
|---|---:|
| Median throughput | **19.283 MB/s** |
| Range | 18.650–19.898 MB/s |
| Median encode | 272.032 ms |
| IDs per iteration | 1,773,892 |
| Total encoded bytes / ids | 47,211,417 / 15,965,028 |
| Model load (read + compile) | 15.920 ms |
| Model read | 0.469 ms |
| Model compile | 15.451 ms |

## Hardware counters and bottleneck

| Metric | Value | Formula |
|---|---:|---|
| IPC | 4.851 | instructions / cpu_cycles |
| Cache-miss rate | 0.366% | cache-misses / cache-references |
| Branch-miss rate | 0.507% | branch-misses / br_pred |
| Backend stalls | 32.455% of cycles | stall_backend / cpu_cycles |
| Frontend stalls | 3.099% of cycles | stall_frontend / cpu_cycles |
| L1D refills per input byte | 0.932581 | l1d_cache_refill / encoded corpus bytes |

This family has no BPE stage profiler. The hottest sampled self-time symbol is `wordpiece.wordpiece.encodeGap` (52.51%). Use the sampling table with the PMU rates above for stage attribution.

<details><summary>Raw counter values and perf multiplexing</summary>

| Event | Count | Runtime enabled |
|---|---:|---:|
| `cpu_cycles` | 11122018626 | 58.0% |
| `instructions` | 53955547676 | 58.0% |
| `l1d_cache` | 12146328338 | 58.0% |
| `l1d_cache_refill` | 44028494 | 58.0% |
| `stall_backend` | 3609705828 | 58.0% |
| `stall_frontend` | 344657761 | 58.0% |
| `br_mis_pred` | 54598841 | 58.0% |
| `br_pred` | 11111067687 | 49.0% |
| `cycles` | 11139635505 | 58.0% |
| `cache-references` | 12005469324 | 58.0% |
| `cache-misses` | 43952720 | 58.0% |
| `branch-misses` | 56300467 | 58.0% |

</details>

## Piece cache

No piece cache (family); this engine family has no BPE worker cache counters.

## BPE counters

No BPE merge counters for this family.

## Top 15 sampled self-time functions

User-only `cycles:u`, 999 Hz, no-children report. Percentages are samples attributed to the function itself, not its callees.

| Self time | Function |
|---:|---|
| 52.51% | `wordpiece.wordpiece.encodeGap` |
| 17.48% | `wordpiece.nfd.appendDecomposed` |
| 8.16% | `unicode.utf8Decode` |
| 4.90% | `wordpiece.nfd.appendOrdered` |
| 4.86% | `wordpiece.utf8.append` |
| 2.30% | `mem.eql__func_50` |
| 2.28% | `compiler_rt.memcpy.memcpyFast` |
| 2.05% | `perf_model_report.encodeOnce` |
| 1.62% | `array_list.Aligned(u21,null).append` |
| 1.49% | `array_list.Aligned(u32,null).append` |
| 0.85% | `0xffffb5a127294f7c` |
| 0.70% | `wordpiece.pretokenizer.appendRange` |
| 0.36% | `hash.wyhash.Wyhash.hash` |
| 0.04% | `0xffffb5a127276f68` |
| 0.04% | `0xffffb5a127276e00` |

## Evidence files and caveats

- [Uninstrumented perf-stat JSON](bert-base-uncased.chinese.stat.json); [separate diagnostics JSON](bert-base-uncased.chinese.diagnostics.json).
- [perf stat CSV](bert-base-uncased.chinese.perf_stat.csv); [self report](bert-base-uncased.chinese.report.self.txt); [children report](bert-base-uncased.chinese.report.children.txt).
- Events: `cpu_cycles,instructions,l1d_cache,l1d_cache_refill,stall_backend,stall_frontend,br_mis_pred,br_pred,cycles,cache-references,cache-misses,branch-misses`.
- If runtime-enabled is below 100%, perf multiplexed the ARM PMU and scaled the count. Ratios remain useful but have additional sampling variance; raw values are retained above.
- ARM stall events are implementation-specific PMU signals, not a complete time breakdown; frontend and backend shares need not sum to 100%. WSL2 perf_event_paranoid=2 restricts kernel visibility, so sampling is explicitly user-only.
