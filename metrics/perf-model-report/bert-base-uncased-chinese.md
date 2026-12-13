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
| Median throughput | **16.468 MB/s** |
| Range | 15.122–17.130 MB/s |
| Median encode | 318.539 ms |
| IDs per iteration | 1,773,892 |
| Total encoded bytes / ids | 47,211,417 / 15,965,028 |
| Model load (read + compile) | 8.585 ms |
| Model read | 0.529 ms |
| Model compile | 8.056 ms |

## Hardware counters and bottleneck

| Metric | Value | Formula |
|---|---:|---|
| IPC | 5.257 | instructions / cpu_cycles |
| Cache-miss rate | 0.266% | cache-misses / cache-references |
| Branch-miss rate | 0.424% | branch-misses / br_pred |
| Backend stalls | 27.810% of cycles | stall_backend / cpu_cycles |
| Frontend stalls | 3.273% of cycles | stall_frontend / cpu_cycles |
| L1D refills per input byte | 0.911934 | l1d_cache_refill / encoded corpus bytes |

This family has no BPE stage profiler. The hottest sampled self-time symbol is `wordpiece.wordpiece.encodeGap` (45.00%). Use the sampling table with the PMU rates above for stage attribution.

<details><summary>Raw counter values and perf multiplexing</summary>

| Event | Count | Runtime enabled |
|---|---:|---:|
| `cpu_cycles` | 12963898184 | 58.0% |
| `instructions` | 68150988512 | 58.0% |
| `l1d_cache` | 16458365160 | 58.0% |
| `l1d_cache_refill` | 43053678 | 58.0% |
| `stall_backend` | 3605214454 | 58.0% |
| `stall_frontend` | 424338565 | 58.0% |
| `br_mis_pred` | 56731556 | 58.0% |
| `br_pred` | 13289005571 | 50.0% |
| `cycles` | 12938748339 | 58.0% |
| `cache-references` | 16498527890 | 58.0% |
| `cache-misses` | 43836375 | 58.0% |
| `branch-misses` | 56293432 | 58.0% |

</details>

## Piece cache

No piece cache (family); this engine family has no BPE worker cache counters.

## BPE counters

No BPE merge counters for this family.

## Top 15 sampled self-time functions

User-only `cycles:u`, 999 Hz, no-children report. Percentages are samples attributed to the function itself, not its callees.

| Self time | Function |
|---:|---|
| 45.00% | `wordpiece.wordpiece.encodeGap` |
| 14.27% | `wordpiece.nfd.appendDecomposed` |
| 10.88% | `mem.eql__func_50` |
| 8.57% | `perf_model_report.encodeOnce` |
| 6.57% | `unicode.utf8Decode` |
| 3.95% | `wordpiece.utf8.append` |
| 3.93% | `wordpiece.nfd.appendOrdered` |
| 2.66% | `compiler_rt.memcpy.memcpyFast` |
| 1.15% | `array_list.Aligned(u21,null).append` |
| 0.88% | `array_list.Aligned(u32,null).append` |
| 0.74% | `0xffffb5a127294f7c` |
| 0.46% | `hash.wyhash.Wyhash.hash` |
| 0.45% | `wordpiece.pretokenizer.appendRange` |
| 0.05% | `json.Scanner.next` |
| 0.04% | `json.dynamic.handleCompleteValue__func_1111` |

## Evidence files and caveats

- [Uninstrumented perf-stat JSON](bert-base-uncased.chinese.stat.json); [separate diagnostics JSON](bert-base-uncased.chinese.diagnostics.json).
- [perf stat CSV](bert-base-uncased.chinese.perf_stat.csv); [self report](bert-base-uncased.chinese.report.self.txt); [children report](bert-base-uncased.chinese.report.children.txt).
- Events: `cpu_cycles,instructions,l1d_cache,l1d_cache_refill,stall_backend,stall_frontend,br_mis_pred,br_pred,cycles,cache-references,cache-misses,branch-misses`.
- If runtime-enabled is below 100%, perf multiplexed the ARM PMU and scaled the count. Ratios remain useful but have additional sampling variance; raw values are retained above.
- ARM stall events are implementation-specific PMU signals, not a complete time breakdown; frontend and backend shares need not sum to 100%. WSL2 perf_event_paranoid=2 restricts kernel visibility, so sampling is explicitly user-only.
