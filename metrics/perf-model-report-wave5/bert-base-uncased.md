# bert-base-uncased — english performance

## Scope and method

- Engine family: `wordpiece`; vocabulary 30,522; merge entries 0.
- Corpus: `fixtures/english.txt` (5,247,644 bytes); 9 measured iterations after 2 warmups.
- Every measured encode calls `engine.reset`, so scratch capacity is retained but the piece cache starts cold. Repeats within the corpus can hit; previous iterations cannot.
- Throughput and engine stages are encode-only. Perf counters/samples cover model read, compile, warmup, and all measured encodes because perf wraps the whole process.
- Perf runs have all cache/BPE statistics disabled. Diagnostics are separate processes and never contribute to the throughput above.
- Sampling unwind: DWARF dwarf,512 fallback after [unknown] frames; FP reports retained as *.fp.txt.

## Throughput and load

| Metric | Value |
|---|---:|
| Median throughput | **24.041 MB/s** |
| Range | 23.248–24.943 MB/s |
| Median encode | 218.276 ms |
| IDs per iteration | 1,146,153 |
| Total encoded bytes / ids | 47,228,796 / 10,315,377 |
| Model load (read + compile) | 17.166 ms |
| Model read | 0.566 ms |
| Model compile | 16.600 ms |

## Hardware counters and bottleneck

| Metric | Value | Formula |
|---|---:|---|
| IPC | 5.056 | instructions / cpu_cycles |
| Cache-miss rate | 0.379% | cache-misses / cache-references |
| Branch-miss rate | 0.690% | branch-misses / br_pred |
| Backend stalls | 26.668% of cycles | stall_backend / cpu_cycles |
| Frontend stalls | 3.941% of cycles | stall_frontend / cpu_cycles |
| L1D refills per input byte | 0.744554 | l1d_cache_refill / encoded corpus bytes |

This family has no BPE stage profiler. The hottest sampled self-time symbol is `wordpiece.wordpiece.encodeGap` (57.83%). Use the sampling table with the PMU rates above for stage attribution.

<details><summary>Raw counter values and perf multiplexing</summary>

| Event | Count | Runtime enabled |
|---|---:|---:|
| `cpu_cycles` | 9023609168 | 58.0% |
| `instructions` | 45620308065 | 58.0% |
| `l1d_cache` | 9659336897 | 58.0% |
| `l1d_cache_refill` | 35164409 | 58.0% |
| `stall_backend` | 2406401615 | 58.0% |
| `stall_frontend` | 355650657 | 58.0% |
| `br_mis_pred` | 68667749 | 58.0% |
| `br_pred` | 9671515932 | 49.0% |
| `cycles` | 9045520882 | 58.0% |
| `cache-references` | 9755995556 | 58.0% |
| `cache-misses` | 36982576 | 58.0% |
| `branch-misses` | 66697106 | 58.0% |

</details>

## Piece cache

No piece cache (family); this engine family has no BPE worker cache counters.

## BPE counters

No BPE merge counters for this family.

## Top 15 sampled self-time functions

User-only `cycles:u`, 999 Hz, no-children report. Percentages are samples attributed to the function itself, not its callees.

| Self time | Function |
|---:|---|
| 57.83% | `wordpiece.wordpiece.encodeGap` |
| 21.05% | `wordpiece.nfd.appendDecomposed` |
| 6.18% | `wordpiece.utf8.append` |
| 3.96% | `compiler_rt.memcpy.memcpyFast` |
| 2.72% | `mem.eql__func_50` |
| 1.96% | `array_list.Aligned(u21,null).append` |
| 1.51% | `perf_model_report.encodeOnce` |
| 1.46% | `wordpiece.nfd.appendOrdered` |
| 0.98% | `wordpiece.pretokenizer.appendRange` |
| 0.84% | `hash.wyhash.Wyhash.hash` |
| 0.69% | `0xffffb5a127294f7c` |
| 0.30% | `array_list.Aligned(u32,null).append` |
| 0.09% | `unicode.utf8Decode` |
| 0.07% | `json.Scanner.next` |
| 0.05% | `0xffffb5a126568f70` |

## Evidence files and caveats

- [Uninstrumented perf-stat JSON](bert-base-uncased.english.stat.json); [separate diagnostics JSON](bert-base-uncased.english.diagnostics.json).
- [perf stat CSV](bert-base-uncased.english.perf_stat.csv); [self report](bert-base-uncased.english.report.self.txt); [children report](bert-base-uncased.english.report.children.txt).
- Events: `cpu_cycles,instructions,l1d_cache,l1d_cache_refill,stall_backend,stall_frontend,br_mis_pred,br_pred,cycles,cache-references,cache-misses,branch-misses`.
- If runtime-enabled is below 100%, perf multiplexed the ARM PMU and scaled the count. Ratios remain useful but have additional sampling variance; raw values are retained above.
- ARM stall events are implementation-specific PMU signals, not a complete time breakdown; frontend and backend shares need not sum to 100%. WSL2 perf_event_paranoid=2 restricts kernel visibility, so sampling is explicitly user-only.
