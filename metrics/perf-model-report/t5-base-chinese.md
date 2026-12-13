# t5-base — chinese performance

## Scope and method

- Engine family: `unigram_sentencepiece`; vocabulary 32,100; merge entries 0.
- Corpus: `fixtures/chinese.txt` (5,245,713 bytes); 9 measured iterations after 2 warmups.
- Every measured encode calls `engine.reset`, so scratch capacity is retained but the piece cache starts cold. Repeats within the corpus can hit; previous iterations cannot.
- Throughput and engine stages are encode-only. Perf counters/samples cover model read, compile, warmup, and all measured encodes because perf wraps the whole process.
- Perf runs have all cache/BPE statistics disabled. Diagnostics are separate processes and never contribute to the throughput above.
- Sampling unwind: DWARF dwarf,512 fallback after [unknown] frames; FP reports retained as *.fp.txt.

## Throughput and load

| Metric | Value |
|---|---:|
| Median throughput | **42.851 MB/s** |
| Range | 39.198–45.376 MB/s |
| Median encode | 122.418 ms |
| IDs per iteration | 419,661 |
| Total encoded bytes / ids | 47,211,417 / 3,776,949 |
| Model load (read + compile) | 35.479 ms |
| Model read | 1.169 ms |
| Model compile | 34.310 ms |

## Hardware counters and bottleneck

| Metric | Value | Formula |
|---|---:|---|
| IPC | 4.211 | instructions / cpu_cycles |
| Cache-miss rate | 0.808% | cache-misses / cache-references |
| Branch-miss rate | 0.698% | branch-misses / br_pred |
| Backend stalls | 39.362% of cycles | stall_backend / cpu_cycles |
| Frontend stalls | 3.514% of cycles | stall_frontend / cpu_cycles |
| L1D refills per input byte | 0.722677 | l1d_cache_refill / encoded corpus bytes |

This family has no BPE stage profiler. The hottest sampled self-time symbol is `unigram.unigram.encodeGap` (80.02%). Use the sampling table with the PMU rates above for stage attribution.

<details><summary>Raw counter values and perf multiplexing</summary>

| Event | Count | Runtime enabled |
|---|---:|---:|
| `cpu_cycles` | 5355688890 | 58.0% |
| `instructions` | 22553319215 | 58.0% |
| `l1d_cache` | 4382112655 | 58.0% |
| `l1d_cache_refill` | 34118606 | 58.0% |
| `stall_backend` | 2108082579 | 58.0% |
| `stall_frontend` | 188219971 | 58.0% |
| `br_mis_pred` | 32894172 | 58.0% |
| `br_pred` | 4815769839 | 49.0% |
| `cycles` | 5348820955 | 58.0% |
| `cache-references` | 4333100791 | 58.0% |
| `cache-misses` | 35023946 | 58.0% |
| `branch-misses` | 33628395 | 58.0% |

</details>

## Piece cache

No piece cache (family); this engine family has no BPE worker cache counters.

## BPE counters

No BPE merge counters for this family.

## Top 15 sampled self-time functions

User-only `cycles:u`, 999 Hz, no-children report. Percentages are samples attributed to the function itself, not its callees.

| Self time | Function |
|---:|---|
| 80.02% | `unigram.unigram.encodeGap` |
| 10.21% | `unicode.utf8ValidateSlice` |
| 4.76% | `unicode.utf8Decode` |
| 1.22% | `compiler_rt.memcpy.memcpyFast` |
| 0.83% | `unigram.viterbi.Vocabulary.init` |
| 0.75% | `sentencepiece.grapheme_tables.isIncbLinker` |
| 0.50% | `0xffffb5a127294f7c` |
| 0.37% | `array_list.Aligned(u32,null).append` |
| 0.34% | `perf_model_report.encodeOnce` |
| 0.30% | `heap.SmpAllocator.free` |
| 0.28% | `json.Scanner.next` |
| 0.11% | `json.Scanner.nextAllocMax` |
| 0.10% | `heap.ArenaAllocator.alloc` |
| 0.07% | `heap.SmpAllocator.alloc` |
| 0.06% | `0xffffb5a1264eba40` |

## Evidence files and caveats

- [Uninstrumented perf-stat JSON](t5-base.chinese.stat.json); [separate diagnostics JSON](t5-base.chinese.diagnostics.json).
- [perf stat CSV](t5-base.chinese.perf_stat.csv); [self report](t5-base.chinese.report.self.txt); [children report](t5-base.chinese.report.children.txt).
- Events: `cpu_cycles,instructions,l1d_cache,l1d_cache_refill,stall_backend,stall_frontend,br_mis_pred,br_pred,cycles,cache-references,cache-misses,branch-misses`.
- If runtime-enabled is below 100%, perf multiplexed the ARM PMU and scaled the count. Ratios remain useful but have additional sampling variance; raw values are retained above.
- ARM stall events are implementation-specific PMU signals, not a complete time breakdown; frontend and backend shares need not sum to 100%. WSL2 perf_event_paranoid=2 restricts kernel visibility, so sampling is explicitly user-only.
