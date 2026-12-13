# t5-base — english performance

## Scope and method

- Engine family: `unigram_sentencepiece`; vocabulary 32,100; merge entries 0.
- Corpus: `fixtures/english.txt` (5,247,644 bytes); 9 measured iterations after 2 warmups.
- Every measured encode calls `engine.reset`, so scratch capacity is retained but the piece cache starts cold. Repeats within the corpus can hit; previous iterations cannot.
- Throughput and engine stages are encode-only. Perf counters/samples cover model read, compile, warmup, and all measured encodes because perf wraps the whole process.
- Perf runs have all cache/BPE statistics disabled. Diagnostics are separate processes and never contribute to the throughput above.
- Sampling unwind: DWARF dwarf,512 fallback after [unknown] frames; FP reports retained as *.fp.txt.

## Throughput and load

| Metric | Value |
|---|---:|
| Median throughput | **7.612 MB/s** |
| Range | 7.227–7.711 MB/s |
| Median encode | 689.394 ms |
| IDs per iteration | 1,253,263 |
| Total encoded bytes / ids | 47,228,796 / 11,279,367 |
| Model load (read + compile) | 25.846 ms |
| Model read | 1.075 ms |
| Model compile | 24.771 ms |

## Hardware counters and bottleneck

| Metric | Value | Formula |
|---|---:|---|
| IPC | 1.587 | instructions / cpu_cycles |
| Cache-miss rate | 3.510% | cache-misses / cache-references |
| Branch-miss rate | 1.807% | branch-misses / br_pred |
| Backend stalls | 61.228% of cycles | stall_backend / cpu_cycles |
| Frontend stalls | 4.604% of cycles | stall_frontend / cpu_cycles |
| L1D refills per input byte | 12.780694 | l1d_cache_refill / encoded corpus bytes |

This family has no BPE stage profiler. The hottest sampled self-time symbol is `unigram.unigram.encodeGap` (95.00%). Use the sampling table with the PMU rates above for stage attribution.

<details><summary>Raw counter values and perf multiplexing</summary>

| Event | Count | Runtime enabled |
|---|---:|---:|
| `cpu_cycles` | 29066142130 | 58.0% |
| `instructions` | 46116136000 | 58.0% |
| `l1d_cache` | 16725167015 | 58.0% |
| `l1d_cache_refill` | 603616796 | 58.0% |
| `stall_backend` | 17796519323 | 58.0% |
| `stall_frontend` | 1338166679 | 58.0% |
| `br_mis_pred` | 245254369 | 58.0% |
| `br_pred` | 13347654616 | 49.0% |
| `cycles` | 29265049287 | 58.0% |
| `cache-references` | 16882164873 | 58.0% |
| `cache-misses` | 592505356 | 58.0% |
| `branch-misses` | 241153536 | 58.0% |

</details>

## Piece cache

No piece cache (family); this engine family has no BPE worker cache counters.

## BPE counters

No BPE merge counters for this family.

## Top 15 sampled self-time functions

User-only `cycles:u`, 999 Hz, no-children report. Percentages are samples attributed to the function itself, not its callees.

| Self time | Function |
|---:|---|
| 95.00% | `unigram.unigram.encodeGap` |
| 2.38% | `unicode.utf8Decode` |
| 1.19% | `unicode.utf8ValidateSlice` |
| 0.48% | `sentencepiece.grapheme_tables.isIncbLinker` |
| 0.34% | `compiler_rt.memcpy.memcpyFast` |
| 0.16% | `unigram.viterbi.Vocabulary.init` |
| 0.13% | `array_list.Aligned(u32,null).append` |
| 0.12% | `0xffffb5a127294f7c` |
| 0.05% | `perf_model_report.encodeOnce` |
| 0.05% | `json.Scanner.next` |
| 0.02% | `heap.ArenaAllocator.alloc` |
| 0.01% | `heap.SmpAllocator.alloc` |
| 0.01% | `0xffffb5a1264fbdb8` |
| 0.01% | `0xffffb5a1264eba40` |
| 0.01% | `0xffffb5a12618ce08` |

## Evidence files and caveats

- [Uninstrumented perf-stat JSON](t5-base.english.stat.json); [separate diagnostics JSON](t5-base.english.diagnostics.json).
- [perf stat CSV](t5-base.english.perf_stat.csv); [self report](t5-base.english.report.self.txt); [children report](t5-base.english.report.children.txt).
- Events: `cpu_cycles,instructions,l1d_cache,l1d_cache_refill,stall_backend,stall_frontend,br_mis_pred,br_pred,cycles,cache-references,cache-misses,branch-misses`.
- If runtime-enabled is below 100%, perf multiplexed the ARM PMU and scaled the count. Ratios remain useful but have additional sampling variance; raw values are retained above.
- ARM stall events are implementation-specific PMU signals, not a complete time breakdown; frontend and backend shares need not sum to 100%. WSL2 perf_event_paranoid=2 restricts kernel visibility, so sampling is explicitly user-only.
