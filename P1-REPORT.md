# P1: Pretoken and pair-cache characterization

## Status

**BATTERY PENDING.** The instrumentation and standalone driver are implemented;
no benchmark battery has been run as part of this change.

## Design

The driver isolates the two BPE caches rather than enabling both in the same
row:

- `pretoken` uses the production ranked BPE kernel. `cache_capacity` sweeps the
  direct-mapped pretoken table and the pair cache is absent.
- `pair` disables the pretoken table and uses the proposal kernel. Capacity zero
  uses exact pair reencoding; positive capacities use cached pair checking and
  size the direct-mapped pair table to the same sweep value.

Both caches are swept over **0, 64, 256, 1024, 4096, 16384, and 65536 entries**.
The worker remains single-threaded so all lookups reach the attached counters.
`WorkerOptions.pair_cache_capacity` now controls the previously fixed 16384-entry
pair table. It must be zero or a power of two.

Every case starts with one untimed warm-up encode. It then runs N diagnostic
iterations, detaches the statistics sinks without clearing the warm cache, and
runs N timed iterations over the identical corpus. The reported hit/miss counts
come from the diagnostic pass; elapsed time and hardware counters come from the
timed pass, which performs no counter writes. The diagnostic binary retains its
null-sink branches, while ordinary production roots compile all pretoken counter
logic and storage out at comptime.

A ranked, uncached encoding is the correctness oracle. Warm-up and timed output
IDs must match it in every case. Output storage and worker scratch are retained
across iterations. Setup, model compilation, warm-up, the diagnostic pass,
correctness checks, and JSON output are outside the timed interval.

## What the counters measure

For `pretoken` rows:

- `hits` is the number of exact key/hash matches returned by `PieceCache.get`.
- `misses` is every other lookup, including keys over the 16-byte cache limit.
- `hit_rate` is `hits / (hits + misses)`, or `null` when there are no lookups.
- Capacity zero has no table and therefore no cache lookups.

For `pair` rows:

- `hits` and `misses` are the existing V2 pair-table probe counters.
- A compatibility decision accepted by the boundary bitmap before a table probe
  is not included. Capacity zero performs reencoding and reports no V2 probes.
- Other proposal counters remain available in `CacheStats.pair` but are not
  duplicated in the output schema.

`MB_per_s` is decimal megabytes per second over the N timed encodes. The clock is
Zig 0.17's monotonic `std.Io.Timestamp` (`awake`). Per-lookup timer reads were
not added: they are not cheap relative to a cache hit and would change the cost
being characterized. Instead, on Linux the driver attempts a grouped
`perf_event_open` measurement of user-mode CPU cycles and instructions for the
whole timed loop. Counts are scaled by `time_enabled / time_running` when the
group is multiplexed. `cycles_per_byte` and `instructions_per_byte` are `null`
when perf is unavailable or the group does not run; wall-clock throughput is
still reported. No cycle value is inferred from elapsed time.

Output is one JSON object per line with `cache`, `capacity`, `hits`, `misses`,
`hit_rate`, `MB_per_s`, `encoded_bytes`, `elapsed_ns`, `cycles_per_byte`, and
`instructions_per_byte`.

## Reproduction

Run from the worktree root. The static archive supplies the separately compiled
SIMD tier objects to the standalone Zig source without changing `build.zig`:

```sh
cd /tmp/p1-wt
~/.zig/latest/zig build -Doptimize=ReleaseFast lib
~/.zig/latest/zig run -O ReleaseFast \
  tools/cache_char.zig zig-out/lib/libzztok.a -- \
  --model models/qwen35-4b/tokenizer.json \
  --corpus fixtures/english.txt \
  --iters 20 > P1-results.jsonl
```

Use a larger iteration count if a row's elapsed time is too short for stable
throughput or PMU measurements. Perf permissions and virtualized PMU support
control whether the two hardware-rate fields are numeric.

## Measured values — BATTERY PENDING

The orchestrator owns the coordinated measurement battery. Populate one table
per cache kind from `P1-results.jsonl` when those results are supplied.

| Cache | Capacity | Hits | Misses | Hit rate | MB/s | Cycles/byte | Instructions/byte |
|---|---:|---:|---:|---:|---:|---:|---:|
| BATTERY PENDING | — | — | — | — | — | — | — |
