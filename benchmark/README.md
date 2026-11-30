# benchmark

The two measurement programs and the code they share. Both run the verification gate first and refuse to measure anything if it fails.

- `build/benchmark` (`timing/`) times the four conditions and writes `data/raw/timing.csv` and `data/raw/verification.csv`.
- `build/memory` (`memory/`) counts allocations, bytes and recorded operations and writes `data/raw/memory.csv`. It replaces `operator new`, so it is never linked into the timed program.

## Who uses whom

```
  timing/benchmark.cpp ──────┐            ┌────── memory/memory.cpp
        │                    ▼            ▼            │       │
        │              verification    metadata        │       ▼
        ▼                    │                         │   memory/memory_use ──▶ memory/allocator
  timing/timing ◀────────────┼──── (warm_up) ──────────┘       │                (replaces new/delete)
        │                    ▼                                 │
        └─────────────▶  conditions  ◀─────────────────────────┘
                             │
                             ▼
             src/: tape, graph, model, model_tape, model_graph
```

- `conditions`: the four conditions behind one function, `run_once(c, condition, beta, grad_out)`. The reused tape and graph are recorded once by `setup_conditions`; the rebuilt ones record inside `run_once`.
- `verification`: the gate. Each condition's gradient at β₀ against the closed form (1e-10) and finite differences (1e-6), and every pair of conditions against each other (1e-12). It returns one row per check.
- `metadata`: the `# key: value` header every raw file starts with (commit, dirty flag, machine, OS, compiler, flags, time, n, d, τ, R, K and the seeds). The Makefile passes the build-time values in as macros.
- `timing/timing`: warm-up, timing one batch of K calls with `std::chrono::steady_clock`, choosing K (`--calibrate`), and R repetitions in a seeded random order with a gradient check after every batch.
- `memory/allocator`: counts `live_bytes`, `peak_bytes` and `alloc_count` by storing each block's size in a 16-byte header in front of it.
- `memory/memory_use`: `measure_call` (allocations and peak bytes of one warm call), `retained_bytes` (what the recording keeps between calls) and `count_ops` (records or nodes, inputs included).

## Protocol of one timing run

```
verify ──▶ write verification.csv ──▶ stop if any check failed
   │
   ▼
warm up each condition (10 calls)
   │
   ▼
for rep in 0..R-1:
    shuffle the four conditions (seeded)
    for each condition:  time the K calls ──▶ check the gradient against tape rebuilt at β₀
   │
   ▼
refuse if any batch is under 10 ms or any error is above 1e-12 ──▶ write timing.csv
```

Raw files are never overwritten. Both programs check their output paths before they start and refuse if a file exists.
