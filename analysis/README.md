# analysis

Everything in `results/` is generated here from the raw files. Nothing reads `src/` or `benchmark/`, so old raw files can be reanalysed after the code changes.

## Data flow

```
data/raw/timing.csv ──▶ build/analysis ──▶ results/bootstrap.csv ──┬──▶ tables.py ──▶ results/table1-3.md
                        (C++)                                      │       ▲
data/raw/verification.csv ─────────────────────────────────────────┼───────┤
data/raw/memory.csv ───────────────────────────────────────────────┼───────┘
                                                                   └──▶ plots.py ──▶ results/figure1-3.png
```

`make results` runs the whole chain, from the benchmark to the figures.

## build/analysis (C++)

- `timing_csv`: reads the timing file. K, R and the minimum batch time come from its own header, not `config.h`. It refuses a wrong row count, an error above 1e-12 (NaN included) or a short batch.
- `statistics`: `median`, `percentile_interval` (drops floor(0.025 B) sorted values from each end, no interpolation) and `supported` (lower bound above 1).
- `bootstrap`: `estimate` gives the four medians, the three speedups and I from one set of times; `bootstrap` repeats it on B = 10,000 resamples, drawing each condition's R values independently with `rng() % R` so the results are the same on any standard library.
- `analysis.cpp`: point estimates from the real data, intervals from the replicates, and the verdicts. It writes `quantity,estimate,lower,upper,verdict`, with the input header copied through and the bootstrap settings added.

| quantity | definition |
| --- | --- |
| `s_graph_reuse` | graph median / graph reused median (H1) |
| `s_tape_reuse` | tape median / tape reused median (H1) |
| `interaction` | `s_graph_reuse` / `s_tape_reuse` (H2) |
| `s_tape_over_graph` | graph reused median / tape reused median (H3) |
| `recording_cost_*` | rebuilt median minus reused median, no interval |

## tables.py and plots.py (Python)

`tables.py` uses only the standard library. `plots.py` needs matplotlib, pinned in `requirements.txt` and installed in `.venv/`.

- `tables.py` refuses to run if the input headers disagree on any shared key (commit, dirty flag, flags, seeds, n, d, R), so no table mixes two runs. Verdicts are copied from `bootstrap.csv`, never recomputed.
  - Table 1: verification errors, plus the largest per-batch error over the timed run.
  - Table 2: allocations, peak bytes, retained bytes and recorded operations.
  - Table 3: each hypothesis, its outcome and the estimate with its 95% interval.
- `plots.py`: Figure 1 (medians with intervals), Figure 2 (the two reuse speedups and I against a line at 1) and Figure 3 (recording and execution cost per representation).

Every table and figure ends with a source line: machine, OS, compiler, flags, n, d, R and commit.
