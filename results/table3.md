**Table 3.** Hypotheses and outcomes.

| Hypothesis | Outcome | Evidence: estimate [95% interval] |
| --- | --- | --- |
| H1 (reuse): reusing a recording is faster than rebuilding it, for both representations | supported | S graph reuse = 1.0507 [1.0498, 1.0514]; S tape reuse = 1.0125 [1.0118, 1.0137] |
| **H2 (interaction, main): reuse saves more time for the graph than for the tape** | supported | I = 1.0376 [1.0361, 1.0387] |
| H3 (layout): with both reused, the tape is faster than the graph | supported | S tape/graph = 1.0651 [1.0643, 1.0661] |

A hypothesis is supported if its 95% percentile bootstrap interval (10000 replicates) lies entirely above 1. H1 needs both reuse speedups. Speedups are ratios of median times per call: above 1 means reuse is faster (H1), reuse saves more for the graph (H2) or the tape is faster (H3).
