# Phase 24 · Does routing use table-specific information?

Before seeing phase 23 held-out results, specify a permutation test.
For each learned selector, reassign its complete eight-decision vectors
among the 256 held-out tables. Preserve format, query position and all
within-table decision dependencies. Recount paired successes under
20,000 permutations. One-sided Monte Carlo p with add-one correction.
Require the unrestricted selector to exceed the shuffled expectation
with p below 0.025 (two selectors). No training, tuning or change to
phase 23. Association cannot identify which internal features matter.
