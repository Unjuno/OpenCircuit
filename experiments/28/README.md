# Phase 28 · Whole-table reassignment

[Design](hypothesis.md). From this directory run `python run.py`
with NumPy 2.3.5. Only public decisions and binary outcomes from
phases 25 and 26 are read. No weights, training or new model calls.
Reassign each eight-query vector as a unit, so correlations between
queries and formats are preserved. Count paired hits on the receiving
table. The exact null mean uses all 256 cyclic shifts, pairing each
table once with each vector. The null tails use unrestricted random
permutations, with add-one Monte Carlo p-values. Quantiles describe
the null distribution.

In results.csv association is observed minus null mean, and composition
is null mean minus separator. Their sum is the observed difference from
the separator. Neither term is a causal intervention estimate.
