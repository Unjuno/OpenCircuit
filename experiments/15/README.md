# Phase 15 · Native branch effects

[Protocol](hypothesis.md) · [Reproduction](reproduction.md)

For Pythia 14m and 31m, remove one native branch at a time before
final layer normalization. Add a quarter of the resulting logit
difference (intact minus ablated) to mean logits. This tests whether
branch-specific reweighting offers useful alternatives to native
weighting. There is no cross-width map. Two controls give one donor
62.5% weight. Four more inject corresponding effects from random
Great Expectations windows (512-window bank, seed 15).

Use the [phase 13 causal EM method](../13/README.md). audit.csv starts
with two donors and mean, followed by four branch candidates, then
six controls. Compare 24 paired differences to mean over two books.
Oracles use labels only to bound available opportunities. This is
a development screen with one model pair and possible pretraining overlap.

All 44,562,432 parameters are frozen. No training. Estimate 410.71
GFLOPs for both backbones including unrelated contexts and 474.73
GFLOPs for vocabulary projections (native and two ablations per model
and context). These estimates omit attention score and elementwise costs.
