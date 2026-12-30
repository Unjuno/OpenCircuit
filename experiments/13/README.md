# Phase 13 · Cross-book development screen

[Protocol](hypothesis.md) · [Reproduction](reproduction.md)

Use the phase 11 frozen pair and centered ridge translation, separately
for each branch. Path 2a is attention at block index 2, 5m the final MLP.
For each path, replace half of the 31m update with the translated 14m
update, zero, or an unrelated translated pair from the training bank.
Use the same random bank index per example across paths. Recompute every
later layer. Average modified 31m and native 14m logits before greedy
decoding. No path selection is trained in this screen.

The causal model processes a 16-token prompt followed by the first
reference token in one pass. Patches affect positions 15 and 16.
Position 15 cannot attend to 16. If the first prediction is wrong,
exact match is already impossible. Otherwise the reference prefix
equals the greedy prefix. This yields the greedy two-token exact hit
indicator only. Do not interpret second-token guesses on failed first
steps as free-running generation or use them as router features.
The unrelated path uses paired training states independent of the query.

audit.csv records binary path hits in book order. results.csv reports
paired EM differences vs mean as lower and upper limits, using 20,000
draws of 16 contiguous 32-window clusters per book and Bonferroni
correction for 28 comparisons across books. Summary oracles use mean
plus the union of four transfers or eight controls. Counts beyond controls
exclude both native donors and mean too. Controls have twice as many
paths in the union. Neither oracle is a deployed model. Training corpora
may include these texts. The two development books cannot establish
generalization to other model families.

## Compute

Four affine maps, 132,096 effective coefficients, fitted on 2,048 states
each. No donor updates. FP32, four CPU threads, no GPU. Dense estimates
with two FLOPs per multiply-add give 205.35 GFLOPs each for training
and screening native backbones, 492.85 for six three-layer suffixes,
712.09 for vocabulary heads, about 0.88 for ridge fits and 1.07 for
projections of bank and query states. No attention score products,
elementwise costs or data movement included. Shared native computations
are counted once. See environment.json for wall time and RSS.
