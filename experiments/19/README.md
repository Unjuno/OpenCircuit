# Phase 19 · Isolate the common logit effect

[Protocol](hypothesis.md) · [Reproduction](reproduction.md)

For each final attention and MLP branch of the frozen phase 15 pair,
compute the difference between native and branch-ablated logits.
Estimate the mean over 512 unrelated training windows per position.
Evaluate four banks in this order on The War of the Worlds and The Prince.

1. Raw branch differences.
2. Mean differences independent of the prompt.
3. Raw minus mean, retaining input dependence.
4. Random training-window effect minus mean (seed 19).

Use a quarter scale throughout and the phase 13 causal two-token hit
method. Each group has four actions in 14m attention, 14m MLP, 31m
attention, 31m MLP order. The summary reports distinct hits excluding
both donors and mean, with a symmetric matrix counting overlaps between
banks. Fixed-policy paired EM intervals use 20,000 bootstrap resamples
of 16 adjacent 32-window clusters per book with Bonferroni correction
for 36 comparisons. Neither the intervals nor the screening rule cover
variation across pretraining seeds. A weak constant effect could also
reflect changes in magnitude or corpus. No online selection is inferred.

No gradient training. The mean stores 402,432 empirical floats. The
local training-effect cache holds 824,180,736 bytes. Each of 1,536
windows uses both frozen backbones and two positions with six vocabulary
heads. Estimated 308.03 GFLOPs in backbone projections plus 356.05
in heads under phase 15 exclusions. Each screening bank shares logits.
