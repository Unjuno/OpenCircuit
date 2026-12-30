# Does broader donor computation outperform a single late head?

Use the eight phase 105 test titles at fresh positions, midpoints
of the first eight gaps between the 16 previous windows. Freeze
layer 29 containing head 268. Remove its entire attention output
or its MLP output at the three prediction positions in Instruct.
Apply half the resulting logit difference to base, just as for
head 268. No search or training. Compare both broader transfers to
intact base, the fixed single head and equal probability mixing.
Flag a path only if its three adjusted lower bounds are positive.
Resample eight whole books 20,000 times seed 10701, Bonferroni 95%
across all six tests. Record mean absolute token log probability
change, greedy hits and losses. These are new excerpts of reused
works, not independent authors relative to confirmation.
