# A quarter-budget interaction audit

Secondary phase 65 analysis registered before examining its results.
Within each block of 16 consecutive prompts, inspect the joint effect
only for the four highest absolute singleton forecasts. Ties favor
earlier prompts. Compare total absolute interaction captured with
uniform choice of four prompts in expectation. Report the fraction
of total mass captured and aggregate net exact-hit difference from
anchor if a system used joint on these prompts and anchor otherwise.
The latter is descriptive and independent of the primary magnitude
test. No claim that larger interaction predicts the sign.

Require more than 25% mass captured and a positive adjusted lower
bound on captured minus expected absolute mass per prompt in all six
book/pair cells. Draw 20,000 paired resamples of the 16 blocks per
cell with Bonferroni 95% over six, seed 6601. Only joint calls are
limited. Baseline and two singleton deletions still run on all inputs.
