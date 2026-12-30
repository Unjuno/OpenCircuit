# Unchanged head on two-digit addition
Use two-digit operands and two-digit sums with equal counts
of carry and no carry. Sample unique unordered operand pairs,
randomize order, exclude all demonstrations and their reversals.
Four fixed demonstrations. Score the entire three-token greedy
answer (space and two digits) with no injected prefix. On the
last token double SmolLM2 layer 23 head 0. Compare with intact,
zeroing the same head and doubling the random control from 219.
Require three positive adjusted lower bounds for exact match,
paired bootstrap within carry strata with 20000 draws and seed
22902, Bonferroni for three two-sided contrasts. No fitting.
Report first errors and available headroom. This is a new task
on the same model and does not test an independent model group.
