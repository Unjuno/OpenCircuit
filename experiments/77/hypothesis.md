# Can the frozen selector improve prompt-constrained retrieval?

Seeds 7701 and 7702. Use the matched 128 tables by two orders by two
formats by two queries design of phase 76. For every path, rank the
three value strings present in the prompt by summed conditional log
probability, breaking ties by row index. The selector uses only first
position unrestricted confidence features as in phase 76. Never use
the correct row or the reference for scoring candidates. This injects
a schema prior shared by all methods. No claim about free generation.

Require positive simultaneous lower bounds on paired exact match
differences against each donor, mean logits, self and transfer under
the same candidate restriction. Use 20,000 paired table bootstrap
replicates, seed 7701, Bonferroni 95% over five comparisons. Also
report pairs gained and lost vs mean, both-donor misses recovered
and counts per order. Reject superiority if any lower bound is
nonpositive. No training. A dictionary can solve this task exactly.
