# Larger frozen-policy test
Use four disjoint new offsets .12, .24, .53 and .67 per twelfth
of each phase 137 book. Exclude prior .37 and .81 groups. Keep
the 136 policy unchanged. Require positive paired lower bounds vs
14M, 31M, token mixture and fixed layer 2 plus a novel hit.
Primary family Bonferroni 95%, 20000 draws of 16 whole books,
seed 14101. Separately test learned selection against uniform
changed actions, uniform on the same questions and a confidence
heuristic choosing the changed path with largest top-two gap
only when greater than intact 31M gap. Require positive simultaneous
lower bounds over those three for a selection claim. Report
the two families separately. No stopping based on partial results.

Pre-inference amendment. Duplicate strings failed the uniqueness
assertion before any scoring. For new groups skip repeated distractor
triples within a group using the existing one-token advance rule.
Keep prior groups unaltered. Retain global uniqueness checks.
