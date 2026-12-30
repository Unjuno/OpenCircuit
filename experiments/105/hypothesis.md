# Functional selection for Instruct-to-base prose transfer

Use first four new Gutenberg titles for screening (eight disjoint
windows each), remaining eight for confirmation (16 each). Authors
are disjoint across splits. Use evenly spaced starts over 10–90%
of each body. Score three next tokens after 20. Freeze both phase
27 donors. Add half the Instruct intact minus head-deleted logits
to base at prediction positions. Pick the largest screening mean
target log probability among intact base then eight fixed heads
in config order, first wins ties. Commit choice before test scoring.
Abstention fails the improvement test. Compare to base, Instruct,
mean logits, equal probability mixture, same head self on base,
and fixed Instruct head 168 transfer. Require all six simultaneous
lower bounds positive. Bootstrap eight whole books 20,000 times
seed 10501, Bonferroni 95%. Report greedy suffix hits, unique
rescues and damage. No gradient fitting or post-test tuning.
