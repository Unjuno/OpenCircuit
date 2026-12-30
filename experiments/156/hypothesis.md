# Matched attention response control
Use 14M attention heads 1,6,13,18,23 (zero-based flattened layer,
head) in place of five MLPs. Ablate only final-token head output
before dense projection. Keep half-scale logit transfer to 70M.
Use phase 150 prompts to fit static eight-component probability
weights by phase 154 EM, 200 updates. Freeze before scoring the
same 7 and 32 token contexts as 155. Compare NLL vs intact learned
blend and MLP blend in both contexts plus 70M and equal mixture
at 32. Require all six positive paired adjusted lower bounds,
20000 draws seed 15601 over 16 books, Bonferroni family 95%.
Secondary comparison on shared targets. No generation claim.
