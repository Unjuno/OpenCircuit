# Phase 36 · Can the head 13 effect be reused?

128 new matched templates, seed 36. Primary endpoint paired noun EM.
Transfer half of the causal logit effect of head 13 (native 14m logits
minus logits after removal, including downstream computation) to intact
31m. Compare to both donors, mean, a 25% small donor mixture, an unrelated
head 13 effect from 32 separate calibration templates and a random other
head effect at equal scale. Require positive simultaneous lower bounds
against all six and a hit missed by both donors and mean. Use paired
bootstrap over whole templates, 20,000 draws and Bonferroni correction.
No tuning. Report numbers as exploratory. This tests output-space reuse,
not transplanting weights or reducing inference compute.
