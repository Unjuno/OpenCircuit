# Phase 26 · Frozen transfer to disjoint tokens

Use 256 seed 26 tables crossed over phase 23 formats. Replace all 48
semantic token IDs with an unseen set. Keep phase 20 calibration, phase
23 logistic heads and original thresholds 0.02 and 0.05. Require paired
hybrid EM to have positive simultaneous lower bounds against both raw
donors, both corrected donors, both means, separator, both phase 23
routers and a four-format lookup choosing the highest paired hit count
among actions 2,3,4,6 on the 192 phase 23 training tables (first on ties).
Also require a hit missed by both raw donors and raw mean. Use 20,000
whole-table bootstrap draws, Bonferroni 95% family. No tuning.
