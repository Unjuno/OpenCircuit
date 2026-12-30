# Confirm prompt-only routing
Freeze 201. Add 240 new tables (seed 19941) after all 199 splits,
including the retired test tables in the duplicate exclusion set.
Generate three tokens greedily. Primary 14M gate uses prompt-only
attention, threshold 0.90. Require positive adjusted lower balanced
EM gains against intact 14M, always, a random other head, intact
70M, probability mean and a cyclic one-table shift of decisions
in generation order after independent within-table permutations.
Also require positive crossed gain over intact 14M and lookup loss
below five points. Bonferroni eight contrasts, 20000 paired
table bootstrap draws seed 20201. Equal task weighting.
Report prompt-key parser and 70M-triggered 14M as secondary,
including novelty beyond parser. Same task template and models.
