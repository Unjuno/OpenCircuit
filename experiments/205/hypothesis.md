# Unlabeled intercept adjustment
Add 64 calibration and 160 evaluation tables after 204. Keep all
201 coefficients. Use the mean raw prompt logit in each known
format on calibration prompts only. Subtract the difference from
the original-format mean, retaining logit(0.9) as threshold.
No target or outcome input. Lock before evaluation. Require positive
lower balanced EM gain vs frozen threshold on each changed-arrow
format and vs intact on all three shifted formats. Require lookup
loss less than five points vs intact on those three. Bonferroni
eight, 20000 paired table draws seed 20501. Unchanged task proportions
and known format IDs are assumptions. Also report the parser.
