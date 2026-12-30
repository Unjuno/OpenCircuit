# Restrict training to actions that change the winning candidate
Before reading phase 139 scores, fit phase 136 ridge heads on changed
actions only. Use phase 134 development for fit, 134 test for calibration,
136 dev for threshold validation. Keep penalty 10, threshold grid and
tie order. Freeze before evaluation. Evaluate once on 139 as a secondary
analysis sharing its sample. Same seven comparisons and criteria as
139 plus comparison to original gate, seed 14001. Use Bonferroni over
eight contrasts. No claim of an independent replication of 139.
