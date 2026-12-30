# Matched continuation versus candidate access
Replay each phase 150 target against four local distractors.
Use identical current-position MLP perturbations and full-vocabulary
gate along each candidate prefix. Rank by mean token log probability.
Also compare a candidate-level gap rule over fixed-path sequence
scores. Verify every true candidate score against phase 150.
Require the accuracy advantage over 70M to increase from free
to restricted scoring for the unchanged gate, and candidate gap
to beat that gate and 70M. Three Bonferroni comparisons, 20000
book draws seed 15201. Retrospective format intervention, not
independent confirmation. No training.
