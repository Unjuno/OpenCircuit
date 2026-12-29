# Phase 37 · Select head effects without the reference

Noun keys only. Fresh seed 37. Split 512 tables into 256 fit, 64
validation and 192 final tests. Evaluate both queries independently
and require a paired hit. Default to 14m, fixed from phase 36.
Fit logistic query-correctness heads for 14m, 31m, mean, 25% small
mixture and phase 36 transfer. Compare full routing (default plus
31m, mean, transfer) to native-only (replace transfer by mixture).
Both see the same prompt-only confidence and margin features including
transfer. Fit ten table-bootstrap heads per action, average predictions.
Tune margin from 0, .01, .03, .1, 1 on validation paired hits, ties
prefer fewer overrides then higher margin. Require simultaneous positive
paired lower bounds vs both donors, mean, transfer and native-only
selector plus an exclusive hit. Bonferroni bootstrap over tables.
