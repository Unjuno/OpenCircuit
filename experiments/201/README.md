# Prompt attention diagonals
For each frozen head and suffix length 1 through 8, take the
maximum over nonoverlapping earlier windows of mean attention from
suffix positions to the corresponding earlier positions. This
preserves relative position without requiring date parsing.
The model sees 36 prompt tokens. No generated tokens or targets
enter the feature calculation. Fit the two sparse classifiers
independently to crossed status with L1 regularization. Calibration
chooses thresholds from 0.05 to 0.95 in steps of 0.05, maximizing
balanced EM then minimizing interventions then favoring a higher
threshold. Use cached greedy 199 decisions to score policies.

One prefill per checkpoint per example, 1600 examples, about
2.310 dense TFLOP excluding attention products, no output head,
84494336 frozen slots. The classifiers fit 192 and 384 slopes
plus one intercept each on 960 rows. Solver iteration counts
and nonzero weights are saved in model.json. No gradient updates
to the language models. No test rows in this phase.
