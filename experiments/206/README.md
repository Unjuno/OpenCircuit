# Single-head screen
Use all 72 candidate heads, eight features each. Global indices
0–23 belong to 14M, 24–71 to 70M. Within-model indices in results.csv
are zero-based. The first layer has four or eight heads respectively.
Train 72 logistic models with nine parameters each and 960 rows.
2356 solver iterations, about 4 × 960 × 8 matrix operations per
loss and gradient evaluation plus line searches. No new model
passes or donor updates. features.csv retains only the selected
columns. The two first-layer winners duplicate the overall winners.
