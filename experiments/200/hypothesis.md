# Conditional month suppression from internal states
Use only the 72 features from 199. Compare logistic regression
(C=0.1, standardized) predicting rescue vs harm on changed
correctness events and a logistic predictor of whether the
prompt is crossed, trained on all queries. Calibration selects
a threshold for each maximizing equal-weight task EM over
0.05 to 0.95 in increments of 0.05, ties prefer less suppression.
Include never and always. Choose policy by validation balanced
EM, then lookup EM then order never, event, crossed, always.
Require a learned policy, positive lower balanced EM gains over
14M, always, random, 70M and equal probability mean, positive
crossed gain over 14M and lookup loss below five percentage points
vs 14M. Bonferroni over seven contrasts, paired bootstrap over
160 held-out tables, 20000 draws seed 20001. Report separately
against a parser that masks only absent keys. No claim of beating
a symbolic date converter. Pre-intervention features available
after local computation, before downstream layers. No labels at inference.
