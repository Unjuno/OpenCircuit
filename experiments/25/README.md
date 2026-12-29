# Phase 25 · Use separator rule as the default

[Protocol](hypothesis.md) · [Reproduction](reproduction.md)

Use the phase 23 code for 256 fresh tables, crossing the same four
formats. Table signatures exclude overlaps with phase 23 even after
reordering. Rebuild the unchanged heads deterministically on the same
192 fit tables. Reuse the 64 validation tables to decide when to switch
away from the separator default. No phase 23 test records enter this
fit or selection. The chosen action must beat the predicted probability
of the default by strictly more than the selected margin. The default
is corrected mean for comma and corrected 31m for newline.

Report rescue and harm relative to this rule. Exclusive means both
raw donors and raw mean failed. Group four formats per table for
20,000 paired resamples and adjust for seven two-sided comparisons.
The fixed 0.05 variant is descriptive. See phase 23 for computation
details and limitations. Rebuilding heads repeats the training cost
of about 3.06 GFLOPs with no new labels or coefficients. Dense forward
estimates include 512 calibration queries, 2048 new test queries
and one 32-query invariance check. No weight updates.
Dense projection estimate including the check is 768.47 GFLOPs.
