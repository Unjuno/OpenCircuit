# Can candidate confidence improve on fixed self?

Use 256 fresh Pythia tables 8801/8802 in original generator order
with both word orders, both formats, and two endpoint queries. Use
96 fit, 32 calibration, 32 validation and 96 final test tables.
No prior test data used for fitting. Fixed self is the default.
Allow override by 14m, 31m or mean logits when their top candidate
differs. Extract each of four paths' top candidate log probability
(normalized over the prompt candidates), log margin, and agreement
with the alternative and with self. Include the alternative identity
as three indicators. Do not encode a preferred row or query key.

Fit pooled binary rescue and harm logistic models (standardized
fit features, C=0.1) on disagreements using ten table bootstraps
seeds 0–9. Average predicted probabilities. Calibrate each with
a logistic model (C=1) on calibration logits. For single-class
fits use a Laplace-smoothed constant. Choose the alternative with
largest estimated rescue minus harm only above a threshold from
0, .02, .05, .1, 1. Choose on validation paired complete hits,
breaking ties toward higher thresholds. Compare a simple maximum
margin selector across all four paths. Ties favor self, then
14m, 31m and mean. Decisions use no reference. This is downstream
routing after all paths execute and cannot establish savings.

Require positive lower bounds vs self, 14m, 31m, mean and margin
in paired complete accuracy on final test. Resample all eight
queries per table jointly 20,000 times seed 8801, Bonferroni 95%
over five contrasts. Report interventions, rescue and harm, test
disagreement AUC, AP and Brier for each predictor. If the gate
abstains, report ties as failure. No adjustment after evaluation.
