# Can recipient uncertainty forecast when to add the MLP response?

Use all twelve phase 105 books with 15 starts per title three quarters
into the fixed 16-start grid gaps. No overlap with earlier starts,
quarters or midpoints. Use first four authors for fitting and final
eight for evaluation. For each next token independently collect intact
base entropy, top log probability and top-two gap before any Instruct
call. Predict the gain in target log probability from adding the
phase 109 tenth step. Fit standardized ridge regression (alpha 10,
intercept) on 180 development tokens. No calibration or tuning.
Use response only if predicted gain strictly positive. No future
tokens or reference scores enter the feature vector. Teacher-forced
exact match is valid for this deterministic causal gate.

Require positive adjusted lower bounds for mean token gain vs
intact base, always tenth step, and equal donor probability mixture,
plus lower prediction squared error than a development mean constant.
Resample eight evaluation books jointly 20,000 times seed 11001
with Bonferroni 95% over four tests. Record hit changes and selection
counts. All paths executed offline, no measured inference savings.
