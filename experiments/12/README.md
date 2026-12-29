# Phase 12 · Does the source state matter?

[Decision rule](hypothesis.md) · [Analysis](analysis.md) · [Reproduction](reproduction.md)

Use the frozen Apache-2.0 Pythia 14m and 31m pair and shared tokenizer from
[phase 11](../11/README.md). Take nonoverlapping 18-token windows from
Pride and Prejudice after 3000 windows, excluding repeated 16-token prompts.
The next 1024 fit an affine attention map, 1024 calibrate gates, 512 select
thresholds. Hold out 1024 windows of Moby Dick, starting at line 863.
Book holdout cannot rule out memorization from the Pile.

The six columns after item ID in audit.csv are greedy two-token exact hits
for path IDs 0–5. Last four columns give gate decisions. Paths 0 and 1
decode donors, 2 averages logits, 3 replaces half of the large final attention
update by a translated small update, 4 simply removes half, 5 substitutes
a translated training update sampled with replacement (seed 12, fixed
per item across steps). These three interventions average modified large
and native small logits. Each path conditions on its own first token.
A training-bank draw avoids mixing held-out prompts.

Predict first-token log-probability change relative to mean with ten
bootstrap ridge regressors using four update norms, three native/mean
confidence and margin pairs and a donor agreement bit. The translated norm
requires local evaluation. No mixed logits or targets enter selection.
Average the estimated gains. Each intervention gate picks its fixed action
or mean, and native routing chooses among donors and mean. Fit one threshold
per gate on validation. Seeds resample calibration only, with shared cuts.
Report NLL for token one as a diagnostic. EM is primary. Comparisons use
equal two-token budgets with different execution costs. The run exhaustively
scores paths offline. No deployed speed comparison was made.

## Cost model

The 44,562,432 donor parameters are unchanged. Added models have 33,024
effective map parameters and 720 ridge coefficients including intercepts
and the zero mean target. Standardization statistics are additional.
Map feature collection costs approximately 193.27 GFLOPs. Ridge normal
equations cost about 110 million FLOPs for translation and 4 million for
ten gate fits. Dense estimates count two FLOPs per multiply-add, six
blocks per donor with twelve square matrix equivalents per block, five
output projections and one map per prefix. See summary.json for actual
prefix counts and estimated projection costs, including calibration labels.
Second steps recompute 17 positions. Attention score products, nonlinearities,
memory traffic, preprocessing and gate application are outside estimates.
