# Pre-projection gating
The local 14M head response and upstream attention summaries from
199 feed two logistic predictors. The event model uses the 121
training rows on which correctness changed. The crossed model
uses 960 rows with structural supervision. Each model has 72 slopes
and one intercept. Feature standardization is folded into the fit.
Calibration uses 320 rows, validation another 320. Validation
scores count repeated-key hits three times and crossed hits once.
The live hook reads internal features before the output projection
and returns the optionally masked activation. Test code verifies
its prediction against offline actions. The parser compares prompt
keys only. Every test path generates freely, including a separate
70M rollout and equal probability rollout.

Frozen 84494336 slots. Offline scoring uses nine 14M and six 70M
passes per query including branch verification and independent
ensemble decoding. About 6.143 dense TFLOP over 640 queries excluding
attention products and normalization. Twelve greedy decisions per
query including live verification. The learned deployment path
itself needs just three 14M passes without KV reuse. Logistic fits
took 39 and 84 solver iterations, respectively. Approximate
matrix-vector work per full loss and gradient evaluation is
4 times rows times 72 FLOP. Solver line search calls are uncounted.
