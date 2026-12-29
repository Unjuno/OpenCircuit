# Format-specific choice of policy class

[Protocol](hypothesis.md) · [Replay](reproduction.md)

Use phase 51 features, donor hashes and action IDs. Fixed actions
0–4 are raw 14m, raw 31m, equal logit average, 25% 14m with 75% 31m,
and half the head 13 response added to 31m. Candidate 5 is the
colon-trained zero-margin gate and 6 the mixed zero-margin gate. Fit
data and validation labels come only from phase 48. The test audit
is opened by evaluate.py after choice generation. Validation is reused
from previous phases and cannot serve as independent confirmation.

Charge phase 51 offline work (1.159 TFLOPs in dense projections,
including repeated development and feature checks), zero donor
updates, plus 4 × 512 × 10 gradient FLOPs per logged iteration over
1,100 fitted coefficients including ten bootstrap replicas per gate.
