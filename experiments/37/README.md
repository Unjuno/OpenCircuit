# Phase 37 · Query routing of a head-dependent effect

[Protocol](hypothesis.md). Reuse phase 36 donor files and phase 33
software. From this directory

    export OPENBLAS_NUM_THREADS=1
    python -m unittest
    python run.py
    python evaluate.py
    python verify.py

Restart a single writer for cached batches. Only verify.py needs no
model files or generated arrays. Each audit row is a two-token query hit.
The 512 tables contribute two rows each in first then last order.
The final 384 rows are test queries. IDs 0–4 follow audit column order.
Both routers see the first-position log confidence and top-two logit
gap for all five paths. The feature invariance check replaces the first
reference token for one batch. No labels or second-step effects enter
selection. Each query can use a different path. Hit rates require
both queries correct. This means an exclusive paired hit can come from
combining native actions, even when no new token is predicted.

Standardize on fit prompts and use logistic heads (C=0.1), ten bootstrap
refits by whole table. Choose the margin separately per router by paired
validation hits. Native-only describes eligible actions. It still pays
the ablation feature cost. The upper bound assumes labels at both
decisions. Five simultaneous comparisons use 20,000 table draws.

Frozen donors, 44,562,432 parameters. Fifty heads with 550 coefficients
plus scaling statistics. Estimate one gradient per solver iteration
(4 × 512 × 10 FLOPs). Dense forward projections cost about 377.86
GFLOPs including a batch for invariance. Deploying this rule requires
both donors and an ablated forward at least for the first token.
