# Post-execution routing
Use the phase 134 models, phase 94 texts and scikit-learn. Run here.

    python -m unittest
    python run.py dev
    python lock.py
    python run.py test
    python evaluate.py --save
    python evaluate.py

For replay skip lock.py with the committed choice. Recount refits
and verifies it. Restart a single writer per cohort. Each row
contains the phase 134 score columns. Groups of five start with
truth. Gate inputs use top-two gaps, top agreement and differences
between competing winners. Tests check candidate permutation
invariance. Exclude actions agreeing with 31M. Intervene only
when the largest clipped rescue minus harm estimate exceeds
the chosen threshold. Ties between paths favor the first.

Per router fit two nine-feature ridge heads (penalty 10) plus
two calibration offsets. 20 fitted coefficients per router,
18 feature normalization statistics and one selected threshold.
Training uses 180 action examples for transfer and 72 for intact
controls from the same 36 targets. Approximate training matrix
cost for both normal equations is 2 × 252 × (81 + 18) ≈ 50k
FLOPs excluding solves and preprocessing. No donor updates.
Validation and test use 240 and 480 candidate strings respectively
at phase 134 cost, about 0.38 matrix TFLOPs combined. No free
generation. All paths execute before routing. Cached phase 134
scores supply training and calibration. Books differ across splits
but authors and potential pretraining exposure may overlap.
