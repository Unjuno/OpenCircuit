# 170 · Joint internal ablations versus summed responses

    python verify.py
    cat experiments/165/run.py
    cat experiments/168/analysis.md

Register simultaneous last-position masking of two heads from
different 14M layers. Use same-prefix intact minus joint logits
and compare to the sum of the two single logit deltas, with 70M
as recipient. Assess NLL, full greedy EM, wins and losses versus
both single responses and intact controls. Use phase 150 only
for selection and lock before evaluation. For fresh phase 134
book positions consider .17 per twelfth, checking 134,158,162
and 165 windows before scoring. Separate effect magnitude from
beneficial synergy. Continue after PR 1 checkpoints.
