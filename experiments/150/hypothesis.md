# Candidate-free continuation
Seven cue tokens then three greedy predictions, full vocabulary.
Each step recompute all prefixes. Half-scale intact minus current
position ablated 14M MLP logits added to 70M for layers 0–4.
Switch from 70M only to a different winner with a strictly larger
top-two gap, highest gap first. Fixed control layer 2. Verify gate
free rollout against causal prefix hits. Score all controls by
causal greedy prefix matches and reference NLL. Pilot one .04
window per work before scoring .92 windows in all 12 twelfths.
Require a new full hit beyond donors and mixture plus positive
paired lower bounds vs three donors, equal probability mixture and
fixed layer 2. Bonferroni 95%, 20000 whole-book draws seed 15001.
Report prefix hits and NLL separately. No training.
