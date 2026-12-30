# Greedy three-token continuations

Use phase 148 checkpoints and books. Run here.

    python -m unittest
    python run.py pilot
    python run.py test
    python evaluate.py --save
    python evaluate.py

Restart one writer per split. Pilot uses 16 separate prompts.
The gate actually generates three tokens from seven initial tokens.
At each prefix evaluate intact 14M, 31M, 70M and five 14M passes
ablating one MLP at the final position. Add half the resulting
intact minus ablated logits to 70M. Switch only if the highest
changed gap exceeds 70M. The mixture is the mean of three intact
probability distributions. Recompute the second and third steps
under reference prefixes for NLL and exact greedy hit checks.
A full greedy match requires all three reference-conditioned
argmaxes to match. Other paths are checked this way, without
materializing incorrect off-reference continuations. No text stored.

Per query five sweeps of lengths 7,8,8,9,9 with no KV reuse.
The first three free predictions use lengths 7,8,9. Including
two audit calls, approximate dense projection FLOPs are twice
[41 × (6 × 1179648 + 4718592 + 18874368) + 5 ×
(6 × 6438912 + 12877824 + 25755648)]. About 0.63 TFLOPs for
192 queries plus 0.053 for pilot. Three checkpoints hold
114,989,056 parameter slots. No updates. Switch and triple-repeat
counts use the actual rollout. Exact repeated triples alone do
not diagnose collapse. Generated tokens 576 plus 48 pilot.
