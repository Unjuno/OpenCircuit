# 209 · Separate learned pairing from rotary effects

    python verify.py
    cat experiments/208/analysis.md
    cat experiments/207/slice_head.py

Register matched controls for the isolated 70M head. Keep rotary
channels unchanged and permute only nonrotary K dimensions.
Use the same permutation on both nonrotary Q and K as a positive
invariance test. Compare ten seeds and refit each classifier on
199 development splits, then freeze before fresh tables after 207.
Require numerically matched joint permutations, paired intervals
vs disrupted controls, 14M local gate and parser outcomes. Record
harm, rescue, AUC, dense cost and frozen checksums. Do not optimize
on 202–205 or 207. Keep the ongoing research and PR active.
