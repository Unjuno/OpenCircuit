# Instruct MLP response on SmolLM2 base

The plus path adds half the intact minus ablated Instruct logits
to base. Minus reverses that transfer. Masked uses ablated Instruct
alone. Hooks silence the MLP output across all nine input positions.
The last three causal outputs score three targets given seven tokens
and the preceding reference tokens. A full greedy hit requires all
three argmax decisions, so later prefixes after a miss cannot earn
a full hit. No free decoding. Raw cache groups contain three losses
then three hit flags. The mean is a probability mixture.

Seven passes per example, approximately 2.797 dense TFLOP over
192 examples (2 FLOP per MAC, includes three final projections,
excludes attention products, hooks and normalization). Two frozen
related checkpoints, 269030016 parameter slots. No training.
NLL intervals compare to equal averaging and are pointwise 95%
book bootstraps. They do not correct for selection among layers.
