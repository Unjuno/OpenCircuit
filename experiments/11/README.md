# Phase 11 · Can a gate recover cross-width gains?

[Criteria](hypothesis.md) · [Results](analysis.md) · [Reproduce](reproduction.md) · [Follow-up](followup.md)

Two frozen Pythia checkpoints share tokenizer and family, have six layers
and widths 128 and 256. They are separate sizes trained on the Pile.
See [Biderman et al., 2023](https://proceedings.mlr.press/v202/biderman23a.html)
for the model suite. We evaluate conditional interventions on this pair.
There is no novelty claim or independent replication across model families.

Take consecutive nonoverlapping windows of 16 prompt and two target tokens
after whitespace normalization, skipping duplicate prompts. Use Pride and
Prejudice for translation (1,024), gate calibration (1,024) and threshold
validation (512), in order. Alice and then Frankenstein each supply 1,024
test windows. Book holdout does not exclude donor pretraining overlap.

For final parallel residual branch j (MLP or attention), fit centered
ridge W from small to large branch outputs on prompt-final states.
Replace half the large update by the translated small update before final
normalization. Apply either or both substitutions, then average the altered
large logits with native small logits. Repeat on the generated prefix.
Paths 0–5 are small, large, mean, MLP, attention and both. No KV cache.
Each correct answer requires both greedy token IDs. Targets never enter
generation or routing. The experiment measures continuation EM, not factual
correctness or the probability of other acceptable continuations.

Use ten bootstrap refits of separate logistic rescue and harm heads per
candidate. Average probabilities and maximize rescue minus harm above
a validation-selected margin. Ties in validation favor higher margins.
The output ablation uses log confidence and margins plus agreement.
Internal adds raw branch outputs and norms including translated deltas,
so it needs both native passes and local translation before selection,
without mixed logits. Interaction prediction subtracts both single expected
gains from the joint expected gain. The follow-up needs all six decodes.
Sequence voting counts exact matches among all six, chooses among paths
2–5 and breaks ties in path order. The oracle uses labels retrospectively.

audit.csv and fresh.csv store path hits and decisions. descriptors.json
summarizes Alice input, update and intervention norms. results.csv gives
functional effects including damage and output diversity. summary.json
includes pooled event diagnostics, not independent candidate observations.
Individual heads, KV, longer outputs and layer-spanning circuits remain open.
