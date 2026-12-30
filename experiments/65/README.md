# Unseen head pairs and interaction rank

[Decision rule](hypothesis.md) · [Replay](reproduction.md)

Use the phase 62 response, table of first-token log probabilities
and partition predictor. Store one row per prompt in order of pair,
book and prompt. Reconstruct the target by adding joint and anchor
log probabilities and subtracting both singleton values. The sign
and absolute magnitude are distinct outcomes. The two hit columns
evaluate entire two-token greedy answers.

For each title and pair rank magnitudes using midranks. Compute
Spearman correlation as the dot product of centered unit rank vectors.
The null permutes 16 consecutive blocks of 16 predictions, keeping
within-block order. Count ties conservatively. The six comparisons
share prompts. Their Bonferroni correction does not assume independence.

No gradients. Three runs over the same 512 queries, each using the
phase 62 forward count and a 32-query check. Estimated dense work
782.17 GFLOPs including repeated native computations. The 44,562,432
donor parameters are counted once. Only two layers are tested.
