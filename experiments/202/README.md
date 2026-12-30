# Live prompt trigger
Apply the locked 14M classifier to attention computed on the
36-token prompt. On the third decision the hook zeros head 6
only on selected rows. Verify the live tokens against counterfactual
intact and suppressed branches. The independent 70M and probability
mean rollouts feed back their own greedy predictions. The 70M
trigger is also evaluated on the cached 14M branches. The parser
masks on absent keys using only the prompt. Permute decisions
within tables using seed 20202 after shifting one table. Random
other head uses one uniformly sampled non-6 head per table.

Offline evaluation uses eight 14M and five 70M passes per query,
with 84494336 frozen slots and zero updates. Approximately 7.766
dense TFLOP excluding attention products and normalization.
Twelve greedy decisions per query including branch verification.
The deployed 14M gate needs three 14M passes, with prompt attention
reused and no 70M dependency. Rescue and harm rankings in the
summary give event count, ROC AUC and average precision.
