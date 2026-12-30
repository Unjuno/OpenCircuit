# Phase 39 · Does the choice of attention head matter?

[Protocol](hypothesis.md) · [Reproduction](reproduction.md) · [Results](analysis.md)

Regenerate phase 37 training and validation (256 and 64 tables).
Check the original five action labels and phase 38 margins. The remaining
1,024 tables use the same 16 noun keys with fresh triple combinations.
Each table needs two correct two-token completions. Teacher forcing gives
the greedy exact match indicator since an incorrect first token already
fails. First-step scores alone enter the router. A first-batch test changes
the supplied continuation and checks feature invariance.

Audit columns index actions from zero. The final two add half of the
14m logit difference induced by removing head 13 or 14 to 31m logits.
This includes all downstream responses. Native and feature_only allow
actions 0–3. Full and action_only replace action 3 with 4. Control replaces
3 with 5 and uses its own scores. Each router estimates query success per
action with standardized logistic regression over ten bootstrap fits,
abstaining to 14m below a validation margin. See phase 38 for feature sets.
Choices cover test only. Exclusive excludes both donors and mean.
Required counts exclude tables solvable by an oracle choosing among
0–3 per query, then additionally allowing the alternative head.

The offline sweep uses three 14m passes and one 31m pass per query,
including 32 extra queries for invariance. Estimated dense projections
total 1.159 TFLOPs over 2,720 evaluations, excluding attention products
and nonlinearities. Full and control each need two 14m passes and one
31m pass at decision time. No donor updates. Both share the same
44,562,432 donor parameters. Each ten-feature policy fits 550 scalar
coefficients including intercepts. The eight-feature fit uses 450.
No throughput or free-running generation claim.
