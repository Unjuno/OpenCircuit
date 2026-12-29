# Phase 17 · Can a gate realize the opportunities?

[Protocol](hypothesis.md) · [Reproduction](reproduction.md)

Follow [phase 15](../15) for six control paths and four native branch
effects. IDs are zero-based audit column indices. Fit three matched
routers with four alternatives each plus no-op ID 2. Native uses 0,
1, 7 and 8. Branch uses 3–6, unrelated uses 9–12. All use the same
data sizes, regression settings and threshold grid. Inputs are
log confidence, log margin, top-one agreement with mean, and log
probability differences vs mean for two leading IDs (the baseline
and the candidate winner). Combine each path's five features with
the first three paths' features. Duplicate columns for native actions
are retained. Each action has separate rescue and harm logistic heads,
C=0.05, with ten bootstrap refits. A constant event uses its empirical
rate. Standardize on the original calibration set. Select maximum
average rescue probability minus harm above one margin per group.
Reference labels are used in fitting and validation and for scoring.

Use the first 1024, next 512 and final 1024 audit rows as calibration,
validation and test respectively. The four alternatives must already
be evaluated at the first step to get these features. This is a
post-local-execution policy. A causal two-position pass gives exact
hit indicators as in phase 13. The initial batch asserts feature
invariance to replacing all first reference tokens by zero. We never
compute policy inputs from second-position logits. choices.csv records
test path indices. summary.json reports counts per calibration seed at
the shared margin and pooled event metrics across candidates. Neither
the refits nor repeated items across paths are independent experiments.

Intervals use paired differences versus five baselines and the same
20,000 resamples of 32 contiguous clusters of 32 items, with Bonferroni
95% family coverage target. Pretraining overlap with these works is
unknown. One pair and a single test book limit generalization.

## Resources

The 44,562,432 native parameters remain frozen. The three policies
together fit up to 240 heads of 21 coefficients each plus feature
scalers. Approximate training FLOPs by 4 times 1024 times 20 times
the sum of reported logistic iterations (one gradient per iteration,
excluding line searches). Dense offline scoring costs about 885.44
GFLOPs per 1024 examples, including unrelated controls. Calibration
and test each use this budget, validation half. The extra invariance
check adds one batch or 27.67 GFLOPs. See phase 15 for exclusions.
No speedup or deployment latency is inferred from shared offline scoring.
