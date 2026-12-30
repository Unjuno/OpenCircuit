# Does changing sign reverse damage?

[Decision rule](hypothesis.md) · [Replay](reproduction.md)

Same three pairs, 25/75 anchor, two-token greedy EM and 256 windows
per title as phase 67, on separate texts. Before the joint forward,
rank each group of 16 by the weighted scale product. Use the highest
four to define the high stratum. Apply both signs in float64 to the
same base logits after the model's float32 forwards. Results count
pair-prompt evaluations, so each title has 256 unique prompts and
768 evaluations. Resampling keeps pairs aligned.

For target log probability changes g+ and g− the positive-direction
term is (g+ − g−)/2. The penalty is −(g+ + g−)/2. Verify the latter
directly from log partitions. The penalty is nonnegative by convexity
and target-independent. A large penalty does not exclude one helpful
direction. The sign comparison uses only the first prediction step.
The hits require both tokens. No training. Approximately 730.21 GFLOPs
of dense projections across five passes per pair and prompt. No
additional forward pass for sign inversion.
