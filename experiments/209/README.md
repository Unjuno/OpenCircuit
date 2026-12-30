# Permuting only nonrotary channels
On 70M head 3, the first 16 QK channels carry rotary position
information. Within the remaining 48, permute keys including
bias. Jointly permuting query and key channels preserves their
dot product in exact arithmetic. Classifiers fit on 960 examples,
then calibrate on 320 with the 206 criterion. The 14M local slice
uses its locked 206 coefficients. All policies share the generated
14M prefix. The original 70M policy also executes in a live hook.
The paired CSV has targets (3), generated prefix (2), intact,
always and live month tokens, original and local scores, ten
K-only scores, ten maximum descriptor errors from joint permutation
and ten trigger flip flags.

Evaluation uses 1280 prompts and five greedy decisions per prompt.
Frozen checkpoints 84494336 slots, extracted slices duplicate
existing weights. Fit 11 classifiers of nine parameters each.
Iteration counts in models.json. Cost per logistic loss and gradient
evaluation roughly 4 × 960 × 8 matrix FLOP. Controller extraction
passes for development cost approximately 0.0664 dense TFLOP.
Test including 21 donor slices, local slice and intact and masked
recipient branches costs approximately 0.775 dense TFLOP. Excludes
attention products, normalization and descriptor computation.
