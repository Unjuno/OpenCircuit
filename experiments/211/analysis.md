Validation chose A at 28.02% balanced EM vs local 26.88%, donor
27.08%, B 27.60%, parser 28.65%. C abstained. A passed screening
but its net score ranks crossed rescues poorly (AUC .388). B uses
two full month branches and ranks lookup harms better (negative
score AUC .865), without a validation win. Task recognition, rare
events and threshold instability could explain selection. A requires
fresh testing. Summary pairs are ROC AUC and average precision.

Frozen parameter slots 84,494,336. Four 14M passes per query,
149 total input positions, four output projections and both QK
slices cost approximately 1.31 dense TFLOP over 3200 queries,
excluding softmax, attention products and feature arithmetic.
Six logistic fits update 78 coefficients including biases plus
three calibrated thresholds. Each objective and gradient costs
roughly 4 × 1920 × feature count FLOP plus nonlinearities, with
iterations in lock.json and unmeasured line searches. Timing and
zero updates in environment.json refer to frozen extraction only.
