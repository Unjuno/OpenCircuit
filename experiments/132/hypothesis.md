# Is convex score routing worth learning?
On 131, maximize each target's minimum true-minus-wrong margin
under nonnegative weights summing to one. Compare the hull of
base, Instruct and mixture against that hull plus five direct MLP substitution
scores. Require at least one newly feasible target in each split
before fitting such a router. This label-aware diagnostic bounds
input-dependent convex combinations of whole candidate score
vectors with common weights across alternatives. No inference
policy or population claim. Treat margins within 1e-7 as unresolved.

Also describe functional effects relative to intact Instruct by
mean absolute score change, mean margin shift, correct rescues,
lost correct answers and top-choice changes. Report these for every
path. No selection on test.
