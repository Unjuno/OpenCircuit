# Nonrotary pairing
Keep 70M layer zero head 3 and its 16 rotary channels fixed.
Seeds 0–9 permute the 48 remaining key channels, biases included.
The same permutation on Q and K is the invariance control.
Require maximum descriptor deviation below 1e-5 and identical
trigger decisions for joint permutations with intact coefficients.
Refit each K-only classifier and intact as in 208 on 199 train/cal.
Freeze before 320 fresh tables after 207. Require higher balanced
EM than every K permutation and a positive lower bound vs their
average. Compare with intact 14M, local 206 slice and parser as
separate tests, Bonferroni over four contrasts, 20000 paired table
draws seed 20901. Do not infer donor advantage without beating local.
