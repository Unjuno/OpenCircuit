Training gate passed. Joint rescued 12 and lost one vs Instruct,
including 11 hits absent from both donors and the probability mean.
First digit hits gained 16, complete hits gained 11. Incorrect
copies fell by 22 but digit inventory failures rose by three.
Opposite scaling lost five net and a random set gained three.
Single-head effects, generic perturbation and copy suppression
are plausible explanations. The descriptive 95% paired bootstrap
interval vs mean includes zero. Reuse of training rows, a single
demo and a single random set preclude generalization claims.
No donor transfer or learned per-example routing here.

134,515,008 frozen parameters. Eight selected scales, no optimizer.
Dense MAC estimate counts two FLOPs per weight per position,
106168320 core and 28311552 readout. Per query train uses 38 core
and two output projections plus one each backward for input gradients.
Screen shares prefix across arms for 77 core and 41 readout calls.
About 0.81 and 1.79 TFLOP across 96 queries respectively, excluding
attention products, elementwise ops and reused 245 outputs.
