# Finite optimization audit
On 184 training scores only, compute the simplex first-order gap
for the 200-step pools. If any gap exceeds 1e-6 nats, investigate
by constrained minimization with analytic derivatives. Require gap
below 1e-6 before treating the result as converged and compare both
directions against the best vertex. Do not change 185 weights or
reuse 185 data for optimization. No inference claim.
