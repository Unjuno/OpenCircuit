# Convergence audit
For per-token component probabilities P and simplex weights w,
the maximum feasible first-order improvement in mean NLL is
max over columns j of mean(P_j / (Pw)) minus one. Convexity
makes this an upper bound on remaining improvement. Optimize
by SLSQP from uniform weights with exact analytic gradients.
No model passes. The three fits update 16 weight entries total.
Objective and gradient call counts in results.csv use 576 tokens
and 2, 7, 7 columns respectively. Each call includes a matrix-vector
product of approximately 1152 FLOP per column. Environment timing
excludes imports. No test data used.
