# Does the donor MLP response point uphill at zero?

Use the same eight test books, new starts one quarter into each of
15 phase 105 gaps. Check separation from prior windows and midpoints.
For frozen Instruct layer 29 MLP deletion direction d (already
scaled by 0.5), compute derivative of target log probability at
base logits u as d[target] minus its expectation under softmax(u).
The exact finite gain is this slope minus KL(base || shifted).
Estimate both signs and a prespecified tenth step. No test-based
scale selection. Compare with base self MLP and equal probability
mixture. Require a positive derivative lower bound for a favorable
local direction. Require positive lower bounds vs base, Instruct,
mixture and same-step self for tenth-step superiority. Bootstrap
eight books 20,000 times seed 10901, Bonferroni 95% over five tests.
No fitting. Labels used for evaluation only.
