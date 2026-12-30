Combined routing rescued 10 and lost 3 on 256 validation queries.
Balanced EM reached 49.48% vs 47.66% intact, 50.78% always,
52.08% structural. The primary screen failed. Targeting was +0.26
points [−0.99,1.51]. Combined rescue AUC was .601, harm .525.
The calibration split had 17 harms vs 12 rescues. Validation had
9 vs 23. Sparse events, a noisy projection and a shift in action
utility may explain under-intervention. No secondary policy was
promoted. Test separate action timing for each digit next.

134,515,008 frozen host and 14,067,712 frozen donor parameters,
using 14,784 donor scalars at deployment. Six fits update 84
coefficients including biases, plus three thresholds. Approximate
feature FLOPs 3.09 million (4 × 512 × sum of width times solver
iterations, excluding line searches). Host paired extraction cost
14.70 dense TFLOP, donor slice 0.645 GFLOP, projection 17.7 MFLOP,
audit 0.473 dense TFLOP. Estimates omit attention products, softmax,
entropy and memory traffic. The 32-query audit matched 192 tokens.
