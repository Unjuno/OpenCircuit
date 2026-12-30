Chosen-path outputs matched replay on all 400 rows. The router
reached 90 vs scaled pair 43, scaled triple 80 and oracle 95.
Switching rescued 52 and harmed five vs pair. All seeds gained
vs pair. Despite 18 wins and eight losses vs triple the raw
p of .03776 exceeds .05/11. The joint confirmation failed.
Rescue AUC .985 and harm AUC .791 contrast with harm AP .211.
High scores may encode token familiarity, a donor's readiness
to repeat or offset effects. All targets are already present
in each prompt, and the closed word vocabulary limits transfer.

114,989,056 frozen slots. Two hundred training prompts, 400
dual coefficients plus two means, equivalent to two linear
heads of width 896. Training state extraction about 0.119
dense TFLOP, Gram and solve below 0.1 GFLOP. Test prefills
for all three plus chosen regeneration (175 small, 225 pair)
cost 0.482 dense TFLOP vs 0.442 for a static triple. This
implementation recomputes prefixes. Verification-only cross
Gram costs 0.143 GFLOP. Separate ten-path replay about 1.51
dense TFLOP. Stage times include model loading.
