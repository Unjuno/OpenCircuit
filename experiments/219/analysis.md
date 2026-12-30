The strongest mean derivative on 90 eligible crossed rows selected
doubling layer 23 head 0. On validation, 187/192 prefixes were
correct. Relative to intact, first month digit failures rose from
49 to 52 and final digit failures fell from 58 to 47. Crossed hits
rose by 12, lookup fell by four and balanced EM tied at 50.69%
(delta interval −7.29 to 6.94 points). The lookup protection rule
failed. Possible causes include training only on crossed rows,
a nonlinear response to doubling and shifting the greedy history.
A conditional policy requires a fresh test. No claim of improved
ability. Opposite direction and random controls both scored lower.

134,515,008 frozen parameters. 1.89 dense TFLOP training forward
plus about 0.069 TFLOP for input gradients over the two final
positions and projections. Validation cost 3.15 dense TFLOP.
No optimizer or parameter updates. Gradients only rank actions.
A finite difference audit on a tiny random one-layer test initially
missed five-place agreement at step 1e-5 (absolute gap 0.000945).
With internal FP32 normalization, steps 0.001 and 0.003 passed
at absolute and relative tolerance 0.0001. This tests the hook and
cached history conditional on unchanged greedy token IDs.
