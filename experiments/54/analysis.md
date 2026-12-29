# Avoiding half the masked calls costs 18 paired hits

The eight-score policy would skip 1,020 of 2,048 deletion calls.
It achieved 355 vs 373, adjusted change interval −3.52 to −0.10
points. The point loss was within two points but the lower bound
was outside tolerance. The source-only policy reached 315, with
22.95% deletion savings and interval −8.20 to −3.13 points. Both
registered rules failed.

The eight-score gap is concentrated on colon (146 vs 165), with 209
vs 208 on equals. The narrower gate can compensate by using transfer
more often. The simulated dense cost fell from 732.83 to 663.24
GFLOPs for eight inputs, a smaller gain than the call count suggests.
This excludes overhead, possible batching effects and the expense of
the score extraction itself. All policies used the same limited fit
data and model family. The response scores may expose confidence,
position or donor disagreement. They do not identify head function.
