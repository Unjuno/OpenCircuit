The donor rescued 37 and lost 15. Balanced EM rose from 47.01%
to 49.35% but adjusted gains in points were 2.34 [−0.39,4.95]
vs intact and 0.39 [−2.99,3.91] vs always. The lookup lower
bound −4.69 missed the −3 margin. The parser led at 50.91%.
Potential explanations include imperfect key detection, the use
of structural labels instead of benefit labels, and low power for
rare harms. Neither host superiority nor unique transfer established.

134,515,008 frozen host parameters plus 14,784 extracted scalars
per gate from a 14,067,712 parameter donor. Dense host cost about
7.84 TFLOP (70 positions and eight projections per prompt).
Two QK projections over 640 prompts cost 0.86 GFLOP combined
excluding attention products. Two fits update 18 coefficients,
57 solver iterations, approximately 233k feature FLOPs for one
loss and gradient per iteration excluding line searches. Gate and
host time and RSS are recorded separately.
