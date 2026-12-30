# Conditional transfer to learned intact mixing
See hypothesis.md. Phase 154 weights remain fixed. The 14M joint
effect from 174 shifts the learned log mixture. Estimate benefit
before the masked pass using all three intact outputs. Each decision
uses the current prefix. The inverse control reverses the sign at
the same positions. Evaluate the conditional candidate even if the
validation choice rejects it. Report selected policy in summary.json.
Reference-path products equal greedy three-token exact matches since
the first divergence already implies a miss. No free decoding here.

Across 672 prompts, 2016 teacher-forced steps, each with two 14M
passes and one each 31M and 70M. Approx 1.045 dense TFLOP including
last projections, excluding attention products and normalizations.
114989056 frozen parameters, nine slopes and one intercept, one
median correction folded into intercept. Ridge normal equations cost
about 105k FLOP for 576 examples excluding scaling and calibration.
The offline cache includes both paths even when abstaining.
