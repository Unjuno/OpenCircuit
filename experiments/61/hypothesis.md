# Can a prose-selected head improve calibrated donor interpolation?

Use the first 128 phase 58 windows from Emma for screening, 128
from Wuthering Heights for validation. New titles Sense and Sensibility
and Ulysses supply 512 test windows each under phase 58 sampling.
Exclude duplicated prompts. Emma and Sense and Sensibility share an
author, so report titles separately. No model updates.

Choose a fixed native ensemble alpha times 14m plus (1−alpha) times
31m divided by temperature. Minimize screening NLL over alpha in
0,.25,.5,.75,1 and temperature .9,1,1.1. Tie break in grid order.
Append ±0.25 times the intact 14m minus head-deleted 14m logit
difference to this calibrated anchor. Screen all 24 heads and both
signs by NLL. Advance three best signed candidates by ascending loss,
head and sign. On validation select by NLL among those and no change,
favor no change on ties. Retain the best active candidate as a
descriptive diagnostic even if abstaining. Match a same-layer cyclic
neighbor with the selected active sign. No test refitting.

Require lower NLL and higher two-token greedy EM than the anchor,
both donors, equal logit average and matched neighbor. Adjust all
ten paired contrasts by Bonferroni 95%, using 20,000 draws of
32-window blocks within title (seed 6101). A small NLL improvement
alone cannot establish capability. Save per-head effects on screen
and validation statistics. Reuse the two active masks at test.
