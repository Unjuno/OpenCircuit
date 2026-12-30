# Does fixed self recover individual queries neither donor solves?

Exploratory phase 82 audit. A pair solved by self but missed by
both intact donors may be solvable by choosing a donor separately
for each query. Partition such pairs into recombinable pairs and
those requiring at least one answer absent from both donors. For a
stricter check also include mean logits among alternatives. Compare
self to a retrospective per-query oracle over both donors and mean
on paired complete accuracy. Flag only a positive 95% lower bound
on net improvement using 20,000 matched table draws seed 8701.
Report opposite-direction losses and distinguish query-level novelty
from paired novelty. The oracle uses labels and cannot be deployed.
This is not a test of multi-model synergy.
