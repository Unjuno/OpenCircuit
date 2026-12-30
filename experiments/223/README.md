# Direct event prediction before month generation

SmolLM2 greedily generates four tokens. The state that produced
the fourth token supplies a 16-dimensional Gaussian projection,
entropy and the top-two logit gap. Pythia sees the original prompt
only. Its locked 220 controller supplies a logit for key absence.
Two logistic models predict an exact match gained and an exact
match lost if head 0 of layer 23 is doubled on both month steps.
Their probability difference controls intervention. No target
or month output enters those features.

The 960 rows follow config order for the last three splits. In
branches.csv the six target IDs precede four generated prefix IDs,
two intact IDs, two amplified IDs, gap, entropy and projection.
donor.csv stores the prompt parser flag and frozen structural logit.
Scoring weights lookup and crossed equally. Targeting subtracts
the expected gain for uniform random intervention at each task's
observed rate. All intervals are exploratory percentile estimates
from 20000 whole-table resamples of the 64 validation tables.

run.py generates paired outcomes using a shared cache. deploy.py
uses one continuation per sample and accepts precomputed donor
logits. audit.py independently generates the first validation batch
after fitting and checks the complete output against paired replay.
No latency advantage is inferred from the audit.
