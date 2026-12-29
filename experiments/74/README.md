# Switch only after an agreed greedy first token

[Design](hypothesis.md). Use phase 71 software and frozen selector.
Run python -m unittest, python run.py and python evaluate.py --save
from this directory. Recount with python evaluate.py. Restart one
writer to reuse cached batches.

The audit stores eight phase 70 hit flags followed by incumbent
action, first-token agreement and differences (to70 minus incumbent)
in second-step highest log probability and margin. Both second-step
scores use the incumbent's generated prefix. A disagreement disables
switching even if the alternate score is higher. The offline sweep
still computes all paths. It checks the incumbent greedy indicators
and all to70 agreement cases against reference-conditioned scoring.
The reference evaluation never supplies the selector's prefix.
Query order, estimand and four formats follow phase 70.

No fitting. Three passes through the four-model-call evaluation per
query with prefix lengths 17, 18 and 18. The third is the independent
reference check. 1,024 queries cost about 3.344 TFLOPs in dense
projections. Both 14m calls share weights. This measures a policy
without benchmarking runtime savings.
