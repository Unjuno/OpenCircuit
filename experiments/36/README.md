# Phase 36 · Transfer of head-dependent output effects

[Protocol](hypothesis.md). Use the phase 11 software and both 14m
and 31m checkpoints. Verify /tmp/14 and /tmp/31 hashes against
../11/inputs.sha256. No books. Run `python run.py` followed by
`python evaluate.py` in this directory. Complete batches are cached
locally. Use one writer. Recount with evaluate.py alone.

Apply the same effect on each prediction step using its causal prefix.
The intact 14m minus ablated 14m difference includes all downstream
changes. Add half this vector to 31m logits. Unrelated uses an effect
from one randomly drawn question in a separate 32-table bank for each
test table. Random uses another head drawn once per table. All arms
share intact donor outputs. No token labels enter policy decisions.
The phase 33 greedy hit shortcut applies here. Audit rows repeat in
number first, number last, noun first, noun last order.

Zero updated parameters and 44,562,432 unique frozen donor parameters.
1,792 small and 512 large logical forward queries include calibration.
Dense block and vocabulary projections cost approximately 235.60
GFLOPs plus hook overhead. A deployed transfer would need three
forward passes, two small and one large. This tests output effects,
without moving head weights between networks.
