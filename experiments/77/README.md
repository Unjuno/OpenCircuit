# Prompt-constrained scoring

[Design](hypothesis.md) and [replay](reproduction.md). Use phase 76
ordering. Audit columns store five zero-based candidate indices,
the selected path index and the reference index appended after inference.
Causal first-position confidence is checked across all candidates.
Nine model calls per query (three candidates times 14m, 31m and masked
14m), length 22, three projected positions. No training or free decode.
The schema provides the candidate boundaries. Equal answers to both
queries count as same_row. Novel pairs may combine separate successes
from two donors. No general reasoning claim.
