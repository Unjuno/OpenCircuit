# Phase 35 · Position-specific replication

[Protocol](hypothesis.md). Follow [phase 33 setup](../33) and run
`python run.py` then `python evaluate.py` here. The public recount
needs only the second command. Use one cache writer. Same fixed Pythia
14m checkpoint, no training. Mask ID 13 at position 16 (first answer
prediction), 17 (second) or both. The first-only intervention can affect
later hidden states. The second-only run asserts first predictions match
the intact model. The audit's first/last field refers to the queried
table entry, separate from the two output positions. The control arms
use phase 33 definitions. Positive excess first damage means removing
the head at step one hurts more. Positive excess noun damage means
a larger loss on nouns. Baseline hit rates differ substantially.
Six arms of 512 queries require roughly 210 GFLOPs of dense operations
plus under 1.3 GFLOPs in hooks using phase 33 accounting.
