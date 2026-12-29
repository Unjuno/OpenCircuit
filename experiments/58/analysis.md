# The lookup gate does not establish prose gains

The locked selector achieved 42/1024 two-token hits vs 40 for 14m,
38 for 31m and 39 for mean. Every EM interval included zero.
Gate NLL was 4.699 vs 4.668 for mean and 4.666 for 31m. Relative
to mean the adjusted interval for NLL reduction was −0.0604 to
−0.0040. The primary test failed. The gate chose transfer on 599
windows, despite transfer reproducing exactly the same hit indicators
as 31m on this book pair. The label-aware ceiling was 59.

A post hoc check found five additional hits and zero losses for self
amplification relative to 14m. Self scored 45, but its NLL was slightly
worse than 14m (4.929 vs 4.926). Check this on new titles. Natural
contexts lack a guaranteed repeated lookup, token margins may have
shifted, and greedy boundary changes need not improve the whole
distribution. The two titles cannot represent general prose.

After inference, an initial replay attempted to read the margin grid
from this phase's donor config and stopped before any choices. Replay
now reads the frozen phase 56 grid directly and verifies its cutoff
and all lookup choices. No prose labels selected the grid.
