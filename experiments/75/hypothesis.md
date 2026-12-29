# Where do incorrect three-token completions come from?

Retrospective phase 73 attribution. Reconstruct public synthetic
prompts and compare full greedy outputs with the three values.
Classify every wrong query as another complete row, a partial or
recombined output using only prompt value tokens in matching roles,
or containing at least one token outside the corresponding role.
Also classify first-token error by row versus outside. Report the
destination row distribution by query position. Require a majority
of errors to copy an entire wrong row for the simple misaddressing
explanation, with positive lower bound on fraction minus one half
from 20,000 table resamples (seed 7501). Descriptive only. Whole-row
matches are not proof of an internal copying mechanism.
