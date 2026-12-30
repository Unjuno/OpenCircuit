# Wider base lists outperform the two-donor union here

Across 120 fresh windows, alternating reached 18 suffixes vs base
21, Instruct 12 and probability mixture 19. Alternating exceeded
only Instruct with a positive adjusted lower bound. Union covered
196 positions vs base four 188 but added zero complete suffixes.
It reached 21 vs base eight 31 (adjusted difference −13.33 to
−4.17 points). Both criteria failed. Union averaged 5.21 distinct
tokens, so the eight-token control has more slots on average.

Common ancestry, overlap and unequal realized budgets may explain
the result. Compare to a base list matching the exact union size.
These are label-aware coverage diagnostics with reference prefixes.
They do not show that a deployed decoder finds the target. 23.14 s,
1.170 matrix TFLOPs, no learning.
