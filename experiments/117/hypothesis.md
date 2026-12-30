# Independent author replication with selected distractors

Four evenly spaced starts from 15% to 85% per new book. Use phase
116 cue, bridge and three generated tokens. Create four disjoint
alternative triples from offset 16 onward with different initial
tokens from truth. Compare valid, first alternative, and highest
base visible-likelihood alternative (first tie wins, overlap allowed).
Retain phase 97 cutoff and phase 116 frozen head 168 policy.

Primary endpoint is balanced exact hits on valid and selected
prompts vs both donors and equal probability mixture. Require
three positive simultaneous lower bounds and at most as many
selected false copies as Instruct, strictly fewer than unconditional
transfer. Bootstrap 12 matched books 20,000 times seed 11701,
Bonferroni 95% across three contrasts. Report all conditions and
true recoveries separately. No training. Valid cues contain answers.
