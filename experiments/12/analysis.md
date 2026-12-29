# Decision · pause scaling

The registered criterion failed. The guided gate scored 35/1024, tying
mean and the larger donor, with no exclusive hits among 980 opportunities.
It selected no interventions after a validation tie at 23/512. All ten
bootstrap refits abstained with this shared margin. Paired simultaneous
95% intervals in percentage points were [0,0] against mean, gated
attenuation and gated unrelated updates, and [−0.78,0.78] against 31m.
Intervals resample 32 contiguous clusters of 32 windows 20,000 times,
with Bonferroni correction for six comparisons. They describe one book
and one model pair. Zero width reflects identical observed hit vectors.

Fixed translation changed 169 continuations relative to attenuation,
scoring 33 vs 32. The exploratory paired interval for that difference
spanned −0.49 to +0.68 points. Neither comparison establishes a benefit
from input-specific content. Unrelated updates scored 31. They used
a training-bank state held constant across steps, so this control also
changes temporal coherence.

The main bottleneck here was the candidate set. No selection of mean
and transfer could exceed 35 because transfer rescued zero and lost two.
Attenuation rescued two and lost five. A small reduction in first-token
gain prediction MSE (0.009151 to 0.009106) did not predict greedy success.
Unrelated updates had slightly lower first-token NLL than transfer.
Possible explanations include soft probability shifts below the argmax,
loss of information in the linear map and book-specific sparse events.
Freeze this evaluation set. Screen earlier circuits for exclusive
development rescues before another routing or scaling experiment.
