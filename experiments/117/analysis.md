# The earlier accuracy gain did not replicate

On 48 new targets the gated rollout solved 33 valid cases vs 34
Instruct, 32 probability mixture and 26 base. No method recovered
an original suffix under either misleading condition. No novel
gated hit. On selected distractors the gate reduced false copies
from 40 to 38 vs transfer and tied Instruct. It triggered 34 times
on valid, seven on first and 13 on selected cues. The observed
copy constraints passed but the adjusted accuracy criterion failed.

The first wrong token differed from truth by construction. Hard
selection uses the gate's own score. A ceiling from Instruct's
copying tendency, small sample and author variation could explain
differences from 116. No training, 145.32 s, 10.678 matrix TFLOPs.
