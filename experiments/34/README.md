# Phase 34 · Joint removal in layer zero

[Design](hypothesis.md). Use the [phase 33 inputs and environment](../33).
From this folder run `python run.py` then `python evaluate.py`.
Only the latter needs no model. Reuse one local cache writer. The
same shared helper and 14m fingerprint are required. Independent tables,
same lexical lists. The two single interventions are checked on the first
batch against phase 33's independent implementation. Mask before the
output projection, preserving its bias. Audit first/last refer to query
position in the table. Logp sums two reference log probabilities per
query. Exact hits use the phase 33 causal shortcut. Report number EM
comparisons and additive interaction (both minus singles plus intact).
The noun intervals are exploratory. No trainable updates. The four arms
and two 32-row checks cost about 144 GFLOPs under phase 33 conventions.
