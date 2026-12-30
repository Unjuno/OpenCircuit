# Soft fallback reduces damage but does not rescue misleading hits

Balanced log probability was −2.584 vs full −2.780, short −3.849,
hard −3.073 and unconditional mix −2.628. Three adjusted lower
bounds cleared zero. The interval against unconditional mixing
was −0.0000502 to +0.07925, failing the joint criterion. Compared
with full, soft lost six valid hits and rescued zero misleading
cases. Hard removal lost 19 valid hits. Valid and misleading hits
for soft were 83 and two of 120 each. Confidence, mixture weight
and cue prevalence may all affect this tradeoff.

Numerical audit before scoring found 25/1800 differences outside
the initial 5e−6 tolerance (maximum 8.35e−6) after a second float32
vocabulary normalization. Recount now checks agreement at 1e−5 and
computes the primary equal mixture directly in float64 from both
component log probabilities. Greedy predictions use the original
mixture argmax. No decision threshold changed. 106.30 s, 5.813
TFLOPs, zero updates.
