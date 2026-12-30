# Whole-code likelihood
On 322 discovery prefixes score every 324 inventory code
including a leading space and final newline. Primary score is
summed log probability including newline. Secondary excludes
newline. Require >=3 net full hits above the greedy inventory
and >=2 exclusive vs 322 controls to qualify for further
exploration. No country-specific candidate restriction.
Reconstruct scores from a shared token prefix tree, checking
one country against teacher forcing. Same base model, no fit.
