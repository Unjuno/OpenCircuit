# Is learned QK pairing necessary?
Exploratory falsification reusing phase 207 evaluation outcomes
without fitting on them. Compare the isolated 70M head with ten
fixed random permutations of K rows including biases, seeds 0–9.
Keep Q, embeddings, normalization and rotary operation fixed.
Refit the nine logistic parameters per permutation and intact
on 199 train, tune thresholds on cal per 206. Require original
balanced EM above all permutations and positive lower 95% bound
against their mean under 20000 paired table draws seed 20801.
Report whether shuffles retain discrimination. No new test claim.
