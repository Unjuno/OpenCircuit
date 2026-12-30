# Single-ranked pair
See hypothesis.md for the locked design. On seven-token contexts predict
three tokens. Perturb the last position before the attention output
projection. Add half the intact minus perturbed donor logits to 70M.
The additive control sums separate effects. Reference-prefix hits
give exact greedy matches by induction. Also roll out joint freely
and check prefix agreement. See test_environment.json for hashes.
