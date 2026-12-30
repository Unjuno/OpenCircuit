# Does the head effect survive unrestricted decoding?

Use 128 new Pythia tables (8601/8602), two orders, two familiar
formats and both endpoint queries. Freeze phase 77 paths. Score
every candidate as before. For each candidate also record whether
every unrestricted vocabulary argmax along its prefixes equals
the candidate. For a deterministic causal path this exactly tests
greedy complete match without generating off-reference suffixes.
No reference enters path selection or candidate construction.

Compare self against both donors and mean logits on paired complete
match under each decoding rule. Additionally estimate the interaction
(self minus 14m under candidate ranking) minus (self minus 14m under
unrestricted decoding). Use 20,000 matched table draws seed 8601,
Bonferroni 95% across seven contrasts. Require six positive method
lower bounds for generalization. A positive interaction lower bound
flags dependence on ranking. Neither criterion implies the other.
Report a descriptive first-token-only restriction that selects the
row by its distinct initial word then copies the remainder. This
is a schema-assisted baseline. No learning or test-driven refits.
