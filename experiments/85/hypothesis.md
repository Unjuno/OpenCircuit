# Independent family screen for constrained head amplification

Use SmolLM2-135M base with the head selected in phase 43 (168)
and its frozen control (169). Match phase 82 value orders, formats
and endpoint queries on the first 64 new tables seeded 8501/8502.
Retokenize identical strings. Rank prompt candidates using summed
log probabilities. Require positive simultaneous lower bounds on
paired exact-match differences of self vs raw base, scale-only
(1.5 logits) and adjacent self. Paired bootstrap 20,000 table
draws, seed 8501, Bonferroni 95% over three comparisons. No training.
This isolates within-model reuse across families. It does not test
cross-family transfer or superiority over ensembles.
