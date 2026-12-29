# Phase 34 · A tradeoff between two heads

Registered from the phase 33 development and selection scores.
Heads 1 and 2 in layer 0 both improved number-word log probability
when separately removed, but removal of 1 harmed noun likelihood.
On fresh seed 34, 128 paired templates, measure whether joint removal
improves number-word retrieval over either alone. Keep the same
uncorrected Pythia 14m and syntax. Measure joint-minus-additive
interaction on paired exact match and sequence log probability on
numbers. Require positive simultaneous lower bounds for joint EM vs
both singles and intact, and positive EM interaction for synergy.
Report noun cost and both query positions. Distinguish a hit available
only jointly from aggregate synergy. Five two-sided tests, 20,000
table bootstrap samples. No training. These are within-model interventions.
