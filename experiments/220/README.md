# Prompt-only transfer across vocabularies
Pythia-14M observes its own 41-token prompt. The frozen head yields
eight lag features as in 207. A logistic classifier predicts whether
the query key is absent. Only training labels enter fitting. They
are derived from prompt strings. The parser applies that rule
directly. No rule checks the date answer during generation.
The control permutes the 24 nonrotary key rows and biases before
refitting with the same supervision. This single permutation cannot
estimate variability across randomizations.

SmolLM2 sees its 63-token prompt and greedily produces six tokens.
For counterfactual replay we execute both continuations regardless
of gate. Doubling affects both month positions. The gate is available
before either branch runs. No inference speedup is measured.

features.csv stores the parser flag then eight original and eight
scrambled features per prompt. Train precedes transfer. transfer.csv
stores six target IDs, four shared greedy IDs then two month IDs each
for intact and doubled outputs. Summary intervals for parser and
scrambled comparisons are exploratory, outside the three primary tests.
