# Held-out vocabulary

[Protocol](hypothesis.md) · [Secondary test](secondary.md) · [Replay](reproduction.md)

Repeat phase 41 with 48 changed lexical tokens. Keep the original
development set. Replace each lexical item by sorted token rank within
its role. Check full text round trips and both answer locations. All
test roles change together. The models may have encountered these
words during pretraining. No claim about zero pretraining exposure.

Same accounting as phase 41 plus one redundant ten-feature refit in
matched.py to reconstruct the alternate action menu. It adds 550 fitted
coefficients in the replay and about 13.4 million gradient FLOPs.
This contrast would require no extra model inference or fitting if
the original predicted probabilities were retained.
