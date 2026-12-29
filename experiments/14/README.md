# Phase 14 · Wider source, same receiver

[Protocol](hypothesis.md) · [Reproduction](reproduction.md)

Use [phase 13 methods](../13/README.md) with Pythia 70m supplying
512-dimensional updates and Pythia 31m receiving them. The 70m model
has a different tokenizer file. Check matching token sequences across
all three normalized documents before evaluation. The full token-to-ID
dictionaries also matched at intake. The books are Tom Sawyer and
The Picture of Dorian Gray. Book numbers and results follow that order.

Four ridge maps with 525,312 affine coefficients total. Two sets of
1024 native 17-position passes cost around 1642.82 GFLOPs together,
six receiver suffixes 492.85 and vocabulary projections 791.21.
Four ridge fits cost roughly 8 GFLOPs and projections 4.29.
Same omissions as phase 13. One shared receiver and training book
preclude claims about independent model pairs.
