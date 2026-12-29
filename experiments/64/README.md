# Confirm absolute interaction prediction across titles

[Decision](hypothesis.md) · [Replay](reproduction.md)

Reuses the phase 62 singleton and joint passes. The saved scalar
prediction is produced before the joint pass. Its absolute value
is transformed by the two frozen phase 63 coefficients. Only target
log probabilities from the joint audit determine actual interaction.
The oracle constant uses each title's observed mean magnitude and
is unavailable for deployment. Rank correlation is calculated within
title. The signed forecast is a separate descriptive control.

No new fitting or donor updates. Identical phase 62 cost, approximately
504.13 GFLOPs of dense projections plus 1,024 scalar transformations.
The measure evaluates a fixed pair of heads from one family.
