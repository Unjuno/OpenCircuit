# Response size controls for interaction rank

[Decision](hypothesis.md) · [Replay](reproduction.md)

Reuse phase 62 definitions for each rotated pair from phase 65.
Record 256 two-token windows per title. The prediction columns
are saved before executing the joint mask. The rank target is
absolute first-token interaction on the observed continuation.
For the two singleton logit changes x and y, RMS is the product
of population standard deviations over vocabulary. Weighted uses
the same calculation under the anchor softmax. Covariance is the
absolute centered cross moment under the same probabilities. All
methods see the same first-token singleton outputs.

Rank correlations are averaged over six cells. Bootstrap draws keep
the three pairs together within each title. Results are conditional
on those pairs and titles. No training. Five donor passes per prompt
per pair with 44,562,432 frozen parameters. Cost is approximately
730.21 GFLOPs in dense projections, excluding
vocabulary reductions and outer bootstrap work.
