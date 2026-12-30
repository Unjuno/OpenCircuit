Both policies cleared the ten-contrast family on the same 192
tables as 225. Last only beat the best single model by 4.25
points [0.61,7.99] and the vote by 8.68 [4.08,13.54].
Of 441 queries all five controls missed, last only solved 48
and structural solved 40. The latter beat intact by 3.04 points
[1.13,5.12] but was below the host-only intervention. Therefore
these data do not isolate useful donor contribution. The weaker
Pythia donors, unequal tokenization and template specificity
limit the scope. Majority voting is particularly vulnerable to
correlated errors of the two smaller models. No scaling inference.

Two additional frozen checkpoints with 84,494,336 parameters
combined. Total across three 219,009,344 parameters. No updates.
Two passes per Pythia donor (standalone and mixture) each use
41 prefill tokens, two decode positions and three projections.
Incremental dense cost 2.95 TFLOP. SmolLM2 results reuse 225.
