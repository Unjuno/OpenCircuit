# Derivative audit on training rows
sweep.csv starts with the generated space ID, then triples of
tens NLL, generated tens and generated units at each multiplier
in hypothesis order. The loss averages over all rows, with zero
weight after an incorrect prefix. No validation data or refit.
