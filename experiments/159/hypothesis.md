# Head identity control
On phase 158 rows shift each source head by one within its layer
modulo four. Keep original mixture weights and execution budget.
Compare original minus neighboring head performance via paired
NLL gain (neighbor minus original) and EM (original minus neighbor).
Require both adjusted lower bounds positive for specificity.
20000 book draws seed 15901, family 95%. Replacing responses by
70M at fixed weights is an additional descriptive comparison.
This cannot compare independently retrained banks.
