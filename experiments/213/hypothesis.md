# Full-model comparison on the 212 tables
Exploratory reuse, no selection or training. Decode three tokens
greedily with 70M and equal probability average on shared prefixes.
Require locked A to exceed 14M, 70M and average in balanced EM with
positive paired lower bounds (20000 table draws, 21301, Bonferroni
for three contrasts). Count A hits missed by all three and measure
the ceiling of either month branch under the fixed first two tokens.
If ceiling falls short, prioritize earlier intervention.
