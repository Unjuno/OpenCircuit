# Can the locked selector generate three-token values?

Fresh phase 56 noun tables seed 7301, 128 table identities, four
renderings. Prepend an independently drawn intensifier to each of
three adjective-noun values, unique within table. Each query now
requires three correct tokens. The phase 56 gate is frozen. Select
once per query using the first prediction only and then roll out
three greedy tokens without references. Compare against intact 14m
and 31m, mean logits, self and transfer. For the five controls compute
greedy exact hits using teacher forcing and verify exact agreement
with the selected free-running path. Zero training. Mask the head
on all prediction positions already present at each step.

Require positive adjusted paired EM gains over all five controls,
20,000 resamples of whole tables, Bonferroni 95%, seed 7301.
Record per-format retrieval, first-, second- and third-token prefix
retention, repeated output rate, and counts beyond both raw donors
and their mean. The added modifier and longer context change the
distribution, so this does not isolate length or establish token
savings. Require all six output tokens per paired hit.
