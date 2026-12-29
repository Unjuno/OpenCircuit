# Does the SmolLM2 head response transfer to Instruct?

Freeze phase 43 head 168 and KV-matched control 169. On 128 new noun
tables from seed 4401, add half the intact base minus deleted base
logit difference to Instruct. No learned routing. Compare paired EM
and NLL against raw base, raw Instruct, mean logits and the identical
control transfer. Require strictly more paired hits and positive
simultaneous lower bounds on reference minus selected NLL against all
four references. Use 20,000 whole-table paired bootstrap draws with
Bonferroni correction. Check label-informed opportunity for future
routing by counting selected hits unavailable to base, Instruct or
mean even allowing per-query choice. If the fixed transfer fails but
has exclusive hits, prioritize a gate. If none, inspect query-level
opportunities and harm before funding a larger experiment.
