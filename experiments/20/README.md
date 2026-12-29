# Phase 20 · Paired retrieval

[Protocol](hypothesis.md) · [Reproduction](reproduction.md)

A table contains three distinct key, adjective and noun triples, with each
column sampled without replacement. The two queries share all 15 tokens
of the same table. Only the queried key differs in the 17-token prompt.
For example, the two prompts may end in " A:" and " C:" after the same
three definitions. Generate the two-token value. The target value appears
once as part of the table. No evaluated table is in the common-effect
bank, though individual words and pairs recur.

A single policy must answer both queries exactly to earn a hit. A
deterministic query-blind answer cannot solve both. An independent
uniform choice of one of three listed values per query has paired
chance 1/9. Success does not establish general retrieval, because
key and position heuristics can still help. Report first and last
query hits separately. Each format has 256 paired trials. Unrelated
effects share the same random bank row for both queries. The rest
follows phase 19 including audit order and the causal EM shortcut.
Paired confidence intervals resample tables 20,000 times with Bonferroni
correction for 36 fixed comparisons. Union counts require the same arm
to succeed on both queries before taking the union.

No donor updates. Estimate 326.15 GFLOPs in dense backbone projections
at context length 18 and 356.05 in heads. Same omissions and empirical
mean storage as phase 19.
