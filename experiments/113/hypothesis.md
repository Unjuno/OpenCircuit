# Does a second donor add reachable answers under a fixed list budget?

Eight phase 105 confirmation titles, fresh three-eighths positions
inside all 15 gaps. Use 20 prompt tokens and three causal targets.
Compare four-token lists per position from each intact donor,
equal probability mixture, and alternating base and Instruct ranks,
skipping duplicates until four distinct tokens. Also use the
deduplicated union of both top-four lists (variable budget up to
eight) vs base top eight and report incremental coverage over
base four. Primary endpoint is all three target tokens reachable
under teacher forcing. Require alternating to exceed all three
size-matched controls with positive adjusted lower bounds. Separately
test union vs base eight. Bootstrap eight books 20,000 times
seed 11301, Bonferroni 95% over four tests. No training, reranking
or label-driven list construction. Reachability is an oracle
diagnostic, not generated accuracy or pass@k.
