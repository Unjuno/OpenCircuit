# Causal retrieval screen
Use 268 tables for exploration. Scale only selected attention
outputs at each of three greedy decisions by 1.5. Compare intact
31M, 70M, probability mean, both scaled singles, scaled probability
mean, mean with selected heads halved and mean with random heads
amplified (seed 269). Require scaled mean at least three complete
hits above every intact comparator and random, two above best
scaled single and two exclusive hits vs all intact outputs.
Report losses, exact first tokens and entropy of slot performance
via per-slot counts. Preserve unrestricted vocabulary. No fitting.
