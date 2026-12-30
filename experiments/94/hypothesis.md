# Can lookup-selected head amplification help prose?

Freeze SmolLM2 base and phase 43 heads. Use 12 previously unused
Gutenberg works in config order, 16 disjoint 23-token chunks per
book at evenly spaced starts between 10% and 90% of body tokens.
Score three continuation tokens after 20 context tokens. Compare
head 168 half-response addition against intact and analogous head
169 at matched logit multipliers 1 and 1.5. Require four positive
simultaneous lower bounds on mean token log probability differences.
Resample 12 whole books 20,000 times seed 9401 with Bonferroni 95%.
Report complete suffix hits descriptively. No fitting or adaptation.
