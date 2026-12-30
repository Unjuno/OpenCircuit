# Prospective prose replication of self amplification

Four new US public-domain Gutenberg editions 46, 140, 215, 514.
Take 1,024 unique stride-18 windows per title as in phase 58, globally
deduplicating the first 16 tokens. Exclude the exact phase 58 prompts
and end matter. Freeze Pythia 14m head 13, scale 0.5. Compare with
14m and the same self amplification of neighboring head 14. Include
31m and equal logit average as additional EM references. No gate,
training or calibration. The candidate was chosen from exposed titles.

Require positive adjusted EM gains vs all four references, plus a
lower bound above −0.01 nats per token on NLL reduction vs 14m.
Use 20,000 stratified 32-window block draws within each title, seed
5901 and Bonferroni 95% over five contrasts. Report signs by book.
As a secondary diagnostic count hits gained and lost by self vs 14m
when the first reference token occurs in the prompt vs not. This is a
label-informed stratum, not a policy. Only publish indicators and NLLs.
