# Does the target gain survive vocabulary normalization?

Fresh SmolLM2 tables 9201/9202. Use the first 64 tables with both
orders, formats and endpoint queries. Evaluate the reference under
causal teacher forcing over the complete vocabulary. Compare mean
token log probability for head 168 amplification against intact
base and base logits scaled by 1.5. Require both adjusted lower
bounds positive, 20,000 matched table draws seed 9201, Bonferroni
95% over two tests. Report perplexity, position-wise differences
and complete greedy matches descriptively. No candidate restriction
or parameter updates. This does not test interactive generation.
