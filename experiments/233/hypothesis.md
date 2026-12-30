# Parallel attention residuals across related checkpoints
On 230 training prompts only, compare frozen base and Instruct
SmolLM2-135M, equal next-token probability mixture and bidirectional
half replacement of the output of all nine heads at layer 10,
20 or 25. At each digit use both networks on the same greedy
history, donor unmodified. Leave prefill unchanged. Compare
matched donor output with a fixed permutation of residual
coordinates (seed 23301 plus layer). Select by most exact hits,
then more carry hits, then earlier listed arm. Require at least
two more hits than every standalone and mixture, strict advantage
over paired permutation, and a hit missed by all three baselines.
Otherwise inspect the available complementarity before redesign.
No fitting. No validation or test rows. This is same-family
transfer, not independent donor training.
