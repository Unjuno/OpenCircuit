# Held-out arithmetic comparison
actions.csv stores three target IDs followed by seven greedy
three-token outputs in results order. Both checkpoints use a
shared vocabulary. Each action has its own generated history.
The first five arms reuse the Instruct prompt prefill. The base
and equal probability average consume the same prompts. The
mixture recomputes at every step. No labels enter decoding.

The primary test uses exact whole answers and paired operand
resampling preserving carry strata. Reported intervals control
six contrasts for this test, conditional on the demonstrations.
The terms plain and carry denote counts, not rates. A rescue
turns an intact Instruct failure into an exact answer. Exclusive
requires a miss by both intact checkpoints and the mixture.
