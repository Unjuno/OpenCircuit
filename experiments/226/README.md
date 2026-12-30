# Exact-string comparison across three checkpoints

controls.csv stores four groups of three IDs per row. These encode
the reference, Pythia-14M greedy, Pythia-70M greedy and their equal
next-token probability mixture. Both tokenizers must agree on the
input and reference. SmolLM2 predictions are the six greedy tokens
from 225. Token dictionaries cover observed continuations only.
No output trimming, numerical coercion or removal of special tokens.
A three-way tie returns intact SmolLM2. Exclusive means missed by
all intact checkpoints, the probability ensemble and the vote.
All contrast limits use the registered ten-test correction.
