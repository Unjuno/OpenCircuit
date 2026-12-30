# Channel permutations at matched change norm
Follow 178. Each permutation is fixed across positions and prompts.
At normalized base inputs compute base MLP output b and Instruct
output i. Reflection returns 2b − i. Controls return b + P(b − i).
Verify intended and realized change norms per token. Original paths
replay phase 178. The random reference averages metrics across the
ten fixed permutations within a prompt. Intervals resample books,
conditional on those seeds. Permutation statistics in summary.json
use EM rate and negative NLL, higher is better.

Fourteen full passes plus twelve extra MLP calls per prompt. About
5.704 dense TFLOP over 192 items by the 177 convention. 269030016
frozen parameter slots, zero gradient updates, no free decoding.
