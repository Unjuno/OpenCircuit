# Does seeing the answer earlier modulate amplification?

Reuse phase 94 titles with disjoint fresh windows halfway between
the first nine phase 94 starts. For each of eight targets per book
take ten prose tokens. Predict the last three from the first seven.
Prepend either that complete ten-token sequence or a different
ten-token sequence 100 tokens later, then three intervening tokens
from offset 50 in both conditions. Match prompt length and suffix.
The repeated prompt intentionally exposes the answer as a copy task.
No inference decision uses labels. Limit primary comparisons to
unit scale. Require positive simultaneous lower bounds for the
self-minus-base repetition interaction, self gain with repetition
and self vs neighbor with repetition. Bootstrap whole books 20,000
times seed 9501, Bonferroni 95% over three contrasts. No training.
