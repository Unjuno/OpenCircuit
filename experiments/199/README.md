# Paired lookup and transposition
A table supplies one repeated input and three novel combinations
of the same day with the other demonstrated months. The four
queries share a table. Equal task weighting gives the lookup
query weight one half and each crossed query one sixth. Generate
the first two tokens once. Branch on the third using intact,
head 6 removed or a uniformly sampled other head fixed per table.
No donor updates. The random branch groups subbatches by head.
Five passes per query at lengths 36,37,38,38,38 with 14,067,712
frozen slots. Five greedy decisions per prompt. The 960 training
queries plus two 320-query splits cost about 0.809 dense TFLOP
excluding attention products. Only training rows enter this report.

Compact CSV columns are three target IDs, two generated IDs, three
final predictions, random head, 32 channels entering the layer 1
attention output projection for head 6, then 16 attention norms
and 24 normalized inner products of layer 0 attention rows over
the final four positions. These descriptors summarize concentration
and overlap of attended positions. The objective is task accuracy.
