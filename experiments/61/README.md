# Direct head screening on prose

[Protocol](hypothesis.md) · [Replay](reproduction.md)

Use the phase 58 sampler in title order with globally unique 16-token
prompts. Both development titles have been used before. The first
128 windows per development title contribute to search and validation
respectively. The grid and screen CSVs give two-token exact hits
and mean teacher-forced NLL per token. The validation sentinel
head −1 with sign zero denotes no change. The test audit contains
the strongest active option on validation even when the registered
policy abstains. No selection uses test outcomes. The signed response
is applied after temperature scaling.

Dense cost about 753.67 GFLOPs with 6,912 logical 14m and 1,408
logical 31m forward queries. This includes recomputing native logits
for each stage but excludes final logit arithmetic, softmax and
attention products. No gradients. Calibration selects two scalar
grid settings, head, sign and abstention. Both model hashes must
match the original frozen checkpoints. The two titles are fixed
strata. Intervals do not quantify uncertainty over arbitrary books.
