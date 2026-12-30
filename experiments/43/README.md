# Query-sensitive attention in SmolLM2

[Decision rule](hypothesis.md) · [Replay](reproduction.md)

Decode the original phase 33 noun template and retokenize for the
base checkpoint from phase 27 without special tokens. Check text
round trips, answer positions and abstract draw overlap. Screen the
first 64 tables with only the prompt. For each layer and query head
sum half the absolute change in attention to the 15 shared positions
as the final key changes. This is a restricted L1 distance. The omitted
query positions can absorb attention mass. No target labels, gradient
steps or validation tuning. Each screen.csv row contains 270 scores
in layer-major order. Use zero-based indices with nine heads per layer.

On 128 held-out tables, mask 64 contiguous coordinates at the input of
the attention output projection. Only prediction positions change.
The test compares intact, selected deletion and a prespecified neighbor
sharing KV. No generation rollout. Each result row gives exact match
and NLL per target token for a table with four target tokens. Query two
asks about the last row while query one asks about the first.

One 134,515,008 parameter model. 128 length-17 prompt evaluations for
selection, 768 length-18 evaluations and two logit projections each
for testing. About 3.484 TFLOPs in dense projections, excluding attention
products, reductions and normalization. No additional learned weights.
One selection index and descriptive scores retained. Concurrent CPU
experiments can affect wall time.
