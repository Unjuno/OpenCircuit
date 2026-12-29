# Predict interaction before joint execution

[Protocol](hypothesis.md) · [Replay](reproduction.md)

Let z be the blended anchor, a and b the two singleton logits, and j
the joint logits. All three interventions add a quarter of a 14m
deletion response to z. For j both masks operate in one forward pass,
so the later head sees altered input. Define L as logsumexp and
log p as the target log probability at the first prediction position.

    observed = log p(j) − log p(a) − log p(b) + log p(z)
    predicted = L(a) + L(b) − L(z) − L(a + b − z)

The second formula follows from substituting a + b − z for j.
The target components cancel. The signed prediction is cached before
the joint forward and compared with a zero forecast. On the first
batch, changing the supplied continuation must leave the prediction
unchanged. The evaluator also checks the additive identity against
the recorded target log probabilities up to FP32 rounding.

Action triples store two-token exact hit, NLL per token and first
target log probability. No fitting or updates. Four 14m and one 31m
passes per query, including the joint reference. Checks add five 14m
and one 31m pass on 32 prompts. About 504.13 GFLOPs in dense projections.
The forecast itself needs intact donors plus both singleton deletions.
A useful forecast does not imply that a joint intervention helps.
