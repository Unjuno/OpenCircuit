# Phase 27 · Same-base branch exchange

[Protocol](hypothesis.md) · [Reproduction](reproduction.md)

Use two public checkpoints from a second family. The instruction model
derives from the base. These donors have shared ancestry and are not
independent replications. Both use the same token IDs, 30 layers,
576 hidden dimensions and tied vocabulary heads. Use raw text with
no chat template or special tokens. The generator checks identical
token sequences and both target positions for every table. As in phase
23, first and last keys must each produce the correct two-token value.
Rows are ordered by table, colon/comma, colon/newline, equals/comma,
equals/newline, and within format first then last query.

On both positions remove half the receiving model's final MLP update
from its pre-normalization residual, then add half the source model's
update computed on the same prefix. No coordinate map. Apply receiver
normalization and head, then average logits with the intact source.
The first output cannot see the reference token. The second is only
relevant when the first is correct. An invariance check changes the
reference in the first scored batch. This shortcut gives greedy EM
only, not free-running output samples.

Use 32 tables to estimate per-position source means, then 32 to choose
the receiver. No gradients or donor updates. Unrelated source states
use a sampled calibration query held fixed within each table. Zero
replacement gives attenuation. The public audit starts at validation.
On 128 held-out tables use paired bootstrap differences, resampling
whole tables 20,000 times with Bonferroni correction for six comparisons.
The opposite receiver and both-swap oracle are descriptive only.

## Accounting

Two frozen 134,515,008 parameter checkpoints. Tied embeddings counted
once per model. Each native backbone runs on 1,536 length-18 inputs
plus a 16-row check. Two source means occupy 2,304 floats, the local
unrelated-state bank 589,824. Each token uses 106,168,320 dense block
weights per donor, including grouped-query projections. Approximate
dense backbone FLOPs 11.864 trillion. Ten head projections per scored
position (two native plus eight altered) add 1.468 trillion. Attention
score products, pointwise work and data movement excluded. Caching
shares the two native passes across actions. No serving speed claim.
