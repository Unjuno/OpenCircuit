# Control for amplification within the source

[Protocol](hypothesis.md) · [Replay](reproduction.md)

For small and large logits u and v and masked small logits m,
transfer uses v + 0.5(u − m). Self uses u + 0.5(u − m).
Internal multiplies the 32 coordinates of the same head by 1.5 at
both prediction positions before the attention output projection.
Internal includes subsequent nonlinear processing. Weighted uses
0.25u + 0.75v. The response includes the entire deletion effect.
No parameter updates. The shared sweep uses three 14m passes and
one 31m pass over 2,048 queries, about 872.55 GFLOPs of dense
projections. Deployed internal needs one 14m pass, self two and
transfer two plus 31m. The two checkpoints have 44,562,432 parameters.

Audit order is colon/comma then equals/newline. Two consecutive
questions per table. All four greedy target tokens are needed.
Oracle bounds use phase 40 half-lines and are recorded only for
transfer-correct questions without any other correct fixed path.
NaN marks skipped intervals. Either self control can replace a whole
query in the expanded oracle. Labels enter only post hoc diagnostics.
