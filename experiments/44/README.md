# Does a deletion-sensitive response help a second checkpoint?

[Protocol](hypothesis.md) · [Replay](reproduction.md)

Use the raw completion interface for both SmolLM2 checkpoints as in
phase 27. Instruct derives from base. Shared tokenization is checked
on every prompt. Repeat phase 43 deletion at both prediction positions.
Add 0.5 times the base logit difference to intact Instruct logits.
This includes the downstream response and incurs another base pass.
The fixed decision uses no labels. A wrong first prediction always
fails query exact match, so teacher forcing is sufficient for greedy
exact match. NLL always conditions on the reference prefix.

Audit rows alternate first and last questions. NLL is per token.
Each table needs both questions entirely correct. The oracle allows
any raw or mean path per question. selected_alone_required counts
tables solved by fixed transfer that this oracle misses. plus_selected
also permits mixed choices. Query-level opportunities need not produce
any new correct pair. Oracle results are descriptive.

Zero training. Two checkpoints with 269,030,016 parameter slots together
after counting tied heads once per model. The sweep evaluates 256 length-18
queries four times (base, Instruct, two deletions). Total dense projection
cost about 4.030 TFLOPs. No serving benchmark or claim of independent
model ancestry. Both pass counts and state hashes refer to this experiment.
