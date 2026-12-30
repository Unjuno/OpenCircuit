# Greedy response transfer with conflicting copies

Use phase 105 software, donors and books. Run python -m unittest,
python run.py and python evaluate.py --save. Restart one writer to
resume. Recount with python evaluate.py. Each target has valid then
misleading context. A 10-token display is followed by a bridge from
before the cue and seven repeated cue tokens. Greedy transfer emits
three tokens without access to references. Recompute prefixes with
the response applied at all prediction positions. Separately score
all paths against the original and displayed continuations. Assert
both transfer indicators agree with actual rollout. Audit columns
store true hits, displayed hits and transfer prefix flags only.
An exact displayed hit is undesirable on misleading prompts.

384 generated tokens. Per query three model calls at each length
20, 21 and 22 plus two verification sweeps at 22. Approximately
9.046 matrix TFLOPs total, 269,030,016 parameter slots and zero
updates. There is no KV reuse or claim about runtime savings.
