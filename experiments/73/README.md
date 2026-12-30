# Three-token greedy retrieval

[Protocol](hypothesis.md). Use phase 71 software, the published
incumbent and phase 11 donors. From here run python -m unittest,
python run.py and python evaluate.py --save. Run python evaluate.py
for a tracked audit recount. Restart one writer to resume cached batches.

Each row of a table contains a key, separator, modifier, adjective,
noun and terminator. The 20-token prompt ends in the queried key and
separator. Choose a path using only its initial first-position scores.
Recompute all prefixes as greedy tokens are appended. Mask the selected
head on each prediction position in the prefix. Independently score
all paths with reference conditioning. Any first error fails exact
match and every selected greedy hit must match its reference-conditioned
indicator. Each query generates three tokens. The audit stores output
IDs for synthetic completions. Paired success needs all six tokens.

No gradients. Three full forward paths per prefix at lengths 20, 21,
22 and a length-22 control, 1,024 queries, 3,072 generated tokens.
About 1.707 TFLOPs in dense projections including the controls. No
KV cache. Donor hashes and incumbent checksum must match.
