# Instruct response added to base

[Decision rule](hypothesis.md). Follow [phase 44](../44/README.md)
with reversed source and receiver. Keep audit column and environment
hash order base then Instruct. Only Instruct receives the deletion.
The effect costs the same additional pass as in phase 44. There are
no gradient steps. From here use python run.py then python evaluate.py
--save. Check for an existing writer before resuming. One cache entry
per completed batch. Public audit recount uses python evaluate.py.
