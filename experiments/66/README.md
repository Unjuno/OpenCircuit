# Rank within a small inspection budget

[Protocol](hypothesis.md). From here run python -m unittest,
python run.py and python evaluate.py --save. Recount with python
evaluate.py. Only the phase 65 audit is needed as prediction data.
No donor work or fitting is repeated. The offline comparator already
computed all joint responses and labels. Selection reads only the
saved pre-joint estimate. A prospective implementation would need
the full block of 16 predictions to identify four candidates.

Per 16 prompts there are 16 intact 14m, 16 intact 31m, 32 singleton
and four joint passes, vs 16 joint passes in the full audit. The
75% reduction applies to joint passes alone. Ignoring extra check
batches the logical pass count drops from 80 to 68. Direct anchor
prediction would cost only 32. This simulation measures targeting
of large interactions without assuming a beneficial direction.
