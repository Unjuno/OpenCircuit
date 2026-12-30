# Conditional prefix removal

Use the phase 94 model and source preparation. Run python -m unittest,
python run.py, python evaluate.py --save. Recount via python evaluate.py.
Resume one inference writer. Each target has a valid prompt then four
alternatives. The first audit column scores visible suffix plausibility,
followed by three true-token log probabilities and a greedy hit each
for intact and shortened context. The audit checks that shortening
makes all five variants identical. Evaluate the most plausible alternative
per target and the valid prompt. Budget 600 rows × three forward calls
at lengths 9, 22 and 12 with three output projections each, 5.813
TFLOPs by phase 94 accounting. Zero weight updates.
