# Static probability mixture
Use files from phase 141 and frozen checkpoints from 150.
Run python -m unittest, python run.py test, python evaluate.py
--save and python evaluate.py here. Restart one inference writer
to resume. To regenerate the lock run python fit.py in a copy
without choice.json. Recount checks the refit and equal mixture.

Use cached teacher-forced losses from 192 phase 150 prompts for
training. EM normalizes weighted likelihoods per token and averages
posterior responsibilities across all 576 tokens. Fit 3 and 8
weights constrained to their simplexes. About 5 million elementary
arithmetic operations over 200 updates for both together, excluding
initial exponentiation. No tuning, donor updates or free generation.
Evaluation at 192 × three prefixes with eight passes per prefix
uses about 0.37 matrix TFLOPs and 114,989,056 parameter slots.
Books differ from training but appeared in earlier ranking work.
