Stage phase 70 models and 199 compact outcomes. Run python -m unittest
and python run.py SPLIT for train, cal and val separately.
Then run python fit.py and python evaluate.py. Regenerate tables
with evaluate.py --save in a scratch checkout. Scores and sparse
coefficients are versioned for offline recount. Large feature files
remain local. Resume under /tmp with one writer per split.
