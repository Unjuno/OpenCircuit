Keep snapshots of 230, 235 and 236 plus phase 27 base weights.
From here run python -m unittest, python lock.py, python run.py
and python evaluate.py. Regenerate results via evaluate.py --save
only in scratch. Atomic batches resume under /tmp. Tests and
replay require no model files.
