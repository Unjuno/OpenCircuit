# Increasing the number of frozen sources

Use phase 145 books plus the phase 70 Pythia checkpoints. Run here.

    python -m unittest
    python run.py test
    python evaluate.py --save
    python evaluate.py

Restart one writer to resume. Groups contain the true suffix first
for evaluation only. Compare changed winners against intact 70M
using the top-two gap after independent three-token scoring. Each
source supplies five half-scale MLP logit responses. Rows contain
14M, 31M, 70M, token probability mixture and ten transfer scores.
The sweep uses six 14M passes, six 31M passes and one 70M pass per
candidate. 960 candidates at nine tokens and three output projections
give about 1.75 dense matrix TFLOPs. The three frozen donors have
114,989,056 slots. No training or free generation.
