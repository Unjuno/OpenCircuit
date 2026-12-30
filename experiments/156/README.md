# Attention responses with matched probability fitting
Use phase 150 and 155 files. Run here.

    python -m unittest
    python run.py train
    python fit.py
    python run.py test
    python evaluate.py --save
    python evaluate.py

Skip fit.py if choice.json is present. Recount verifies the lock.
Restart one writer per split. Mask one head before the dense
projection at the current position. Add half the intact minus
ablated 14M logits to 70M. Reuse cached 14M and 31M token losses
and verify 70M replay. Fit eight weights by 200 EM updates on
576 reference tokens, roughly 3.7 million scalar operations.
No donor updates. Per reference step six 14M passes and one 70M
pass, about 0.313 training-data and 1.374 test matrix TFLOPs.
84,494,336 active checkpoint slots plus cached 31M scores.
