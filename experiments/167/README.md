# Locked pooled replication
Use phase 141 local texts and phase 70 checkpoints. Run here.

    python -m unittest
    python run.py
    python evaluate.py --save
    python evaluate.py

A single writer resumes by batch. Test rows come from different
works than phases 150 and 165. Prefixes follow 165 with the phase
166 joint blend generating 576 tokens freely. Recount reconstructs
all five fitted or averaged distributions at the true tokens.
Each of 192 items uses five sweeps with six passes per small model
and one 70M pass. About 1.126 dense matrix TFLOPs, 114,989,056
frozen parameter slots. No additional learning.
