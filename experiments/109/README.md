# Direction and softmax curvature

Use phase 105 donors and downloads. Run python -m unittest, python
run.py and python evaluate.py --save. Recount with python evaluate.py.
Restart one writer to resume. Each path records three token log
probabilities and a suffix hit. Final columns store the true-target
directional derivative and KL penalty per position. The evaluator
checks the identity in double precision. Forward and reverse apply
±0.5 of the Instruct ablation difference, small and self apply +0.05
from Instruct and base respectively. Four length-22 calls per window
with three projections cost 2.340 matrix TFLOPs. No updates.
