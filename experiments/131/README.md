# Development-selected transfer
Use local models from 27 and books from 105 and 117. Run here.

    python -m unittest
    python run.py dev
    python evaluate.py --lock
    python run.py test
    python evaluate.py --save
    python evaluate.py

The lock command requires an absent choice file. For reproduction
with the committed lock skip that command. Recount verifies it
against development data. Restart one writer per split. Per split
180 independently scored strings × seven passes, nine input
tokens and three output projections per pass, about 2.67 matrix
TFLOPs. No free generation or gradient updates. Selection stores
one discrete index. Donor slots 269,030,016. Development and test
books differ but the shared lineage and earlier book reuse limit
generalization. No calibration stage or threshold optimization.

The estimate includes recomputing five donor MLPs for all nine
positions, using only the last three outputs. Two additional
nine-token identity checks per split cost about 0.004 TFLOPs.
Layer 14 is replaced with itself on one sample before scoring.
The final hidden state must be bitwise identical. Forward hooks
are removed even on exceptions.
