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
tokens and three output projections per pass, about 2.62 matrix
TFLOPs. No free generation or gradient updates. Selection stores
one discrete index. Donor slots 269,030,016. Development and test
books differ but the shared lineage and earlier book reuse limit
generalization. No calibration stage or threshold optimization.
