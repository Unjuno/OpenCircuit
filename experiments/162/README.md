# Isolated response validation
Use phase 158 sources. Run python -m unittest, python run.py,
python evaluate.py --save and python evaluate.py here. One writer
can resume. Offset .55 avoids 134 and 158 targets. The collapsed
control moves all response mass to 70M. The isolated blend restores
only the locked 0.10509 component to head 1. Neighbor restores the
same mass to head 2. Recount reconstructs token probabilities.
The expanded rollout in this directory uses the isolated head.
No updates. Three 14M passes plus 31M and 70M per sweep, five
sweeps per prompt, about 0.808 matrix TFLOPs total. 864 free tokens.
