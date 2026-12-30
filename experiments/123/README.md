# Candidate likelihood with equal access
Use the models and books in phase 117. Run here.

    python -m unittest
    python run.py
    python evaluate.py --save
    python evaluate.py

Restart a single writer for batch resume. Each audit group stores
mean log probabilities for truth then four alternatives, scored
independently. Only evaluation knows the order. The mix averages
token probabilities. Self and transfer add half the base logit change
from restoring layer 18 head 6 at all three prediction positions.
This includes downstream computation. No weight updates or free
generation. Dense projection cost 540 passes of nine tokens and
three vocabulary projections each, approximately 1.124 TFLOPs.
Hard selection targets base and is shared by all paths.
