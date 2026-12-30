Use phase 39 software and regenerate features.npz in phases 39, 41
and 42. In this directory run

    export OPENBLAS_NUM_THREADS=1
    python -m unittest
    python run.py
    python evaluate.py --save

Only the public score and audit CSVs are needed for python evaluate.py.
The two saved probabilities follow book order 39, 41, 42 and original
test-query order. The replay verifies all full-menu choices. One repeated
fit with 550 coefficients, 655 solver iterations and approximately
13.41 million gradient FLOPs. No new donor evaluations or updates.
Timing in environment.json covers refitting and scoring.
