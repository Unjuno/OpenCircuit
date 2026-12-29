# From experiments/26

Use phase 23 software, checkpoints and local states.npz. No books.

    export OPENBLAS_NUM_THREADS=1
    python -m unittest
    python run.py
    python evaluate.py
    python verify.py

Use one cache writer. The phase 23 runner reuses complete batches.
The tracked audit and phase 23 files suffice for verify.py.
