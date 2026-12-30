Keep phase 220 and the 14M checkpoint. From this folder run

    python -m unittest
    OPENBLAS_NUM_THREADS=1 python run.py
    python evaluate.py

Use --save on the last command only to regenerate in scratch.
Offline replay only needs tests and evaluation.
