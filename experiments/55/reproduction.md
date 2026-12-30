Use phase 51 dependencies and regenerate phase 48 features locally.
In this directory

    export OPENBLAS_NUM_THREADS=1
    python -m unittest
    python run.py
    python policy.py
    python evaluate.py --save

To recount from tracked choices, path labels and validation scores,
use python evaluate.py alone. Restart run.py with one writer for
cache reuse.
