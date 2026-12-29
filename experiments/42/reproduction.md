From here with phase 39 dependencies and the tracked phase 41 code

    export OPENBLAS_NUM_THREADS=1
    python -m unittest
    python run.py
    python evaluate.py
    python matched.py
    python oracle.py
    python verify.py --save

Use python verify.py alone for public recount. Restart run.py with a
single writer to reuse completed batches. The primary and secondary
outcomes are stored in oracle.json and matched.json respectively.
