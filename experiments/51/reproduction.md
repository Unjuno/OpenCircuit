Use phase 48 dependencies and regenerate its features.npz if necessary.
In this folder

    export OPENBLAS_NUM_THREADS=1
    python -m unittest
    python run.py
    python policy.py
    python evaluate.py --save

Run python evaluate.py to recount from tracked CSV files. Use one
inference writer to reuse completed batches. The prediction script
does not read the new audit labels.
