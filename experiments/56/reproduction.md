Use phase 39 dependencies and the phase 11 donor files. Run here

    export OPENBLAS_NUM_THREADS=1
    python -m unittest
    python run.py
    python policy.py
    python evaluate.py --save

Restart inference with one writer to reuse completed batches.
Replay the policy from the tracked audit. Recount with python evaluate.py.
