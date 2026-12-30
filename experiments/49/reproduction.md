Use phase 47 checkpoints and phase 39 scikit-learn environment. Run here

    export OPENBLAS_NUM_THREADS=1
    python -m unittest
    python run.py
    python policy.py
    python evaluate.py --save

Use python evaluate.py to recount. Single writer only for inference.
Completed batches can be reused by restarting run.py. The public audit
also suffices for policy.py. It records updated timing if replayed.
