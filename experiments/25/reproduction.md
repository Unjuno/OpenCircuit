# Reproduce from experiments/25

Run phase 23 first, retaining local states.npz. Use the same software
and model files, one cache writer, and run scripts from this directory.

    export OPENBLAS_NUM_THREADS=1
    python -m unittest
    python run.py
    python evaluate.py
    python verify.py

Use verify.py alone to recount tracked decisions. run.py executes the
phase 23 scorer with a new table generator in a separate script process.
