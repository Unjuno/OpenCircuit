Use phase 39 dependencies. From here run

    export OPENBLAS_NUM_THREADS=1
    python run.py
    python evaluate.py
    python oracle.py
    python verify.py --save

For public CSV recount run python verify.py alone. Single-writer
inference resumes cached phase 39-style batches. Only the 640 development
queries repeat. See phase 39 and 40 for unit tests.
