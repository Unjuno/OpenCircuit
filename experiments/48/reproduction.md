Use phase 39 software and files. From here

    export OPENBLAS_NUM_THREADS=1
    python -m unittest
    python run.py
    python policy.py
    python evaluate.py --save

Use python evaluate.py alone for a public recount. Restart run.py
with a single writer to resume cached inference. The gate reads only
development labels before writing choices. Do not change the format
or margins on the exposed tables.
