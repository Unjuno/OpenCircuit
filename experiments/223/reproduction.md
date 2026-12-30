Use the 220 environment with both local checkpoints and preserve
the 219 action and 220 structural controller. From a scratch copy run

    export OPENBLAS_NUM_THREADS=1
    python -m unittest
    python gate.py
    python run.py
    python fit.py
    python evaluate.py
    python audit.py

Offline replay uses only the tests and evaluate.py. To regenerate
reports in scratch use evaluate.py --save. One writer can resume
run.py via atomic 32-prompt batches under /tmp. Environment and
donor records cover separate extraction processes. lock.json
records fitting time. audit.json covers additional single-path
inference including model loading. Do not compare cached runtime
to a cold run.
