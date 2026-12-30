Keep the 229 configuration and 230 training snapshot. Follow
phase 27 for the Apache-2.0 checkpoints, local paths and hashes.
From this folder run

    python -m unittest
    python run.py
    python evaluate.py

Regenerate reports only in scratch with evaluate.py --save.
Cache batches resume under /tmp with one writer. Offline evaluation
uses the stored IDs. Intervals are descriptive after arm selection,
with 20000 stratified operand resamples and seed 23302.
