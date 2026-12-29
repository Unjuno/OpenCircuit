Reuse phase 27 base checkpoint, phase 11 tokenizer and software.
From this directory run

    python -m unittest
    python run.py
    python evaluate.py --save

A single writer can reuse completed batches. The cache key includes
script, rows, configuration, donor fingerprint and torch version.
Run python evaluate.py without model files to recompute from tracked
tables with NumPy. Only the initial inference checks model immutability.
