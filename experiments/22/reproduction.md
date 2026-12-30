# From experiments/22

Follow phase 21 setup. Keep the same donor files and tokenizer.

    python -m unittest
    python run.py
    python evaluate.py

The committed audit is sufficient for evaluate.py. The script checks
disjoint vocabulary IDs and table collisions. Keep caches local and
use one writer per run.
