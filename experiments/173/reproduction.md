From this directory with phase 70 models, phase 150 and 134 book
caches and committed upstream choices, run

    python -m unittest
    python run.py
    python evaluate.py

For 171 run python replay.py before evaluate.py. Use --save with
evaluate.py for regenerated reports in a separate working copy.
Keep one writer per directory. Cached batches resume under /tmp.
