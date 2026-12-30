Use phase 27 Instruct checkpoint and 233 output. Run locally

    python -m unittest
    python run.py train
    python run.py screen
    python evaluate.py

Use evaluate.py --save only in scratch. Batches resume via /tmp.
The second pass reads lock.json. No validation rows are used.
