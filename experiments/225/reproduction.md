Use the same checkpoints and setup as 223. In scratch run

    python -m unittest
    python gate.py
    python run.py
    python evaluate.py

Use evaluate.py --save only for new snapshots. Offline verification
uses the first and last commands. The runner resumes 32-query batches.
