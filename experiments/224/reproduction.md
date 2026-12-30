Use the same environment as 223 with the 219 lock and 223 snapshots.
Run here in scratch

    python -m unittest
    python run.py
    python evaluate.py

Only regenerate the reports with evaluate.py --save in scratch.
Atomic batches of 32 resume in /tmp. Evaluation checks all controls
against 223 and verifies that the later hook does not change an
earlier token. No model files needed for evaluation.
