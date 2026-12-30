Stage the phase 27 SmolLM2 checkpoints and phase 150 source books
at their original /tmp paths. In this directory run

    python -m unittest
    python run.py
    python evaluate.py

A single writer resumes completed batches in /tmp. Regenerate reports
in a scratch copy with python evaluate.py --save. For phase 178
retain the 177 training cache in the adjacent directory.
