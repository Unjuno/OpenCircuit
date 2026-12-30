Stage phase 70 models and use the phase 201 lock. Run here

    python -m unittest
    python run.py adapt
    python fit.py
    python run.py confirm
    python evaluate.py

Skip fit.py with committed offsets. Recount checks them. Regenerate
with evaluate.py --save in a scratch checkout. Batch checkpoints
resume under /tmp with one writer per split.
