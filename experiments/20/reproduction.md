# Reproduce from experiments/20

Use the phase 11 Python environment, tokenizer and frozen checkpoints
only. Check hashes against ../11/inputs.sha256 for the two models.
Synthetic tables are generated from seed 20. No book files are needed.

    python -m unittest
    python run.py
    python evaluate.py

Use a clean temporary environment and one writer. Restart run.py after
interruption for cached batches. evaluate.py only needs the published
binary indicators and NumPy.
