# Pythia MLP response across widths

Use phase 11 local Pythia checkpoints and phase 105 and 117 books.
Run in this directory.

    python -m unittest
    python run.py dev
    python evaluate.py --lock
    python run.py test
    python evaluate.py --save
    python evaluate.py

Skip --lock with a committed choice. Recount validates it. Restart
one writer per split to resume. Each five-row group stores mean
three-token log probabilities, original first. Each path adds half
the intact minus ablated 14M logits to 31M before normalization.
Mixture averages intact probabilities. No gradient training or
generation. Selection fits one index. Each cohort uses 180 ×
(six 14M passes plus one 31M pass), nine inputs and three vocabulary
projections each, approximately 0.094 dense matrix TFLOPs.
Combined slots 44,562,432. These models share a tokenizer and
training corpus. Position checks are relative to Pythia tokens,
so overlap with earlier SmolLM2 text cannot be excluded.
