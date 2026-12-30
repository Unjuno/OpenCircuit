# Locked selection across authors

Use the phase 137 models. Each entry ID in sources.json contains
a folder number D and SHA-256. Store the corresponding public
Gutenberg text at /tmp/booksD/ID.txt using
https://www.gutenberg.org/cache/epub/ID/pgID.txt with ID replaced.
For the optional historical audit also provision 134, 136 and 137.

    python -m unittest
    python audit.py
    python run.py test
    python evaluate.py --save
    python evaluate.py

Run here, restarting one writer to reuse cached batches. Candidate
scores, window construction and costs follow 141. Each of 3840
strings requires six 14M passes and one 31M pass, about 2.00
matrix TFLOPs total. No training or free generation. Gap selection
retains 31M unless a different winner has a larger top-two gap.
Intact gap uses 14M and mixture as alternatives. Novel hits exclude
both donors and mixture. The header audit compares exact normalized
first-author strings only and does not address pretraining exposure.
