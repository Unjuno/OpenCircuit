# Reproduce from experiments/19

Use phase 13 inputs, software and local cache precautions. These
additional US public domain Gutenberg editions are subject to local terms.

    for i in 36 1232; do
      curl -fsSL https://www.gutenberg.org/cache/epub/$i/pg$i.txt -o /tmp/$i.txt
    done
    sha256sum -c inputs.sha256
    python -m unittest
    python run.py
    python evaluate.py

Stop on hash mismatch. Complete batches are reusable by run.py.
The summary can be regenerated with evaluate.py from tracked files.
