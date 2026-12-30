# Run from experiments/17

Prepare [phase 13 inputs](../13/reproduction.md) and phase 11 software.

    for i in 1260 345 76; do
      curl -fsSL https://www.gutenberg.org/cache/epub/$i/pg$i.txt -o /tmp/$i.txt
    done
    sha256sum -c inputs.sha256
    export OPENBLAS_NUM_THREADS=1
    python -m unittest
    python run.py
    python evaluate.py
    python verify.py

US public domain Project Gutenberg editions. Check local terms and stop
on hash mismatch. Source files and cached features remain outside Git.
Use a single writer. Restart run.py to pick up complete batches. A clean
temporary environment is recommended across dependency changes. To
recount policy decisions without downloads, run only verify.py.
