# Reproduction

Use a disposable checkout and [phase 11 dependencies and inputs](../11/reproduction.md).
From experiments/12 after running fetch.sh in ../11

    sha256sum -c ../11/inputs.sha256
    curl -fsSL https://www.gutenberg.org/cache/epub/2701/pg2701.txt -o /tmp/2701.txt
    sha256sum -c input.sha256
    export OPENBLAS_NUM_THREADS=1
    python -m unittest
    python run.py
    python evaluate.py
    python verify.py

Stop on any input mismatch. Project Gutenberg ebook 2701 is public domain
in the US. Check local terms. No text or weights are redistributed.
The runner reads phase 11 helper functions with the local config.
Use the exact registered settings. Split sizes, half scaling and data paths
are fixed in code. A single writer resumes complete batches in /tmp under
the cache key in environment.json. Use a clean temporary environment for
dependency changes. The NPZ stays local. Verification of counts uses only
tracked files. Reproduction may change timings and floating point values.
