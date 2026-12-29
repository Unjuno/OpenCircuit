# From experiments/23

Use phase 11 software and only the two Pythia models and tokenizer.
Verify their hashes against ../11/inputs.sha256. No book files needed.

    export OPENBLAS_NUM_THREADS=1
    python -m unittest
    python run.py
    python evaluate.py
    python verify.py

The runner uses one writer and resumes from complete batches in /tmp.
Use a fresh temporary environment across dependency changes. Fixed
settings are given in config.yaml and source. Keep generated arrays
local. Rerunning overwrites tables. For a public evidence recount,
run verify.py alone. Path IDs are zero-based audit column numbers.
