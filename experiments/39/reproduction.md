Use the phase 11 Pythia files and phase 37 software. Run from this folder.

    export OPENBLAS_NUM_THREADS=1
    python -m unittest
    python run.py
    python evaluate.py
    python verify.py

A single writer can resume from completed batches in /tmp. Clear the
cache named in environment.json if changing imported inference code.
Timing on resume omits cached work. Only verify.py is needed for the
public CSV recount. It uses Python standard library and adjacent records.
