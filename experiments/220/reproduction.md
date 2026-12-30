Keep the 212 modules, 215 fingerprints, 219 action lock and local
Pythia-14M and SmolLM2 checkpoints. In a scratch copy run

    python -m unittest
    python gate.py
    python run.py
    python evaluate.py

Use evaluate.py --save only to regenerate snapshots. Offline replay
requires only the first and last commands. The runner resumes batches
under /tmp. Gate extraction is small and runs from scratch.
