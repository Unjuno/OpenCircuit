Use the local phase 211 checkpoints and HuggingFaceTB/SmolLM2-135M
at /tmp/SmolLM2-135M. Run here with the previous Python environment.

    python -m unittest
    python run.py
    python smol.py
    python audit.py
    python evaluate.py

Use evaluate.py --save in a scratch copy to replace reports.
Pythia batches resume atomically under /tmp. The exact mismatch
assertion documents this build and may require a new audit if
changing hardware or library versions.
