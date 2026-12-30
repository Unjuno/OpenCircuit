Keep 225 outputs and local checkpoints /tmp/14, /tmp/70 and
/tmp/SmolLM2-135M. Run in a scratch copy

    python -m unittest
    python run.py
    python evaluate.py

Only regenerate dictionaries and reports with evaluate.py --save
in scratch. Replaying tests and reports requires no checkpoints.
Resume run.py with the same command and one writer under /tmp.
