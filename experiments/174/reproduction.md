With the phase 70 models and phase 150 and 134 books staged, run here

    python -m unittest
    python run.py train
    python run.py test
    python evaluate.py

Use evaluate.py --save to regenerate tables in a separate checkout.
Each split resumes by batch under /tmp. Use one writer per split.
