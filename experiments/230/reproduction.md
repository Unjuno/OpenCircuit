Use the same environment as 229. Keep its configuration and
the frozen 215 checkpoint. From this folder run

    python -m unittest
    python run.py train
    python run.py val
    python evaluate.py

Keep lock.json frozen before validation. Only regenerate reports
with evaluate.py --save in scratch. The two generators resume
cached batches independently. Offline tests need no weights.
