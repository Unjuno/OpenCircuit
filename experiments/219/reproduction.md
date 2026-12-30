Use the local phase 215 SmolLM2 checkpoint. Keep earlier snapshots
and run from this directory in a scratch checkout.

    python -m unittest
    python run.py train
    python run.py val
    python evaluate.py

Freeze lock.json before validation. Only save new reports with
python evaluate.py --save in scratch. Batches resume atomically
under /tmp. Runtime and peak RSS are per process. Validation
shares a prompt prefill and four generated tokens across actions.
