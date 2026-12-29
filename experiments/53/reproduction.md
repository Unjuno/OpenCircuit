Use the tracked phase 49 CSVs and root requirements. Run here

    python -m unittest
    python run.py
    python evaluate.py --save

For recount run python evaluate.py. It independently checks each
threshold by direct selection. Rerun run.py for the null distribution.
No donor inference, training or new labels. Runtime covers the sweep
and 10,000 null sweeps.
