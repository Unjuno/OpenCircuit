Use the 215 environment and local checkpoints. Keep 217 and 211
snapshots. From this directory run

    python -m unittest
    python run.py
    python evaluate.py

Only regenerate decoded dictionaries and reports with
python evaluate.py --save in a scratch copy. Use the last
evaluation command without --save for offline verification.
Single-writer batches resume from /tmp.
