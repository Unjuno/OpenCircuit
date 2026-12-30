# Fixed decision replication
Use phase 136 software, models and choice. Put each Project Gutenberg
text at /tmp/ID.txt from https://www.gutenberg.org/cache/epub/ID/pgID.txt
with ID replaced by each key in sources.json. SHA-256 pins bytes.
Run here.

    python -m unittest
    python run.py test
    python evaluate.py --save
    python evaluate.py

One writer can resume from cached batches. No fitting or updates.
960 candidate strings at phase 134 cost, about 0.50 matrix TFLOPs.
All five responses execute before selection. Metrics pool correlated
actions and are descriptive. Changed metrics exclude responses
with the same top choice as 31M. Titles are disjoint from 134 and
136 by ID. Prior exposure in earlier research is possible.
