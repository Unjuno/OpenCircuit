# Query recombination audit

Run python -m unittest and python evaluate.py with NumPy here.
Use --save to regenerate from phase 82. Each row covers 1,024
pairs and 2,048 queries. Same oracle selects one alternative per
pair. Query oracle selects separately. Recombinable and required
partition self successes outside the same oracle. Losses count
query-oracle pairs missed by self. No training or model calls.
