Use phase 207 dependencies and local checkpoints. From this folder run

    python -m unittest
    python run.py
    OPENBLAS_NUM_THREADS=1 python fit.py
    python evaluate.py

For replay from CSV only run the last command. CSV fields are three
target IDs, two greedy prefix IDs, intact and suppressed month IDs,
then the 18 features in run.generate order.
