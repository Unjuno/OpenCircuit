# Fit 31M attention mixture
Use phase 150 sources and phase 70 Pythia models. Run here.

    python -m unittest
    python run.py train
    python fit.py
    python evaluate.py --save
    python evaluate.py

Skip fit.py for a committed lock. Evaluation verifies the refit.
One writer can resume cached batches. Six 31M passes and one 70M
pass per prefix at lengths 7,8,9 on 192 items cost approximately
0.554 matrix TFLOPs. Reuse 14M and 31M reference scores, verify
70M replay and fit eight weights by 200 EM iterations (about
3.7 million scalar operations). No donor updates or free decoding.
