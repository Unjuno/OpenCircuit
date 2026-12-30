# Margin decomposition
metrics0.csv (31M) and metrics1.csv (70M) have 128 rows, each
with 11 actions, three teacher-forced steps and two values per
step (logit margin and NLL) in that order. Actions follow
results.csv. Accuracy counts strictly positive token margins.
Use phase 70 files. Run python -m unittest, python run.py
and python evaluate.py. Evaluation alone works offline.
