# Duplicated component control
Run python -m unittest, python run.py and python evaluate.py here.
Use cached losses only. Collapsing moves all five response weights
onto 70M. Refit uses 200 EM updates over 576 tokens and eight
components, roughly 3.7 million scalar operations. No new passes.
