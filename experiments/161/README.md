# Exact score attribution
Run python -m unittest, python run.py and python evaluate.py here.
Use all 32 subsets for each bank. Compute Shapley values of
true-token log probability, restoring each omitted component's
mass to 70M. Validate efficiency against full minus collapsed
log probability. No additional inference or fitting.
