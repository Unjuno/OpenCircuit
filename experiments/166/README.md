# Joint score mixture
Run python -m unittest, python run.py and python evaluate.py here.
Recount verifies the saved lock. To regenerate it use python fit.py
in a copy without choice.json. Each fit uses 13 weights and 200 EM
iterations over 576 token positions, about 12 million elementary
operations for two fits combined. No additional model calls.
Use only cached true-token probabilities, so greedy EM is unknown.
