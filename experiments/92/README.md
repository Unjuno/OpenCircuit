# Vocabulary-normalized response likelihood

Use phase 85 software and model files. Run python -m unittest,
python run.py, python evaluate.py --save. Resume one writer only.
Recount with python evaluate.py. Each path records three natural
log probabilities and a complete match indicator. Scale preserves
greedy argmax. Score every reference suffix causally. The two
forward passes per query use length 22 with three projections
each, approximately 4.992 TFLOPs total, no fitting.
