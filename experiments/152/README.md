# Same continuation under two decision rules
Run python -m unittest, python run.py test, python evaluate.py --save
and python evaluate.py here using the 150 models and books.
Resume with one writer. Full-vocabulary token routing is rerun on
each candidate history. Sequence routing selects the largest changed
top-two candidate gap above 70M among five fixed responses. Truth
is first for evaluation only. Replayed true mean log probabilities
must agree with 150 within 0.0001. NLL is per token. No independent
holdout or free generation here. 960 candidates × three sweeps
(lengths 7,8,9) × eight passes, about 1.86 matrix TFLOPs. No updates.
