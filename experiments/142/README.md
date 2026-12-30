# Learned linear controls
Run python -m unittest and python evaluate.py --save here after
141. Recount with python evaluate.py. To regenerate the lock run
python fit.py in a copy without choice.json. The 3 and 8 weights
are shared across all five candidate positions. Coefficients may
be negative. The larger scorer requires all five response paths.
No extra model calls. Six fits × 200 steps. Approximate forward
and backward matrix products 4 × 36 × 5 × 11 × 3 × 200 = 4.752
million FLOPs excluding softmax, regularization and model selection.
Uses the same splits as 136. Novel excludes both intact donors,
mixture and the learned intact scorer.
