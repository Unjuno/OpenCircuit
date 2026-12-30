# Matched full-bank replay
Use the phase 158 setup on 162 positions. Run python -m unittest,
python run.py, python evaluate.py --save and python evaluate.py.
One writer may resume. Costs match 158, about 0.95 matrix TFLOPs,
864 free tokens and no training. Compare intact and head 1 causal
scores and prefix flags against 162. Novel excludes the same
controls as 162.
