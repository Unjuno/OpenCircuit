In a scratch copy, retain source, reference inventory and
configuration. Delete env322.json, env324.json and env325.json
in that scratch directory to request fresh inference. Run
python -m unittest, python run.py and python evaluate.py here
using phase 27 checkpoints. Each subprocess writes its env file
last for stage-level resumption. Offline replay only needs NumPy
and python evaluate.py. Data follow the seed 322 permutation,
positions 37–62 excluding the three demonstrations. Token blocks
follow 322, constrained codes follow 324 and scores follow 325.
