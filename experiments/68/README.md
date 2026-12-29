# Does a larger response identify helpful intervention?

[Protocol](hypothesis.md). Run python -m unittest then python run.py
and python evaluate.py --save. Recount with python evaluate.py.
Use phase 67 audit and phase 66 selection code. No donor computation
or training repeated. The offline comparison reuses all 1,536 joint
calls including those omitted from each simulated policy. Selection
itself uses only the weighted product column before joint execution.
First-token effects are log probabilities in nats. Counts include
three reuses of each prompt across pairs. The bootstrap retains
alignment across pairs and separates titles.
