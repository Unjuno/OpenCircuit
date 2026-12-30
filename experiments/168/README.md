# Fixed coefficient contribution audit
Run python -m unittest, python run.py and python evaluate.py here.
Use cached probabilities only, with no new model calls or updates.
For each source removed move its five component weights to 70M.
Positive differences favor the joint blend. Interaction is the gain
of restoring both banks minus the sum of individual gains in mean
log probability. It can reflect log curvature even though mixture
probabilities are additive. These interventions differ from separately
fitted single-source ensembles.
