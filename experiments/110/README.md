# Predicting intervention gain before donor execution

Use phase 105 source downloads and local models. Run python
-m unittest, python run.py and python evaluate.py --save. Recount
with python evaluate.py. Resume one inference writer. Audit rows
are token-level, ordered by book, window and position. The first
180 rows supply fit features and labels. Test decisions receive
only three intact recipient features at the current causal position.
No free generation beyond an error is recovered. Raw texts stay
outside Git. Titles were used in previous phases with different
windows and are not a new author replication of the whole project.

The offline sweep costs three calls per window (base, Instruct and
masked Instruct), approximately 2.632 matrix TFLOPs including
controls. The ridge fit uses four coefficients and six normalization
statistics. training.json counts 2 × 180 × (9 + 3) operations for
the Gram matrix and right-hand side only, excluding centering,
normalization and the three-dimensional solve. No donor updates.
