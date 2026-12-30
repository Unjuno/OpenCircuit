# Forecasting MLP gains from both intact donors

Use phase 105 downloads and model files. Run python -m unittest,
python run.py, then python evaluate.py --save here. Recount with
python evaluate.py. Restart one writer to resume. Token rows follow
book, window and position. First 180 rows fit the two ridge models.
The three-feature model uses only recipient data. The six-feature
model also uses the intact donor before its MLP is masked. No
future position or observed target gain enters a test decision.
Each token-level hit contributes to greedy complete suffix match.

The offline audit evaluates every path. Each of recipient, intact
donor and masked donor costs about 0.877 matrix TFLOPs, 180 calls
of length 22 with three output projections. Both frozen models
total 269,030,016 parameter slots. The extended model incurs the
intact donor call even when abstaining. No savings measured.
Training counts 2 × 180 × (9 + 3 + 36 + 6) Gram and right-hand
side operations, excluding standardization and small solves.
