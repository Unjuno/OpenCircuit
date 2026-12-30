# Transfer targeting on exposed Pythia books

[Diagnostic](hypothesis.md) · [Replay](reproduction.md) · [Analysis](analysis.md)

Use the gap in predicted exact match probability between the transfer
and 14m. The recorded policy requires a gap over 0.10 and a win against
other eligible actions. Prediction uses first-step scores after donor
and deletion inference. This diagnostic cannot estimate pre-execution
targeting. Each query needs a complete two-token answer. The unit of
resampling remains a table with both queries.

For each query let g be transfer correctness minus 14m correctness and
s the indicator that the full gate picked transfer. Compute sum(s g)
minus mean(s) times sum(g). The second term is the expected net gain
from assigning the same number of interventions uniformly. It does not
depend on a random draw. Other paths revert to 14m in both arms.
The conditional AUC and AP scores stratify only for evaluation. The
Brier score concerns absolute transfer success across all queries.
