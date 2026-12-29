# Partition-only interaction failed on both titles

On War and Peace the predictor raised MSE from 0.001359 to 0.001402.
On The Brothers Karamazov it rose from 0.000712 to 0.000727.
Both adjusted reduction intervals crossed zero. Correlations were
0.005 and −0.002. The forecast matched the additive path identity
within 0.000002. The primary rule failed on the actual joint path.

Joint deletion produced 38/1024 vs 42 for calibrated mixing, 40 for
equal logits and 44 for 31m. Extra passes did not yield more hits.
A nonlinear downstream transformation, a change in head 11 caused
by removing head 0, or unpredictable target-specific effects can
all invalidate signed forecasts. Separate interaction magnitude from
direction before expanding the candidate set.
