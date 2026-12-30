# Predict actual intervention events
Append risk_train 128, risk_cal 48, risk_val 64 disjoint tables
after 220. Keep 219 action. Use the last shared state predicting
token four, its logit margin and entropy, and a fixed 16-coordinate
Gaussian projection (seed 22301). Primary policy combines these
with the locked Pythia task logit from 220. Compare host-only,
confidence-only, structural, parser, always and never. Fit separate
standardized logistic rescue and harm probabilities (C=.1, equal
total weight for each task). Calibrate each learned threshold on
rescue probability minus harm probability by balanced EM over
−.30 to .30 in .01 increments plus abstention. Prefer fewer calls
then higher threshold. Require primary validation balanced EM above
always and never and positive mean within-task targeting relative
to matched random gates before testing on unused tables. No switches
to secondary policies. Report table bootstrap descriptive intervals.
