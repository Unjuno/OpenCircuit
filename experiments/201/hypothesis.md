# Prompt-only attention for conditional suppression
Use the 199 development splits only. From each frozen model's
prompt pass measure maximum mean attention along diagonals ending
at the prompt boundary, lengths 1–8, at any earlier nonoverlapping
lag. No parser or generated tokens. Fit sparse logistic predictors
of crossed status separately for each network using standardized
features, L1 C=0.1. Calibrate thresholds on 199 cal by balanced
EM, validation selects never, 14M or 70M by balanced EM then
lookup EM, ties prefer earlier. Include parser and always controls.
Advance only if a learned policy beats intact on validation
balanced EM with no more than five points of lookup loss.
Development reuse after 200. Reserve entirely new tables for testing.
