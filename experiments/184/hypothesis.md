# Cross-family learned pools
Exploratory development. Use 183 connector on identical prompts.
For each of Pythia heads 1,6,13,18,23 compare positive and negative
half responses on SmolLM2. Fit three probability pools by 200 EM
iterations on all 576 target tokens starting uniform. Intact uses
base and projected donor, positive adds five responses, negative adds
five reversals. No tuning. Require lower development NLL than intact
and negative for positive screening. Regardless of sign lock all
weights for new passages. No test claim.
