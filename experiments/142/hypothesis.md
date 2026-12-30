# Learned output-only ensemble control
Before reading 141, fit a shared linear scorer over the three
intact scores (14M,31M,token mixture) and an expanded scorer
including five response scores. Use mean five-way cross entropy,
200 full gradient steps at .05 initialized to 31M, L2 penalties
.01,.1,1 toward initialization. Calibrate temperature on 134 test
by NLL over .5,1,2. Fit on 134 dev. Select penalty on 136 dev
by hits then calibrated NLL then first. No candidate position
features. Apply to 141 without tuning. Compare expanded to intact
scorer, 31M, token mixture and frozen gate with simultaneous
book intervals as in 141. Require all lower bounds positive and
a novel hit outside intact scorer, both donors and mixture.
Also report frozen gate minus intact scorer as a fifth contrast
(Bonferroni over five). Secondary analysis on the same sample.
