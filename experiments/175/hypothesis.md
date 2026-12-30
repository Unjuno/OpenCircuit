# Conditional abstention before masking
Use 174 fixed heads across all positions and add the same half
delta to log probabilities of the 154 learned intact mixture.
Fit ridge (penalty 100 on standardized slopes) predicting per-token
NLL gain from intact donor entropies, top gaps and pairwise argmax
agreements. Use 150 training, phase 167 first eight books for
median residual calibration and remaining eight for choosing between
never, positive calibrated prediction and always by lowest mean NLL,
ties in that order. Reused development outcomes are exploratory.
Lock before .43 on 134 books. Require conditional selection and
positive lower gain bounds vs each donor, equal, intact, always and
inverted sign with same gate. Separate families NLL and EM, latter
also needs a hit missed by all controls. Bonferroni seven comparisons,
20000 paired book draws seed 17501. Report raw conditional even
when rejected. Evaluate all paths offline, no compute saving claim.
