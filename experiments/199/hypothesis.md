# Does unconditional suppression damage lookup?
Development only. Use 240 fresh tables, one demonstrated query
and three crossed queries sharing a day. Generate three tokens
greedily. Compare intact 14M and final-step head 6 suppression.
Require a positive lower EM gain bound for crossed queries and
nonnegative lower bound for lookup before recommending universal
use. Paired table bootstrap, seed 19902, 20000 draws, Bonferroni
two. Also report equally weighted task average and one random
non-6 head per table. Cache head 6 activations and layer 1
attention before masking for later conditional prediction.
Keep calibration, validation and test tables disjoint.
