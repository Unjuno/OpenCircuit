# Does longer context increase the contribution of MLP responses?
At phase 141 works, use .45 per twelfth as seven-token start.
Extend left by 25 tokens for paired 32-token contexts. Verify
boundaries against .37 and .53 windows. Lock phase 154 weights,
phase 150 gate and all donors. Generate expanded blend greedily
for three steps and verify against causal prefix hits. Primary
gain is control minus expanded NLL at 32 for each donor, equal
mixture and learned intact blend, plus the increase in learned
intact minus expanded gain from 7 to 32. Require six positive
simultaneous lower bounds (Bonferroni 95%, seed 15501, 20000
paired draws of 16 books). Require novel full EM for ability claims.
No fitting. Report gate results and prefix counts descriptively.
