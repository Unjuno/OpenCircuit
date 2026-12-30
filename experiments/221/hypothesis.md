# Replicated negative controls
Reuse 220 continuations, without policy tuning. Seeds 22101–22110
independently permute nonrotary K rows before fitting the same
classifier. Joint QK permutations are invariance controls. Require
identical joint decisions, higher original task AUC than every
scramble, and positive lower 95% bound for balanced EM gain over
the per-table mean of all K-only controls (20000 paired table
draws, seed 22111). This interval conditions on ten controls.
No attribution beyond this checkpoint, head and template. Report
mean, median, sample SD, range and fraction beaten.
