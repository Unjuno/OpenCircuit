# Phase 21 · Held-out common effect

[Protocol](hypothesis.md) · [Reproduction](reproduction.md)

Keep the 512 development prompts from phase 20 and recompute the same
position-specific 31m final MLP effect. Add one quarter to mean logits.
Use 512 new seed-21 tables, two queries each. The run checks for
identical serialized tables across seeds. Report first and last query
EM and paired exact hits as defined in [phase 20](../20). The prior
control subtracts mean 31m native logits estimated on those development
prompts after vocabulary centering and matching centered RMS per position.
The shuffled effect uses one vocabulary permutation for both positions.
The 25/75 mixtures vary model weights without changing either network.

Bootstrap 256 tables per format with replacement 20,000 times. Report
simultaneous intervals for MLP minus each control with Bonferroni
adjustment over 14 contrasts. The eligibility mask excludes both donors
and mean. beyond_all also excludes the other four controls. Synthetic
format-specific replication cannot establish open-ended language gains.

No gradient updates. The correction stores 100,608 floats. Development
uses 512 receiver passes with three vocabulary projections over two
positions. Test uses both donors for 1,024 prompts at 18 positions
with two last-position pairs projected. Estimated dense backbone and
head costs are 304.41 and 158.24 GFLOPs respectively (phase 15
omissions). Check environment.json for measured time and peak RSS.
