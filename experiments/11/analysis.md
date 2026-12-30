# Negative result on learned selection

Both registered tests failed. On Alice the internal gate selected mean logits
on every item (52/1024), versus 49 and 47 for the donors. Its gain over
mean was exactly zero. Simultaneous paired intervals in percentage points
were [−0.68, 1.27] vs small, [−0.78, 1.66] vs large and [0, 0] vs mean.
We resampled 32 contiguous 32-item clusters 20,000 times, Bonferroni
adjusting three two-sided comparisons within each pilot. Longer dependencies
and book selection remain unmodeled. All ten calibration bootstraps share
one validation cutoff, donor pair and test set. Zero variation reflects
abstention. Secondary comparisons are exploratory.

* Sparse supervision. MLP, attention and joint paths rescued 4, 1 and 5
  calibration errors while losing 12, 4 and 15 correct answers. Validation
  rescues were one per path. Threshold 1 disabled intervention. On Alice
  hindsight selection could reach 62, including 5/955 exclusive rescues.
  The deployed gate achieved 0/955. The output ablation also abstained.
* Extra computation and confidence. Fixed attention gained three (5 rescues,
  2 losses) but native-only routing also scored 55. Internal rescue AP
  was 0.0136 vs 0.0280 output-only. Interaction MSE 0.01041 exceeded
  predicting zero (0.00977). Two joint-only wins relative to mean and
  single patches did not imply positive mean interaction.
* Distribution shift. Fixed attention tied mean on Frankenstein (41),
  below the larger donor (47). The pooled post-decode selector also
  abstained, with paired bounds vs large of [−1.66, 0.49] points.
  Always applying both rescued nine and lost eleven, including five
  exclusive successes among 964 opportunities. Short phrase coincidence
  and residual attenuation could explain exclusive hits. Test a zero-update
  attenuation control before attributing them to transferred knowledge.

## Accounting

44,562,432 unique donor parameters across two complete networks, zero
updated. Two affine maps have 66,048 effective coefficients including
intercepts. Internal heads have up to 47,160 coefficients plus standardizer
statistics. Constant event fits use a scalar. Forward calls reuse weights.
Each path emits two tokens, 12 logical tokens per window offline, sharing
first passes and duplicate second prefixes. See environment files for
wall seconds and peak RSS. Four CPU threads, 16 GiB limit, no GPU used.
The initial run took 117.48 s and the new-book run 40.07 s excluding
separate gate evaluation and setup. No inference speed claim.

costs.json estimates multiply-adds as two FLOPs using dense projections,
full square attention projection weights and FFNs, final vocabulary heads
and translation. It omits attention score products, normalization, nonlinear
ops and optimizer line searches. Gradient costs assume one gradient per
reported iteration. Both runs refit maps. Calibration label collection
alone costs about 806 GFLOPs. Offline Alice evaluation costs about
825 GFLOPs for all paths, including about 513 for uncached decode.
No direct hardware counters, token NLL or serving latency were measured.
