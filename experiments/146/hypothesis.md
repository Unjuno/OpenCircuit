# Does score scale explain path choice?
Before inspecting phase 145 outcomes, fix per-path temperature
on phase 136 validation by minimizing five-way NLL over 0.25, 0.5,
1, 2, 4 (prefer closest to 1 in ties). Apply the same gap rule
after scaling all paths including 31M. Positive temperatures
preserve each individual winner. Compare against raw confidence,
31M, mixture and similarly calibrated intact gap. Require all
four simultaneous lower bounds positive and a novel hit. Paired
book bootstrap as in 145, seed 14601. Shared-sample diagnostic.
Report how often the selected path changes. This tests sensitivity,
not causal attribution of prior gains.

Pre-test amendment. Validation selected 2 for every path, so
coarse calibration cannot change decisions. Retain it as an
identity check. For a separate exploratory sensitivity analysis
minimize validation NLL on a geometric grid of 257 temperatures
from 0.25 through 4. Use the same contrasts and success rule.
