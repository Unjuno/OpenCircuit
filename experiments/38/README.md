# Phase 38 · Separate candidate availability from feature availability

[Decision rule](hypothesis.md). Reuse phase 37 software, weights,
local features.npz, and published fit and validation labels. In this folder

    export OPENBLAS_NUM_THREADS=1
    python run.py
    python evaluate.py
    python verify.py

Restart a single writer to reuse completed batches. For independent
recounts run only verify.py. Fresh test choices are saved before reading
test labels in evaluate.py. The ten-feature gates reproduce the phase
37 thresholds. Eight-feature gates omit transfer confidence and margin.
Action availability replaces the weighted mixture with the transferred
effect while keeping the number of paths fixed. All methods default to
14m with validation-tuned thresholds. The test uses 256 new noun tables.

| Method | Transfer features | May select transfer | Initial donor passes per query |
|---|---|---|---|
| native | no | no | 2 |
| action_only | no | yes | 2 plus ablated 14m if selected |
| feature_only | yes | no | 3 |
| full | yes | yes | 3 |

All paths run offline, including a feature-invariance check. About
194.66 GFLOPs for dense projections. No donor updates. The original
50 heads and 50 eight-feature heads cost approximately 23.5 million
gradient FLOPs in total. No additional labels. The logged timings do
not benchmark conditional inference. Exclusive means neither raw
donor nor mean solves the pair. requires_transfer means on at least
one query no candidate among 14m, 31m, mean or weighted is correct.
This bound concerns only these four alternatives.
