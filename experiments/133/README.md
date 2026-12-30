# Joint substitution

Use the phase 131 setup. Complete 131 and 132 before evaluation.

    python -m unittest
    python run.py dev
    python run.py test
    python evaluate.py --save
    python evaluate.py

Restart a single writer per cohort. The first column recomputes
intact Instruct and must match 131 exactly. The second uses five
donor MLPs on evolving recipient states. Additive prediction sums
five single score shifts from phase 131 relative to intact Instruct.
Mean absolute interaction is measured in nats per token. This can
include log normalization effects. The joint-only count excludes
both additive hits and all feasible convex scores from 132.

Each cohort uses 360 nine-token passes plus 900 extra nine-token
MLPs and the identity check, about 0.80 matrix TFLOPs. No parameter
updates or free generation. Model parameters are reused across passes.
