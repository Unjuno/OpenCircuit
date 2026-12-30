# Changed-action refit
Run here after 139. Recount verifies the committed parameters.

    python -m unittest
    python evaluate.py --save
    python evaluate.py

To recreate the lock run python fit.py in a copy without choice.json.
33 changed training actions and 20 calibration actions from phase
134. Validate on 48 groups from phase 136. Ridge penalty 10,
two nine-feature heads, two offsets, 18 normalization statistics
and a threshold. Roughly 6534 matrix FLOPs for the normal equation
products excluding solve and preprocessing. No new model calls.
Use phase 139 column definitions. Thin uses this gate's validation
propensity. Shared test rows limit independence.
