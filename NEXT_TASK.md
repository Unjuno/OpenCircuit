# 214 · Isolate calibration from donor information

    python verify.py
    cd experiments
    mkdir -p 214
    cat 211/fit.py 212/hypothesis.md 213/analysis.md

Register a matched ablation before fitting. Reuse only 211 train
and calibration for local-only and donor-only logistic event gates
with identical threshold search. Freeze both and compare against
locked A and parser on new tables appended after event_test. Require
positive family-adjusted paired lower bounds over both single-input
refits to attribute joint value. Keep the goal active. If this fails,
change the candidate month computation and test another family.
