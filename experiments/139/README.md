# Prospective changed-action controls
Use the phase 137 setup. Run in this directory.

    python -m unittest
    python run.py test
    python evaluate.py --save
    python evaluate.py

One writer can resume. Each group has five candidate continuations
with truth first for evaluation only. Verify prior distractor windows
end before the new position and new windows end before the next
prior position. Tokenizer, donor hashes and inputs follow 137.
960 strings, about 0.50 matrix TFLOPs. No training or free generation.

Uniform assigns equal probability to every response changing
31M's winner. Ineligible questions retain 31M. Thin mixes uniform
with 31M using the validation intervention fraction among eligible
questions. This matches validation propensity, not necessarily the
test intervention count. Same questions uses uniform only where
the learned policy acts. Differences against this last control
isolate action choice conditional on question selection. Fractional
counts are analytic expectations. All responses execute first.
