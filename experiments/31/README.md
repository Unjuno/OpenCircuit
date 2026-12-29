# Phase 31 · Separate changes to keys from changes to values

[Protocol](hypothesis.md). For each table compare the phase 23 lexical
set with a matched number-word substitution at keys, the phase 30
substitution at both answer words, and both substitutions together.
Use only colon/comma format. The unit is the same underlying table.
A hit requires two exact two-token responses. In the primary analysis
subtract original from changed performance for each factor and average
over the other factor. The difference is key-only minus value-only.
The interaction is joint minus both single effects plus original.
Bootstrap 128 whole tables 20,000 times with four Bonferroni intervals.

Use phase 23 environment and models. From this folder

    python -m unittest
    python run.py
    python evaluate.py

Only evaluate.py is needed to recount the public audit. Scoring reuses
the phase 23 script, with a different generator and no gate. No donor
training or learned router. Same fixed 31m prior. Cache behavior and
compute assumptions match phase 23. Projection estimate for 512
calibration, 1024 test and 32 invariance queries is 471.92 GFLOPs.
Known vocabularies, fixed substitutions and a single template limit
generalization.
