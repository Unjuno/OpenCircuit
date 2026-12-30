# 218 · Independent-family headroom

    python verify.py
    cd experiments
    mkdir -p 218
    cat 215/smol.py 217/analysis.md 217/run.py
    ls /tmp/SmolLM2-135M /tmp/14 /tmp/70

Register a diagnostic replay of the consumed 217 tables. Generate
six greedy SmolLM2 tokens and verify exact decoded strings against
the same targets as Pythia. Reuse 217 predictions. Count conditional
rescues and losses, unique hits beyond SmolLM2, and table-paired
uncertainty. Report label-based ceilings separately. If few
opportunities exist, use a harder unseen format on training data
and screen SmolLM2 internal interventions. Otherwise fit a small
cross-family gate using disjoint training rows. Require untouched
new tables for confirmation. Keep the broader goal active.
