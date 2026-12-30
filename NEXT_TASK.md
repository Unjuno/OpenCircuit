# 215 · Change the month computation

    python verify.py
    cd experiments
    mkdir -p 215
    cat 211/run.py 214/analysis.md 213/analysis.md
    ls /tmp/14 /tmp/70 /tmp/SmolLM2-135M

Register a train-only screen on 211 prompts. Sweep signed scaling
of individual attention heads at the final month position using
the cached greedy prefix. Compare with zeroing layer 1 head 2,
intact and a random head. Rank by crossed EM and report lookup
damage, marginal unique hits and cost. Require additional crossed
hits beyond both existing branches before testing a frozen choice
on new tables appended after 214. Never tune on 212–214 outcomes.
If no additional hits, switch to a multi-head or MLP intervention.
Check tokenizer and greedy prefix feasibility for SmolLM2 independently.
