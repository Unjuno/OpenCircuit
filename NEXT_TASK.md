# 232 · Test two-position interactions on addition

    python verify.py
    cd experiments
    mkdir -p 232
    cat 230/addition.py 231/analysis.md 230/run.py
    ls /tmp/SmolLM2-135M

Register a 2 × 2 train-only screen. Compare intact, half strength
at layer 20 head 8 on tens, double layer 23 head 0 on units,
and both. Use 230 training rows with independent greedy histories.
Require joint EM above both singles and intact, positive interaction
and at least one exclusive answer. Check carry harms. Only after
passing confirm on new unordered pairs disjoint from 229 and all
230 prompts. If failed, move from single-head scaling to a
multi-head residual intervention with controls on a different
public checkpoint. Do not optimize on used validation sets.
