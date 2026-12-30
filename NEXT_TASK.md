# 223 · Direct rescue and harm prediction in SmolLM2

    python verify.py
    cd experiments
    mkdir -p 223
    cat 220/run.py 222/analysis.md 219/hypothesis.md
    ls /tmp/SmolLM2-135M /tmp/14

Register before scoring. Append fresh tables after transfer in
220/config.yaml. Start with 128 training, 48 calibration and 64
validation tables. Cache 220 branches and pre-action features from
the last shared state predicting the fourth token, including margin,
entropy and a fixed small projection. No labels or doubled branch
features at inference. Compare rescue minus harm logits to structural
gating, host alone, abstention and always. Require positive validation
targeting within task and balanced improvement over always and intact
before independent testing. Otherwise revisit the action or input
domain. Record training, frozen hashes and incremental cost. None
of 218–222 is an unused confirmation set.
