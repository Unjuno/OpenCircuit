# 244 · Cross-checkpoint cache transfer

    python verify.py
    cd experiments
    mkdir -p 244
    cat 243/run.py 233/run.py 234/analysis.md
    ls /tmp/SmolLM2-135M /tmp/SmolLM2-135M-Instruct

Register a training screen on the 96 phase 230 rows. Instruct
as host, base as donor. Verify their generated space tokens and
identical prompt IDs. Replace K and V together only for the space
position, in early, middle or late thirds of layers, holding
host tens fixed. Compare with intact host, base, 233 probability
mixture and matched shuffled donor cache. Report reachable misses,
exclusive hits, harms and output collapse. Require at least two
net hits above all natural baselines and the matched control
plus an exclusive hit before confirmation. If failed, change task
to a multi-token problem with greater baseline complementarity.
Keep 229, 230 validation, 236 and 238 closed to tuning.
