# 131 · Direct MLP substitution

    python verify.py
    cat experiments/127/{run.py,hypothesis.md}
    mkdir -p experiments/131

Register a direct substitution test at previously unused 5/16
positions between quarter and three-eighths. Run frozen base MLP
on Instruct inputs, replacing the recipient MLP output at only
the three prediction positions. Use layers 2, 8, 14, 20 and 26,
a same-module identity test and intact abstention. Check whether
new hits exist before learning a router. Preserve development lock,
adjusted book intervals and novel hits. Record any zero-effect
result and continue beyond PR sync.
