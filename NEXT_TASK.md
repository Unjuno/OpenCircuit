# 150 · Candidate-free continuation

    python verify.py
    cat experiments/148/{run.py,analysis.md}
    cat experiments/145/evaluate.py

Register a vocabulary-wide top-two logit gap selector for 14M
MLP responses into 70M at three successive greedy steps. Mask
only the current prediction position and re-evaluate prefixes.
Use new .92 per twelfth offsets on 145 works, verifying neighbor
separation. Start with one target per book for software tests
outside final positions. For the full run compare both donors,
31M, simple probability mixture and a fixed path. Verify free
rollout vs causal exact hits and record prefix and full EM, novel
hits, losses, NLL and compute. If EM is sparse retain it and
report attainable accuracy separately. Keep the goal active.
