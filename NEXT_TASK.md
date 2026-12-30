# 145 · Test confidence on separate works

    python verify.py
    cat experiments/141/{hypothesis.md,evaluate.py}
    cat experiments/142/evaluate.py
    ls /tmp/books94 /tmp/books105 /tmp/books117

Find public domain works outside 134–144, pin byte hashes and check
author and cue overlap. Register top-two gap selection unchanged.
Compare against both Pythia donors, token mixture, 136 gate, 142
linear scorer and the same confidence rule restricted to intact
outputs. Require new hits and paired book bounds. Report rescue,
damage and passes. If unavailable use disjoint positions with an
explicit limitation. Preserve the standing goal after PR sync.
