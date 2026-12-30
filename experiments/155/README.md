# Matched context length

Use phase 141 local books and phase 70 checkpoints. Run here.

    python -m unittest
    python run.py
    python evaluate.py --save
    python evaluate.py

Restart a single writer for cached batches. Lock both blends from
154. In each twelfth of a book, use .45 as the start of a seven
token prompt. Prepend 25 tokens for the long condition. Check
the bounds against earlier groups. The expanded distribution
generates freely. As in 150, verify exact prefix hits on causal
replay and compute other paths on reference prefixes. Check both
mixture NLLs against weighted reference probabilities. Switch
counts describe what the gap rule would choose on expanded
rollout prefixes. Repetition counts refer to expanded triples.

No updates. Each prompt length uses five sweeps with six 14M
passes, one 31M and one 70M per sweep. Per pair the sweeps cover
207 input positions with ten vocabulary projections per model
pass type, about 2.735 dense matrix TFLOPs overall. Total slots
114,989,056. Generated 1152 tokens. Positive gains favor expansion.
