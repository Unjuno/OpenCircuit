# Exhaustive key rotation

[Protocol](hypothesis.md) and [reproduction](reproduction.md).
Read phase 77 for candidate scoring. Each table and format receives
three original key queries each at three positions, in that order.
The correct row is appended after candidate scoring. Robust counts
key-format combinations solved at all positions out of 384. Fixed
position counts identical predicted indices across rotations. All9
requires every key at every position and has denominator 64 per
format. No training. 1,152 queries × three candidates × three model
calls at length 22 and three projected positions, one CPU thread.
