# Unscaled top-token membership baseline
Replay the intact small donor's first output from 297. Use the
small scaled path if that token appears anywhere in the input,
and the scaled pair otherwise. The control does not locate the
target cue. Estimated deployment FLOPs include the full 14M
vocabulary readout and fresh generation on the chosen path.
No new inference was needed for this audit.
