# Matched recurring suffixes in natural prose

[Protocol](hypothesis.md) · [Replay](reproduction.md)

Match within one book. Collect alternating recurring and following
nonrecurring prompt windows. The two-token suffix occupies positions
30 and 31. Earlier start indices 0 through 26 allow two intervening
continuation tokens entirely before the suffix. Selection uses no
answer tokens. Skip the entire 34-token window before looking for
the next case. The first 64 matched pairs from each book form the
audit, ordered by book then pair then condition. The two positions
scored are 31 and 32, predicting the held-out tokens at 32 and 33.

Use the phase 59 deletion-response amplification and controls.
No fitting. Four frozen forward passes per query, about 344.97 GFLOPs
for dense projections across all 512 queries. Context length differs
from phase 59. Compare conditions within phase 60. Following windows
are not randomized and may differ in syntax or continuation difficulty.
