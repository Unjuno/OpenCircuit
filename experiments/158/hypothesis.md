# Short-context attention replication
On 24 works from 134 with IDs disjoint from 150 and 155 use
12 points per work at (k+.34)/12, avoiding previous 134 windows.
Seven input tokens, three generated tokens. Freeze phase 156 head
weights and phase 154 intact blend. Require lower NLL than intact,
70M, equal mixture, 14M and 31M, with simultaneous positive lower
bounds on control minus expanded (20000 paired book resamples seed
15801, Bonferroni family 95%). Separately require a novel complete
hit plus positive full EM differences vs these controls for a
generation claim. No training. Prior work on these titles limits
independence beyond the current policy.
