# Strong likelihood responses, inconclusive controlled EM

Layer 0 head 2 removal gained 1.81 nats per reference sequence for
number words (simultaneous interval 1.32 to 2.34). The gain was
1.73 nats larger than for nouns. Paired hits increased from one to
seven out of 128, six rescues and no losses. The difference vs intact
had a positive bootstrap lower limit, but intervals vs random and
rotated controls included zero. With six discordant pairs and no
losses the exact two-sided sign test gives 0.03125 before adjustment.
Sparse bootstrap tails warrant caution. Five previously correct noun
tables were lost and three rescued.

Layer 3 head 1 (ID 13) removal lost 2.97 nats on number keys, but the
baseline had only a single paired success to lose. All 34 intact noun
successes were lost. The latter finding is secondary. Neither EM rule
passed. A larger effect on nominal retrieval may reflect baseline
headroom, general disruption of copying or a role specific to one
prediction position. Test position-specific ablation on fresh data
before discussing transfer.

14,067,712 frozen parameters, zero updated and zero training FLOPs.
7,680 logical queries used roughly 524 GFLOPs for six dense blocks
and two vocabulary projections per query, with less than 3.1 extra
GFLOPs for hook projections even if all six ran per query. Excludes
attention score products, normalization and activation overhead.
Measured CPU run 139.01 seconds, 518,664 KiB peak RSS.
