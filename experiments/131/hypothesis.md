# Reselect by five-way ranking
Use 12 books from 105 for development and 12 from 117 for held-out
assessment. Take one target per gap at 5/16, with collision checks
between quarter and three-eighths. Compare direct
transfer from MLPs 2, 8, 14, 20 and 26. Select maximum
five-way hits then mean margin then first index on 36 development
groups only. Include intact Instruct first as abstention. Lock
choice before test scoring. On 36 test groups require a new hit
and positive Bonferroni paired lower bounds vs base, Instruct and
token mixture (20000 book draws seed 13101). Report bank oracle
as retrospective. No fitting beyond discrete selection.
Replace Instruct MLP outputs with Base applied to Instruct inputs at the three prediction positions. Screen convex reachability on both splits as in 126 before training a router.
