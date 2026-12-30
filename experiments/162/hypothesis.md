# Isolated head 1 replication
Use fresh .55 windows on 158 books. Check 134 and 158 spacing.
Preserve the phase 156 weights, moving four unused responses to
70M and routing the original head 1 weight to either source
head 1 or head 2, both layer zero. At seven-token context require
lower NLL for head 1 vs matched head 2, all response mass collapsed
onto 70M, intact phase 154 blend, 70M and equal mixture. Use
20000 paired book draws seed 16201, Bonferroni family 95%.
Score full vocabulary and generate three tokens with isolated
head 1. Report exact rescues and losses descriptively. Fresh
positions in previously studied books, no refitting.
