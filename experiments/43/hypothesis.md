# Can query sensitivity find a causal head in another family?

Screen frozen SmolLM2-135M base on 64 new paired tables. For each of
270 query heads, measure total variation between attention distributions
at the first answer prediction position on the two queries sharing a
table. Use only the 15 shared table positions, without renormalization.
Select the largest mean score, breaking ties by lower flat index. Use
the next head cyclically within its grouped-query KV group as control.
No answer or prediction labels enter selection. Test on the next 128
tables from the same new seed. Mask only the two prediction positions.
Measure paired EM and mean teacher-forced NLL across four targets.
Require positive simultaneous lower bounds for selected deletion NLL
minus intact and control deletion, plus fewer paired hits than intact.
Use Bonferroni-adjusted percentile intervals from 20,000 paired table
draws. Otherwise treat the screen as inconclusive. A head can change
attention without contributing useful values. This test precedes any
attempt at response transfer in this family.
