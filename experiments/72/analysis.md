# The action was available more often than the gate used it

A query-wise oracle using only the incumbent and to70 reached 464
vs 364, leaving 100 possible pair rescues. The actual net fraction
was −1%. Confidence switching at equal volume reached 364. Direct
top probability and margin switching reached 298 and 308. The first
rescued 50 and lost 116. The primary rule failed.

Harm AUC was 0.890 and rescue AUC 0.735, yet the learned threshold
selected only two queries. When the paths disagreed on the first
token there were 121 rescue and 414 harm opportunities. On 1,147
agreements there were 24 and 14 respectively. No agreement was
overridden. This suggests testing a switch based on the second step
of a shared generated prefix. The agreement condition was chosen
after examining these data. It requires a new test book.
