# Conditional response vs attention rank
Training diagnostic only on 268. With teacher prefixes compute
gold minus strongest competitor logit margin and full NLL for
each of three targets. Scale attention at all three positions
jointly in time. Evaluate intact, eight single heads from the
selected layer, 268 pair and 27414 pair per donor. If attention
rank suffices, both selected pairs must equal the two largest
single-head mean margin benefits. Report mean pair interaction,
NLL, early/late stability, and correlation of single-head
per-query gains. Flag redundancy when correlation exceeds .8
and joint margin gain fails to exceed best member. No use of
teacher prefixes in any deployed policy. Freeze two top mean
margin heads per model for a new greedy screen.
