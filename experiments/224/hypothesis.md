# Factorial timing on the 223 training split
Compare head doubling at neither, first, second or both month
steps. Shared greedy prefix. Require exact branch replay on the
two prior actions. Rank single-step actions by balanced EM, break
ties in favor of second. Require strict gains over both prior
actions and at most two net lookup losses vs intact for further
testing. Report the paired factorial interaction in balanced EM
and descriptive 95% table intervals (20000 draws seed 22401).
No reused validation labels. No fit.
