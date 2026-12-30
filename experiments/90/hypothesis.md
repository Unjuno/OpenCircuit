# Does damage from deletion imply benefit from amplification?

SmolLM2 base, phase 85 design on 32 fresh tables seeded 9001/9002.
Compare intact, deletion of head 168 and half-response amplification.
For each query compute log probability of the target normalized over
the three candidate strings. Require both intact minus deleted and
amplified minus intact mean gains to have positive simultaneous
lower bounds. Bootstrap 32 matched tables 20,000 times seed 9001,
Bonferroni 95% over two comparisons. Report paired hits and the sign
of amplification among deletion-sensitive queries descriptively.
Both differences reuse the same logits. Association does not establish
prediction on unseen heads. No learning or scale selection.
