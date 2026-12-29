# Reverse the transfer direction

Freeze head 168 and its control 169 by index across same-base
checkpoints. This tests portability of a source choice without new
search. Add half the Instruct logit response to the stronger base
on 128 fresh tables, seed 4701. Apply phase 44 decision unchanged,
with rescues and losses now relative to base. Require strictly more
paired hits and positive simultaneous NLL gains vs base, Instruct,
mean and control. Report per-query oracle gains separately. If no
new pairs are available, switch away from this fixed transfer menu.
