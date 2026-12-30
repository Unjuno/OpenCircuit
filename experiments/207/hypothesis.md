# Isolate one prompt head
Freeze the two training-selected heads from 206. On 320 original
format tables after 205, seed 19991, compute only head 3 Q and K
from the frozen 70M or 14M first block. Restrict embedding storage
to the prompt alphabet fixed by the generator, reject unseen IDs.
Compare all eight descriptor values against full-width QKV first
block attention on these prompts (max absolute error 1e-5) and
require identical binary triggers. Test the 70M slice controlling
14M head 6. Require positive lower balanced EM gain over intact,
always and the 14M slice and lookup loss below five points.
Bonferroni four, paired 20000 table bootstrap seed 20701.
Report parser separately. Reuse final-position branches for all
decisions and verify the 70M slice path live. No new training.
