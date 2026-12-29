# Phase 15 · Transfer through the vocabulary

Independent alternative to ridge translation. Screen the original 14m and
31m pair on the first 512 distinct 16+2 windows from each of Gutenberg
35 and 219 after line 500. No alignment training. For each model, compute
the final attention or MLP contribution to logits as native logits minus
logits with that residual update removed, including final normalization.
Add 0.25 times the contribution to mean logits. Four matched controls
instead add 0.25 times the corresponding centered full native logits
(native minus mean) or 0.25 times a contribution from an unrelated
prompt. For the latter use a fixed training bank from 1400, sampled with
replacement. Two distinct weighting controls and four unrelated controls.
Require two exclusive transfer-union hits per book, one beyond every
control in each book before advancing to routing. Record individual harm.
This changes branch influence in output space. It cannot establish
hidden-state translation.
