# Post-generation choice
Compare max sequence log probability, plurality with confidence
tie-break, and confidence restricted to attention and margin
(the two paths covering the oracle). Tie order attention, margin,
matched, intact. Compare with attention and a slot selector
trained on other folds (eight contiguous blocks, balanced slot).
Advance a policy if at least two exact hits above both controls.
Select by hits then fewer generated paths then confidence.
No refit on held-out tables. Report harm and slot accuracy.
